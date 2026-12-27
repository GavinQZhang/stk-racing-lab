"""Synthetic races exercise real CPU SGD, restart and public verification."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import train_sectors as trainer
from src.race import race_seed, training_seeds


def config():
    return json.loads(Path("configs/sectors.json").read_text())


def test_schedule_uses_one_shared_engine_deck():
    cfg = config()
    deck = list(training_seeds())[900:4996]
    assert len(set(map(race_seed, deck))) == 4096
    assert np.ravel(trainer.schedule(cfg)).tolist() == deck
    orders = set()
    for init in cfg["seeds"]:
        order = trainer.schedule(cfg, init)
        assert np.shape(order) == (128, 32)
        flat = np.ravel(order).tolist()
        assert sorted(flat) == deck
        orders.add(tuple(flat))
    assert len(orders) == 3


def test_control_variate_is_out_of_sample_and_per_race():
    # E[W | W0=1] = 1, E[W | W0=0] = 1/2, past mean W0 = 1/4.
    past = [(1, 1)] * 32 + [(0, 0)] * 48 + [(1, 0)] * 48
    win = np.array([0, 1, 0], np.uint8)
    control = np.array([1, 0, 1], np.uint8)
    beta, y = trainer.targets(past, win, control)
    assert beta == 0.5 and y.dtype == np.float32
    np.testing.assert_array_equal(y, [-0.375, 1.125, -0.375])
    for h in (past[:-1], [(1, 0)] * 128, [(1, 0), (0, 1)] * 64):
        beta, y = trainer.targets(h, win, control)
        assert beta == 0
        np.testing.assert_array_equal(y, win)


def fake_race(job):
    profiles, mode, members, seed, init = job
    assert profiles.shape == (2, 100)
    assert (mode == "safe") == (not members and init is None)
    truncated = seed % 5 == 0
    rng = np.random.default_rng([init or 0, seed])
    choices = []
    for j in range(seed % 3 if truncated else 8):
        x = np.zeros(64, np.float32)
        x[j] = 2.5
        if mode == "context":
            x[8] = seed % 2
        if members:
            p = trainer.probabilities(x, members[0])
            a = min(int(np.searchsorted(p.cumsum(), rng.random())), 2)
        else:
            a, p = 0, np.array([1, 0, 0], np.float32)
        choices.append((x, a, p))
    win = int(not truncated and (seed + sum(a for _, a, _ in choices)) % 2 == 1)
    row = {
        "difficulty": 2,
        "seed": seed,
        "engine_seed": race_seed(seed),
        "start": 4,
        "finished": int(not truncated),
        "truncated": int(truncated),
        "rank": 5 if truncated else 2 - win,
        "win": win,
        "finish_s": None if truncated else 36.9,
        "passes": 0,
        "events": "[]",
        "options": "".join(str(a) for _, a, _ in choices),
    }
    return row, choices


@pytest.fixture
def study(tmp_path, monkeypatch):
    calls = []

    def synthetic(sample, jobs, workers):
        for job in jobs:
            calls.append((job[1], job[3]))
            yield fake_race(job)

    monkeypatch.setattr(trainer, "isolated", synthetic)
    (tmp_path / "results").mkdir()
    np.savez(tmp_path / "results/solo.npz", profiles=np.zeros((2, 100)))
    cfg = dict(config(), epochs=3, races_per_epoch=6, checkpoints=[1, 3], seeds=[17])
    return tmp_path, cfg, calls


def test_interrupted_commit_replays_exactly_and_skips_completed_races(
    study, monkeypatch
):
    root, cfg, calls = study
    source, out = root / "local", root / "published"
    real_replace = Path.replace

    def interrupt(tmp, path):
        if path == source / "context-17/002.npz":
            raise KeyboardInterrupt
        return real_replace(tmp, path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            trainer.train(root, source, cfg, workers=1)
    assert (source / "context-17/002.tmp").exists()
    assert len(calls) == 18 + 2 * 6
    calls.clear()
    trainer.train(root, source, cfg, workers=2, resume=True)
    assert [mode for mode, _ in calls] == ["context"] * 12 + ["static"] * 18
    calls.clear()
    trainer.train(root, source, cfg, workers=2, resume=True)
    trainer.export(root, source, out, cfg)
    trainer.export(root, source, out, cfg)
    assert not calls
    trainer.train(root, root / "straight", cfg, workers=1)
    assert len(calls) == 54
    assert [s for _, s in calls[18:36]] == [s for _, s in calls[36:]]
    trainer.export(root, root / "straight", root / "expected", cfg)
    for file in (root / "expected").iterdir():
        assert file.read_bytes() == (out / file.name).read_bytes()
    with np.load(out / "static-17.npz") as tape:
        assert not tape["states"][:, :, 8:].any()
        assert 0 < tape["valid"].sum() < 18 * 8
    assert len(trainer.read(out / "baseline.csv")) == 18
    assert len(trainer.read(out / "updates.csv")) == 6


def test_rejects_changed_inputs_and_missing_batch(study):
    root, cfg, calls = study
    source = root / "local"
    trainer.train(root, source, cfg, workers=1)
    calls.clear()
    with pytest.raises(ValueError, match="settings"):
        trainer.train(
            root, source, dict(cfg, training_offset=0), workers=1, resume=True
        )
    (source / "baseline/002.npz").unlink()
    with pytest.raises(ValueError, match="prefix"):
        trainer.train(root, source, cfg, workers=1, resume=True)
    assert not calls


def test_rejects_inconsistent_public_records(study):
    root, cfg, _calls = study
    source, out = root / "local", root / "published"
    trainer.train(root, source, cfg, workers=1)
    trainer.export(root, source, out, cfg)
    for path, field, problem in [
        ("context-17.npz", "oldp", "Behavior policy"),
        ("static-17.npz", "baseline", "Race and tape"),
        ("actors.npz", "static-17-003.1", "actor bytes"),
    ]:
        raw = (out / path).read_bytes()
        with np.load(out / path) as saved:
            data = dict(saved)
        if field == "oldp":
            data[field][data["valid"]] *= 0.9
        else:
            data[field].flat[0] += 1
        np.savez(out / path, **data)
        with pytest.raises(ValueError, match=problem):
            trainer.verify(root, out, cfg)
        (out / path).write_bytes(raw)
    updates = trainer.read(out / "updates.csv")
    updates[0]["beta"] = "0.5"
    trainer.write(out / "updates.csv", updates)
    with pytest.raises(ValueError, match="Update mismatch"):
        trainer.verify(root, out, cfg)
    with pytest.raises(ValueError, match="Refusing to replace"):
        trainer.export(root, source, out, cfg)
    assert trainer.read(out / "updates.csv")[0]["beta"] == "0.5"


def test_first_adjusted_epoch_repeats_one_target_per_visited_gate(study, monkeypatch):
    from src.sector_ppo import SectorPPO

    root, cfg, _ = study
    cfg.update(epochs=5, races_per_epoch=32, checkpoints=[5], modes=["context"])
    batches = []
    original = SectorPPO.update

    def record(self, states, actions, oldp, returns, epoch):
        batches.append((states, actions, oldp, returns))
        return original(self, states, actions, oldp, returns, epoch)

    monkeypatch.setattr(SectorPPO, "update", record)
    source = root / "local"
    trainer.train(root, source, cfg, workers=1)
    records = [
        trainer.load_batch(p) for p in sorted((source / "context-17").glob("*.npz"))
    ]
    assert all(update["beta"] == 0 for _, _, update, _ in records[:4])
    win, baseline = (
        np.concatenate([batch[k] for _, batch, _, _ in records[:4]])
        for k in ("win", "baseline")
    )
    beta = np.cov(win, baseline)[0, 1] / np.var(baseline, ddof=1)
    _, tape, update, _ = records[4]
    assert update["beta"] == pytest.approx(beta) and 0 < beta < 1
    target = tape["win"] - beta * (tape["baseline"] - baseline.mean())
    valid = tape["valid"]
    for observed, key in zip(
        batches[4][:3], ("states", "actions", "oldp"), strict=True
    ):
        np.testing.assert_array_equal(observed, tape[key][valid])
    np.testing.assert_array_equal(
        batches[4][3], np.repeat(target.astype(np.float32), valid.sum(axis=1))
    )

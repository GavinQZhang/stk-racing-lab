"""Synthetic paired races exercise the real search, restart and public replay."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import train_free as trainer
from src.race import race_seed, training_seeds


def config():
    return json.loads(Path("configs/free_line.json").read_text())


def test_matched_engine_schedule():
    cfg = config()
    deck = list(training_seeds())[900 : 900 + 128 * 16]
    assert len(set(map(race_seed, deck))) == 2048
    for init in cfg["seeds"]:
        ordered = trainer.schedule(cfg, init)
        assert np.shape(ordered) == (128, 16)
        np.testing.assert_array_equal(
            np.ravel(ordered), np.random.default_rng(init).permutation(deck)
        )


def synthetic(job):
    profiles, residual, seed = job
    assert profiles.shape == (2, 100) and residual.shape == (44,)
    assert residual.dtype == np.float64
    dnf = seed % 5 == 0
    win = int(not dnf and residual.sum() > 0)
    return {
        "difficulty": 2,
        "seed": seed,
        "engine_seed": race_seed(seed),
        "steps": 1500 if dnf else 390,
        "start": 4,
        "finished": int(not dnf),
        "truncated": int(dnf),
        "rank": 5 if dnf else 2 - win,
        "win": win,
        "finish_s": None if dnf else float(36 - residual.mean()),
        "max_progress_m": 850,
        "progress_m": 850,
        "passes": 0,
        "late_passes": 0,
        "offroad": 0.1,
        "rescues": 0,
        "reward": 5.5,
        "env_return": 1,
        "events": "[]",
        "options": "00" if dnf else "00000000",
    }


@pytest.fixture
def study(tmp_path, monkeypatch):
    calls = []

    def fake(sample, jobs, workers):
        for job in jobs:
            calls.append((job[2], job[1].tobytes()))
            yield synthetic(job)

    monkeypatch.setattr(trainer, "isolated", fake)
    (tmp_path / "results").mkdir()
    np.savez(tmp_path / "results/solo.npz", profiles=np.zeros((2, 100)))
    cfg = dict(config(), epochs=3, pairs=3, checkpoints=[1, 3], seeds=[17])
    return tmp_path, cfg, calls


def test_atomic_restart_and_deterministic_export(study, monkeypatch):
    root, cfg, calls = study
    source, out = root / "local", root / "export"
    original = Path.replace

    def interrupt(tmp, path):
        if path == source / "race-17/002.json":
            raise KeyboardInterrupt
        return original(tmp, path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            trainer.train(root, source, cfg, workers=1)
    assert len(calls) == 12 and (source / "race-17/002.tmp").exists()
    interrupted = calls[6:]
    calls.clear()
    with pytest.raises(ValueError, match="Missing"):
        trainer.export(root, source, out, cfg)
    trainer.train(root, source, cfg, workers=2, resume=True)
    assert len(calls) == 30 and calls[:6] == interrupted
    calls.clear()
    trainer.train(root, source, cfg, workers=2, resume=True)
    trainer.export(root, source, out, cfg)
    trainer.export(root, source, out, cfg)
    assert not calls
    trainer.train(root, root / "straight", cfg, workers=1)
    assert len(calls) == 36 and calls[:6] == calls[18:24]
    for i in range(0, 36, 2):
        assert calls[i][0] == calls[i + 1][0]
    assert [s for s, _ in calls[:18]] == [s for s, _ in calls[18:]]
    trainer.export(root, root / "straight", root / "expected", cfg)
    for p in (root / "expected").iterdir():
        assert p.read_bytes() == (out / p.name).read_bytes()
    with np.load(out / "lines.npz") as lines, np.load(out / "means.npz") as means:
        assert len(lines) == 4 and len(means) == 2
        for name in ("race-17", "win-17"):
            h = means[name]
            assert h.shape == (4, 44) and h.dtype == np.float64
            assert not h[0].any() and h[-1].any()
            for epoch in cfg["checkpoints"]:
                assert lines[f"{name}-{epoch:03d}"].tobytes() == h[epoch].tobytes()


def test_resume_requires_bound_inputs_and_continuous_records(study):
    root, cfg, calls = study
    source = root / "local"
    trainer.train(root, source, cfg, workers=1)
    calls.clear()
    with pytest.raises(ValueError, match="settings"):
        trainer.train(root, source, dict(cfg, limit=2), workers=1, resume=True)
    path = source / "race-17/002.json"
    data = json.loads(path.read_text())
    data["rows"][0]["reward"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Update mismatch"):
        trainer.train(root, source, cfg, workers=1, resume=True)
    path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        trainer.train(root, source, cfg, workers=1, resume=True)
    np.savez(root / "results/solo.npz", profiles=np.ones((2, 100)))
    with pytest.raises(ValueError, match="settings"):
        trainer.train(root, source, cfg, workers=1, resume=True)
    assert not calls


def test_public_replay_checks_scores_metadata_and_all_policy_bytes(study):
    root, cfg, calls = study
    source, out = root / "local", root / "export"
    trainer.train(root, source, cfg, workers=1)
    trainer.export(root, source, out, cfg)
    calls.clear()
    for file, key in [("means.npz", "race-17"), ("lines.npz", "win-17-003")]:
        path = out / file
        original = path.read_bytes()
        with np.load(path) as data:
            values = dict(data)
        values[key].flat[0] = -0.0 if file == "means.npz" else 90
        np.savez(path, **values)
        with pytest.raises(ValueError, match="Policy mismatch"):
            trainer.verify(root, out, cfg)
        path.write_bytes(original)
    path = out / "train.csv"
    original = path.read_bytes()
    for field in ("sign", "pair", "seed", "options", "objective", "env_return"):
        rows = trainer.read(path)
        rows[0][field] = "99"
        trainer.write(path, rows)
        with pytest.raises(ValueError):
            trainer.verify(root, out, cfg)
        path.write_bytes(original)
    updates = trainer.read(out / "updates.csv")
    updates[0]["grad_norm"] = "0"
    trainer.write(out / "updates.csv", updates)
    with pytest.raises(ValueError, match="Update mismatch"):
        trainer.verify(root, out, cfg)
    with pytest.raises(ValueError, match="Refusing to replace"):
        trainer.export(root, source, out, cfg)
    assert not calls


def test_smoke_uses_separate_output_and_both_arms(study, monkeypatch):
    root, cfg, calls = study
    (root / "configs").mkdir()
    (root / "configs/free_line.json").write_text(json.dumps(cfg))
    monkeypatch.chdir(root)
    for out in ("runs/free", "runs/free/try"):
        monkeypatch.setattr(sys, "argv", ["train_free", "--smoke", "--out", out])
        with pytest.raises(SystemExit):
            trainer.main()
    monkeypatch.setattr(sys, "argv", ["train_free", "--smoke"])
    trainer.main()
    updates = trainer.read(root / "runs/free-smoke/export/updates.csv")
    assert len(calls) == 16 and len(updates) == 4
    assert {u["run"] for u in updates} == {"race-17", "win-17"}
    assert not (root / "runs/free").exists()

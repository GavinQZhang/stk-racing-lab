"""Run real world-model updates on synthetic batches without an STK process."""

import json
import sys
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import train_tail as trainer
from scripts.analyze import read, write
from scripts.efficiency import Trial, collect
from scripts.freeze import sha256
from scripts.sprint_eval import load
from scripts.train_sprint import schedule
from src.imagination import LOCAL
from src.race import race_seed
from src.sprint import DIM, load_actor


def synthetic(job):
    params, pairs, seed = job
    assert len(pairs) == 4
    rng = np.random.default_rng([seed, pairs[0][1]])
    x = rng.standard_normal((28, DIM), dtype=np.float32)
    x[:, LOCAL:] = 0
    x[:, LOCAL] = 3
    actions = rng.integers(9, size=len(x))
    rewards = x[:, 0] + params[-1][actions]
    cut = np.zeros(len(x), dtype=np.float32)
    cut[6::7] = 1
    rows = [
        {
            "difficulty": d,
            "seed": s,
            "engine_seed": race_seed(s),
            "steps": 30,
            "decisions": 7,
            "training_return": float(r.sum()),
            "start": 4,
            "finished": 1,
            "rank": 2,
            "win": 0,
        }
        for (d, s), r in zip(pairs, rewards.reshape(4, 7), strict=True)
    ]
    return rows, (x, actions, rewards, np.roll(x, -1, axis=0), cut, cut, cut * 0)


class SyntheticPool:
    def __init__(self):
        self.calls = 0

    def map(self, fn, jobs, chunksize):
        assert fn is collect and chunksize == 1
        self.calls += len(jobs)
        return list(map(synthetic, jobs))


@pytest.fixture
def pool(monkeypatch):
    torch.set_num_threads(1)
    pool = SyntheticPool()

    def context(method):
        assert method == "forkserver"

        def create(workers, maxtasksperchild):
            assert workers == 6 and maxtasksperchild == 1
            return nullcontext(pool)

        return SimpleNamespace(Pool=create, set_forkserver_preload=lambda _: None)

    monkeypatch.setattr(trainer, "mp", SimpleNamespace(get_context=context))
    return pool


def test_smoke_cli_and_resume(tmp_path, pool, monkeypatch):
    command = ["train_tail", "--smoke", "--out", str(tmp_path / "tail")]
    monkeypatch.setattr(sys, "argv", command)
    trainer.main()
    folder = tmp_path / "tail-smoke"
    assert not (tmp_path / "tail").exists()
    assert pool.calls == 9
    assert trainer.verify(Path("."), folder / "export", smoke=True) == 36
    command.append("--resume")
    trainer.main()
    assert pool.calls == 9
    path = folder / "full-37/settings.json"
    spec = load(path)
    spec["config"]["tail"]["variants"]["quarter"] = 0
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="configuration"):
        trainer.main()
    assert pool.calls == 9


def test_private_weight_on_resume_and_original_progress(tmp_path, pool):
    args = Namespace(root=Path("."), out=tmp_path, workers=6, resume=False)
    cfg, base = trainer.settings(args.root)
    cfg["races_per_epoch"] = 4
    cfg["model"].update(model_updates=1, actor_updates=2, minibatch=8, value_epochs=1)
    decks = schedule(base, 17, "mixed")
    trial = trainer.TailTrial("quarter", 17, cfg, base, args)
    for ep in range(1, 6):
        trial.run(ep, decks[ep - 1][:4], pool, 0)
        assert trial.learner.cfg.get("tail_weight") == (None if ep <= 4 else 0.25)
    snapshot = trial.state.read_bytes()
    trial.run(6, decks[5][:4], pool, 0)
    trial.state.write_bytes(snapshot)
    args.resume = True
    restored = trainer.TailTrial("quarter", 17, cfg, base, args)
    assert restored.epoch == 5
    assert "tail_weight" not in restored.learner.cfg
    restored.run(6, decks[5][:4], pool, 0)
    assert "tail_weight" not in cfg["model"]
    assert restored.learner.cfg["tail_weight"] == 0.25
    assert restored.learner.policy_opt.param_groups[0]["lr"] == pytest.approx(
        cfg["model"]["actor_lr"] * (1 - 0.7 * 5 / 63)
    )
    torch.testing.assert_close(
        restored.learner.checkpoint(), trial.learner.checkpoint(), rtol=0, atol=0
    )


def world_archive(root, pool):
    """Build the independent reference in both local and published layouts."""
    cfg = load(root / "configs/imagination.json")
    base = load(root / "configs/sprint.json")
    args = Namespace(root=root, out=root / "original", workers=2, resume=False)
    dest = root / "results/efficiency"
    dest.mkdir(parents=True)
    records = {"train.csv": [], "updates.csv": []}
    setup, actors = {}, {}
    for seed in cfg["seeds"]:
        trial = Trial("world", seed, cfg, base, args)
        for ep, deck in enumerate(schedule(base, seed, "mixed")[:16], 1):
            trial.run(ep, deck, pool, 3)
        setup[trial.name] = {"initial_sha256": sha256(trial.folder / "epoch-000.npz")}
        for key, rows in records.items():
            rows.extend(dict(run=trial.name, **r) for r in read(trial.folder / key))
        for ep in (4, 8, 16):
            for i, p in enumerate(load_actor(trial.folder / f"epoch-{ep:03d}.npz")):
                actors[f"{trial.name}-{ep:03d}.{i}"] = p
    for key, rows in records.items():
        write(dest / key, rows)
    (dest / "setup.json").write_text(json.dumps(setup))
    np.savez(dest / "actors.npz", **actors)
    return args.out


def test_all_starts_actors_and_original_log_prefixes(tmp_path, pool):
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in ("imagination.json", "sprint.json", "tail.json"):
        cfg = load(Path("configs") / name)
        if name == "imagination.json":
            cfg["model"].update(
                model_updates=1,
                actor_updates=1,
                minibatch=32,
                value_epochs=1,
                windows=40,
            )
        (configs / name).write_text(json.dumps(cfg))
    args = Namespace(
        root=tmp_path, out=tmp_path / "local", workers=6, resume=False, smoke=False
    )
    trainer.train(args)
    assert pool.calls * 4 == 3456
    source = world_archive(tmp_path, pool)
    out = tmp_path / "export"
    assert trainer.export(tmp_path, args.out, out, source=source) == 3456
    assert trainer.verify(tmp_path, out) == 3456
    with np.load(out / "actors.npz") as z:
        assert len(z.files) == 54 * 6
    assert len(read(out / "updates.csv")) == 144
    for file, run, ep, field, error in [
        ("train.csv", "quarter-37", 5, "training_return", "Original training race"),
        ("updates.csv", "zero-17", 5, "model_loss", "Original update"),
        ("updates.csv", "full-73", 16, "policy_loss", "Original update"),
        ("updates.csv", "quarter-17", 8, "updates", "counters"),
        ("train.csv", "zero-73", 16, "engine_seed", "Invalid training race"),
    ]:
        path = out / file
        original = path.read_bytes()
        rows = read(path)
        row = next(r for r in rows if r["run"] == run and int(r["epoch"]) == ep)
        row[field] = "99999"
        write(path, rows)
        with pytest.raises(ValueError, match=error):
            trainer.verify(tmp_path, out)
        path.write_bytes(original)
    with np.load(out / "actors.npz") as z:
        actors = dict(z)
    actors["quarter-37-007.0"].flat[0] += 1
    np.savez(out / "actors.npz", **actors)
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        trainer.verify(tmp_path, out)
    with pytest.raises(ValueError, match="Refusing to replace"):
        trainer.export(tmp_path, args.out, out)

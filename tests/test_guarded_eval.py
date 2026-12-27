"""Exercise the paired checkpoint protocol without starting a simulator."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts import guarded_eval as ev
from scripts.analyze import read, write
from scripts.sprint_eval import load
from src.sprint import DIM, HIDDEN, N_ACTIONS


def test_split_skips_old_and_new_engine_aliases(monkeypatch):
    monkeypatch.setattr(ev.sector_eval, "used_seeds", lambda _: {0})
    monkeypatch.setattr(
        ev.sector_eval, "split_ids", lambda *_: {"camera": [1], "test": [2]}
    )
    monkeypatch.setattr(
        ev.free_eval, "split_ids", lambda *_: {"qualify": [3], "test": [4]}
    )
    monkeypatch.setattr(ev, "race_seed", lambda s: 5 if s == 66006 else s % 66000)
    assert ev.split_ids(Path(".")) == [66005, *range(66007, 66134)]


@pytest.fixture
def trial(tmp_path, monkeypatch):
    out = tmp_path / "runs/guarded-eval"
    old = tmp_path / "results/efficiency"
    configs = tmp_path / "configs"
    for folder in (out, old, configs):
        folder.mkdir(parents=True)
    cfg = dict(load(Path("configs/guarded.json")), panel=2)
    study = {"seeds": [17], "checkpoints": [1, 64]}
    (configs / "guarded.json").write_text(json.dumps(cfg))
    (configs / "imagination.json").write_text(json.dumps(study))
    (configs / "sprint.json").write_text("{}")
    for name in ("setup.json", "train.csv", "updates.csv"):
        (out / name).touch()
    shapes = (
        (HIDDEN, DIM),
        HIDDEN,
        (HIDDEN, HIDDEN),
        HIDDEN,
        (N_ACTIONS, HIDDEN),
        N_ACTIONS,
    )
    for folder, arms in [(old, cfg["controls"]), (out, cfg["variants"])]:
        np.savez(
            folder / "actors.npz",
            **{
                f"{arm}-17-{epoch:03d}.{i}": np.full(shape, epoch, np.float32)
                for arm in arms
                for epoch in study["checkpoints"]
                for i, shape in enumerate(shapes)
            },
        )
    monkeypatch.setattr(ev, "split_ids", lambda _: [66001, 66002])
    calls = []

    def pool(fn, jobs, workers):
        assert fn is ev.sprint_eval.run_one and workers == 2
        assert (out / "manifest.json").is_file() and not (out / "tested.json").exists()
        for root, method, params, d, seed in jobs:
            folder = old if method.split("-")[0] in cfg["controls"] else out
            assert params == (folder / "actors.npz", [method])
            actor = ev.sprint_eval.lineup(root, method, params, seed)
            assert actor.members[0][-1][0] == int(method[-3:])
            calls.append((method, d, seed))
            yield {
                "method": method,
                "difficulty": d,
                "seed": seed,
                "engine_seed": ev.race_seed(seed),
                "steps": 340 if d == 1 else 1500,
                "start": 4,
                "finished": 2 - d,
                "truncated": d - 1,
                "rank": 1 if d == 1 else 5,
                "win": 2 - d,
                "finish_s": 32.5 if d == 1 else None,
                "max_progress_m": 880,
                "progress_m": 880,
                "passes": 0,
                "late_passes": 0,
                "offroad": 0.1,
                "rescues": 0,
                "reward": 1,
                "env_return": 3,
                "events": "[]",
            }

    monkeypatch.setattr(ev.sprint_eval, "isolated", pool)
    return Namespace(root=tmp_path, out=out, workers=2), calls


def test_lock_resume_every_checkpoint_and_read_only_replay(trial, monkeypatch):
    args, calls = trial
    original = ev.sprint_eval.isolated

    def interrupt(fn, jobs, workers):
        yield from original(fn, jobs[:3], workers)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(ev.sprint_eval, "isolated", interrupt)
        with pytest.raises(InterruptedError):
            ev.run(args)
    test = args.out / "test.csv"
    prefix = test.read_bytes()
    assert len(read(test)) == 3 and not (args.out / "tested.json").exists()
    with pytest.raises(ValueError):
        ev.verify(args.root, args.out)
    for broken in (prefix[:-1], prefix.splitlines(keepends=True)[0]):
        test.write_bytes(broken)
        with pytest.raises(ValueError):
            ev.run(args)
        assert test.read_bytes() == broken
    test.write_bytes(prefix)
    for path in (
        args.root / "results/efficiency/actors.npz",
        args.out / "actors.npz",
        args.root / "configs/guarded.json",
        args.out / "updates.csv",
    ):
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        with pytest.raises(ValueError, match="manifest.json"):
            ev.run(args)
        path.write_bytes(data)
    rows = ev.run(args)
    spec = load(args.out / "manifest.json")
    assert len(rows) == len(set(calls)) == len(calls) == 40
    assert spec["engine_seeds"] == list(map(ev.race_seed, spec["seeds"]))
    assert calls == [
        (m, d, s) for m in spec["methods"] for d in (1, 2) for s in spec["seeds"]
    ]
    assert test.read_bytes().startswith(prefix)
    snapshot = {p: p.stat().st_mtime_ns for p in args.out.iterdir()}
    assert ev.verify(args.root, args.out) == ev.run(args) == rows
    assert snapshot == {p: p.stat().st_mtime_ns for p in args.out.iterdir()}


def test_refuse_unbound_changed_and_incomplete_results(trial):
    args, calls = trial
    test = args.out / "test.csv"
    test.touch()
    with pytest.raises(ValueError, match="manifest.json"):
        ev.run(args)
    test.unlink()
    rows = ev.run(args)
    calls.clear()
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], reward=9), *rows[1:]]):
        write(test, bad)
        with pytest.raises(ValueError):
            ev.run(args)
    assert not calls
    (args.out / "tested.json").unlink()
    write(test, [dict(rows[0], rank=5, win=0), *rows[1:]])
    with pytest.raises(ValueError, match="Invalid"):
        ev.run(args)
    assert not calls and not (args.out / "tested.json").exists()

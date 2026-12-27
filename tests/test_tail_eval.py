"""Exercise the paired terminal-value protocol without an engine."""

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import tail_eval as ev
from scripts.analyze import read, write
from scripts.sprint_eval import load
from src import sprint
from src.driver import HOLD


def test_split_excludes_earlier_studies_and_fresh_engine_aliases(monkeypatch):
    monkeypatch.setattr(ev.sector_eval, "used_seeds", lambda _: {0})
    monkeypatch.setattr(
        ev.sector_eval, "split_ids", lambda *_: {"camera": [1], "test": [2]}
    )
    monkeypatch.setattr(
        ev.free_eval, "split_ids", lambda *_: {"screen": [3], "qualify": [4]}
    )
    monkeypatch.setattr(ev.guarded_eval, "split_ids", lambda _: [5])
    monkeypatch.setattr(ev, "race_seed", lambda s: 6 if s == 68007 else s % 68000)
    assert ev.split_ids(Path(".")) == [68006, *range(68008, 68103)]


def test_counter_uses_greedy_requests_including_final_partial_hold(monkeypatch):
    choices = iter((0, 0, 3, 5, 6, 8, 1))
    monkeypatch.setattr(sprint, "features", lambda *_: None)
    monkeypatch.setattr(sprint, "vote", lambda *_: np.eye(9)[next(choices)])
    monkeypatch.setattr(sprint.SprintDriver, "drive", lambda self, obs, a: a)
    actor = ev.CountedActor(())
    assert [actor.act({"phase": p}) for p in (0, 1, 1)] == [5, 5, 5]
    assert (actor.decisions, actor.lifts) == (0, 0)
    actions = [actor.act({"phase": 2}) for _ in range(6 * HOLD + 1)]
    assert actions == [k for k in (0, 0, 3, 5, 6, 8) for _ in range(HOLD)] + [1]
    assert (actor.decisions, actor.lifts) == (7, 4)


def test_full_schedule_includes_each_common_checkpoint_once(tmp_path, monkeypatch):
    for name in ("actors.npz", "setup.json", "train.csv", "updates.csv"):
        (tmp_path / name).touch()
    monkeypatch.setattr(ev, "split_ids", lambda _: list(range(96)))
    monkeypatch.setattr(
        ev, "load_members", lambda _, names: [(np.zeros(1),)] * len(names)
    )
    entries, spec = ev.plan(Path("."), tmp_path)
    assert set(entries) == {
        f"{arm}-{seed}-{epoch:03d}"
        for seed in (17, 37, 73)
        for arm in ("full", "quarter", "zero")
        for epoch in (4, 5, 6, 7, 8, 16)
        if arm == "full" or epoch > 4
    }
    assert len(entries) * len(spec["difficulties"]) * len(spec["seeds"]) == 9216


@pytest.fixture
def trial(tmp_path, monkeypatch):
    out = tmp_path / "runs/tail-eval"
    configs = tmp_path / "configs"
    out.mkdir(parents=True)
    configs.mkdir()
    cfg = dict(load(Path("configs/tail.json")), panel=2, checkpoints=[4, 5])
    (configs / "tail.json").write_text(json.dumps(cfg))
    (configs / "imagination.json").write_text('{"seeds":[17]}')
    (configs / "sprint.json").write_text("{}")
    for name in ("setup.json", "train.csv", "updates.csv"):
        (out / name).touch()
    h = sprint.HIDDEN
    shapes = ((h, sprint.DIM), h, (h, h), h, (9, h), 9)
    params = {
        f"{arm}-17-{epoch:03d}.{i}": np.zeros(shape, np.float32)
        for arm in cfg["variants"]
        for epoch in cfg["checkpoints"]
        for i, shape in enumerate(shapes)
    }
    for i, arm in enumerate(cfg["variants"]):
        params[f"{arm}-17-005.5"][i + 1] = 1
    np.savez(out / "actors.npz", **params)
    monkeypatch.setattr(ev, "split_ids", lambda _: [68001, 68002])
    monkeypatch.setattr(sprint, "features", lambda *_: np.zeros(sprint.DIM, np.float32))
    monkeypatch.setattr(sprint.SprintDriver, "drive", lambda self, obs, a: a)
    calls = []

    def pool(fn, jobs, workers):
        assert fn is ev.run_one and workers == 2
        assert (out / "manifest.json").exists() and not (out / "tested.json").exists()
        for job in jobs:
            _, method, archive, d, s = job
            assert archive == out / "actors.npz"
            calls.append((method, d, s))
            yield fn(job)

    def make(d):
        return SimpleNamespace(
            unwrapped=SimpleNamespace(config=SimpleNamespace(difficulty=d)),
            close=lambda: None,
        )

    def rollout(env, seed, actor):
        done = env.unwrapped.config.difficulty == 1
        steps = 340 if done else 1500
        for i in range(steps):
            actor.act({"phase": 1 if i < 20 else 2})
        return {
            "seed": seed,
            "engine_seed": ev.race_seed(seed),
            "steps": steps,
            "start": 4,
            "finished": int(done),
            "truncated": int(not done),
            "rank": 1 if done else 5,
            "win": int(done),
            "finish_s": 32.5 if done else None,
            "max_progress_m": 880,
            "progress_m": 880,
            "passes": 1,
            "late_passes": 1,
            "offroad": 0.1,
            "rescues": 0,
            "reward": 1,
            "env_return": 3,
        }, [{"rival": 1, "ahead_s": 6, "confirmed_s": 7, "rank": 2}]

    monkeypatch.setattr(ev.sprint_eval, "isolated", pool)
    monkeypatch.setattr(ev, "make_race", make)
    monkeypatch.setattr(ev, "rollout", rollout)
    return Namespace(root=tmp_path, out=out, workers=2, verify=False), calls


def test_shared_checkpoint_must_match_before_lock(trial):
    args, calls = trial
    archive = args.out / "actors.npz"
    with np.load(archive) as data:
        params = dict(data)
    params["zero-17-004.5"][0] += 1
    np.savez(archive, **params)
    with pytest.raises(ValueError, match="shared checkpoint"):
        ev.run(args)
    assert not calls and not (args.out / "manifest.json").exists()


def test_resume_preserves_manifest_and_counts_and_replays_read_only(trial, monkeypatch):
    args, calls = trial
    pool = ev.sprint_eval.isolated

    def interrupt(fn, jobs, workers):
        yield from pool(fn, jobs[:3], workers)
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
        args.out / "actors.npz",
        args.root / "configs/tail.json",
        args.out / "updates.csv",
    ):
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        with pytest.raises(ValueError, match="manifest.json"):
            ev.run(args)
        path.write_bytes(raw)
    rows = ev.run(args)
    assert test.read_bytes().startswith(prefix)
    spec = load(args.out / "manifest.json")
    assert spec["engine_seeds"] == list(map(ev.race_seed, spec["seeds"]))
    assert calls == [
        (m, d, s) for m in spec["methods"] for d in (1, 2) for s in spec["seeds"]
    ]
    assert len(rows) == len(set(calls)) == 16
    for row in rows:
        assert list(row) == ev.FIELDS
        assert int(row["decisions"]) == (int(row["steps"]) - 20 + HOLD - 1) // HOLD
        lift = row["method"] in ("full-17-004", "zero-17-005")
        assert int(row["lifts"]) == int(row["decisions"]) * lift
    snapshot = {p: p.stat().st_mtime_ns for p in args.out.iterdir()}
    args.verify = True
    assert ev.run(args) == ev.verify(args.root, args.out) == rows
    assert snapshot == {p: p.stat().st_mtime_ns for p in args.out.iterdir()}


def test_reject_unbound_incomplete_or_corrupt_races(trial):
    args, calls = trial
    test = args.out / "test.csv"
    test.touch()
    with pytest.raises(ValueError, match="manifest.json"):
        ev.run(args)
    test.unlink()
    rows = ev.run(args)
    calls.clear()
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], lifts=1), *rows[1:]]):
        write(test, bad)
        with pytest.raises(ValueError):
            ev.run(args)
    tested = args.out / "tested.json"
    tested.unlink()
    for invalid in (
        {"lifts": -1},
        {"lifts": 108},
        {"decisions": 0},
        {"decisions": 340},
        {"rank": 5, "win": 0},
        {"engine_seed": -1},
        {"extra": 1},
    ):
        write(test, [dict(rows[0], **invalid), *rows[1:]])
        with pytest.raises(ValueError, match="Invalid"):
            ev.run(args)
    assert not calls and not tested.exists()


def test_source_change_during_collection_blocks_certification(trial, monkeypatch):
    args, calls = trial
    pool = ev.sprint_eval.isolated

    def change_source(fn, jobs, workers):
        yield from pool(fn, jobs, workers)
        (args.out / "updates.csv").write_text("changed\n")

    monkeypatch.setattr(ev.sprint_eval, "isolated", change_source)
    with pytest.raises(ValueError, match="manifest.json"):
        ev.run(args)
    assert len(calls) == 16
    (args.out / "updates.csv").write_text("")
    with pytest.raises(ValueError, match="tested.json"):
        ev.verify(args.root, args.out)
    assert not (args.out / "tested.json").exists()

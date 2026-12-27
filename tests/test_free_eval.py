"""Replay synthetic training and level-2 selection without launching the game."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts import free_eval as ev
from scripts import sector_eval, train_free
from scripts.analyze import read, write
from scripts.freeze import sha256
from src.sprint import DIM, HIDDEN, N_ACTIONS

IDS = {"screen": [11, 12], "qualify": [21, 22], "test": [31, 32]}
WINNERS = {"race": "race-mean", "win": "win-37", "overall": "race-mean"}


def test_split_excludes_earlier_panels_and_aliases(monkeypatch):
    monkeypatch.setattr(sector_eval, "used_seeds", lambda _: {100})
    monkeypatch.setattr(sector_eval, "split_ids", lambda *_: {**IDS, "camera": [41]})
    aliases = {101: 11, 102: 22, 103: 31, 104: 41, 106: 105, 109: 107}
    monkeypatch.setattr(ev, "race_seed", lambda seed: aliases.get(seed, seed))
    cfg = {"seed_start": 100, "screen": 1, "qualify": 1, "test": 2}
    assert ev.split_ids(Path("."), cfg) == {
        "screen": [105],
        "qualify": [107],
        "test": [108, 110],
    }
    with pytest.raises(ValueError, match="Insufficient"):
        ev.split_ids(Path("."), dict(cfg, seed_start=65535))


def race(seed, rank=2, options="00000000"):
    return {
        "difficulty": 2,
        "seed": seed,
        "engine_seed": ev.race_seed(seed),
        "steps": 340,
        "start": 4,
        "finished": 1,
        "truncated": 0,
        "rank": rank,
        "win": int(rank == 1),
        "finish_s": 34.0,
        "max_progress_m": 880,
        "progress_m": 880,
        "passes": 0,
        "late_passes": 0,
        "offroad": 0.1,
        "rescues": 0,
        "reward": 1,
        "env_return": 5.0,
        "events": "[]",
        "options": options,
    }


def bundle(folder, winners, shapes):
    folder.mkdir()
    members = {name: [name + "-032"] for name in winners.values()}
    np.savez(
        folder / "actors.npz",
        **{
            f"{labels[0]}.{i}": np.zeros(shape, dtype=np.float32)
            for labels in members.values()
            for i, shape in enumerate(shapes)
        },
    )
    ev.lock(
        folder / "frozen.json",
        {
            "winners": winners,
            "members": members,
            "actors_sha256": sha256(folder / "actors.npz"),
            "profiles_sha256": sha256(folder.parent / "solo.npz"),
        },
        True,
    )


@pytest.fixture
def trial(tmp_path, monkeypatch):
    cfg = json.loads(Path("configs/free_line.json").read_text())
    cfg.update(
        seeds=[37, 17, 73],
        arms=["win", "race"],
        epochs=2,
        pairs=2,
        checkpoints=[1, 2],
        screen=2,
        qualify=2,
        test=2,
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/free_line.json").write_text(json.dumps(cfg))
    results = tmp_path / "results"
    results.mkdir()
    np.savez(results / "solo.npz", profiles=np.zeros((2, 100)))
    bundle(
        results / "sectors",
        {"context": "context-17", "static": "static-37"},
        [(64, 64), 64, (32, 64), 32, (3, 32), 3],
    )
    bundle(
        results / "sprint",
        {"2": "hard", "overall": "easy"},
        [
            (HIDDEN, DIM),
            HIDDEN,
            (HIDDEN, HIDDEN),
            HIDDEN,
            (N_ACTIONS, HIDDEN),
            N_ACTIONS,
        ],
    )

    def training(fn, jobs, workers):
        for (_, _, seed), rank in zip(jobs, (1, 2, 2, 4), strict=True):
            yield race(seed, rank)

    monkeypatch.setattr(train_free, "isolated", training)
    local, out = tmp_path / "local", results / "free"
    train_free.train(tmp_path, local, cfg, workers=2)
    train_free.export(tmp_path, local, out, cfg)
    with np.load(out / "lines.npz") as saved:
        lines = dict(saved)
    mean = np.mean([lines[f"race-{s}-002"] for s in cfg["seeds"]], axis=0)
    ablated = mean.copy()
    ablated[15:19] = 0
    calls = []

    def free(job):
        profiles, residual, seed = job
        assert profiles.shape == (2, 100)
        calls.append((seed, residual.copy()))
        if seed in IDS["screen"]:
            win = any(
                np.array_equal(residual, lines[f"race-{s}-002"]) for s in cfg["seeds"]
            )
        elif seed in IDS["qualify"]:
            win = np.array_equal(residual, mean)
        else:
            # The overall winner cannot change when another method sweeps the test.
            win = np.array_equal(residual, lines["win-17-001"])
        return race(seed, 1 if win else 2)

    def baseline(job):
        _, mode, members, seed, init = job
        assert init is None and seed in IDS["test"] and mode in ev.BASELINES
        assert len(members) == int(mode in ("context", "static", "specialist"))
        calls.append((seed, mode))
        options = sector_eval.fixed_options(mode, members)
        return race(seed, options="12000000" if options is None else options), []

    def pool(fn, jobs, workers):
        assert fn is ev.sample and workers == 2
        for job in jobs:
            if job[3] in IDS["test"]:
                assert (out / "frozen.json").is_file()
            yield fn(job)

    monkeypatch.setattr(ev, "split_ids", lambda *_: IDS)
    monkeypatch.setattr(ev.free_rollout, "sample", free)
    monkeypatch.setattr(ev.sector_rollout, "sample", baseline)
    monkeypatch.setattr(sector_eval, "isolated", pool)
    args = Namespace(root=tmp_path, out=out, workers=2, stage="all")
    return args, cfg, calls, ablated


def test_stages_replay_ensemble_and_ablation(trial):
    args, cfg, calls, ablated = trial
    out = args.out
    args.stage = "screen"
    chosen = ev.run(args)["chosen"]
    assert chosen["race-17"] == "race-17-002"
    assert chosen["win-17"] == "win-17-001"
    assert not (out / "qualify.csv").exists()
    args.stage = "qualify"
    decision = ev.run(args)
    assert decision["winners"] == WINNERS
    assert decision["specialist"]["name"] == "hard"
    assert decision["members"]["race-mean"] == [f"race-{s}-002" for s in cfg["seeds"]]
    assert not (out / "test.csv").exists()
    args.stage = "test"
    assert ev.run(args) == decision
    assert len(calls) == 24 + 16 + 28
    test = read(out / "test.csv")
    assert [(r["method"], int(r["seed"])) for r in test] == [
        (method, seed)
        for method in [*decision["members"], *ev.BASELINES, "ablated"]
        for seed in IDS["test"]
    ]
    assert [r["method"] for r in test if r["win"] == "1"] == ["win-17"] * 2
    for _, residual in calls[-2:]:
        np.testing.assert_array_equal(residual, ablated)
    snapshot = {p: p.stat().st_mtime_ns for p in out.iterdir()}
    calls.clear()
    args.stage = "all"
    assert ev.verify(args.root, out, cfg) == ev.run(args) == decision
    assert not calls and {p: p.stat().st_mtime_ns for p in out.iterdir()} == snapshot


def test_ties_use_config_order_before_means(trial, monkeypatch):
    args, _, _, _ = trial
    monkeypatch.setattr(ev.free_rollout, "sample", lambda job: race(job[2]))
    assert ev.run(args)["winners"] == {
        "race": "race-37",
        "win": "win-37",
        "overall": "win-37",
    }


@pytest.mark.parametrize("stage", ev.PANELS)
def test_verified_resume_does_not_rerun_completed_races(trial, monkeypatch, stage):
    args, _, calls, _ = trial
    original = sector_eval.isolated

    def interrupt(fn, jobs, workers):
        for row in original(fn, jobs, workers):
            yield row
            if sum(seed in IDS[stage] for seed, _ in calls) == 3:
                raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(sector_eval, "isolated", interrupt)
        with pytest.raises(InterruptedError):
            ev.run(args)
    path = args.out / f"{stage}.csv"
    prefix = path.read_bytes()
    assert len(read(path)) == 3
    actors = args.root / "results/sprint/frozen.json"
    raw = actors.read_bytes()
    data = json.loads(raw)
    data["winners"]["2"] = "easy"
    actors.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="eval-inputs.json"):
        ev.run(args)
    actors.write_bytes(raw)
    assert ev.run(args)["winners"] == WINNERS
    assert path.read_bytes().startswith(prefix)
    assert len(calls) == 24 + 16 + 28


def test_rejects_stale_records_and_unbound_races(trial):
    args, cfg, calls, _ = trial
    out = args.out
    (out / "test.csv").touch()
    with pytest.raises(ValueError, match="without frozen"):
        ev.run(args)
    (out / "test.csv").unlink()
    ev.run(args)
    calls.clear()
    for name in ("split", "eval-inputs", "screened", "frozen", "tested"):
        path = out / f"{name}.json"
        original = path.read_bytes()
        path.write_text("{}")
        with pytest.raises(ValueError, match=name):
            ev.run(args)
        assert path.read_text() == "{}"
        path.write_bytes(original)
    for name in ("train", *ev.PANELS):
        path = out / f"{name}.csv"
        original = path.read_bytes()
        rows = read(path)
        # Even edits that leave the competition score unchanged must fail.
        write(path, [dict(rows[0], reward="8"), *rows[1:]])
        with pytest.raises(ValueError):
            ev.verify(args.root, out, cfg)
        path.write_bytes(original)
    test = out / "test.csv"
    write(test, read(test)[:-1])
    with pytest.raises(ValueError, match="Missing"):
        ev.run(args)
    assert not calls

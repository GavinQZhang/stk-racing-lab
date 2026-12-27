"""Synthetic fresh-process results exercise the protocol without launching STK."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts import branches, solo_search, sprint_eval, time_eval, transfer_eval
from scripts import sector_eval as ev
from scripts.analyze import read, write
from scripts.freeze import sha256
from scripts.sprint_eval import load
from scripts.train_sectors import check_rows
from src.sprint import DIM, HIDDEN, N_ACTIONS


def test_split_excludes_prior_panels_and_engine_aliases(monkeypatch):
    monkeypatch.setattr(sprint_eval, "prior_engine_seeds", lambda _: {100})
    monkeypatch.setattr(sprint_eval, "split_ids", lambda _: {"camera": [101]})
    monkeypatch.setattr(time_eval, "fresh_panel", lambda *_: {"test": [102]})
    monkeypatch.setattr(branches, "panel", lambda _: [103])
    monkeypatch.setattr(
        transfer_eval, "split_ids", lambda *_: {"qualify": [104], "test": [105]}
    )
    # 106 is a solo alias. Other collisions cross newly reserved panels.
    aliases = {106: solo_search.SEED, 107: 104, 109: 108, 112: 110}
    monkeypatch.setattr(ev, "race_seed", lambda seed: aliases.get(seed, seed))
    cfg = {"seed_start": 100, "screen": 1, "qualify": 1, "test": 2, "camera": 1}
    assert ev.split_ids(Path("."), cfg) == {
        "screen": [108],
        "qualify": [110],
        "test": [111, 113],
        "camera": [114],
    }
    with pytest.raises(ValueError, match="Insufficient"):
        ev.split_ids(Path("."), dict(cfg, seed_start=65535))


IDS = {"screen": [11, 12], "qualify": [21, 22], "test": [31, 32], "camera": [41]}
WINNERS = {"context": "context-vote", "static": "static-37", "overall": "static-37"}


def synthetic(job):
    profiles, mode, members, seed, init = job
    assert profiles.shape == (2, 100) and init is None and isinstance(members, tuple)
    assert seed not in IDS["camera"]
    values = tuple(int(p[-1][0]) for p in members)
    if mode == "specialist":
        assert values == (8, 9)
    elif mode in ev.BASELINES:
        assert not values
    else:
        assert mode in ("context", "static") and len(values) in (1, 3)
    if seed in IDS["screen"]:
        # Only the later-listed context checkpoint wins. Static scores tie.
        win = mode == "context" and values[0] % 1000 == 32
    elif seed in IDS["qualify"]:
        win = mode == "static" or (len(values) == 3 and seed == 21)
    else:
        # A different context model dominates the test. It cannot win qualification.
        win = mode == "context" and values == (17032,)
    cap = mode == "safe" and seed == 32
    options = {
        "context": "11200001",
        "static": "00000000",
        "arc": "00000000",
        "safe": "000" if cap else "00000000",
    }
    return {
        "difficulty": 2,
        "seed": seed,
        "engine_seed": ev.race_seed(seed),
        "steps": 1500 if cap else 340,
        "start": 4,
        "finished": int(not cap),
        "truncated": int(cap),
        "rank": 5 if cap else 2 - win,
        "win": int(win),
        "finish_s": None if cap else 32.5,
        "max_progress_m": 880,
        "progress_m": 880,
        "passes": 1,
        "late_passes": 1,
        "offroad": 0.2,
        "rescues": 0,
        "reward": 85.0,
        "env_return": 31.7,
        "events": '[{"rival":2,"ahead_s":7,"confirmed_s":8,"rank":2}]',
        "options": options.get(mode, ""),
    }, []


def bundle(path, shapes, actors):
    np.savez(
        path,
        **{
            f"{name}.{i}": np.full(shape, value, dtype=np.float32)
            for name, value in actors.items()
            for i, shape in enumerate(shapes)
        },
    )


@pytest.mark.parametrize("mode", ["context", "static", "arc", "safe"])
def test_sector_finish_requires_all_gates_and_timeout_accepts_prefix(mode):
    profiles = np.zeros((2, 100))
    finished, _ = synthetic((profiles, "safe", (), 31, None))
    timeout, _ = synthetic((profiles, "safe", (), 32, None))
    options = "12012000" if mode in ("context", "static") else "00000000"
    trace = None if mode == "context" else options

    def validate(row, prefix, train):
        row = dict(row, options=prefix)
        if train:
            check_rows([row], [row["seed"]], mode)
        else:
            ev.validate(dict(row, method=mode), (mode, row["seed"]), trace)

    stages = (False,) if mode == "arc" else (False, True)
    for train in stages:
        validate(finished, options, train)
        for prefix in ("", options[:3], options[:-1]):
            validate(timeout, prefix, train)
            with pytest.raises(ValueError):
                validate(finished, prefix, train)
        validate(timeout, options, train)
        for invalid in (options + "0", "3", " "):
            with pytest.raises(ValueError):
                validate(timeout, invalid, train)
        if mode in ("safe", "arc") or (mode == "static" and not train):
            with pytest.raises(ValueError):
                validate(timeout, "2", train)


@pytest.mark.parametrize("mode", ["ai", "sprint-rule", "specialist"])
def test_non_sector_baselines_must_have_no_gate_choices(mode):
    trace = ev.fixed_options(mode, ())
    for seed in (31, 32):
        row, _ = synthetic((np.zeros((2, 100)), "safe", (), seed, None))
        row.update(method=mode, options="")
        ev.validate(row, (mode, seed), trace)
        with pytest.raises(ValueError):
            ev.validate(dict(row, options="0"), (mode, seed), trace)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path
    out = root / "results/sectors"
    out.mkdir(parents=True)
    cfg = {
        "seeds": [37, 17, 73],
        "modes": ["context", "static"],
        "checkpoints": [64, 32],
    }
    (root / "configs").mkdir()
    (root / "configs/sectors.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(ev, "split_ids", lambda *_: IDS)
    np.savez(root / "results/solo.npz", profiles=np.zeros((2, 100)))
    bundle(
        out / "actors.npz",
        [(64, 64), 64, (32, 64), 32, (3, 32), 3],
        {
            f"{mode}-{seed}-{epoch:03d}": 1000 * seed + epoch
            for mode in cfg["modes"]
            for seed in cfg["seeds"]
            for epoch in cfg["checkpoints"]
        },
    )
    sprint = root / "results/sprint"
    sprint.mkdir()
    bundle(
        sprint / "actors.npz",
        [
            (HIDDEN, DIM),
            HIDDEN,
            (HIDDEN, HIDDEN),
            HIDDEN,
            (N_ACTIONS, HIDDEN),
            N_ACTIONS,
        ],
        {"x": 8, "y": 9},
    )
    ev.lock(
        sprint / "frozen.json",
        {
            "members": {"pair": ["x", "y"], "solo": ["y"]},
            "winners": {"2": "pair", "overall": "solo"},
            "actors_sha256": sha256(sprint / "actors.npz"),
        },
        True,
    )

    def fake_pool(fn, jobs, workers):
        assert fn is ev.sample and workers == 2
        for job in jobs:
            if job[3] in IDS["test"]:
                assert load(out / "frozen.json")["winners"] == WINNERS
            yield synthetic(job)

    monkeypatch.setattr(ev, "isolated", fake_pool)
    return Namespace(root=root, out=out, workers=2, stage="all"), cfg


def test_independent_stages_freeze_and_read_only_replay(trial, monkeypatch):
    args, cfg = trial
    out = args.out
    args.stage = "screen"
    choices = ev.run(args)["chosen"]
    assert choices["context-17"] == "context-17-032"
    assert choices["static-17"] == "static-17-064"
    assert not (out / "qualify.csv").exists()
    args.stage = "qualify"
    decision = ev.run(args)
    assert decision["winners"] == WINNERS
    assert decision["specialist"] == {"name": "pair", "members": ["x", "y"]}
    assert decision["members"]["context-vote"] == [
        f"context-{s}-032" for s in cfg["seeds"]
    ]
    assert set(decision["scores"]["static"]) == {
        "static-vote",
        "static-17",
        "static-37",
        "static-73",
    }
    assert not (out / "test.csv").exists()
    assert not (out / "tested.json").exists()
    args.stage = "test"
    assert ev.run(args) == decision
    assert load(out / "tested.json") == {
        "frozen_sha256": sha256(out / "frozen.json"),
        "test_sha256": sha256(out / "test.csv"),
    }
    assert [len(read(out / f"{k}.csv")) for k in ("screen", "qualify", "test")] == [
        24,
        16,
        26,
    ]
    assert [(r["method"], int(r["seed"])) for r in read(out / "test.csv")] == [
        (method, seed)
        for method in [*decision["members"], *ev.BASELINES]
        for seed in IDS["test"]
    ]
    snapshot = {p: p.stat().st_mtime_ns for p in out.iterdir()}
    monkeypatch.setattr(ev, "isolated", lambda *_: pytest.fail("Unexpected simulation"))
    assert ev.verify(args.root, out, cfg) == decision
    args.stage = "all"
    assert ev.run(args) == decision
    assert {p: p.stat().st_mtime_ns for p in out.iterdir()} == snapshot


@pytest.mark.parametrize("stage", ["screen", "qualify", "test"])
def test_resume_validated_prefix_without_changing_actors(trial, monkeypatch, stage):
    args, cfg = trial
    seen = []
    original = ev.isolated

    def interrupt_once(fn, jobs, workers):
        for job in jobs:
            if job[3] in IDS[stage]:
                if len(seen) == 3:
                    raise InterruptedError
                seen.append(job[3])
            yield synthetic(job)

    monkeypatch.setattr(ev, "isolated", interrupt_once)
    with pytest.raises(InterruptedError):
        ev.run(args)
    assert not (args.out / "tested.json").exists()
    path = args.out / (stage + ".csv")
    prefix = path.read_bytes()
    assert len(read(path)) == 3
    archive = args.out / "actors.npz"
    raw = archive.read_bytes()
    archive.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="eval-inputs.json"):
        ev.run(args)
    archive.write_bytes(raw)

    def resume(fn, jobs, workers):
        jobs = list(jobs)
        if jobs[0][3] in IDS[stage]:
            seen.extend(j[3] for j in jobs)
        yield from original(fn, jobs, workers)

    monkeypatch.setattr(ev, "isolated", resume)
    ev.run(args)
    assert seen == [int(r["seed"]) for r in read(path)]
    assert path.read_bytes().startswith(prefix)
    assert ev.verify(args.root, args.out, cfg)["winners"] == WINNERS


@pytest.mark.parametrize("record", ["split", "screened", "frozen", "tested"])
def test_cannot_overwrite_frozen_records(trial, record):
    args, _ = trial
    ev.run(args)
    path = args.out / (record + ".json")
    path.write_text("{}")
    with pytest.raises(ValueError, match=record):
        ev.run(args)
    assert path.read_text() == "{}"


def test_locked_panel_cannot_be_edited_or_extended(trial, monkeypatch):
    args, cfg = trial
    ev.run(args)
    monkeypatch.setattr(ev, "isolated", lambda *_: pytest.fail("Unexpected simulation"))
    path = args.out / "test.csv"
    rows = read(path)
    tested = args.out / "tested.json"
    lock = tested.read_bytes()
    frozen = args.out / "frozen.json"
    original = frozen.read_bytes()
    frozen.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="tested.json"):
        ev.verify(args.root, args.out, cfg)
    frozen.write_bytes(original)
    write(path, [dict(rows[0], reward="86"), *rows[1:]])
    with pytest.raises(ValueError, match="tested.json"):
        ev.verify(args.root, args.out, cfg)
    write(path, rows[:-1])
    with pytest.raises(ValueError, match="Missing 1 races"):
        ev.run(args)
    assert len(read(path)) == len(rows) - 1 and tested.read_bytes() == lock
    write(path, rows)
    tested.unlink()
    with pytest.raises(ValueError, match="tested.json"):
        ev.verify(args.root, args.out, cfg)
    assert not tested.exists()
    # A writer may have stopped immediately after flushing the final race.
    args.stage = "test"
    ev.run(args)
    assert tested.read_bytes() == lock


def test_rejects_unbound_test_and_substituted_specialist(trial):
    args, _ = trial
    test = args.out / "test.csv"
    test.touch()
    with pytest.raises(ValueError, match="without frozen"):
        ev.run(args)
    test.unlink()
    tested = args.out / "tested.json"
    tested.write_text("{}")
    with pytest.raises(ValueError, match="without frozen"):
        ev.run(args)
    tested.unlink()
    args.stage = "qualify"
    with pytest.raises(ValueError, match="split.json"):
        ev.run(args)
    args.stage = "all"
    ev.run(args)
    path = args.root / "results/sprint/frozen.json"
    spec = load(path)
    spec["winners"]["2"] = "solo"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="eval-inputs.json"):
        ev.run(args)


def test_rejects_incomplete_reordered_or_inconsistent_rows(trial):
    args, cfg = trial
    ev.run(args)
    path = args.out / "test.csv"
    rows = read(path)
    for bad in (
        rows[:-1],
        [rows[1], rows[0], *rows[2:]],
        [*rows, rows[-1]],
        [dict(rows[0], difficulty="1"), *rows[1:]],
        [dict(rows[0], engine_seed="-1"), *rows[1:]],
        [dict(rows[0], rank="5"), *rows[1:]],
        [dict(rows[0], truncated="1"), *rows[1:]],
        [dict(rows[0], options="3"), *rows[1:]],
        [*rows[:-1], dict(rows[-1], options="0")],
        [dict(r, options="1") if r["method"] == "safe" else r for r in rows],
        [
            dict(r, options="21000000") if r["method"] == "static-vote" else r
            for r in rows
        ],
    ):
        write(path, bad)
        with pytest.raises(ValueError):
            ev.verify(args.root, args.out, cfg)
    write(path, rows)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Incomplete final row"):
        ev.run(args)
    write(path, rows)
    # Even a change that leaves the score and winner intact must be detected.
    qual = args.out / "qualify.csv"
    rows = read(qual)
    write(qual, [dict(rows[0], reward="86"), *rows[1:]])
    with pytest.raises(ValueError, match="frozen.json"):
        ev.verify(args.root, args.out, cfg)


def test_static_policy_replays_probability_average():
    def actor(logits):
        return (
            np.zeros((64, 64), np.float32),
            np.zeros(64, np.float32),
            np.zeros((32, 64), np.float32),
            np.zeros(32, np.float32),
            np.zeros((3, 32), np.float32),
            np.array(logits, np.float32),
        )

    weak = actor([0, 0.2, 0])
    strong = actor([0, 0, 4])
    assert ev.fixed_options("static", (weak,)) == "1" * len(ev.STAGES)
    assert ev.fixed_options("static", (weak, weak, strong)) == "2" * len(ev.STAGES)

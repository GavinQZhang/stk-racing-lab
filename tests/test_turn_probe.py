"""Synthetic controller executions only. No engine or released results required."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import turn_probe as turn
from scripts.analyze import read, write
from scripts.freeze import sha256
from src.race import race_seed

SEEDS = (11, 12, 13)


def observation(d, speed):
    return {
        "phase": 2,
        "distance_down_track": [d],
        "center_path_distance": [-0.5],
        "velocity": [0, 0, speed],
        "paths_start": [(0, 0, -1)],
        "paths_end": [(0, 0, 50)],
        "paths_width": [12.0],
        "max_steer_angle": [0.5],
        "jumping": 0,
        "shield_time": [0],
        "energy": [0],
        "attachment": 9,
        "skeed_factor": [1],
        "attachment_time_left": [0],
        "items_position": (),
        "items_type": (),
        "karts_position": (),
        "powerup_count": 0,
        "powerup_type": 0,
    }


def stats(seed, option):
    timeout = seed == 13 or (seed == 11 and option == 1)
    win = option == 2 and not timeout
    return {
        "seed": seed,
        "engine_seed": race_seed(seed),
        "steps": 1500 if timeout else 25,
        "start": 4,
        "finished": int(not timeout),
        "truncated": int(timeout),
        "rank": 5 if timeout else 1 if win else 2,
        "win": int(win),
        "finish_s": None if timeout else 32 if win else 36,
        "max_progress_m": 880,
        "progress_m": 880,
        "passes": 0,
        "late_passes": 0,
        "offroad": 0,
        "rescues": 0,
        "reward": 2,
        "env_return": 1,
    }


def simulate(env, seed, recorder):
    recorder.act(dict(observation(855, 0), phase=1))
    for d in (72, 135, 219, 299):
        recorder.act(observation(d, 25))
    if seed == 13:
        return stats(seed, None), []
    # The first in-window control holds an earlier macro. A later reversal
    # to 350 m after reaching 377 m must never generate another observation.
    for d in (300, 314, 320, 321, 322, 323, 324, 325, 338, 376, 377, 350):
        recorder.act(observation(d, 31 if seed == 11 else 19))
    option = getattr(recorder.actor, "options", [2] * 8)[3]
    for d in (478, 520, 684, 755):
        recorder.act(observation(d, 19 if option == 2 else 31))
    return stats(seed, option), []


def tensors(n, h1, h2, output):
    return [
        np.zeros(s, np.float32)
        for s in ((h1, n), h1, (h2, h1), h2, (output, h2), output)
    ]


@pytest.fixture
def panel(tmp_path, monkeypatch):
    root = tmp_path
    ddqn = root / "checkpoints"
    ddqn.mkdir()
    weights = tensors(40, 8, 8, 9)
    weights[-1][6] = 1
    np.savez(ddqn / "chosen.npz", *weights, masked=False)
    (ddqn / "manifest.json").write_text(
        json.dumps(
            {
                "deployed": "chosen",
                "models": {"chosen": {"sha256": sha256(ddqn / "chosen.npz")}},
            }
        )
    )
    sprint = root / "results/sprint"
    sprint.mkdir(parents=True)
    weights = tensors(92, 128, 128, 9)
    weights[-1][4] = 1
    np.savez(
        sprint / "actors.npz",
        **{f"{tag}.{i}": w for tag in ("a", "b") for i, w in enumerate(weights)},
    )
    (sprint / "frozen.json").write_text(
        json.dumps(
            {
                "scores": {
                    "2": {"all-vote": [9], "ppo-1": [1], "ppo-vote": [3], "ppo-2": [3]}
                },
                "winners": {"2": "all-vote"},
                "members": {"ppo-vote": ["a", "b"]},
                "actors_sha256": sha256(sprint / "actors.npz"),
            }
        )
    )
    sectors = root / "results/sectors"
    sectors.mkdir()
    np.savez(root / "results/solo.npz", profiles=np.zeros((2, 100)))
    weights = tensors(64, 64, 32, 3)
    weights[0][0, 8] = weights[2][0, 0] = weights[4][2, 0] = 2
    weights[-1][1] = 0.1
    np.savez(
        sectors / "actors.npz", **{f"context-a.{i}": w for i, w in enumerate(weights)}
    )
    (sectors / "frozen.json").write_text(
        json.dumps(
            {
                "winners": {"context": "context-17"},
                "members": {"context-17": ["context-a"]},
                "split": {"test": SEEDS},
                "actors_sha256": sha256(sectors / "actors.npz"),
                "profiles_sha256": sha256(root / "results/solo.npz"),
                "sprint_sha256": sha256(sprint / "actors.npz"),
            }
        )
    )
    write(
        sectors / "test.csv",
        [
            dict(
                method="context-17",
                difficulty=2,
                **stats(s, opt),
                events="[]",
                options=trace,
            )
            for s, opt, trace in [
                (13, None, "111"),
                (12, 1, "11112222"),
                (11, 2, "11121111"),
            ]
        ],
    )

    calls, closed = [], []

    def fake_env(d):
        base = SimpleNamespace(
            config=SimpleNamespace(difficulty=d), current_track="lighthouse", num_kart=4
        )
        return SimpleNamespace(unwrapped=base, close=lambda: closed.append(base))

    def pool(fn, jobs, workers):
        assert workers == 3 and fn is turn.sample
        for job in jobs:
            calls.append(job[:2])
            yield fn(job)

    monkeypatch.setattr(turn, "PANEL", len(SEEDS))
    monkeypatch.setattr(turn, "CHUNK", 1)
    monkeypatch.setattr(turn, "make_race", fake_env)
    monkeypatch.setattr(turn, "evaluate", simulate)
    monkeypatch.setattr(turn, "isolated", pool)
    return root, root / "out", calls, closed


def test_five_fresh_trials_and_verified_telemetry(panel, monkeypatch):
    root, out, calls, closed = panel
    result = turn.run(root, out, 3)
    assert calls == [(m, s) for s in SEEDS for m in turn.METHODS]
    assert len({id(env) for env in closed}) == 15
    assert (
        json.loads((out / "manifest.json").read_text())["sources"]["sprint-ppo"]
        == "ppo-vote"
    )
    assert not (out / ".turn-progress.npz").exists()
    rows = read(out / "races.csv")
    legacy, _, base, off, on = rows[:5]
    assert off["options"] == "11112222" and base["options"] == "11121111"
    assert base["trace"] == on["trace"] != off["trace"]
    assert off["prefix_sha"] == base["prefix_sha"] == on["prefix_sha"]
    assert off["race_sha"] != base["race_sha"] == on["race_sha"]
    assert (off["p_sha"], off["x_sha"]) == (base["p_sha"], base["x_sha"])
    with np.load(out / "steps.npz", allow_pickle=False) as z:
        assert len(z["bounds"]) == 1 + 4 + 4 + 3
        (_, _), (i, j) = z["bounds"][:2]
        assert (i, j) == (10, 3) and legacy["trace"] == "0"
        steps = z["steps"][:i]
        assert steps["distance_down_track"].tolist() == [
            300,
            314,
            320,
            321,
            322,
            323,
            324,
            325,
            338,
            376,
        ]
        assert np.all(steps["tactic"] == 6) and np.all(steps["option4"] == -1)
        assert np.flatnonzero(steps["macro"]).tolist() == [2, 5, 8]
        assert steps["center_path_distance"].mean() < 0 < steps["offset"].mean()
    summary = {(r["method"], r["from_m"]): r for r in result["summary"]}
    full, early = summary["ddqn", 300], summary["ddqn", 314]
    assert full["controls"] == full["right_controls"] == 20
    assert full["decisions"] == full["right_decisions"] == 6
    assert early["decisions"] == 4 and early["races_two_right"] == 2
    assert summary["sprint-ppo", 300]["right_fraction"] == 0
    assert summary["context", 300]["option2_fraction"] == 0.5
    assert summary["context", 300]["races_two_right"] == ""
    delta = {(r["a"], r["subset"], r["metric"]): r for r in result["paired"]}
    win = delta["no-option2", "all", "win"]
    assert win["seed_pairs"] == 3 and (win["a_only"], win["b_only"]) == (0, 1)
    assert (win["difference"], win["low_95"], win["high_95"]) == (-0.333333, -1, 0)
    assert delta["no-option2", "changed", "rank"]["difference"] == 4
    assert delta["no-option2", "changed", "finished"]["difference"] == -1
    assert delta["no-option2", "changed", "finish_s"]["seed_pairs"] == 0
    assert delta["force-option2", "changed", "finish_s"]["difference"] == -4
    monkeypatch.setattr(turn, "isolated", lambda *_: pytest.fail("Offline only"))
    timestamps = [p.stat().st_mtime_ns for p in sorted(out.iterdir())]
    assert turn.verify(root, out) == turn.run(root, out, 3) == result
    assert timestamps == [p.stat().st_mtime_ns for p in sorted(out.iterdir())]


def test_resume_only_complete_groups(panel, monkeypatch):
    root, out, calls, _ = panel
    original = turn.isolated

    def stop(fn, jobs, workers):
        for i, race in enumerate(original(fn, jobs, workers)):
            if i == 6:
                raise InterruptedError
            yield race

    monkeypatch.setattr(turn, "isolated", stop)
    with pytest.raises(InterruptedError):
        turn.run(root, out, 3)
    monkeypatch.setattr(turn, "isolated", original)
    calls.clear()
    source = root / "checkpoints/manifest.json"
    frozen = source.read_bytes()
    source.write_bytes(frozen + b"\n")
    with pytest.raises(ValueError, match="Changed turn inputs"):
        turn.run(root, out, 3)
    assert not calls
    source.write_bytes(frozen)
    turn.run(root, out, 3)
    assert calls == [(m, s) for s in SEEDS[1:] for m in turn.METHODS]


def test_offline_checks_detect_mutation(panel):
    root, out, _, _ = panel
    turn.run(root, out, 3)
    path = out / "races.csv"
    rows = read(path)
    for index, key, value, label in (
        (2, "reward", "3", "test.csv"),
        (3, "prefix_sha", "1" * 24, "prefix"),
        (3, "options", "11112221", "choices"),
        (3, "p0", "0.9", "choices"),
        (4, "reward", "3", "Unchanged"),
    ):
        bad = rows.copy()
        bad[index] = dict(bad[index], **{key: value})
        write(path, bad)
        with pytest.raises(ValueError, match=label):
            turn.verify(root, out)
    write(path, rows)
    summary = read(out / "summary.csv")
    summary[0]["wins"] = "10"
    write(out / "summary.csv", summary)
    with pytest.raises(ValueError, match="summary"):
        turn.verify(root, out)


def test_right_held_controls_do_not_count_as_new_decisions():
    row = {"option4": "", "win": 0, "rank": 2, "finished": 1}
    steps = np.zeros(10, turn.STEP)
    steps["tick"] = np.arange(10)
    steps["distance_down_track"] = 310 + np.arange(10)
    steps["macro"][1::3] = 1
    steps["tactic"] = [7, 7, 7, 7, 5, 5, 5, 6, 6, 6]
    s = turn.summarize("ddqn", [(row, steps, None)], 300, 377)
    assert s["right_fraction"] == 0.666667 and s["right_control_fraction"] == 0.7
    assert s["races_two_decisions"] == 1 and s["races_two_right"] == 0


def test_matching_fails_before_deduplication(panel):
    root, _, _, _ = panel
    _, params, _, reference = turn.inputs(root)
    trials = [turn.sample((name, 11, params[name])) for name in turn.METHODS]
    turn.validate(trials, params, [11], reference)
    trials[3][1]["center_path_distance"][0] += 1
    with pytest.raises(ValueError, match="pre-action"):
        turn.validate(trials, params, [11], reference)
    trials[3][1]["center_path_distance"][0] -= 1
    trials[4][1]["speed"][-1] -= 1
    with pytest.raises(ValueError, match="Unchanged"):
        turn.validate(trials, params, [11], reference)
    trials[0][1]["tactic"][:] = 8
    with pytest.raises(ValueError, match="choices for ddqn"):
        turn.validate(trials, params, [11], reference)

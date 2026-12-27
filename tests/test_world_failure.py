"""Synthetic screen and controller checks. No simulator or user files needed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import world_failure as wf
from scripts.analyze import read, write
from scripts.freeze import sha256
from src.race import TRACK, race_seed
from src.sprint import DIM, HIDDEN, N_ACTIONS


def fixed(choice):
    dims = (
        (HIDDEN, DIM),
        HIDDEN,
        (HIDDEN, HIDDEN),
        HIDDEN,
        (N_ACTIONS, HIDDEN),
        N_ACTIONS,
    )
    weights = [np.zeros(shape, np.float32) for shape in dims]
    weights[-1][choice] = 1
    return weights


def obs(d, phase=2):
    return {
        "phase": phase,
        "distance_down_track": [d],
        "center_path_distance": [0],
        "velocity": [0, 0, 30],
        "paths_start": [(0, 0, -1)],
        "paths_end": [(0, 0, 50)],
        "paths_width": [12.0],
        "max_steer_angle": [0.5],
        "energy": [2],
        "attachment": 9,
        "items_position": (),
        "items_type": (),
        "karts_position": (),
        "powerup_count": 0,
    }


def fake_env(d):
    world = SimpleNamespace(karts=[SimpleNamespace(is_on_road=True)], time=0)
    base = SimpleNamespace(
        config=SimpleNamespace(difficulty=d),
        current_track=TRACK,
        num_kart=4,
        kart_ix=0,
        world=world,
    )
    return SimpleNamespace(unwrapped=base, close=lambda: None)


def simulate(env, seed, actor, after):
    actor.act(obs(860, phase=1))
    # Cross the seam, use a partial last hold. Mark ordinal speed outcomes
    # using a deterministic fixture independent of the simulator.
    base = env.unwrapped
    for i in range(40):
        cmd = actor.act(obs((860 + 22 * i) % 880))
        base.world.time = (i + 1) * 0.1
        rank = 1 if cmd["acceleration"][0] else 2
        audit = SimpleNamespace(prev_dist=(i + 1) * 22, prev_rank=rank)
        after(base, None, cmd, actor, audit, i + 1)
    return {
        "seed": seed,
        "engine_seed": race_seed(seed),
        "steps": 41,
        "start": 4,
        "finished": 1,
        "truncated": 0,
        "rank": rank,
        "win": int(rank == 1),
        "finish_s": 3.98,
        "progress_m": 880,
        "passes": 0,
        "offroad": 0,
        "rescues": 0,
    }, []


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(wf, "PANEL", 2)
    monkeypatch.setattr(wf, "evaluate", simulate)
    monkeypatch.setattr(wf, "make_race", fake_env)
    monkeypatch.setattr(wf, "isolated", lambda fn, jobs, workers: map(fn, jobs))
    seeds = [11, 12]
    (tmp_path / "split.json").write_text(json.dumps({"screen": seeds}))
    hashes, bundle, screen = {}, {}, []
    for e in wf.EPOCHS:
        name = wf.label(e)
        weights = fixed(3 if e == 8 else 4)
        path = tmp_path / f"epoch-{e:03d}.npz"
        np.savez(path, *weights)
        hashes[name] = sha256(path)
        bundle.update({f"{name}.{i}": w for i, w in enumerate(weights)})
        for d in (1, 2):
            for s in seeds:
                screen.append(wf.race(("greedy", e, d, s, weights, ()))[0])
    np.savez(tmp_path / "actors.npz", **bundle)
    (tmp_path / "epoch-hashes.json").write_text(json.dumps(hashes))
    write(tmp_path / "screen.csv", list(reversed(screen)))
    return tmp_path


def test_verified_panel_and_same_state_commands(source, monkeypatch):
    out = source / "experiment"
    wf.run(source, source, out, workers=1)
    monkeypatch.setattr(wf, "isolated", lambda *args: pytest.fail("no simulation"))
    wf.run(source, None, out, workers=1, verify=True)
    rows = [r for r in read(out / "counterfactual.csv") if r["segment"] == "all"]
    assert [int(r["epoch"]) for r in rows] == list(wf.EPOCHS)
    assert rows[0]["flips"] == "0"
    assert rows[2]["flips"] == rows[2]["gas_removed"] == str(4 * 14)
    assert rows[2]["gas_removed_center_cruise_to_lift"] == str(4 * 14)
    assert rows[2]["lift_below_half_mass"] == str(4 * 14)
    assert rows[2]["brake"] == "1.0" and rows[2]["line_flip"] == "0.0"
    assert rows[2]["pace_flip"] == "1.0" and rows[2]["nitro"] == "0.0"
    assert 0 < float(rows[2]["p_lift"]) < 1 and rows[2]["lift"] == "1.0"
    paired = read(out / "paired.csv")
    loss = next(
        r
        for r in paired
        if r["mode"] == "greedy" and r["epoch"] == "8" and r["metric"] == "win"
    )
    assert (loss["races"], loss["seeds"], loss["wins_lost"]) == ("4", "2", "4")
    assert loss["low_95"] == loss["high_95"] == "-1.0"
    summary = read(out / "summary.csv")
    assert len(summary) == 3 * len(wf.RUNS)
    assert summary[0]["mean_longest_run"] == "14.0" and summary[0]["repeat"] == "1.0"
    assert summary[0]["above_24"] == summary[0]["above_29"] == "1.0"
    assert summary[0]["gas_ticks"] == summary[0]["controls"]
    summary[0]["repeat"] = "0"
    write(out / "summary.csv", summary)
    with pytest.raises(ValueError, match="incomplete table"):
        wf.run(source, None, out, workers=1, verify=True)


def test_changed_tactic_state_and_screen_rejected(source):
    _, keys, screen, params = wf.inputs(source, None)
    records = [
        wf.race(("greedy", 2, d, s, params[2], tuple(params.values()))) for d, s in keys
    ]
    verify = lambda: wf.validate(("greedy", 2), records, keys, screen, params)
    verify()
    row, t, x, p = records[0]
    t["choice"][1] = 2
    with pytest.raises(ValueError, match="decision trace"):
        verify()
    t["choice"][1] = 4
    p["gas"][0, 0] = 0
    with pytest.raises(ValueError, match="decision trace"):
        verify()
    p["gas"][0, 0] = 1
    x[1, 18] = 1
    with pytest.raises(ValueError, match="decision trace"):
        verify()
    row["events"] = "changed"
    with pytest.raises(ValueError, match="differs from screen"):
        verify()


def test_inherited_drift_does_not_count_as_a_start():
    params = {e: fixed(3 if e == 8 else 4) for e in wf.EPOCHS}
    actor = wf.Recorder(params[2], 11, "greedy", tuple(params.values()))
    base = fake_env(1).unwrapped
    for i in range(4):
        state = dict(obs(i), paths_end=[(0, 0, 5), (30, 0, 32)])
        cmd = actor.act(state)
        audit = SimpleNamespace(prev_dist=i, prev_rank=4)
        actor.after(base, state, cmd, actor, audit, i + 1)
    steps, x = np.array(actor.steps, wf.STEP), np.stack(actor.states)
    probe = np.array(actor.probe, wf.CONTROL)
    panel = [({}, steps, x, probe)]
    bins = np.array([0, 0])
    rows = [r for r in wf.counterfactual(panel, params, bins) if r["segment"] == "all"]
    assert rows[0]["drift_starts"] == 1 and rows[2]["drift_starts"] == 0
    assert rows[0]["drift_inherited"] == rows[2]["drift_inherited"] == 1
    assert rows[2]["drift_removed"] == 1 and rows[2]["drift"] == 0.5
    probe["drift"][1, 2] = 0
    with pytest.raises(ValueError, match="controller response"):
        wf.counterfactual(panel, params, bins)


def test_hash_and_seed_provenance(source):
    np.savez(source / "epoch-002.npz", *fixed(5))
    with pytest.raises(ValueError, match="Wrong actor"):
        wf.inputs(source, source)
    rows = read(source / "screen.csv")
    write(source / "screen.csv", rows + [rows[0]])
    with pytest.raises(ValueError, match="Duplicate race"):
        wf.inputs(source, None)
    rows[0]["engine_seed"] = "42"
    write(source / "screen.csv", rows)
    with pytest.raises(ValueError, match="wrong engine seed"):
        wf.inputs(source, None)


def test_first_passage_and_reversals():
    t = np.zeros(6, wf.STEP)
    t["progress"] = [90, 100, 80, 99, 101, 202]
    t["time"] = [1, 2, 3, 4, 5, 6]
    t["rank"] = [4, 3, 4, 4, 2, 2]
    bins, times, ranks = wf.spans(t, {"finish_s": ""})
    assert bins.tolist() == [0, 0, 1, 1, 1, 1]
    assert times[:3] == [2, 6, None] and ranks[:3] == [3, 2, None]
    assert wf.lock_binary(np.array([True, True, False, True, True, True])) == 3
    assert wf.lock_binary(np.array([False, False])) == 0
    assert wf.lock(np.array([1, 2, 2, 2, 3])) == 3


def test_probability_gap_turn_direction_and_sampling():
    p = np.array([[0.5, 0.5] + [0.0] * 7])
    row = wf.uncertainty(p)
    assert row["entropy_nats"] == pytest.approx(np.log(2), abs=1e-6)
    assert row["margin"] == 0 and row["top_p"] == 0.5
    a = wf.choices(np.array([0, 8, 4]), np.array([-0.5, 0.2, 0.1]))
    assert a["turn_decisions"] == 2 and a["turn_inside"] == 1
    r = np.random.default_rng([37, 123])
    q = np.random.default_rng([37, 123])
    assert [wf.draw(p[0], r) for _ in range(20)] == [int(u > 0.5) for u in q.random(20)]

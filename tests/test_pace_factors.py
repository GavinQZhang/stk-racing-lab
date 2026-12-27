"""Synthetic controls and a paired factorial panel. No engine or trained model."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import pace_factors as pf
from scripts.analyze import read, write
from scripts.freeze import sha256
from scripts.world_failure import EPOCHS, label
from src import sprint
from src.race import TRACK, race_seed
from src.sprint import DIM, HIDDEN, SprintActor, SprintDriver


def weights():
    shapes = [(HIDDEN, DIM), HIDDEN, (HIDDEN, HIDDEN), HIDDEN, (9, HIDDEN), 9]
    params = tuple(np.zeros(s, np.float32) for s in shapes)
    params[-1][3] = 0.1
    return params


def obs(speed=30, phase=2, energy=2):
    return {
        "phase": phase,
        "distance_down_track": [42],
        "center_path_distance": [0],
        "velocity": [0, 0, speed],
        "paths_start": [(0, 0, -1)],
        "paths_end": [(0, 0, 14), (16, 0, 48)],
        "paths_width": [12],
        "max_steer_angle": [0.5],
        "energy": [energy],
        "attachment": 9,
        "items_position": (),
        "items_type": (),
        "karts_position": (),
        "powerup_count": 1,
    }


@pytest.mark.parametrize("mask", [0, 7])
def test_exact_endpoints_across_turns_holds_stalls_and_other_paces(mask):
    driver, reference = pf.FactorDriver(mask), SprintDriver()
    for i, choice in enumerate([3, 3, 3, 0, 6, 5, 4, 8, 1, 2, 7] * 9):
        state = obs(
            24 + i % 14 if i < 40 else 0, phase=1 if i == 0 else 2, energy=i % 2
        )
        actual = driver.drive(state, choice)
        promoted = choice + int(mask == 7 and choice % 3 == 0)
        expected = reference.drive(state, promoted)
        np.testing.assert_equal(actual, expected)
        assert {k: getattr(driver, k) for k in vars(reference)} == vars(reference)


@pytest.mark.parametrize("mask", pf.MASKS)
def test_independent_bits_and_inherited_drift(mask):
    driver = pf.FactorDriver(mask)
    cmd = driver.drive(obs(), 3)
    assert cmd["acceleration"][0] == bool(mask & 1)
    assert cmd["brake"] == (not mask & 1)
    assert driver.target_speed == (31 if mask & 1 else 24)
    assert cmd["drift"] == bool(mask & 2)
    assert cmd["nitro"] == bool(mask & 4)
    assert cmd["fire"] == 1 and driver.ticks == 1
    assert driver.drive(obs(), 5)["drift"]
    inherited = driver.drive(obs(30, energy=0), 3)
    assert inherited["drift"] and not inherited["nitro"]
    assert driver.counts["lift_drift_starts"] == bool(mask & 2)
    assert driver.counts["lift_ticks"] == 2


@pytest.mark.parametrize("mask", [4, 5, 6, 7])
def test_nitro_uses_drift_corrected_steering_even_on_a_straight(mask):
    driver = pf.FactorDriver(mask)
    assert driver.drive(obs(), 5)["drift"]
    straight = obs()
    straight["paths_end"] = [(0, 0, 50)]
    cmd = driver.drive(straight, 3)
    assert driver.target[0] == 0 and driver.steering == -1
    assert cmd["drift"] and not cmd["nitro"]


def test_actor_remembers_lift_but_observes_live_drift_and_steering(monkeypatch):
    # Alternate center lift and attack from the previous pace feature.
    params = weights()
    params[0][0, 19] = params[2][0, 0] = 1
    params[4][3, 0], params[4][5, 0] = 1, -1
    actor = SprintActor(params)
    actor.driver = pf.FactorDriver(7)
    features, seen = sprint.features, []

    def observe(*args):
        seen.append(features(*args))
        return seen[-1]

    monkeypatch.setattr(sprint, "features", observe)
    for _ in range(3):
        assert actor.act(obs())["acceleration"][0] and actor.choice == 3
    steering = actor.driver.steering
    assert actor.driver.counts["lift_ticks"] == 3
    actor.act(obs())
    assert actor.choice == 5 and seen[1][19] == -1
    assert seen[1][21] == pytest.approx(8 / 11)
    assert seen[1][44] == np.float32(steering)


def test_shapley_splits_pair_and_three_way_interactions():
    # Baseline 17, gas +2, gas x nitro -6, three-way +12.
    values = np.array([17, 19, 17, 19, 17, 13, 17, 25], float)
    terms, allocated = pf.decompose(values)
    assert terms == {1: 2, 2: 0, 3: 0, 4: 0, 5: -6, 6: 0, 7: 12}
    assert allocated == {1: 3, 2: 4, 4: 1}


def fake_env(d):
    base = SimpleNamespace(
        config=SimpleNamespace(difficulty=d), current_track=TRACK, num_kart=4
    )
    return SimpleNamespace(unwrapped=base, close=lambda: None)


def simulate(env, seed, actor):
    d = env.unwrapped.config.difficulty
    cmd = actor.act(obs())
    gas = int(cmd["acceleration"][0])
    win = int(d == (1 if gas else 2))
    timeout = int(d == 2 and gas and cmd["nitro"])
    return {
        "seed": seed,
        "engine_seed": race_seed(seed),
        "steps": 1,
        "start": 4,
        "win": win,
        "finished": 1 - timeout,
        "truncated": timeout,
        "rank": 5 if timeout else 2 - win,
        "finish_s": None if timeout else 40 - gas,
        "passes": 0,
    }, []


def test_resume_full_panel_verify_and_reject_tampering(monkeypatch, tmp_path):
    monkeypatch.setattr(pf, "make_race", fake_env)
    monkeypatch.setattr(pf, "evaluate", simulate)
    seeds = list(range(48))
    hashes, bundle, screen = {}, {}, []
    (tmp_path / "split.json").write_text(json.dumps({"screen": seeds}))
    for e in EPOCHS:
        params, path = weights(), tmp_path / f"epoch-{e:03d}.npz"
        np.savez(path, *params)
        hashes[label(e)] = sha256(path)
        bundle.update({f"{label(e)}.{i}": w for i, w in enumerate(params)})
        for d in (1, 2):
            for s in seeds:
                stats, _ = simulate(fake_env(d), s, SprintActor(params))
                screen.append(dict(method=label(e), difficulty=d, **stats, events="[]"))
    write(tmp_path / "screen.csv", screen)
    np.savez(tmp_path / "actors.npz", **bundle)
    (tmp_path / "epoch-hashes.json").write_text(json.dumps(hashes))
    out = tmp_path / "out"

    def interrupted(worker, jobs, workers):
        yield from map(worker, jobs[:17])
        raise RuntimeError("interrupted")

    monkeypatch.setattr(pf, "isolated", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        pf.run(tmp_path, tmp_path, out, 1)
    dst = out / "races.csv"
    assert len(read(dst)) == 17

    def resume(worker, jobs, workers):
        assert len(jobs) == 768 - 17
        return map(worker, jobs)

    monkeypatch.setattr(pf, "isolated", resume)
    tables = pf.run(tmp_path, tmp_path, out, 1)
    full = tables["masks"][7]
    assert (full["wins"], full["finishes"], full["engine_ids"]) == (48, 48, 48)
    assert full["finish_s"] == 94.5 and full["finish_s_delta"] == 54.5
    # Opposite effects on paired levels must cancel in every resample.
    assert full["win_delta_low_95"] == full["win_delta_high_95"] == 0
    monkeypatch.setattr(pf, "isolated", lambda *_: pytest.fail("reran panel"))
    assert pf.run(tmp_path, None, out, 1, verify=True) == tables
    rows = read(dst)
    rows[0]["steps"] = "2"
    write(dst, rows)
    with pytest.raises(ValueError, match="differs from screen"):
        pf.run(tmp_path, None, out, 1, verify=True)

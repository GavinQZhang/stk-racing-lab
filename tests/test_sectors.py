"""Gate timing, partial observations and actions for the level-2 controller."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import sector_rollout
from src.driver import path
from src.sectors import (
    STAGES,
    SectorActor,
    SectorDriver,
    features,
    load_members,
    load_profiles,
    probabilities,
)

P = load_profiles("results/solo.npz")


def obs(d, **overrides):
    return {
        "phase": 2,
        "distance_down_track": [d],
        "paths_start": [(0, 0, -2)],
        "paths_end": [(0, 0, 50)],
        "paths_width": [11.0],
        "velocity": [0, 0, 25],
        "energy": [1],
        "center_path_distance": [0],
        "skeed_factor": [1],
        "jumping": 0,
        "shield_time": [0],
        "attachment_time_left": [0],
        "attachment": 9,
        "powerup_type": 0,
        "powerup_count": 0,
        "items_position": (),
        "items_type": (),
        "karts_position": (),
        **overrides,
    }


def bias(logits):
    return tuple(
        np.zeros(shape, np.float32)
        for shape in ((64, 64), (64,), (32, 64), (32,), (3, 32))
    ) + (np.array(logits, np.float32),)


def test_gates_only_once_after_launch():
    actor = SectorActor(P, (bias([0, 3, 0]),))
    actor.act(obs(850, phase=1))
    assert not actor.decisions
    actor.act(obs(71.999))
    assert not actor.decisions
    for i, d in enumerate(STAGES):
        for distance in (d, d + 1, d - 10, d):
            actor.act(obs(distance))
            assert len(actor.decisions) == i + 1
        x, a, p = actor.decisions[i]
        assert a == 1 and x[i] == 2.5 and np.count_nonzero(x[:8]) == 1
        np.testing.assert_array_equal(p, probabilities(x, actor.members[0]))
    actor.act(obs(0))
    assert actor.options == [1] * 8 and len(actor.decisions) == 8


def test_fixed_policy_equivalence_and_mask():
    safe = SectorActor(P, mode="safe")
    learned = SectorActor(P, (bias([2, 0, 0]),))
    for d in range(0, 880, 3):
        frame = obs(
            d, karts_position=[(2, 0, 3)], items_position=[(1, 0, 15)], items_type=[4]
        )
        a, b = safe.act(frame), learned.act(frame)
        assert a.keys() == b.keys()
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    frame = obs(
        139,
        karts_position=[(-1, 0, 7), (0, 0, -5)],
        powerup_count=1,
        powerup_type=4,
        items_type=(3, 4),
        items_position=[(1, 0, 3), (3, 0, 4)],
    )
    x = features(1, frame, obs(136), safe.driver)
    assert x[29] == 1 and x[43] == x[49] == 1
    np.testing.assert_allclose(x[52:54], [-1 / 6, 7 / 25])
    m = features(1, frame, obs(136), safe.driver, static=True)
    assert m[1] == 2.5 and np.count_nonzero(m) == 1


def test_item_timing_and_expiring_switch():
    driver = SectorDriver(P)
    box = obs(100, powerup_count=2, powerup_type=4)
    route = path(box)
    assert not driver._fire(box, route, 23, 0.92, False)
    assert not driver._fire(box, route, 23, 0.12, True)
    assert driver._fire(box, route, 23, 0.12, False)
    driver.ticks += 1
    assert not driver._fire(box, route, 23, 0.12, False)
    gum = obs(501, items_position=[(2, 0, 21)], items_type=[4])
    assert driver._pickup(gum, route, 4.0, 4.5, 501, 23, 0) == 0.5
    assert driver._pickup(gum, route, 4.0, 4.5, 501, 23, 1) == 4.0
    driver.switch_until = driver.ticks + 4
    assert driver._pickup(gum, route, 4.0, 4.5, 501, 23, 0) == 4.0
    assert driver._pickup(gum, route, 4.0, 4.5, 501, 23, 2) == 0.5
    bottle = obs(508, items_position=[(2, 0, 14)], items_type=[3])
    assert driver._pickup(bottle, route, 4.0, 4.5, 508, 23, 0) == pytest.approx(2.7)


def test_shield_and_target_alignment():
    driver = SectorDriver(P)
    shield = obs(92, powerup_type=1, powerup_count=2, attachment=6)
    route = path(shield)
    assert not driver._fire(shield, route, 20, 0, False)
    attack = obs(
        93, powerup_type=3, powerup_count=2, karts_position=[(0, 0, -3), (4, 0, 10)]
    )
    assert not driver._fire(attack, route, 20, 0, False)
    attack["karts_position"].append((0, 0, 13))
    assert driver._fire(attack, route, 20, 0, False)
    driver.ticks += 1
    assert not driver._fire(attack, route, 20, 0, False)


def test_vote_uses_probabilities_and_checked_archives(tmp_path):
    path = tmp_path / "policy.npz"
    one, two = bias([2, 1, 0]), bias([0, 3, 4])
    packed = {
        f"{tag}.{i}": v
        for tag, model in zip("ab", (one, two), strict=True)
        for i, v in enumerate(model)
    }
    np.savez(path, **packed)
    actor = SectorActor(P, load_members(path, ["a", "b"]))
    actor.act(obs(72))
    x, a, p = actor.decisions[0]
    expected = (probabilities(x, one) + probabilities(x, two)) / 2
    np.testing.assert_allclose(p, expected)
    assert a == int(expected.argmax())
    packed["a.0"] = np.full((64, 64), np.nan, np.float32)
    np.savez(path, **packed)
    with pytest.raises(ValueError):
        load_members(path, ["a"])
    with pytest.raises(ValueError):
        SectorActor(P, (), "context")
    with pytest.raises(ValueError):
        SectorActor(P, (one,), "safe")


def test_timeout_is_a_loss_and_track_is_checked(monkeypatch):
    base = SimpleNamespace(
        config=SimpleNamespace(difficulty=2), current_track="lighthouse"
    )
    closed = []
    env = SimpleNamespace(unwrapped=base, close=lambda: closed.append(True))
    monkeypatch.setattr(sector_rollout, "make_race", lambda *a, **kw: env)
    result = {"truncated": 1, "finished": 1, "win": 1, "rank": 1, "finish_s": 150.0}
    monkeypatch.setattr(sector_rollout, "evaluate", lambda *a: (result.copy(), []))
    job = (P, "safe", (), 112, None)
    row, decisions = sector_rollout.sample(job)
    assert not row["finished"] and not row["win"] and row["rank"] == 5
    assert row["finish_s"] is None and not decisions
    base.current_track = "unexpected"
    with pytest.raises(RuntimeError):
        sector_rollout.sample(job)
    assert len(closed) == 2

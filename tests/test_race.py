"""Headless integration tests. Requires STK assets just like an actual race."""

import numpy as np

from src.driver import N_FEATURES, Driver, tactical_state
from src.race import command, make_race, reset


def test_grid_and_opponent_mask():
    env = make_race()
    try:
        s = reset(env, 21)
        b = env.unwrapped
        assert [k.kart_type for k in b.world.karts] == ["gnu", "konqi", "xue", "tux"]
        assert [k.position for k in b.world.karts] == [1, 2, 3, 4]
        assert b.kart_ix == 3 and not b.agent.use_ai
        assert [p.controller.name for p in b.config.players] == ["AI_CONTROL"] * 3 + [
            "PLAYER_CONTROL"
        ]
        d = Driver()
        x = tactical_state(s, None, 5, d)
        masked = tactical_state(s, None, 5, d, True)
        assert x.shape == (N_FEATURES,) and np.isfinite(x).all()
        np.testing.assert_array_equal(x[:-12], masked[:-12])
        assert x[-12:].any() and not masked[-12:].any()
        assert env.action_space.contains(command())
    finally:
        env.close()


def test_closed_loop_repeat():
    from pathlib import Path

    from scripts.evaluate import run_one
    from src.isolation import isolated

    job = (Path("."), "probe", 1, 4, "rule", 601)
    r1, r2, r3 = isolated(run_one, [job] * 3, 2)
    assert r1["finished"] and r1["start"] == 4
    assert r1 == r2 == r3
    import json

    events = json.loads(r1["events"])
    assert 0 <= len(events) <= 3 and len({e["rival"] for e in events}) == len(events)


def test_cached_engine_seeds_preserve_the_reference_draw_without_global_rng():
    from src.race import race_seed

    before = np.random.get_state()
    for seed in (0, 7, 9000, 12041, 31015, 41001, 51001, 61037, 2**32 - 1):
        expected = int(np.random.RandomState(seed).randint(2**16))
        assert race_seed(seed) == race_seed(np.int64(seed)) == expected
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[0] == after[0] and before[2:] == after[2:]

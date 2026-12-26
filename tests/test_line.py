"""Additional checks for the optional track-specific feedback controller."""

from pathlib import Path

import numpy as np

from scripts.evaluate import policy
from scripts.fit_line import DEFAULTS, splits
from src.line import SPECS, LineDriver, decode
from src.race import make_race, race_seed, reset


def test_center_reproduces_the_original_controller():
    factory = policy(Path("."), "deployed")
    a, b = factory(14), factory(14)
    b.driver = LineDriver(decode(np.zeros(len(SPECS))))
    env = make_race()
    try:
        obs = reset(env, 14)
        for _ in range(1500):
            cmd = a.act(obs)
            other = b.act(obs)
            assert a.choice == b.choice
            for k in cmd:
                np.testing.assert_array_equal(cmd[k], other[k])
            obs, _, term, trunc, _ = env.step(cmd)
            if term or trunc:
                break
        assert term
    finally:
        env.close()


def test_profile_bounds_and_wrap():
    x = np.zeros(len(SPECS))
    x[-1] = 1
    line = LineDriver(decode(x))
    assert line.residual(840) == 0.8
    assert line.residual(860) == 0.4
    assert line.residual(880) == 0
    assert line.residual(-20) == line.residual(860)
    top = decode(np.full(len(SPECS), 1e6))
    assert top["skid_length"] == 17 and top["slew"] == 1.1


def test_followup_seeds():
    data = splits(Path("."), DEFAULTS)
    deck = [data[key] for key in ("training", "validation", "test")]
    assert [len(g) for g in deck] == [60, 20, 100]
    assert len({race_seed(s) for g in deck for s in g}) == 180

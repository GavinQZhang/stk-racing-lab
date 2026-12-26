import json

import numpy as np

from scripts.freeze import held_out
from scripts.scout import camera_seeds
from src.driver import N_ACTIONS, Driver, aim, path
from src.race import TEST, VALID, race_seed, training_seeds


def straight():
    return {
        "phase": 3,
        "paths_start": np.array([(0.0, 0.0, -2.0), (0.0, 0.0, 8.0)]),
        "paths_end": np.array([(0.0, 0.0, 8.0), (0.0, 0.0, 26.0)]),
        "paths_width": np.array([10.0, 10.0]),
        "velocity": np.array([0.0, 0.0, 25.0]),
        "energy": np.array([1.0]),
        "powerup_count": 0,
    }


def test_arc_length_and_offset_respect_kart_axes():
    road = path(straight())
    assert aim(road, 0.0) == (0.0, 0.0)
    assert aim(road, 15.0, 1.45) == (1.45, 15.0)
    assert aim(road, 40.0, -1.45) == (-1.45, 40.0)


def test_steer_signs_pace_and_waiting():
    obs = straight()
    actions = [Driver().drive(obs, i) for i in range(N_ACTIONS)]
    assert actions[2]["steer"][0] < actions[5]["steer"][0] < actions[8]["steer"][0]
    assert [a["acceleration"][0] for a in actions[:3]] == [0, 0, 1]
    assert [a["brake"] for a in actions[:3]] == [1, 0, 0]
    assert [a["nitro"] for a in actions[:3]] == [0, 1, 1]
    obs["phase"] = 1
    prestart = Driver().drive(obs, 5)
    assert not any(np.any(a) for a in prestart.values())


def test_observation_spaces_and_recovery_gate():
    obs = straight()
    obs["velocity"][:] = 0
    driver = Driver()
    calls = [n for n in range(1, 72) if driver.drive(obs, 5)["rescue"]]
    assert calls == [50, 70]


def test_reserved_seeds_and_demos_do_not_collide():
    val, extra = held_out()
    meta = {
        "validation": VALID,
        "test": TEST,
        "deployment_panel": val,
        "extra_medium": extra,
    }
    demo = camera_seeds(json.loads(json.dumps(meta)))
    groups = [list(training_seeds()), VALID, val, TEST, extra, demo]
    assert list(map(len, groups))[1:] == [10, 40, 30, 120, 48]
    ids = [race_seed(x) for group in groups for x in group]
    assert len(set(ids)) == len(ids)

"""Exercise the race recorder and real sector controller on synthetic telemetry."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import plan_race
from src.race import TRACK, command, race_seed
from src.sectors import STAGES

PROFILES = np.zeros((2, 100), np.float64)
PLAN = "01220102"
SEED = 127


def observation(d, phase, energy):
    return {
        "phase": phase,
        "distance_down_track": [d],
        "paths_start": [(0, 0, -2)],
        "paths_end": [(0, 0, 50)],
        "paths_width": [11.0],
        "velocity": [0, 0, 25],
        "energy": [energy],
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
    }


class Race:
    """Run the standard reset, decision, step and audit loop without a game."""

    def __init__(self):
        self.unwrapped = self
        self.agent = SimpleNamespace(use_ai=False)
        self.num_kart = 4
        self.kart_ix = 3
        self.current_track = TRACK
        self.config = SimpleNamespace(difficulty=2)
        self.track = SimpleNamespace(
            length=880.0,
            path_nodes=np.arange(690).reshape(115, 2, 3),
            path_distance=np.arange(230).reshape(115, 2),
            path_width=np.full((115, 1), 11.5),
        )
        self.world = SimpleNamespace(
            karts=[
                SimpleNamespace(
                    id=i,
                    position=i + 1,
                    distance_down_track=3 - i,
                    speed=20,
                    location=[i + 1, 90, -i],
                    is_on_road=True,
                    has_finished_race=False,
                )
                for i in (2, 0, 1, 3)
            ],
            phase=SimpleNamespace(name="READY_PHASE"),
        )
        self.distances = [0, 0, 70, *STAGES, 0]
        self.actions = []
        self.truncate = False
        self.closed = False

    def reset(self, seed):
        self.config.seed = race_seed(seed)
        return observation(850, 1, 0), {}

    def step(self, action):
        self.actions.append(action)
        i = len(self.actions)
        d = self.distances[i - 1]
        self.world.time = (i - 2) / 10
        if i >= 2:
            self.world.phase.name = "RACE_PHASE"
        me = self.world.karts[self.kart_ix]
        done = i == len(self.distances)
        if done:
            me.has_finished_race = True
            me.finish_time = self.world.time
            me.position = 1
        obs = observation(d, 1 if i == 1 else 2, i / 4)
        return obs, 0, done, done and self.truncate, {"distance": d}

    def close(self):
        self.closed = True


@pytest.fixture
def race(monkeypatch):
    env = Race()

    def make_race(difficulty):
        assert difficulty == 2
        return env

    monkeypatch.setattr(plan_race, "make_race", make_race)
    return env


def test_shared_crossing_frame_and_context(race):
    row, motion, cuts, states, track = plan_race.sample((PROFILES, SEED, PLAN))
    assert race.closed
    assert row["options"] == row["plan"] == PLAN
    assert row["seed"] == SEED and row["engine_seed"] == race_seed(SEED)
    assert row["difficulty"] == 2 and row["start"] == 4 and row["win"] == 1
    assert row["events"] == "[]" and row["steps"] == 12 and "method" not in row
    assert motion.dtype == states.dtype == track.dtype == np.float32
    assert cuts.dtype == np.int32
    assert motion.shape == (10, 16) and states.shape == (8, 64)
    np.testing.assert_array_equal(cuts, [0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    np.testing.assert_array_equal(motion[cuts[1:-1] - 1, 3], STAGES)
    np.testing.assert_array_equal(states[:, :8], 2.5 * np.eye(8))
    np.testing.assert_array_equal(states[:, 20], motion[cuts[1:-1] - 1, 4] / 2)
    np.testing.assert_allclose(
        motion[0], [0.1, 72, 4, 70, 0.75, 1, 0, 1, 0, 2, -1, 3, -2, 4, -3, 0]
    )
    np.testing.assert_array_equal(
        motion[:, 15], [a["steer"][0] for a in race.actions[2:]]
    )
    assert motion[-1, 0] == row["finish_s"] and motion[-1, 2] == 1
    assert track.shape == (115, 4)
    np.testing.assert_array_equal(track[1], [2, 6, 8, 11.5])


def test_new_choice_changes_steering_only_after_shared_state(monkeypatch):
    def make_race(_):
        env = Race()
        env.distances = [0, 0, 70, 81, 85, 140, 141]
        return env

    monkeypatch.setattr(plan_race, "make_race", make_race)
    _, a, cuts, x, _ = plan_race.sample((PROFILES, SEED, "10000000"))
    _, b, _, y, _ = plan_race.sample((PROFILES, SEED, "20000000"))
    first = cuts[1]
    np.testing.assert_array_equal(a[:first], b[:first])
    np.testing.assert_array_equal(x[0], y[0])
    assert a[first, 15] < 0 < b[first, 15]
    assert x[1, 15] < 0 < y[1, 15]


def test_simultaneous_gates_and_timeout_padding(race):
    race.truncate = True
    race.distances = [0, 0, 70, 140, 141]
    row, motion, cuts, states, _ = plan_race.sample((PROFILES, SEED, PLAN))
    assert race.closed
    assert row["truncated"] and row["rank"] == 5 and row["finish_s"] is None
    assert not row["win"] and not row["finished"]
    assert row["options"] == "01" and row["plan"] == PLAN
    assert motion.shape == (3, 16)
    np.testing.assert_array_equal(cuts, [0, 2, 2, 3, 3, 3, 3, 3, 3, 3])
    assert not states[2:].any()


def test_pass_appears_only_after_confirmation(race):
    race.distances = [0, 0, *range(2, 15)]
    step = race.step

    def pass_rival(action):
        obs, *result = step(action)
        if race.world.time > 0:
            me = race.world.karts[race.kart_ix]
            me.distance_down_track = obs["distance_down_track"][0]
            if not me.has_finished_race:
                me.position = 3
                race.world.karts[0].position = 4
        return obs, *result

    race.step = pass_rival
    row, motion, _, _, _ = plan_race.sample((PROFILES, SEED, PLAN))
    assert row["events"] == '[{"rival":2,"ahead_s":0.1,"confirmed_s":1.1,"rank":3}]'
    assert row["passes"] == 1
    np.testing.assert_array_equal(motion[:, 6], [0] * 10 + [1] * 3)


@pytest.mark.parametrize("flag", ["nitro", "drift", "fire", "brake", "rescue"])
def test_action_bits_and_pass_count(race, flag):
    race.world.time = 1
    race.world.karts[3].is_on_road = False
    action = command()
    action[flag] = 1
    frame = plan_race._frame(race.world, 3, observation(1, 2, 0), action, 2)
    bit = {"nitro": 1, "drift": 2, "fire": 4, "brake": 8, "rescue": 16}[flag]
    assert frame[5:7] == (32 + bit, 2)


@pytest.mark.parametrize(
    "code", ["0000000", "000000000", "00000312", "000000０1", 11111111]
)
def test_bad_plan_before_launch(monkeypatch, code):
    monkeypatch.setattr(
        plan_race, "make_race", lambda *_: pytest.fail("engine started")
    )
    with pytest.raises(ValueError, match="plan"):
        plan_race.sample((PROFILES, SEED, code))


@pytest.mark.parametrize("field", ["difficulty", "current_track", "num_kart"])
def test_reject_wrong_race_and_close(race, field):
    setattr(race.config if field == "difficulty" else race, field, 3)
    if field == "num_kart":
        race.world.karts = sorted(race.world.karts, key=lambda k: k.id)[:3]
        race.kart_ix = 2
    with pytest.raises(RuntimeError):
        plan_race.sample((PROFILES, SEED, PLAN))
    assert race.closed

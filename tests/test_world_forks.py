"""One-decision forks on a deterministic Gym test double. No engine required."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts import world_forks as wf
from scripts.train_sprint import sample_race
from src.race import race_seed
from src.rollout import evaluate
from src.sprint import DIM, HIDDEN, SprintActor


def actor():
    shapes = [(HIDDEN, DIM), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,), (9, HIDDEN), (9,)]
    params = tuple(np.zeros(shape, np.float32) for shape in shapes)
    params[-1][5] = 80.0
    return params


class Race:
    """One warm-up tick, seven complete decisions and a one-tick final decision."""

    def __init__(self, difficulty, timeout=False):
        self.unwrapped = self
        self.timeout, self.closed = timeout, False
        self.config = NS(difficulty=difficulty)
        self.agent = NS(use_ai=False)
        self.track = NS(length=880)
        self.num_kart, self.kart_ix = 4, 3
        karts = [
            NS(
                id=i,
                position=i + 1,
                distance_down_track=0.0,
                is_on_road=True,
                has_finished_race=False,
            )
            for i in range(4)
        ]
        self.world = NS(karts=karts, time=0, phase=NS(name="RACE_PHASE"))

    def reset(self, seed):
        self.config.seed = race_seed(seed)
        self.tick = 0
        return self.obs(), {}

    def obs(self):
        return {
            "phase": 2 if self.tick else 1,
            "distance_down_track": [self.world.karts[3].distance_down_track],
            "paths_start": [[0, 0, 0]],
            "paths_end": [[0, 0, 60]],
            "paths_width": [12],
            "velocity": [0, 0, 23],
            "center_path_distance": [0],
            "energy": [0],
            "powerup_count": 0,
            "attachment": 9,
            "max_steer_angle": [0.1],
            "items_position": [],
            "items_type": [],
            "karts_position": [],
        }

    def step(self, cmd):
        self.tick += 1
        self.world.time = self.tick / 10
        me = self.world.karts[3]
        me.distance_down_track += 2.3 + float(cmd["steer"][0])
        me.is_on_road = self.tick % 5 != 0
        done = self.tick == 23
        if done:
            me.position = self.config.difficulty
            me.has_finished_race, me.finish_time = True, self.world.time
        return (
            self.obs(),
            1.0,
            done and not self.timeout,
            done and self.timeout,
            {"distance": me.distance_down_track},
        )

    def close(self):
        self.closed = True


@pytest.mark.parametrize(("level", "timeout"), [(1, False), (2, False), (1, True)])
def test_one_decision_and_exact_training_tail(monkeypatch, level, timeout):
    net = actor()
    _, batch = sample_race(Race(level, timeout), net, (level, 42), 37)
    created, choices = [], []

    def make(d):
        created.append(Race(d, timeout))
        return created[-1]

    class Trace(wf.SprintDriver):
        def drive(self, obs, choice):
            choices.append(choice)
            return super().drive(obs, choice)

    monkeypatch.setattr(wf, "make_race", make)
    monkeypatch.setattr(wf, "SprintDriver", Trace)
    job = (net, 0.993, 4, level, 42, 1)
    control, (states, tail, actions) = wf.branch((*job, 5))
    np.testing.assert_array_equal(states, np.stack([t[0] for t in batch[1:6]]))
    np.testing.assert_array_equal(tail, [t[2] for t in batch[1:]])
    np.testing.assert_array_equal(actions, [5] * 4)
    assert control["tail_return"] == pytest.approx(tail @ (0.993 ** np.arange(7)))
    assert control["truncated"] == timeout and control["finished"] != timeout
    assert control["steps"] == 23 and control["warmup_steps"] == 1
    choices.clear()
    fork, (x, _, actions) = wf.branch((*job, 7))
    assert choices == [5] * 3 + [7] * 3 + [5] * 16
    np.testing.assert_array_equal(actions, [7, 5, 5, 5])
    np.testing.assert_array_equal(states[0], x[0])
    assert not np.array_equal(states[1], x[1])
    history = batch[0][0].tobytes() + bytes([5]) + batch[1][0].tobytes()
    assert fork["digest"] == control["digest"] == hashlib.sha256(history).hexdigest()
    assert all(env.closed for env in created)


def test_replan_on_the_intervened_state_through_the_final_tick(monkeypatch):
    net = actor()
    # Maintain center until the intervention, then alternate sides on feedback.
    net[-1][5] = 0.2
    net[0][0, 18] = net[2][0, 0] = 1
    net[4][1, 0], net[4][7, 0] = 5, -5
    actions = []

    class Trace(wf.SprintDriver):
        def drive(self, obs, choice):
            actions.append(choice)
            return super().drive(obs, choice)

    monkeypatch.setattr(wf, "make_race", Race)
    monkeypatch.setattr(wf, "SprintDriver", Trace)
    row, (_, _, first) = wf.branch((net, 0.993, 4, 1, 42, 1, 7))
    assert row["greedy"] == 5
    np.testing.assert_array_equal(first, [7, 1, 7, 1])
    np.testing.assert_array_equal(actions, np.repeat([5, 7, 1, 7, 1, 7, 1, 7], 3)[:22])


def test_resume_bundle_verification_and_tampering(monkeypatch, tmp_path):
    net = actor()
    np.savez(tmp_path / "epoch-002.npz", *net)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    np.savez(bundle / "actors.npz", **{f"{wf.LABEL}.{i}": p for i, p in enumerate(net)})
    seeds = list(range(41000, 41013))
    monkeypatch.setattr(wf, "fresh_panel", lambda *_: {"screen": seeds})
    screen = bundle / "screen.csv"
    reference = []
    for d in (1, 2):
        for seed in seeds[:12]:
            row, events = evaluate(Race(d), seed, SprintActor(net))
            reference.append(
                dict(method=wf.LABEL, difficulty=d, **row, events=json.dumps(events))
            )
    wf.write(screen, reference)
    # Keep the full selection check, then exercise two valid groups and two short ones.
    jobs = wf.jobs
    monkeypatch.setattr(
        wf,
        "jobs",
        lambda cfg, s: jobs({**cfg, "levels": [1], "decisions": [1, 3, 7, 8]}, s[:1]),
    )
    monkeypatch.setattr(wf, "make_race", Race)
    monkeypatch.setattr(wf, "isolated", lambda fn, tasks, workers: map(fn, tasks))
    out = tmp_path / "out"
    args = NS(
        root=Path("."), source=tmp_path, screen=screen, out=out, workers=1, verify=False
    )
    wf.run(args)
    assert wf.load(out / "selection.json")["seeds"] == seeds[:12]
    assert wf.load(out / "excluded.json") == [[1, 41000, 7], [1, 41000, 8]]
    monkeypatch.setattr(wf, "isolated", lambda *_: pytest.fail("reran completed races"))
    wf.run(args)
    rows = wf.verify(args.root, out, bundle, screen)
    assert len(rows) == 18
    for field, value in (
        ("tail_return", "1000"),
        ("digest", "ff" * 32),
        ("finish_s", "1000"),
    ):
        changed = [row.copy() for row in rows]
        changed[5][field] = value
        wf.write(out / "prefixes.csv", changed)
        with pytest.raises((AssertionError, ValueError)):
            wf.verify(args.root, out, bundle, screen)

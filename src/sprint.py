"""Mixed-difficulty policy I/O. No simulator state beyond the Gym observation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .driver import (
    HOLD,
    N_ACTIONS,
    Driver,
    aim,
    clamp,
    get_view,
    tactical_state,
    tangent,
)
from .race import command

KNOTS = 44
DIM = 40 + 8 + KNOTS
HIDDEN = 128
NO_ATTACHMENT = 9  # pystk2.Attachment.Type.NOTHING in the pinned 0.7.4 binding.


def features(obs, previous, choice, driver):
    """Local state, motion context and two active position basis functions."""
    x = np.zeros(DIM, dtype=np.float32)
    x[:40] = tactical_state(obs, previous, choice, driver)
    x[0] = clamp((float(obs["velocity"][2]) - 23) / 9, -2, 2)
    x[6] = float(obs["attachment"] != NO_ATTACHMENT)
    route, speed, width = get_view(obs)
    ux, uz = tangent(route, 0)
    for i, d in enumerate((10, 18, 26, 35)):
        tx, tz = tangent(route, d)
        x[40 + i] = tx * uz - tz * ux
    x[44] = driver.steering
    x[45] = float(driver.skid == 0 and driver.cool <= HOLD)
    x[46] = clamp((width - 11.0) / 5.0, -2, 2)
    x[47] = clamp(speed / 30, 0, 1)
    # Lighthouse is ~880 m. A triangular basis gives the network track context
    # without sending it the seed, engine rank, future actions or absolute pose.
    phase = float(obs["distance_down_track"][0]) / 20
    j = math.floor(phase)
    weight = phase - j
    x[48 + j % KNOTS] = 3 * (1 - weight)
    x[48 + (j + 1) % KNOTS] = 3 * weight
    return x


class SprintDriver(Driver):
    """Longer lookahead and separate drift permissions for three pace modes."""

    def __init__(self):
        super().__init__()
        self.steering = 0.0

    def drive(self, obs, choice):
        if obs["phase"] < 2:
            return command(gas=0)
        self.ticks += 1
        route, speed, width = get_view(obs)
        line, pace = divmod(choice, 3)
        tx, tz = tangent(route, 0)
        vx, vz = tangent(route, 26)
        bend = vx * tz - vz * tx
        nominal = 2.7 * clamp(1.88 * bend, -1, 1)
        limit = max(0, width * 0.5 - 0.95)
        desired = clamp(nominal + (line - 1) * 1.6, -limit, limit)
        self.offset += clamp(desired - self.offset, -0.72, 0.72)
        preview = clamp(5.36 + 0.47 * speed, 6.0, 17.0)
        x, z = self.target = aim(route, preview, self.offset)
        curvature = 2 * x / max(1, x * x + z * z)
        radius = max(2.3, 0.575 * speed + 2.875)
        steer = clamp(curvature * radius * 1.19, -1, 1)
        if z < 0:
            steer = math.copysign(1.0, x)
        self.cool = max(0, self.cool - 1)
        if (
            self.cool == self.skid == 0
            and speed > 12
            and pace != 0
            and abs(bend) > (0.32 if pace == 1 else 0.17)
            and steer * bend > 0
            and abs(steer) > 0.116
        ):
            self.direction = math.copysign(1.0, bend)
            self.skid = 11
        drift = self.skid > 0
        if drift:
            if self.skid < 11:
                steer = clamp((steer - 0.45 * self.direction) / 0.28, -1, 1)
            self.skid -= 1
            self.cool = 15
        self.steering = steer
        self.target_speed = (24.0, 31.0, 50.0)[pace]
        gas = float(speed <= self.target_speed)
        brake = speed > self.target_speed + 5.0
        boost = pace != 0 and obs["energy"][0] > 0 and abs(steer) < 0.64
        self.stall = self.stall + 1 if speed < 2.0 and self.ticks > 30 else 0
        rescue = self.stall >= 20
        if rescue:
            self.stall = 0
        a = command(steer, gas, brake, boost, rescue, obs["powerup_count"] > 0)
        a["drift"] = int(drift)
        return a


def probabilities(state, params):
    w1, b1, w2, b2, w3, b3 = params
    h = np.tanh(w1 @ state + b1)
    h = np.tanh(w2 @ h + b2)
    logits = w3 @ h + b3
    ex = np.exp(logits - logits.max())
    return ex / ex.sum()


def load_actor(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        params = tuple(archive[f"arr_{i}"] for i in range(6))
    return validate(params)


def validate(params):
    dims = (
        (HIDDEN, DIM),
        (HIDDEN,),
        (HIDDEN, HIDDEN),
        (HIDDEN,),
        (N_ACTIONS, HIDDEN),
        (N_ACTIONS,),
    )
    for p, shape in zip(params, dims, strict=True):
        if p.shape != shape or not np.isfinite(p).all() or p.dtype != np.float32:
            raise ValueError("Unexpected policy parameters")
    return params


class SprintActor:
    """Greedy deployment. With no weights, use the fixed center/attack control."""

    def __init__(self, params=None, fixed=5):
        self.members = (params,) if params is not None else ()
        self.driver = SprintDriver()
        self.prev = self.q = None
        self.choice, self.left = fixed, 0

    @classmethod
    def team(cls, members):
        if not members:
            raise ValueError("Empty ensemble")
        self = cls()
        self.members = members
        return self

    def act(self, obs):
        if self.left == 0 and obs["phase"] >= 2:
            if self.members:
                state = features(obs, self.prev, self.choice, self.driver)
                self.q = vote(state, self.members)
                self.choice = int(self.q.argmax())
            self.prev, self.left = obs, HOLD
        self.left = max(0, self.left - 1)
        return self.driver.drive(obs, self.choice)


def vote(state, members):
    if len(members) == 1:
        return probabilities(state, members[0])
    return np.mean([probabilities(state, params) for params in members], axis=0)


def load_members(path, labels):
    """Read selected actor tensors only. No pickle, optimizer or PyTorch import."""
    if not labels:
        raise ValueError("Expected a non-empty list of policy names")
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            validate(tuple(data[f"{label}.{i}"] for i in range(6))) for label in labels
        )

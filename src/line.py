"""A Lighthouse-specific extension. The main benchmark always uses Driver."""

import json
import math
from pathlib import Path

import numpy as np

from .driver import Driver, aim, clamp, get_view, tangent
from .race import command

# Each scalar is (center, initial std, min, max). The last 22 coordinates are
# residuals at 40 m intervals. The policy never looks up the race seed or rank.
SPECS = {
    "apex": (3.28, 0.6, 1, 4.8),
    "bend_preview": (22, 5.0, 10, 34),
    "bend_gain": (1.74, 0.5, 0.7, 3.5),
    "steering_gain": (1.11, 0.13, 0.73, 1.43),
    "preview_base": (4.8, 1.2, 2.6, 8.2),
    "preview_scale": (0.37, 0.07, 0.18, 0.58),
    "skid_threshold": (0.25, 0.08, 0.12, 0.55),
    "skid_length": (11, 1.4, 10, 17),
    "cooldown": (15, 4.5, 5, 25),
    "nitro_limit": (0.54, 0.22, 0.2, 1.05),
    "slew": (0.65, 0.19, 0.18, 1.1),
    "edge_margin": (1.1, 0.3, 0.65, 2.25),
    "lane_shift": (1.45, 0.35, 0.8, 2.25),
    "cruise": (24.5, 1.8, 22.5, 30.0),
    "lift": (18, 1.7, 15.5, 22),
    **{f"at_{i:03d}m": (0.0, 0.8, -2.8, 2.8) for i in range(0, 880, 40)},
}
CENTER, SCALE, LOWER, UPPER = np.asarray(list(SPECS.values()), dtype=float).T


def decode(z):
    """Normalized search coordinates to bounded physical parameters."""
    v = np.clip(CENTER + SCALE * np.asarray(z), LOWER, UPPER)
    return dict(zip(SPECS, v.tolist(), strict=True))


class LineDriver(Driver):
    """Same observation, action semantics and 10 Hz loop, new feedback parameters."""

    def __init__(self, profile):
        super().__init__()
        if set(profile) != set(SPECS):
            raise ValueError("Invalid racing-line profile")
        x = np.asarray([profile[k] for k in SPECS])
        if not np.all(np.isfinite(x) & (x >= LOWER) & (x <= UPPER)):
            raise ValueError("Profile outside physical bounds")
        self.cfg = profile
        self.knots = [profile[k] for k in SPECS if k.startswith("at_")]
        self.duration = round(profile["skid_length"])

    def residual(self, distance):
        phase = distance / 40.0
        j = math.floor(phase)
        alpha = phase - j
        n = len(self.knots)
        return (1 - alpha) * self.knots[j % n] + alpha * self.knots[(j + 1) % n]

    def drive(self, obs, choice):
        if obs["phase"] < 2:
            return command(gas=0.0)
        cfg = self.cfg
        self.ticks += 1
        route, speed, width = get_view(obs)
        line, pace = divmod(choice, 3)
        dx, dz = tangent(route, 0.0)
        fx, fz = tangent(route, cfg["bend_preview"])
        bend = fx * dz - fz * dx
        nominal = cfg["apex"] * clamp(bend * cfg["bend_gain"], -1.0, 1.0)
        local = self.residual(float(obs["distance_down_track"][0]))
        limit = max(0.0, 0.5 * width - cfg["edge_margin"])
        desired = clamp(nominal + local + (line - 1) * cfg["lane_shift"], -limit, limit)
        self.offset += clamp(desired - self.offset, -cfg["slew"], cfg["slew"])
        preview = clamp(cfg["preview_base"] + cfg["preview_scale"] * speed, 6.0, 16.0)
        x, z = self.target = aim(route, preview, self.offset)
        curvature = 2.0 * x / max(1.0, x * x + z * z)
        radius = max(2.3, 0.575 * speed + 2.875)
        steer = clamp(curvature * radius * cfg["steering_gain"], -1.0, 1.0)
        if z < 0:
            steer = math.copysign(1.0, x)
        self.cool = max(0, self.cool - 1)
        if (
            self.cool == self.skid == 0
            and pace != 0
            and speed > 13
            and abs(bend) > cfg["skid_threshold"] + 0.10 * (pace == 1)
            and steer * bend > 0
            and abs(steer) > 0.13
        ):
            self.direction = math.copysign(1.0, bend)
            self.skid = self.duration
        drift = self.skid > 0
        if drift:
            if self.skid < self.duration:
                steer = clamp((steer - 0.5 * self.direction) / 0.3, -1.0, 1.0)
            self.skid -= 1
            self.cool = round(cfg["cooldown"])
        self.target_speed = (cfg["lift"], cfg["cruise"], 50.0)[pace]
        self.stall = self.stall + 1 if speed < 2.0 and self.ticks > 30 else 0
        rescue = self.stall >= 20
        if rescue:
            self.stall = 0
        gas = float(speed <= self.target_speed)
        brake = speed > self.target_speed + 5
        boost = pace != 0 and obs["energy"][0] > 0 and abs(steer) < cfg["nitro_limit"]
        a = command(steer, gas, brake, boost, rescue, obs["powerup_count"] > 0)
        a["drift"] = int(drift)
        return a


def attach(actor, path):
    actor.driver = LineDriver(json.loads(Path(path).read_text())["profile"])
    return actor

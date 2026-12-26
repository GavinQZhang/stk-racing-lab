"""Vehicle-frame features and shared low-level controller. No engine queries here."""

from __future__ import annotations

import math

import numpy as np

from .race import command

LINES = ("left", "center", "right")
PACES = ("lift", "cruise", "attack")
N_ACTIONS = 9
N_FEATURES = 40
HOLD = 3  # 3 x 100 ms per tactical action


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


def path(obs):
    """Return points sampled by arc length, not by the simulator's mesh indices."""
    x, _, z = obs["paths_start"][0]
    x, z = float(x), float(z)
    d = None
    out = []
    for end in obs["paths_end"]:
        ex, ez = float(end[0]), float(end[2])
        dx, dz = ex - x, ez - z
        length = math.hypot(dx, dz)
        if length < 1e-6:
            continue
        dx, dz = dx / length, dz / length
        if d is None:
            d = clamp(x * dx + z * dz, -length, 0.0)
        out.append((d, d + length, x, z, dx, dz))
        d += length
        x, z = ex, ez
        if d > 46:
            break
    return out or [(0.0, 50.0, 0.0, 0.0, 0.0, 1.0)]


def aim(segments, distance, offset=0.0):
    for start, end, x, z, dx, dz in segments:
        if distance <= end:
            break
    return x + (distance - start) * dx + offset * dz, z + (
        distance - start
    ) * dz - offset * dx


def get_view(obs):
    route = path(obs)
    speed = float(obs["velocity"][2])
    width = float(np.asarray(obs["paths_width"][0]).item())
    return route, speed, width


def tactical_state(obs, prev, previous_action, driver, masked=False):
    route, speed, width = get_view(obs)
    x = [
        speed / 25.0,
        float(obs["velocity"][0]) / 6.0,
        float(obs["center_path_distance"][0]) / 6.0,
        width / 14.0,
        float(obs["energy"][0]) / 10.0,
        float(obs["powerup_count"] > 0),
        float(obs["attachment"] != 0),
        float(obs["max_steer_angle"][0]) * 8,
    ]
    for d in (4, 9, 16, 26, 40):
        xx, zz = aim(route, d)
        x += [xx / d, zz / d]
    x += [previous_action // 3 - 1.0, previous_action % 3 - 1.0]
    x += [
        driver.offset / 4.0,
        driver.skid * driver.direction / 11.0,
        driver.cool / 15.0,
        driver.stall / 20.0,
    ]
    # The closest useful pickup and obstacle ahead, all in the kart frame.
    found = [None, None]
    for pt, kind in zip(obs["items_position"], obs["items_type"]):
        if 0 < pt[2] < 35 and abs(pt[0]) < 10:
            group = int(kind in (1, 4))
            if found[group] is None:
                found[group] = pt
    for pt in found:
        x.extend((pt[0] / 8.0, pt[2] / 35.0) if pt is not None else (0.0, 0.0))
    # karts_position is sorted in the current frame, not by permanent opponent ID.
    # Match previous detections locally. Limit implausible inter-frame differences.
    old = [] if prev is None else list(prev["karts_position"])
    cars = [] if masked else sorted(obs["karts_position"], key=lambda p: abs(p[2]))
    for i in range(3):
        if i >= len(cars) or abs(cars[i][2]) > 50:
            x.extend((0.0, 0.0, 0.0, 0.0))
            continue
        px, _, pz = cars[i]
        dx, dz = 0.0, 0.0
        if old:
            j = min(
                range(len(old)),
                key=lambda j: (old[j][0] - px) ** 2 + (old[j][2] - pz) ** 2,
            )
            last = old.pop(j)
            dx, dz = px - last[0], pz - last[2]
        x.extend((px / 7.0, pz / 25.0, dx / 3.0, dz / 5.0))
    return np.clip(np.asarray(x, dtype=np.float32), -2.0, 2.0)


def tangent(segments, distance):
    for start, end, x, z, dx, dz in segments:
        if distance <= end:
            break
    return dx, dz


class Driver:
    """Shared low-level control. All decisions are based on local telemetry."""

    def __init__(self, simple=False):
        self.offset = 0.0
        self.stall = self.ticks = self.skid = self.cool = 0
        self.direction = 0.0
        self.target = (0.0, 0.0)
        self.target_speed = 0.0
        self.simple = simple

    def drive(self, obs, choice):
        if obs["phase"] < 2:
            return command(gas=0.0)
        self.ticks += 1
        route, speed, width = get_view(obs)
        line, pace = divmod(choice, 3)
        # Angle between two road tangents. An inside line shortens wide bends.
        dx, dz = tangent(route, 0.0)
        fx, fz = tangent(route, 22.0)
        bend = fx * dz - fz * dx
        apex = 3.28 * clamp(bend * 1.74, -1.0, 1.0)
        limit = max(0.0, 0.5 * width - 1.1)
        desired = clamp(apex + (line - 1) * 1.45, -limit, limit)
        if self.simple:
            desired = 0.0
        self.offset += clamp(desired - self.offset, -0.65, 0.65)
        lookahead = clamp(4.8 + 0.37 * speed, 6.0, 16.0)
        x, z = self.target = aim(route, lookahead, self.offset)
        curvature = 2.0 * x / max(1.0, x * x + z * z)
        radius = max(2.3, 0.575 * speed + 2.875)
        steer = clamp(curvature * radius * (1.0 if self.simple else 1.11), -1.0, 1.0)
        if z < 0:
            steer = math.copysign(1.0, x)

        # While drifting the engine maps the stick to either [-.8,-.2]
        # or [.2,.8]. Invert the mapping after initiating the turn.
        self.cool = max(0, self.cool - 1)
        if (
            not self.simple
            and self.cool == self.skid == 0
            and pace != 0
            and abs(bend) > (0.35 if pace == 1 else 0.25)
            and speed > 13
            and steer * bend > 0
            and abs(steer) > 0.13
        ):
            self.direction = math.copysign(1.0, bend)
            self.skid = 11
        drift = self.skid > 0
        if drift:
            if self.skid < 11:
                steer = clamp((steer - 0.5 * self.direction) / 0.3, -1.0, 1.0)
            self.skid -= 1
            self.cool = 15
        self.target_speed = (18.0, 24.5, 50.0)[pace]
        self.stall = self.stall + 1 if speed < 2.0 and self.ticks > 30 else 0
        rescue = self.stall >= 20
        if rescue:
            self.stall = 0
        gas = float(speed <= self.target_speed)
        brake = speed > self.target_speed + 5
        boost = pace != 0 and obs["energy"][0] > 0 and abs(steer) < 0.54
        action = command(steer, gas, brake, boost, rescue, obs["powerup_count"] > 0)
        action["drift"] = int(drift)
        return action

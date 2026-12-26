"""One option per gate on Lighthouse. The actor reads only Gym observations."""

from __future__ import annotations

import math

import numpy as np

from .driver import Driver, aim, clamp, get_view, tangent
from .race import command

STAGES = (72.0, 135.0, 219.0, 300.0, 478.0, 520.0, 684.0, 755.0)
GATE_NAMES = (
    "First boxes",
    "Nitro bend",
    "Left apex",
    "Switchback",
    "Twin bottles",
    "Exit boost",
    "Chicane",
    "Final hairpin",
)
OPTION_NAMES = (
    ("Apex", "Tight entry", "Wide entry"),
    ("Arc", "Inside bottle", "Outside line"),
    ("Arc", "Left bottle", "Wider exit"),
    ("Arc", "Delay drift", "Later turn"),
    ("Read items", "Commit right", "Centre gap"),
    ("Early attack", "Delay drift", "Save boost"),
    ("Arc", "Earlier left", "Hold right"),
    ("Cut inside", "Skip drift", "Late apex"),
)
FEATURES = 64
N_OPTIONS = 3


def probabilities(x, params):
    w1, b1, w2, b2, w3, b3 = params
    h = np.tanh(w1 @ x + b1)
    logits = w3 @ np.tanh(w2 @ h + b2) + b3
    p = np.exp(logits - logits.max())
    return p / p.sum()


def load_profiles(path):
    with np.load(path, allow_pickle=False) as bundle:
        return _profiles(bundle["profiles"])


def _profiles(p):
    p = np.asarray(p)
    if p.shape != (2, 100) or p.dtype != np.float64 or not np.isfinite(p).all():
        raise ValueError("Expected two finite Lighthouse profiles")
    return p


def load_members(path, labels):
    if not labels:
        raise ValueError("Empty policy ensemble")
    shapes = ((64, FEATURES), (64,), (32, 64), (32,), (N_OPTIONS, 32), (N_OPTIONS,))
    with np.load(path, allow_pickle=False) as z:
        members = tuple(tuple(z[f"{tag}.{i}"] for i in range(6)) for tag in labels)
    for params in members:
        for item, shape in zip(params, shapes, strict=True):
            if (
                item.shape != shape
                or item.dtype != np.float32
                or not np.isfinite(item).all()
            ):
                raise ValueError("Unexpected sector policy parameters")
    return members


def _bend(route, distance):
    tx, tz = tangent(route, 0)
    vx, vz = tangent(route, distance)
    return vx * tz - vz * tx


def features(gate, obs, previous, driver, static=False):
    """The gate ID, 18 control/vehicle signals, inventory, track items and rivals."""
    x = np.zeros(FEATURES, dtype=np.float32)
    x[gate] = 2.5
    if static:
        return x

    route, speed, _ = get_view(obs)
    energy = float(obs["energy"][0])
    x[8:26] = (
        (speed - 25) / 6,
        float(obs["velocity"][0]) / 4,
        float(obs["center_path_distance"][0]) / 5,
        tangent(route, 0)[0],
        _bend(route, 19),
        _bend(route, 26),
        driver.steering,
        driver.offset / 4,
        driver.skid * driver.direction / 11,
        driver.cool / 15,
        float(obs["skeed_factor"][0]) - 1,
        obs["jumping"],
        energy / 2,
        energy - driver.energy,
        max(0, driver.until - driver.ticks) / 13,
        int(obs["powerup_count"]) / 2,
        float(obs["shield_time"][0]) / 6,
        max(0, driver.switch_until - driver.ticks) / 50,
    )
    held = int(obs["powerup_type"])
    if 1 <= held <= 10 and obs["powerup_count"]:
        x[25 + held] = 1
    x[36] = float(obs["attachment"] in (0, 1, 2))
    x[37] = float(obs["attachment_time_left"][0]) / 6

    # Closest forward bonus box, nitro bottle, banana and patch of gum.
    for item, typ in zip(obs["items_position"], obs["items_type"]):
        xx, zz = float(item[0]), float(item[2])
        if not (0 < zz <= 55 and abs(xx) <= 24 and 0 <= typ <= 4):
            continue
        group = (0, 2, 1, 1, 3)[int(typ)]
        x[38] += 0.5 * (group == 3)
        x[39] += 0.5 * (group == 1)
        i = 40 + 3 * group
        if x[i] == 0:
            x[i : i + 3] = 1, xx / 10, zz / 35

    # The binding orders detections by distance, with no stable tracking ID.
    old = list(previous["karts_position"]) if previous is not None else []
    for i, pt in enumerate(obs["karts_position"][:3]):
        xx, zz = float(pt[0]), float(pt[2])
        if abs(zz) > 60:
            continue
        dx = dz = 0.0
        if old:
            j = min(
                range(len(old)),
                key=lambda j: (old[j][0] - xx) ** 2 + (old[j][2] - zz) ** 2,
            )
            prev = old.pop(j)
            dx, dz = xx - float(prev[0]), zz - float(prev[2])
        x[52 + 4 * i : 56 + 4 * i] = xx / 6, zz / 25, dx / 2, dz / 2.5
    return np.clip(x, -2.5, 2.5)


def _ramp(x, lo, hi):
    return clamp((x - lo) / (hi - lo), 0.0, 1.0)


def _window(x, a, b, c, d):
    return _ramp(x, a, b) * (1 - _ramp(x, c, d))


def _shift(d, action):
    """Metres relative to the interpolated driving line. Positive is right."""
    if 72 <= d < 132:
        return (0, -1.10, 1.45)[action[0]] * _window(d, 72, 81, 106, 132)
    if 135 <= d < 206:
        return (0, 1.65, -1.55)[action[1]] * _window(d, 135, 145, 184, 206)
    if 219 <= d < 291:
        return (0, -1.25, 1.85)[action[2]] * _window(d, 219, 232, 258, 291)
    if 300 <= d < 377 and action[3] == 2:
        return 1.65 * _window(d, 300, 314, 338, 377)
    if 684 <= d < 739:
        return (0, -1.45, 1.55)[action[6]] * _window(d, 684, 701, 716, 739)
    if 755 <= d < 816 and action[7] == 2:
        return -1.95 * _window(d, 755, 768, 791, 816)
    return 0.0


class SectorDriver(Driver):
    """Pure pursuit with a solo line prior and eight local tactical adjustments."""

    def __init__(self, profiles, guarded=True):
        super().__init__()
        self.early, self.late = _profiles(profiles).tolist()
        self.guarded = guarded
        self.steering = self.energy = 0.0
        self.until = self.switch_until = self.fire_until = 0
        self.power = self.held_since = 0
        self.gap = False

    def _pickup(self, obs, route, target, limit, d, speed, option):
        # Recheck live items. A switch can expire during the approach. The
        # driver's own switch has a 5 s clock, other users' expiry is unknown.
        magnet = None
        hazard = False
        for pt, typ in zip(obs["items_position"], obs["items_type"]):
            x, z = float(pt[0]), float(pt[2])
            if abs(x) > 10 or not 0 < z < 45:
                continue
            if typ == 4 and z < 40 and abs(x) < 9:
                own = self.switch_until - self.ticks
                if not (0 < own < 10 * z / max(speed, 8) - 0.5):
                    hazard = True
            if typ in (2, 3) and 6 < z < 23 and abs(x) < 9 and magnet is None:
                cx, cz = aim(route, z)
                dx, dz = tangent(route, z)
                magnet = clamp((x - cx) * dz - (z - cz) * dx, -limit, limit)
        if d < 519:
            self.gap = hazard
        if option == 2 or (self.guarded and option == 0 and self.gap):
            return 0.5
        return 0.35 * target + 0.65 * magnet if magnet is not None else target

    def _fire(self, obs, route, speed, steer, drifting):
        power = int(obs["powerup_type"]) if obs["powerup_count"] else 0
        if not self.guarded:
            return bool(power)
        if power != self.power:
            self.power, self.held_since = power, self.ticks
        if not power or self.ticks < self.fire_until:
            return False
        if power == 1 and obs["attachment"] == 6:
            return False
        if power == 4 and (
            speed < 12
            or drifting
            or abs(steer) > 0.45
            or abs(_bend(route, 19)) > 0.35
            or abs(_bend(route, 26)) > 0.60
        ):
            return False
        if (
            power in (3, 5)
            and self.ticks - self.held_since < 25
            and not any(
                2.5 < p[2] < 25 and abs(p[0]) < min(2.1, 0.18 * p[2] + 0.45)
                for p in obs["karts_position"]
            )
        ):
            return False
        if power == 6:
            self.switch_until = self.ticks + 50
        self.fire_until = self.ticks + (12 if power == 4 else 3)
        return True

    def drive(self, obs, options):
        if obs["phase"] < 2:
            return command(gas=0.0)
        self.ticks += 1
        route, speed, width = get_view(obs)
        d = float(obs["distance_down_track"][0])
        phase = d / 20.0
        k = math.floor(phase)
        frac = phase - k
        mix = _ramp(d, 275, 300)

        def par(j):
            return (1 - mix) * self.early[j] + mix * self.late[j]

        def knot(j):
            return (1 - frac) * par(j + k % 44) + frac * par(j + (k + 1) % 44)

        bend = _bend(route, clamp(23 + par(1) * 4, 12.0, 34.0))
        apex = (3.2 + 0.6 * par(0)) * clamp(bend * (1.74 + 0.45 * par(2)), -1.0, 1.0)
        limit = max(0.0, 0.5 * width - 0.95)
        target = apex + knot(12) * 1.25
        target += 4.25 * _window(d, 469, 491, 513, 538)
        target -= 1.4 * _window(d, 685, 699, 708, 724)
        target += 1.25 * _window(d, 710, 728, 742, 750)
        target -= 0.75 * _window(d, 746, 757, 770, 779)
        if 480 <= d < 534:
            target = self._pickup(obs, route, target, limit, d, speed, options[4])
        desired = clamp(target + _shift(d, options), -limit, limit)
        rate = clamp(0.7 + 0.23 * par(3), 0.16, 1.5)
        self.offset += clamp(desired - self.offset, -rate, rate)
        preview = clamp(4.8 + 1.2 * par(4) + (0.37 + 0.075 * par(5)) * speed, 6.0, 17.0)
        x, z = self.target = aim(route, preview, self.offset)
        curvature = 2 * x / max(1.0, x * x + z * z)
        radius = max(2.3, 0.575 * speed + 2.875)
        steer = clamp(curvature * radius * (1.11 + 0.14 * par(6)), -1.0, 1.0)
        if z < 0:
            steer = math.copysign(1.0, x)
        self.cool = max(0, self.cool - 1)
        threshold = 0.26 + 0.09 * par(7) + 0.23 * knot(56)
        can_skid = not (
            667 < d < 763
            or 462 < d < 527
            or (options[3] == 1 and 300 <= d < 335)
            or (options[5] == 1 and 520 <= d < 561)
            or (options[7] == 1 and 755 <= d < 815)
        )
        if (
            can_skid
            and self.cool == self.skid == 0
            and speed > 12
            and abs(bend) > threshold
            and steer * bend > 0
            and abs(steer) > 0.116
        ):
            self.direction = math.copysign(1.0, bend)
            self.skid = 11
        active = self.skid > 0
        if active:
            if self.skid < 11:
                steer = clamp(
                    (steer - (0.5 + 0.05 * par(9)) * self.direction)
                    / (0.30 + 0.04 * par(10)),
                    -1.0,
                    1.0,
                )
            self.skid -= 1
            self.cool = round(clamp(15 + par(8) * 4, 5, 25))
        self.steering = steer
        self.target_speed = 50.0
        self.energy = float(obs["energy"][0])
        allow = self.energy > 0 and abs(steer) < 0.58 + 0.20 * par(11)
        if d > 455:
            allow = (
                allow
                and self.ticks >= self.until
                and not 710 < d < 818
                and not (options[5] == 2 and 520 <= d < 567)
            )
            if allow:
                self.until = self.ticks + 13
        self.stall = self.stall + 1 if speed < 2.0 and self.ticks > 30 else 0
        rescue = self.stall >= 20
        if rescue:
            self.stall = 0
        cmd = command(
            steer,
            float(speed <= self.target_speed),
            speed > self.target_speed + 5,
            allow,
            rescue,
            self._fire(obs, route, speed, steer, active),
        )
        cmd["drift"] = int(active)
        return cmd


class SectorActor:
    """Repeated calls between gates update the driver without resampling."""

    def __init__(self, profiles, members=(), mode="context", rng=None):
        if mode not in ("context", "static", "arc", "safe"):
            raise ValueError("Unknown sector mode")
        if bool(members) != (mode in ("context", "static")):
            raise ValueError("Only learned modes require weights")
        self.driver = SectorDriver(profiles, guarded=mode != "arc")
        self.mode, self.members, self.rng = mode, members, rng
        self.previous = None
        self.decisions = []
        self.options = [0] * len(STAGES)

    def select(self, gate, x, p):
        """Hooks for interventions may override a single gate before applying control."""
        if self.rng is None:
            return int(p.argmax())
        return min(N_OPTIONS - 1, int((np.cumsum(p) < self.rng.random()).sum()))

    def act(self, obs):
        if obs["phase"] >= 2:
            d = float(obs["distance_down_track"][0])
            i = len(self.decisions)
            while i < len(STAGES) and d >= STAGES[i]:
                x = features(i, obs, self.previous, self.driver, self.mode == "static")
                if self.members:
                    p = np.mean([probabilities(x, a) for a in self.members], axis=0)
                else:
                    p = np.array([1, 0, 0], np.float32)
                action = self.select(i, x, p)
                self.decisions.append((x, action, p))
                self.options[i] = action
                i += 1
            self.previous = obs
        return self.driver.drive(obs, self.options)

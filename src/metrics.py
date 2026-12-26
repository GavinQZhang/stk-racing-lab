"""Race auditing from engine telemetry, separate from the policy's observation."""

from __future__ import annotations

from dataclasses import dataclass


def wrap(x, length):
    return (x + length * 0.5) % length - length * 0.5


@dataclass
class Duel:
    """Hysteresis + a full second ahead, without recycling reward for repasses."""

    armed: bool = False
    since: float | None = None
    passed: bool = False

    def update(self, gap, ahead, t, valid=True):
        if self.passed:
            return False
        if not valid:
            self.since = None
            return False
        if gap < -0.5 and not ahead:
            self.armed = True
        if not (self.armed and ahead and gap > 0.5):
            self.since = None
        elif self.since is None:
            self.since = t
        elif t - self.since >= 1.0 - 1e-4:
            self.passed = True
            return True
        return False


class Audit:
    def __init__(self, base):
        self.length = base.track.length
        me = base.world.karts[base.kart_ix]
        self.me = me.id
        self.start = me.position
        self.last = {k.id: k.distance_down_track for k in base.world.karts}
        self.s = {
            i: wrap(x - self.last[self.me], self.length) for i, x in self.last.items()
        }
        self.duels = {i: Duel(armed=x > 0.5) for i, x in self.s.items() if i != self.me}
        self.events = []
        self.off = self.n = self.rescues = 0
        self.best = self.raw_return = self.reward = 0.0
        self.prev_dist = 0.0
        self.prev_rank = self.start
        self.previous_rescue = False

    def step(self, base, info, raw, rescue=False):
        karts = base.world.karts
        me = karts[base.kart_ix]
        t = float(base.world.time)
        for k in karts:
            i = k.id
            d = k.distance_down_track
            self.s[i] += wrap(d - self.last[i], self.length)
            self.last[i] = d
        self.raw_return += float(raw)
        d = float(info["distance"])
        self.best = max(self.best, d)
        delta = d - self.prev_dist
        gain = self.prev_rank - me.position
        self.prev_dist, self.prev_rank = d, me.position
        if base.world.phase.name in ("SET_PHASE", "READY_PHASE") or t < 0:
            return 0.0
        self.n += 1
        self.off += int(not me.is_on_road)
        trigger = rescue and not self.previous_rescue
        self.rescues += int(trigger)
        self.previous_rescue = rescue
        count = 0
        for k in karts:
            if k.id == self.me:
                continue
            gap = self.s[self.me] - self.s[k.id]
            duel = self.duels[k.id]
            if duel.update(
                gap,
                me.position < k.position,
                t,
                not (k.has_finished_race or rescue or abs(delta) > 6),
            ):
                self.events.append(
                    {
                        "rival": k.id,
                        "ahead_s": round(duel.since, 3),
                        "confirmed_s": round(t, 3),
                        "rank": me.position,
                    }
                )
                count += 1
        # Dense progress, telescoping rank change, one bonus per rival, finish bonus.
        reward = (
            max(-4.0, min(4.0, delta)) * 0.10
            - 0.08
            + 0.5 * gain
            + 1.5 * count
            - 0.14 * (not me.is_on_road)
            - 2.0 * trigger
        )
        if me.has_finished_race:
            reward += 8.0 + 4.0 * (base.num_kart - me.position)
        self.reward += reward
        return reward

    def result(self, base, terminated, truncated):
        me = base.world.karts[base.kart_ix]
        ok = bool(terminated and me.has_finished_race)
        return {
            "start": self.start,
            "finished": int(ok),
            "truncated": int(truncated),
            "rank": int(me.position) if ok else base.num_kart + 1,
            "win": int(ok and me.position == 1),
            "finish_s": round(me.finish_time, 4) if ok else None,
            "max_progress_m": round(self.best, 3),
            "progress_m": round(self.prev_dist, 3),
            "passes": len(self.events),
            "late_passes": sum(e["ahead_s"] >= 5 for e in self.events),
            "offroad": round(self.off / max(1, self.n), 6),
            "rescues": self.rescues,
            "reward": round(self.reward, 4),
            "env_return": round(self.raw_return, 4),
        }

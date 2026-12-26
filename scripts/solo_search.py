"""Lighthouse solo development search. Only the explicit run command starts STK.

Three workers reused their worlds across resets. Fixed seeds reproduce proposals
given the old scores, not necessarily new race times (see results/repeatability.csv
for a separate reset probe). These two profiles are development priors, not RL
results, validation winners or evidence about traffic.
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from src.driver import Driver, aim, clamp, get_view, tangent
from src.race import DT, TRACK, command, make_race, race_seed, reset

DIFFICULTY, SEED, WORKERS, STEPS = 1, 20011, 3, 580
BATCHES, POPULATION, ELITES, DIM = 85, 21, 6, 100
STAGES = (12, 84)  # Zero-based snapshots selected for later development.
RNG_SEED = 4812 + DIFFICULTY
# sha256 of g000.json || g001.json || ... || g084.json, with no separators.
SOURCE_SHA256 = "e18f7d1bb5dcb9cdff4c56217192562b161488a97ac302c5b204d398a5e4f1e4"
SETTINGS = {
    "track": TRACK,
    "dt": DT,
    "difficulty": DIFFICULTY,
    "karts": 1,
    "choice": 5,
    "seed": SEED,
    "engine_seed": race_seed(SEED),
    "rng_seed": RNG_SEED,
    "workers": WORKERS,
    "reuse_world": True,
    "max_steps": STEPS,
    "stages": STAGES,
    "fields": ["cost", "finish_or_80_s", "offroad_steps", "nitro_steps", "drift_steps"],
    "source_sha256": SOURCE_SHA256,
}


class RaceDriver(Driver):
    """12 global parameters, then 44 line and 44 drift offsets every 20 m."""

    def __init__(self, x):
        super().__init__()
        self.x = x

    def drive(self, obs, choice):
        if obs["phase"] < 2:
            return command(gas=0)
        self.ticks += 1
        route, speed, width = get_view(obs)
        p = self.x
        line, pace = divmod(choice, 3)
        position = float(obs["distance_down_track"][0]) / 20
        m = math.floor(position)
        r = position - m
        i, j = m % 44, (m + 1) % 44
        corr = (1 - r) * p[12 + i] + r * p[12 + j]
        drift = (1 - r) * p[56 + i] + r * p[56 + j]
        tx, tz = tangent(route, 0)
        vx, vz = tangent(route, clamp(23 + p[1] * 4, 12, 34))
        bend = vx * tz - vz * tx
        apex = (3.2 + 0.6 * p[0]) * clamp(bend * (1.74 + 0.45 * p[2]), -1.0, 1.0)
        limit = max(0, 0.5 * width - 0.95)
        desired = clamp(apex + corr * 1.25 + (line - 1) * 0.75, -limit, limit)
        rate = clamp(0.7 + 0.23 * p[3], 0.16, 1.5)
        self.offset += clamp(desired - self.offset, -rate, rate)
        preview = clamp(4.8 + 1.2 * p[4] + (0.37 + p[5] * 0.075) * speed, 6.0, 17.0)
        x, z = self.target = aim(route, preview, self.offset)
        curvature = 2 * x / max(1.0, x * x + z * z)
        radius = max(2.3, 0.575 * speed + 2.875)
        steer = clamp(curvature * radius * (1.11 + 0.14 * p[6]), -1.0, 1.0)
        if z < 0:
            steer = math.copysign(1, x)
        self.cool = max(0, self.cool - 1)
        if (
            self.cool == self.skid == 0
            and speed > 12
            and abs(bend) > (0.26 + 0.09 * p[7] + 0.23 * drift)
            and steer * bend > 0
            and abs(steer) > 0.116
        ):
            self.direction = math.copysign(1.0, bend)
            self.skid = 11
        active = self.skid > 0
        if active:
            if self.skid < 11:
                raw = (steer - (0.5 + 0.05 * p[9]) * self.direction) / (
                    0.30 + 0.04 * p[10]
                )
                steer = clamp(raw, -1.0, 1.0)
            self.skid -= 1
            self.cool = round(clamp(15 + p[8] * 4, 5, 25))
        boost = obs["energy"][0] > 0 and abs(steer) < (0.58 + 0.20 * p[11])
        self.target_speed = (23.5, 28, 50)[pace]
        gas = float(speed <= self.target_speed)
        action = command(steer, gas, False, boost, False, obs["powerup_count"] > 0)
        action["drift"] = int(active)
        return action


def propose(rng, parents):
    if not parents:
        return [np.zeros(DIM)] + [
            rng.normal(0, 0.55, size=DIM) for _ in range(POPULATION - 1)
        ]
    children = []
    for scale in rng.choice([0.1, 0.25, 0.45, 0.7, 1.0, 1.5], POPULATION):
        k = int(rng.choice(ELITES, p=[0.42, 0.20, 0.12, 0.10, 0.08, 0.08]))
        x = parents[k][1].copy()
        u = rng.uniform()
        if u < 0.22:
            s = rng.choice(12, size=rng.integers(1, 5))
        elif u < 0.92:
            block = (rng.integers(0, 44) + np.arange(rng.integers(1, 7))) % 44
            s = block + (12 if u < 0.72 else 56)
        else:
            s = rng.integers(12, DIM, size=10)
        # Keep NumPy advanced indexing semantics when s contains duplicates.
        x[s] += scale * rng.normal(size=len(s))
        children.append(np.clip(x, -3, 3))
    return children


def select(current, parents):
    # Stable ties favor new trials over incumbents. This matters at g084.
    ranked = sorted(current + parents, key=lambda row: row[0][0])
    keep = []
    for score, x in ranked:
        if all(np.max(abs(x - y)) > 0.09 for _, y in keep):
            keep.append((score, x))
        if len(keep) == ELITES:
            return keep
    return ranked[:ELITES]


def evolve(score):
    """One shared search loop for fresh measurements and recorded scores."""
    rng = np.random.default_rng(RNG_SEED)
    parents = []
    for g in range(BATCHES):
        children = propose(rng, parents)
        current = list(zip(score(g, children), children, strict=True))
        parents = select(current, parents)
        yield g, current, parents


def record(current, parents):
    def rows(pairs):
        return [(score, x.tolist()) for score, x in pairs]

    return json.dumps({"trial": rows(current), "parents": rows(parents)}).encode()


def replay(data):
    """Check every proposal and elite, then reconstruct the original source bytes."""
    shapes = {
        "candidates": (BATCHES, POPULATION, DIM),
        "scores": (BATCHES, POPULATION, 5),
        "elites": (BATCHES, ELITES, DIM),
        "elite_scores": (BATCHES, ELITES, 5),
        "profiles": (len(STAGES), DIM),
    }
    if set(data) != {*shapes, "settings"} or data["settings"].item() != json.dumps(
        SETTINGS
    ):
        raise ValueError("Unexpected solo search settings or fields")
    for key, shape in shapes.items():
        a = data[key]
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}")
    counts = data["scores"][:, :, 2:]
    if not np.array_equal(counts, np.rint(counts)):
        raise ValueError("Non-integer step counts")

    def recorded(g, children):
        if not np.array_equal(children, data["candidates"][g]):
            raise ValueError(f"g{g:03d} candidate mismatch")
        # Restore original JSON numbers, including integer step counts.
        return [[s, t, *map(int, c)] for s, t, *c in data["scores"][g].tolist()]

    digest = hashlib.sha256()
    profiles = {}
    for g, current, parents in evolve(recorded):
        scores, vectors = zip(*parents)
        if not (
            np.array_equal(vectors, data["elites"][g])
            and np.array_equal(scores, data["elite_scores"][g])
        ):
            raise ValueError(f"g{g:03d} elite mismatch")
        digest.update(record(current, parents))
        if g in STAGES:
            profiles[g] = vectors[0].copy()
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError("Source digest mismatch")
    if not np.array_equal(list(profiles.values()), data["profiles"]):
        raise ValueError("Selected profile mismatch")
    return profiles


def verify(path):
    """Return {12: vector, 84: vector} after a full offline replay. No STK."""
    with np.load(path, allow_pickle=False) as data:
        return replay(dict(data))


def init_worker():
    global env
    env = make_race(DIFFICULTY, karts=1)


def trial(x):
    driver = RaceDriver(x)
    obs = reset(env, SEED)
    base = env.unwrapped
    me = base.kart_ix
    off = nitro = skid = 0
    for _ in range(STEPS):
        action = driver.drive(obs, 5)
        obs, _, term, trunc, _ = env.step(action)
        kart = base.world.karts[me]
        off += int(not kart.is_on_road)
        nitro += action["nitro"]
        skid += action["drift"]
        if term or trunc:
            break
    t = kart.finish_time if kart.has_finished_race else 80.0
    return [round(t + off * 0.012, 5), round(t, 5), off, nitro, skid]


def run(folder):
    """Start an independent search in a new directory. Never overwrite old logs."""
    folder.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    with ctx.Pool(WORKERS, initializer=init_worker) as pool:

        def measure(g, children):
            return pool.map(trial, children, chunksize=1)

        for g, current, parents in evolve(measure):
            (folder / f"g{g:03d}.json").write_bytes(record(current, parents))
            print(
                g,
                "best",
                parents[0][0],
                "other",
                parents[-1][0],
                "first",
                current[0][0],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a new solo search in STK")
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    run(parser.parse_args().out)

"""Separate three low-level responses to lift for greedy world-37-008.

On every active lift tick (including holds), mask bits enable cruise's
1 gas/brake target (24 -> 31 m/s), 2 drift initiation (|bend| > .32 with
the normal guards), 4 nitro eligibility (energy > 0 and |steer| < .64).
Ongoing drifts continue. The actor remembers its own original line and
pace. Observations, steering, driver state and subsequent decisions stay
live. Thus mask 7 differs from replacing the actor's lift memory by cruise.
Lift counts refer to requests, not measured tire slip or delivered boost.

All estimates concern this selected actor and screen. Win changes are
fractions, finish times include 150 s for timeouts. Deltas compare with
mask 0. Interactions are inclusion-exclusion terms anchored at mask 0.
Shapley values divide each term equally among its participants. Intervals
are paired 95% percentiles from 10,000 resamples of whole engine IDs,
keeping both levels together. They do not cover training variability.
"""

import argparse
import json
from copy import copy
from itertools import permutations
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.branches import interval
from scripts.freeze import sha256
from scripts.sprint_eval import check, load, save_once
from scripts.train_sprint import append
from scripts.world_failure import inputs, label, strings
from src.isolation import isolated
from src.race import TRACK, make_race, race_seed
from src.rollout import evaluate
from src.sprint import SprintActor, SprintDriver

FACTORS = {1: "gas_brake", 2: "drift", 4: "nitro"}
MASKS = range(8)
COUNTS = ("lift_ticks", "lift_gas", "lift_brake", "lift_drift_starts", "lift_nitro")


class FactorDriver(SprintDriver):
    def __init__(self, mask):
        super().__init__()
        if mask not in MASKS:
            raise ValueError("Expected mask 0 through 7")
        self.mask = mask
        self.counts = dict.fromkeys(COUNTS, 0)

    def drive(self, obs, choice):
        if obs["phase"] < 2 or choice % 3:
            return super().drive(obs, choice)
        inherited = self.skid > 0
        drift = bool(self.mask & 2)
        other = copy(self) if self.mask not in (0, 7) else None
        cmd = super().drive(obs, choice + drift)
        if other is not None:
            alt = SprintDriver.drive(other, obs, choice + (not drift))
            # A new drift changes the stick only on subsequent ticks. Check
            # the unrounded steering before borrowing the nitro decision.
            if self.steering != other.steering:
                raise ValueError("Lift and cruise used different steering")
            if bool(self.mask & 1) != drift:
                self.target_speed = other.target_speed
                cmd["acceleration"], cmd["brake"] = alt["acceleration"], alt["brake"]
            if bool(self.mask & 4) != drift:
                cmd["nitro"] = alt["nitro"]
        self.counts["lift_ticks"] += 1
        self.counts["lift_gas"] += int(cmd["acceleration"][0])
        self.counts["lift_brake"] += cmd["brake"]
        self.counts["lift_drift_starts"] += int(cmd["drift"] and not inherited)
        self.counts["lift_nitro"] += cmd["nitro"]
        return cmd


def race(job):
    mask, d, seed, weights = job
    actor = SprintActor(weights)
    actor.driver = FactorDriver(mask)
    env = make_race(d)
    try:
        stats, events = evaluate(env, seed, actor)
        b = env.unwrapped
        if (b.config.difficulty, b.current_track, b.num_kart) != (d, TRACK, 4):
            raise ValueError("Wrong simulator settings")
        return strings(
            dict(
                mask=mask,
                method=label(8),
                difficulty=d,
                **stats,
                events=json.dumps(events, separators=(",", ":")),
                **actor.driver.counts,
            )
        )
    finally:
        env.close()


def validate(row, job, screen):
    mask, d, seed, _ = job
    reference = screen[8, d, seed]
    if (
        (int(row["mask"]), int(row["difficulty"]), int(row["seed"])) != job[:3]
        or row["method"] != label(8)
        or row.keys() != reference.keys() | {"mask", *COUNTS}
    ):
        raise ValueError("Mismatched factorial panel")
    if mask == 0 and any(row[k] != v for k, v in reference.items()):
        raise ValueError(f"Mask 0 differs from screen at {d}/{seed}")
    check(row)
    ticks, gas, brake, starts, nitro = [int(row[k]) for k in COUNTS]
    if not (
        0 <= ticks <= int(row["steps"])
        and min(gas, brake, starts, nitro) >= 0
        and gas + brake <= ticks
        and starts <= (ticks if mask & 2 else 0)
        and nitro <= (ticks if mask & 4 else 0)
        and int(row["finished"]) + int(row["truncated"]) == 1
        and 0 < float(row["finish_s"] or 150) <= 150
    ):
        raise ValueError("Invalid lift counts or race result")


def decompose(values):
    """Compute per-race changes before resampling. Cross-check all six orders."""
    terms = {}
    for mask, y in enumerate(values):
        terms[mask] = y - sum(t for m, t in terms.items() if m & mask == m)
    del terms[0]
    allocations = {
        bit: sum(t / m.bit_count() for m, t in terms.items() if m & bit)
        for bit in FACTORS
    }
    marginal = dict.fromkeys(FACTORS, 0)
    for order in permutations(FACTORS):
        before = 0
        for bit in order:
            marginal[bit] += (values[before | bit] - values[before]) / 6
            before |= bit
    for bit in FACTORS:
        np.testing.assert_allclose(allocations[bit], marginal[bit], atol=1e-12)
    for effects in (terms, allocations):
        np.testing.assert_allclose(
            sum(effects.values()), values[7] - values[0], atol=1e-12
        )
    return terms, allocations


def report(keys, rows):
    ids = np.array([race_seed(s) for _, s in keys])
    n = len(keys)
    groups = [rows[m * n : (m + 1) * n] for m in MASKS]

    def entry(m):
        names = "+".join(name for bit, name in FACTORS.items() if m & bit)
        return {
            "mask": m,
            "factors": names or "none",
            "races": n,
            "engine_ids": len(set(ids)),
        }

    masks = [entry(m) for m in MASKS]
    interactions = {m: entry(m) for m in MASKS if m}
    shapley = {m: entry(m) for m in FACTORS}
    for row, group in zip(masks, groups, strict=True):
        row["wins"] = sum(int(r["win"]) for r in group)
        row["finishes"] = sum(int(r["finished"]) for r in group)
        for k in COUNTS:
            row[k] = sum(int(r[k]) for r in group)
    for metric in ("win", "finish_s"):
        values = np.array([float(r[metric] or 150) for r in rows]).reshape(8, n)
        terms, allocations = decompose(values)
        for row, y in zip(masks, values, strict=True):
            row[metric] = round(float(y.mean()), 7)
        for table, changes in (
            (masks, dict(enumerate(values - values[0]))),
            (interactions, terms),
            (shapley, allocations),
        ):
            for mask, delta in changes.items():
                mean, low, high = interval(delta, ids)
                table[mask][f"{metric}_delta"] = mean
                table[mask][f"{metric}_delta_low_95"] = low
                table[mask][f"{metric}_delta_high_95"] = high
    return {
        "masks": masks,
        "shapley": list(shapley.values()),
        "interactions": list(interactions.values()),
    }


def run(source, actors, out, workers, verify=False):
    origin, keys, screen, params = inputs(source, actors)
    src, dst, lock = (
        out / name for name in ("inputs.json", "races.csv", "manifest.json")
    )
    collect = not verify and not lock.exists()
    if collect and not dst.exists():
        out.mkdir(exist_ok=True, parents=True)
        save_once(src, origin)
    if load(src) != origin:
        raise ValueError("Different actors, screen or seeds")
    jobs = [(m, d, s, params[8]) for m in MASKS for d, s in keys]
    rows = read(dst) if dst.exists() else []
    for row, job in zip(rows, jobs[: len(rows)], strict=True):
        validate(row, job, screen)
    if collect and len(rows) < len(jobs):
        pending = jobs[len(rows) :]
        for job, row in zip(pending, isolated(race, pending, workers), strict=True):
            validate(row, job, screen)
            append(dst, [row])
            rows.append(row)
            if len(rows) % 24 == 0:
                print("Pace factors", len(rows), "/", len(jobs), flush=True)
    if len(rows) != len(jobs) or read(dst) != rows:
        raise ValueError("Incomplete factorial races")
    tables = report(keys, rows)
    files = [src, dst]
    for name, data in tables.items():
        path = out / f"{name}.csv"
        if collect:
            write(path, data)
        if read(path) != list(map(strings, data)):
            raise ValueError(f"Inconsistent table {path}")
        files.append(path)
    manifest = {
        "screen_matches": len(keys),
        "sha256": {path.name: sha256(path) for path in files},
    }
    if collect:
        save_once(lock, manifest)
    if load(lock) != manifest:
        raise ValueError("Factorial manifest mismatch")
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("results/efficiency"))
    cli.add_argument("--actors", type=Path)
    cli.add_argument("--out", type=Path, default=Path("runs/pace-factors"))
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    for table, data in run(
        args.source, args.actors, args.out, args.workers, args.verify
    ).items():
        for row in data:
            print(table, row)

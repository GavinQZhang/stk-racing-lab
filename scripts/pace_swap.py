"""Pair two world-37 policies on the same observations and exchange pace decisions.

Greedy intervention at every macro-step. Each driver sees the command that was
actually executed. Both controls are the original screen runs. Steering is live,
so holding the lateral policy fixed does not hold the trajectory or wheel fixed.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.branches import interval
from scripts.freeze import sha256
from scripts.sprint_eval import check, save_once
from scripts.world_failure import inputs, strings
from src.driver import HOLD
from src.isolation import isolated
from src.race import make_race
from src.rollout import evaluate
from src.sprint import SprintActor, features, probabilities

MODES = ("line8-pace2", "line2-pace8", "raise-lift8")
REFS = ("original2", "original8")


def swap(mode, a2, a8):
    if mode == MODES[0]:
        return 3 * (a8 // 3) + a2 % 3
    if mode == MODES[1]:
        return 3 * (a2 // 3) + a8 % 3
    if mode == MODES[2]:
        return a8 + int(a8 % 3 == 0)
    raise ValueError("Invalid hybrid")


class Hybrid(SprintActor):
    def __init__(self, mode, pair):
        super().__init__()
        self.mode, self.pair = mode, pair
        self.trace = []

    def act(self, obs):
        if not self.left and obs["phase"] >= 2:
            x = features(obs, self.prev, self.choice, self.driver)
            a, b = [int(probabilities(x, w).argmax()) for w in self.pair]
            self.choice = swap(self.mode, a, b)
            self.trace.append((a, b, self.choice))
            self.prev, self.left = obs, HOLD
        return super().act(obs)


def race(job):
    mode, d, s, pair = job
    env = make_race(d)
    try:
        agent = Hybrid(mode, pair)
        r, events = evaluate(env, s, agent)
        assert env.unwrapped.config.difficulty == d
        return dict(
            method=mode,
            difficulty=d,
            **r,
            events=json.dumps(events, separators=(",", ":")),
            trace="".join(str(x) for abc in agent.trace for x in abc),
        )
    finally:
        env.close()


def report(keys, screen, rows):
    groups = {
        name: [screen[e, d, s] for d, s in keys]
        for e, name in zip((2, 8), REFS, strict=True)
    }
    for mode in MODES:
        group = [r for r in rows if r["method"] == mode]
        groups[mode] = group
        for (d, s), r in zip(keys, group, strict=True):
            check(r)
            if (int(r["difficulty"]), int(r["seed"])) != (d, s):
                raise ValueError("Mismatched race")
            t = r["trace"]
            if not t or len(t) % 3 or set(t) - set("012345678"):
                raise ValueError("Malformed control sequence")
            for a, b, c in np.fromiter(map(int, t), int).reshape(-1, 3):
                if swap(mode, a, b) != c:
                    raise ValueError("Wrong intervention")
    if len(rows) != len(keys) * len(MODES):
        raise ValueError("Unexpected race count")
    summary = []
    seeds = np.array([s for _, s in keys])
    for metric in ("win", "rank", "finish_s"):

        def score(r, metric=metric):
            return (
                float(r[metric] or 150)
                if int(r["finished"])
                else {"win": 0, "rank": 5, "finish_s": 150}[metric]
            )

        values = {m: np.array(list(map(score, g))) for m, g in groups.items()}
        for name, x in values.items():
            point, low, high = interval(x - values[REFS[1]], seeds)
            summary.append(
                {
                    "method": name,
                    "metric": metric,
                    "starts": len(x),
                    "mean": round(float(x.mean()), 7),
                    "delta_from_8": point,
                    "low": low,
                    "high": high,
                }
            )
    return summary


def run(source, actors, out, workers, verify=False):
    origin, keys, screen, params = inputs(source, actors)
    dst = out / "hybrids.csv"
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
        save_once(out / "swap-inputs.json", origin)
        known = read(dst) if dst.exists() else []
        pair = params[2], params[8]
        jobs = [(m, d, s, pair) for m in MODES for d, s in keys]
        if [(r["method"], int(r["difficulty"]), int(r["seed"])) for r in known] != [
            j[:3] for j in jobs[: len(known)]
        ]:
            raise ValueError("Corrupt partial hybrid panel")
        if len(known) < len(jobs):
            for r in isolated(race, jobs[len(known) :], workers):
                known.append(strings(r))
                if len(known) % 24 == 0:
                    tmp = dst.with_suffix(".tmp")
                    write(tmp, known)
                    tmp.replace(dst)
                    print("Pace swap", len(known), "/", len(jobs), flush=True)
    if json.loads((out / "swap-inputs.json").read_text()) != origin:
        raise ValueError("Different actors, race controls or seeds")
    summary = report(keys, screen, read(dst))
    path = out / "swap.csv"
    lock = out / "swap-hash.json"
    if not verify:
        write(path, summary)
        save_once(lock, {"sha256": sha256(dst)})
    if json.loads(lock.read_text()) != {"sha256": sha256(dst)} or read(path) != list(
        map(strings, summary)
    ):
        raise ValueError("Inconsistent hybrid races")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("results/efficiency"))
    cli.add_argument("--actors", type=Path)
    cli.add_argument("--out", type=Path, default=Path("runs/pace-swap"))
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    for row in run(a.source, a.actors, a.out, a.workers, a.verify):
        print(row)

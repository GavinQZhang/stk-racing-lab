"""Exploratory changes to one gate at a time on an in-training panel."""

import argparse
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.sector_rollout import sample
from src.isolation import isolated
from src.race import race_seed, training_seeds
from src.sectors import load_profiles


def weights(gate, act):
    """A gate-only actor with constant choice zero except for one gate."""
    w1 = np.eye(64, dtype=np.float32)
    w2 = np.eye(32, 64, dtype=np.float32)
    w3 = np.zeros((3, 32), dtype=np.float32)
    b3 = np.array([1, 0, 0], np.float32)
    if act:
        w3[act, gate] = 10
    return ((w1, w1[0] * 0, w2, w2[:, 0] * 0, w3, b3),)


def grid():
    seeds = list(training_seeds())[650:682]
    groups = [(0, 0)] + [(i, a) for i in range(8) for a in (1, 2)]
    return [(i, a, s) for i, a in groups for s in seeds]


def check(rows):
    for (gate, act, seed), r in zip(grid(), rows, strict=True):
        tags = ("gate", "act", "seed", "engine_seed", "difficulty", "start", "finished")
        if tuple(int(r[k]) for k in tags) != (
            gate,
            act,
            seed,
            race_seed(seed),
            2,
            4,
            1,
        ):
            raise ValueError("Mismatched development panel")
        if r["options"] != "0" * gate + str(act) + "0" * (7 - gate) or int(
            r["win"]
        ) != (int(r["rank"]) == 1):
            raise ValueError("Incorrect option or result")
    for j in range(0, len(rows), 32):
        group = rows[j : j + 32]
        print(
            group[0]["options"],
            sum(int(r["win"]) for r in group),
            "/32",
            round(np.mean([float(r["finish_s"]) for r in group]), 4),
            "s",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--replay", type=Path, help="Run all 544 starts and save separately"
    )
    args = parser.parse_args()
    target = args.root / "results/sector-dev.csv"
    rows = read(target)
    check(rows)
    if args.replay:
        if args.replay.resolve() == target.resolve():
            raise ValueError("Use a fresh output path")
        profiles = load_profiles(args.root / "results/solo.npz")
        jobs = [(profiles, "static", weights(i, a), s, None) for i, a, s in grid()]
        repeated = [
            dict(gate=i, act=a, **row)
            for (i, a, _), (row, _) in zip(
                grid(), isolated(sample, jobs, args.workers), strict=True
            )
        ]
        check(repeated)
        args.replay.parent.mkdir(parents=True, exist_ok=True)
        write(args.replay, repeated)
        if read(args.replay) != rows:
            raise ValueError(
                "Engine outcomes differ from the archived development races"
            )


if __name__ == "__main__":
    main()

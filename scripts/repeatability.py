"""Reproduce the same-seed reset issue with an entirely deterministic driver."""

import argparse
import csv
from pathlib import Path

from scripts.evaluate import run_one
from src.isolation import isolated
from src.policy import Actor
from src.race import make_race
from src.rollout import evaluate


def probe(out):
    job = (Path("."), "probe", 1, 4, "rule", 601)
    env = make_race()
    rows = []
    try:
        for i in range(6):
            r, _ = evaluate(env, 601, Actor(method="rule"))
            rows.append({"mode": "reset", "run": i + 1, **r})
    finally:
        env.close()
    for i, row in enumerate(isolated(run_one, [job] * 6, 2)):
        rows.append({"mode": "isolated", "run": i + 1, **row})
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("Repeated reset vs fresh world")
    for r in rows:
        print(r["mode"], r["run"], r["finish_s"], r["rank"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/repeatability.csv"))
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    probe(args.out)

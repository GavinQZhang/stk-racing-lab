"""Audit actor bytes and logs, then aggregate paired multi-difficulty tests."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

from scripts.analyze import NAMES, paired, read, summary, write
from scripts.sprint_eval import (
    BASELINES,
    CELLS,
    check_training,
    checked,
    load,
    split_ids,
    tested,
)
from src.sprint import load_members


def integrity(root, out):
    cfg = load(root / "configs/sprint.json")
    ids = split_ids(root)
    assert load(out / "split.json") == ids
    train = read(out / "train.csv")
    updates = read(out / "updates.csv")
    check_training(cfg, train, updates)
    decision = tested(out, cfg, ids)
    hashes = load(out / "epoch-hashes.json")
    assert set(hashes) == {r["method"] for r in read(out / "screen.csv")}
    items = load_members(out / "actors.npz", tuple(hashes))
    for name, params in zip(hashes, items, strict=True):
        temp = io.BytesIO()
        np.savez(temp, *params)
        assert hashlib.sha256(temp.getvalue()).hexdigest() == hashes[name], name
    print("Verified", len(train), "training races and", len(hashes), "policy exports")
    print("Frozen before testing", decision["winners"])
    return decision


def summarize(rows, decision):
    models = list(decision["members"])
    assert len(models) == 17
    groups = {name: [name] for name in models + list(BASELINES)}
    for cell in CELLS:
        groups[cell] = [
            name
            for name in models
            if name.startswith(cell + "-") and not name.endswith("-vote")
        ]
        assert len(groups[cell]) == 3
    stats = []
    variants = []
    effects = []
    for d in ("1", "2"):
        matches = [r for r in rows if r["difficulty"] == d]
        winner = decision["winners"]["overall"]
        expert = decision["winners"][d]
        for name, methods in groups.items():
            scores = [
                summary([r for r in matches if r["method"] == m]) for m in methods
            ]
            if name not in CELLS:
                row = dict(
                    difficulty=d,
                    method=name,
                    overall=int(name == winner),
                    specialist=int(name == expert),
                    **scores[0],
                )
                stats.append(row)
                if name in BASELINES or name in (winner, expert):
                    print(
                        d,
                        name,
                        row["finishes"],
                        "finishes",
                        row["wins"],
                        "wins",
                        row["rank"],
                        "rank",
                        row["finish_s"],
                        "s",
                    )
            else:
                cell = {
                    "difficulty": d,
                    "cell": name,
                    "n_models": len(methods),
                    "paired_seeds": scores[0]["n"],
                }
                for metric in NAMES:
                    values = [r[metric] for r in scores]
                    cell[metric] = round(float(np.mean(values)), 6)
                    cell[metric + "_sd"] = round(float(np.std(values, ddof=1)), 6)
                variants.append(cell)
        comparisons = [
            (chosen, baseline)
            for chosen in dict.fromkeys((winner, expert))
            for baseline in BASELINES
        ]
        if winner != expert:
            comparisons.append((expert, winner))
        comparisons.extend(
            [
                ("ppo-staged", "ppo-mixed"),
                ("sac-staged", "sac-mixed"),
                ("ppo-mixed", "sac-mixed"),
                ("ppo-staged", "sac-staged"),
            ]
        )
        for x, y in comparisons:
            effects.extend(
                dict(difficulty=d, **r)
                for r in paired(matches, groups[x], groups[y], x, y)
            )
    return stats, variants, effects


def report(root, out, dest):
    decision = integrity(root, out)
    entries = list(decision["members"]) + list(BASELINES)
    rows = checked(out / "test.csv", entries, decision["split"]["test"])
    stats, cells, effects = summarize(rows, decision)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "summary.csv", stats)
    write(dest / "cells.csv", cells)
    write(dest / "paired.csv", effects)
    print("Verified", len(rows), "test races")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("results/sprint"),
        help="Directory with source tables",
    )
    p.add_argument("--dest", type=Path, default=Path("runs/sprint-summary"))
    a = p.parse_args()
    report(a.root, a.out, a.dest)

"""Aggregate results and quantify uncertainty without treating three policies as 3x the tracks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.evaluate import jobs
from scripts.freeze import sha256
from src.race import race_seed


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return (
        row["split"],
        int(row["difficulty"]),
        int(row["karts"]),
        row["method"],
        int(row["seed"]),
    )


def verify(root, rows, meta):
    expected = {
        (split, d, n, m, s) for _, split, d, n, m, seeds in jobs(root) for s in seeds
    }
    assert {key(r) for r in rows} == expected and len(rows) == len(expected)
    reserved = [
        race_seed(i)
        for name in ("validation", "deployment_panel", "test", "extra_medium")
        for i in meta[name]
    ]
    assert len(set(reserved)) == len(reserved)
    for name, item in meta["models"].items():
        assert sha256(root / "checkpoints" / (name + ".npz")) == item["sha256"]
        folder = root / "results" / "training" / name
        train = read(folder / "train.csv")
        cfg = json.loads((folder / "config.json").read_text())
        assert int(train[-1]["decisions"]) == cfg["decisions"]
        assert not {int(r["engine_seed"]) for r in train}.intersection(reserved)
        assert all(
            int(r["start"]) == 4 and np.isfinite(float(r["reward"])) for r in train
        )
        validation = read(folder / "validation.csv")
        assert {int(r["seed"]) for r in validation} == set(meta["validation"])
        assert item["decisions"] in {int(r["decisions"]) for r in validation}
    for r in rows:
        _split, _d, karts, _method, s = key(r)
        assert int(r["engine_seed"]) == race_seed(s)
        assert int(r["start"]) == karts and int(r["rank"]) in range(1, karts + 2)
        assert int(r["finished"]) or int(r["truncated"])
        assert bool(int(r["finished"])) == bool(r["finish_s"])
        assert int(r["win"]) == int(int(r["rank"]) == 1 and int(r["finished"]))
        assert 0 <= float(r["offroad"]) <= 1
        events = json.loads(r["events"])
        assert (
            len(events) == int(r["passes"]) == len({e["rival"] for e in events}) < karts
        )
        assert all(e["confirmed_s"] - e["ahead_s"] >= 0.9999 for e in events)


def features(r):
    return [
        int(r["finished"]),
        int(r["win"]),
        int(r["rank"]),
        int(r["passes"]) > 0,
        int(r["passes"]),
        float(r["offroad"]),
        int(r["late_passes"]) > 0,
        int(r["rescues"]),
        float(r["finish_s"] or "nan"),
    ]


NAMES = (
    "completion",
    "win",
    "rank",
    "any_pass",
    "mean_passes",
    "offroad",
    "pass_after_5s",
    "rescue_calls",
    "finish_s",
)


def summary(rows):
    x = np.asarray([features(r) for r in rows], float)
    values = np.nanmean(x, axis=0)
    return dict(
        n=len(rows),
        wins=int(x[:, 1].sum()),
        finishes=int(x[:, 0].sum()),
        **dict(zip(NAMES, np.round(values, 6))),
    )


def paired(rows, a, b, na, nb):
    def group(methods):
        groups = defaultdict(list)
        for r in rows:
            if r["method"] in methods:
                groups[int(r["seed"])].append(features(r))
        assert all(len(g) == len(methods) for g in groups.values())
        return {s: np.mean(v, axis=0) for s, v in groups.items()}

    left, right = group(a), group(b)
    assert left.keys() == right.keys()
    delta = np.array([left[s] - right[s] for s in sorted(left)])
    result = []
    for j, name in enumerate(NAMES):
        values = delta[:, j]
        values = values[np.isfinite(values)]
        rng = np.random.default_rng(2604)
        means = rng.choice(values, (10000, len(values))).mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        result.append(
            {
                "a": na,
                "b": nb,
                "metric": name,
                "seed_pairs": len(values),
                "difference": round(float(values.mean()), 6),
                "low_95": round(float(lo), 6),
                "high_95": round(float(hi), 6),
            }
        )
    return result


def report(root, source, dest):
    meta = json.loads((root / "checkpoints/manifest.json").read_text())
    deployed = meta["deployed"]
    rows = read(source)
    verify(root, rows, meta)
    dest.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in rows:
        split, d, k, m, _ = key(row)
        groups[(split, d, k, m)].append(row)
        if k == 4 and d == 1 and (m == "rule" or m in meta["models"]):
            groups[("pooled", d, k, m)].append(row)
    stats = [
        dict(split=s, difficulty=d, karts=n, method=m, **summary(g))
        for (s, d, n, m), g in groups.items()
    ]
    write(dest / "summary.csv", stats)
    names = {
        v: [m for m in meta["models"] if m.split("-")[0] == v]
        for v in ("full", "full5", "masked", "masked5")
    }
    variants = []
    for split in ("test", "extra", "pooled"):
        for d in (0, 1, 2) if split == "test" else (1,):
            for label, methods in names.items():
                data = [summary(groups[(split, d, 4, m)]) for m in methods]
                agg = {
                    "split": split,
                    "difficulty": d,
                    "variant": label,
                    "n_seeds": len(data),
                    "n_races": data[0]["n"],
                }
                for name in NAMES:
                    vals = [x[name] for x in data]
                    agg[name] = round(float(np.mean(vals)), 6)
                    agg[name + "_sd"] = round(float(np.std(vals, ddof=1)), 6)
                variants.append(agg)
    write(dest / "variants.csv", variants)
    comparisons = []
    for split in ("test", "extra", "pooled"):
        block = [
            r
            for r in rows
            if r["difficulty"] == "1"
            and r["karts"] == "4"
            and (split == "pooled" or r["split"] == split)
        ]
        pairs = [([deployed], ["rule"], deployed, "rule")]
        for a, b in (
            ("full", "masked"),
            ("full5", "masked5"),
            ("full5", "full"),
            ("masked5", "masked"),
        ):
            pairs.append((names[a], names[b], a, b))
        for args in pairs:
            comparisons.extend([dict(split=split, **r) for r in paired(block, *args)])
    write(dest / "paired.csv", comparisons)
    print("Checked", len(rows), "races. Selected model", deployed)
    for r in stats:
        if (
            r["method"] in (deployed, "rule", "ai", "pursuit", "random")
            and r["difficulty"] == 1
        ):
            print(
                r["split"],
                r["method"],
                r["n"],
                "win",
                r["win"],
                "rank",
                r["rank"],
                "any pass",
                r["any_pass"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--input", type=Path, default=Path("results/races.csv"))
    p.add_argument("--dest", type=Path, default=Path("runs/summary"))
    a = p.parse_args()
    report(a.root, a.input, a.dest)

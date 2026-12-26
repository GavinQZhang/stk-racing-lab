"""Rebuild the frozen level 2 test comparisons, conditional on the fitted policies.

Win fractions include all starts. Means exclude votes and weight each training
run equally. A vote is one evaluated policy. Counts pool races, while uncertainty
resamples only engine seeds. Summary times average each policy's finishers.
Paired times require every policy on both sides to finish that seed.

Intervals use the pointwise 2.5th and 97.5th percentiles of 10,000 draws.
Exact two-sided McNemar p-values are unadjusted and apply only to individual
policies. The primary and secondary win contrasts use qualification winners.
Picking another comparison after seeing test outcomes is exploratory.
Outcome strata and option use are descriptive.
"""

import argparse
import json
from collections import defaultdict
from itertools import combinations, product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import sector_eval
from scripts.analyze import NAMES, features, read, write
from src.race import race_seed
from src.sectors import N_OPTIONS, STAGES

BOOTSTRAPS = 10_000


def mcnemar(a_only, b_only):
    """Under the null each discordance favors A with probability one half."""
    n = a_only + b_only
    tail = sum(comb(n, k) for k in range(min(a_only, b_only) + 1))
    return min(1.0, 2 * tail / (1 << n))


def rounded(x):
    if not np.isfinite(x):
        return ""
    return round(float(x), 6) or 0.0  # Avoid writing negative zeros.


def intervals(effects):
    """Draw multinomial counts over seed pairs in batches of equal sample size."""
    groups = defaultdict(list)
    for row, delta in effects:
        if len(delta):
            groups[len(delta)].append((row, delta))
    for n, group in groups.items():
        values = np.column_stack([delta for _, delta in group])
        rng = np.random.default_rng(2604)
        means = np.empty((BOOTSTRAPS, len(group)))
        for start in range(0, BOOTSTRAPS, 500):
            block = means[start : start + 500]
            counts = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
            block[:] = counts @ values / n
        limits = np.quantile(means, [0.025, 0.975], axis=0).T
        for (row, _), (lo, hi) in zip(group, limits, strict=True):
            row.update(low_95=rounded(lo), high_95=rounded(hi))


def options(name, rows):
    """Frequencies condition on visiting the gate. 'all' pools visited gates."""
    counts = np.zeros((len(STAGES), N_OPTIONS), dtype=int)
    for r in rows:
        trace = r["options"]
        if len(trace) > len(STAGES) or set(trace) - set("012"):
            raise ValueError("Invalid option sequence")
        for i, action in enumerate(trace):
            counts[i, int(action)] += 1
    for i, vector in enumerate([counts.sum(axis=0), *counts]):
        n = int(vector.sum())
        for action, count in enumerate(vector):
            yield {
                "method": name,
                "gate": i or "all",
                "option": action,
                "count": int(count),
                "decisions": n,
                "frequency": rounded(count / n) if n else "",
            }


def summarize(name, x, winners):
    # One row per policy, one column per engine seed, then metrics.
    runs, n, _ = x.shape
    per_run = np.ma.masked_invalid(x).mean(axis=1).filled(np.nan)
    return dict(
        difficulty=2,
        method=name,
        selected=int(name in (winners["context"], winners["static"])),
        overall=int(name == winners["overall"]),
        n_models=runs,
        paired_seeds=n,
        n=runs * n,
        wins=int(x[:, :, 1].sum()),
        finishes=int(x[:, :, 0].sum()),
        **dict(zip(NAMES, map(rounded, per_run.mean(axis=0)), strict=True)),
        win_sd=rounded(per_run[:, 1].std(ddof=1)) if runs > 1 else "",
    )


def paired(averages, methods, planned):
    """Compute A minus B and test only binary outcomes for individual policies."""
    # Orient the contrasts as context minus static, learned minus fixed, safe minus arc.
    arms = {"context": 0, "static": 1, "safe": 2}
    order = sorted(averages, key=lambda m: arms.get(m.partition("-")[0], 3))
    return paired_rows(averages, methods, planned, combinations(order, 2))


def paired_rows(averages, methods, planned, comparisons):
    """For each named contrast, resample complete seed pairs for each metric."""
    effects = []
    for a, b in comparisons:
        left, right = averages[a], averages[b]
        for metric, delta in zip(NAMES, (left - right).T, strict=True):
            delta = delta[np.isfinite(delta)]
            role = planned.get((a, b)) if metric == "win" else None
            row = {
                "a": a,
                "b": b,
                "metric": metric,
                "role": role or "exploratory",
                "seed_pairs": len(delta),
                "difference": rounded(delta.mean()) if len(delta) else "",
                "low_95": "",
                "high_95": "",
                "both_win": "",
                "a_only": "",
                "b_only": "",
                "neither_win": "",
                "mcnemar_p": "",
            }
            if metric == "win" and a in methods and b in methods:
                cells = (2 * left[:, 1] + right[:, 1]).astype(int)
                neither, minus, plus, both = np.bincount(cells, minlength=4).tolist()
                row.update(
                    both_win=both,
                    a_only=plus,
                    b_only=minus,
                    neither_win=neither,
                    mcnemar_p=mcnemar(plus, minus),
                )
            effects.append((row, delta))
    intervals(effects)
    priority = {"primary": 0, "secondary": 1, "exploratory": 2}
    return sorted((r for r, _ in effects), key=lambda r: priority[r["role"]])


def gains(records, planned):
    """Keep concordant seeds as well as gains and losses for both planned contrasts."""
    for (a, b), role in planned.items():
        for x, y in zip(records[a], records[b], strict=True):
            u, v = int(x["win"]), int(y["win"])
            yield {
                "role": role,
                "a": a,
                "b": b,
                "seed": x["seed"],
                "engine_seed": x["engine_seed"],
                "a_win": u,
                "b_win": v,
                "difference": u - v,
                "outcome": ("neither_win", "b_only", "a_only", "both_win")[2 * u + v],
                "a_rank": x["rank"],
                "b_rank": y["rank"],
                "a_options": x["options"],
                "b_options": y["options"],
            }


def tables(cfg, frozen, rows):
    """Align by engine identity, independently of file order or training seeds."""
    methods = [*frozen["members"], *sector_eval.BASELINES]
    seeds = frozen["split"]["test"]
    engine = sorted(map(race_seed, seeds))
    data = {(r["method"], int(r["engine_seed"])): r for r in rows}
    if (
        not engine
        or len(set(engine)) != len(engine)
        or len(data) != len(rows)
        or data.keys() != set(product(methods, engine))
        or any(race_seed(int(r["seed"])) != s for (_, s), r in data.items())
    ):
        raise ValueError("Expected one race per method and distinct test engine seed")
    records = {m: [data[m, s] for s in engine] for m in methods}
    groups = {m: [m] for m in methods}
    for mode in cfg["modes"]:
        groups[mode + "-mean"] = [f"{mode}-{s}" for s in cfg["seeds"]]
    winners = frozen["winners"]
    first, second = winners["context"], winners["static"]
    stats, choices = [], []
    scores = {
        m: np.array(list(map(features, rows)), float) for m, rows in records.items()
    }
    averages = {}
    for name, members in groups.items():
        x = np.stack([scores[m] for m in members])
        stats.append(summarize(name, x, winners))
        averages[name] = x.mean(axis=0)
        if name in frozen["members"] or name in ("arc", "safe"):
            choices.extend(options(name, records[name]))

    planned = {(first, "safe"): "primary", (first, second): "secondary"}
    return {
        "summary": stats,
        "paired": paired(averages, methods, planned),
        "options": choices,
        "gains": list(gains(records, planned)),
    }


def report(root, out, dest=None):
    cfg = json.loads((root / "configs/sectors.json").read_text())
    frozen = sector_eval.verify(root, out, cfg)
    result = tables(cfg, frozen, read(out / "test.csv"))
    dest = dest or out
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        write(dest / f"{name}.csv", rows)
    for row in result["paired"][:2]:
        print(row)
    print(
        "Pointwise seed intervals and unadjusted p-values conditional on frozen policies."
    )
    return result


def verify(root, out, dest=None):
    """Regenerate all four tables without changing the published files."""
    with TemporaryDirectory() as tmp:
        for name in report(root, out, Path(tmp)):
            table = (dest or out) / f"{name}.csv"
            if table.read_bytes() != (Path(tmp) / table.name).read_bytes():
                raise ValueError(f"Rebuild {table}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results/sectors"))
    parser.add_argument("--dest", type=Path, help="Table folder. Defaults to --out")
    parser.add_argument(
        "--verify", action="store_true", help="Check published tables offline"
    )
    args = parser.parse_args()
    (verify if args.verify else report)(args.root, args.out, args.dest)

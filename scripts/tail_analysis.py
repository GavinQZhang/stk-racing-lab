"""Reconstruct results of changing only the weight of the imagined tail value."""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.analyze import write
from scripts.sprint_eval import load
from src.race import race_seed

METRICS = ("win_rate", "finish_s", "lift_fraction", "rank", "completion")


def score(row):
    """Mean of within-race lift fractions gives each start equal weight."""
    n, m = int(row["decisions"]), int(row["lifts"])
    if n <= 0 or not 0 <= m <= n:
        raise ValueError("Invalid decision counts")
    w = int(row["win"])
    t = float(row["finish_s"] or 150)
    done = int(row["finished"])
    rank = int(row["rank"]) if done else 5
    if not np.isfinite(t) or bool(w) != (rank == 1):
        raise ValueError("Invalid race outcome")
    return [w, t, m / n, rank, done]


def tables(cfg, inits, rows):
    seeds = sorted({int(r["seed"]) for r in rows}, key=race_seed)
    n = len(seeds)
    if n != cfg["panel"] or n != len(set(map(race_seed, seeds))):
        raise ValueError("Wrong panel size or engine collision")
    values = {
        (r["method"], int(r["difficulty"]), int(r["seed"])): score(r) for r in rows
    }
    if len(values) != len(rows) or any(
        int(r["engine_seed"]) != race_seed(int(r["seed"])) for r in rows
    ):
        raise ValueError("Duplicate row or mismatched seed")
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    # One common set of cluster weights. Each draw retains both levels, all
    # initializations and every arm for that engine.
    draws = rng.integers(n, size=(cfg["resamples"], n))
    weights = np.stack([np.bincount(ids, minlength=n) for ids in draws]) / n
    summary, paired = [], []
    for ep in cfg["checkpoints"]:
        grid = {}
        for arm, wt in cfg["variants"].items():
            if ep <= cfg["switch_after"] and arm != "full":
                continue
            try:
                raw = [
                    values.pop((f"{arm}-{s}-{ep:03d}", d, u))
                    for s, d, u in product(inits, [1, 2], seeds)
                ]
            except KeyError as e:
                raise ValueError(f"Missing trial {e}") from e
            grid[arm] = np.array(raw, dtype=float).reshape(
                len(inits), 2, n, len(METRICS)
            )
            for i, init in enumerate([*inits, "pooled"]):
                selected = grid[arm][i : i + 1] if i < len(inits) else grid[arm]
                for j, level in enumerate([1, 2, "pooled"]):
                    a = selected[:, j : j + 1] if j < 2 else selected
                    flat = a.reshape(-1, len(METRICS))
                    summary.append(
                        {
                            "arm": arm,
                            "tail_weight": wt,
                            "epoch": ep,
                            "init": init,
                            "difficulty": level,
                            "starts": len(flat),
                            "wins": int(flat[:, 0].sum()),
                            **dict(
                                zip(METRICS, np.round(flat.mean(0), 7), strict=True)
                            ),
                        }
                    )
        for arm in cfg["variants"]:
            if arm == "full" or arm not in grid:
                continue
            diff = grid[arm] - grid["full"]
            for i, init in enumerate([*inits, "pooled"]):
                a = diff[i : i + 1] if i < len(inits) else diff
                group = a.mean(axis=(0, 1))
                boot = weights @ group
                ci = np.quantile(boot, [0.025, 0.975], axis=0)
                for j, metric in enumerate(METRICS):
                    paired.append(
                        {
                            "a": arm,
                            "b": "full",
                            "epoch": ep,
                            "init": init,
                            "metric": metric,
                            "primary": int(
                                arm == "zero"
                                and ep == 8
                                and init == "pooled"
                                and metric == "win_rate"
                            ),
                            "engine_pairs": n,
                            "difference": round(float(group[:, j].mean()), 7),
                            "low_95": round(float(ci[0, j]), 7),
                            "high_95": round(float(ci[1, j]), 7),
                        }
                    )
    if values:
        raise ValueError("Unexpected trial rows")
    return {"summary": summary, "paired": paired}


def report(root, out, dest):
    from scripts import tail_eval

    cfg = load(root / "configs/tail.json")
    seeds = load(root / "configs/imagination.json")["seeds"]
    result = tables(cfg, seeds, tail_eval.verify(root, out))
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in result.items():
        write(dest / f"{name}.csv", rows)
    return result


def verify(root, out):
    with TemporaryDirectory() as temp:
        result = report(root, out, Path(temp))
        for name in result:
            if (out / f"{name}.csv").read_bytes() != (
                Path(temp) / f"{name}.csv"
            ).read_bytes():
                raise ValueError(f"Stale value coefficient report {name}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/tail-eval"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    stats = verify(a.root, a.out) if a.verify else report(a.root, a.out, a.out)
    print(next(r for r in stats["paired"] if r["primary"]))

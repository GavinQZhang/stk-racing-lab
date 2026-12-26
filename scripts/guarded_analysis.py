"""Compare all guarded checkpoints on the locked engine panel.

All starts count. Timeouts receive 150 s and rank 5. Each checkpoint has
equal weight regardless of the gap in training epochs. Pool difficulties
before computing each run's minimum and drawdown, then average runs.
Positive differences mean A is larger, so positive drawdown differences
favor B. The 95% percentile intervals resample whole engines and are
pointwise and conditional on the fitted actors.
"""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import guarded_eval
from scripts.analyze import write
from scripts.sector_analysis import rounded
from scripts.sprint_eval import load
from src.race import race_seed

METRICS = ("mean_win_rate", "final_win_rate", "min_win_rate", "max_drawdown")
PAIRS = (
    ("blend", "world"),
    ("blend", "actor_only"),
    ("blend", "vertices"),
    ("blend", "ppo"),
    ("vertices", "world"),
)


def panel(arms, inits, epochs, n, rows):
    """Align arm, initialization, checkpoint, level, engine and race outcomes."""
    labels = [f"{a}-{i}-{e:03d}" for a, i, e in product(arms, inits, epochs)]
    seeds = sorted({int(r["seed"]) for r in rows}, key=race_seed)
    data = {(r["method"], int(r["difficulty"]), int(r["seed"])): r for r in rows}
    if (
        len(seeds) != n
        or len(set(map(race_seed, seeds))) != n
        or len(data) != len(rows)
        or data.keys() != set(product(labels, (1, 2), seeds))
        or any(int(r["engine_seed"]) != race_seed(s) for (_, _, s), r in data.items())
    ):
        raise ValueError("Expected one race per checkpoint, level and engine seed")
    values = []
    for key in product(labels, (1, 2), seeds):
        r = data[key]
        if int(r["finished"]):
            values.append((int(r["win"]), 1, float(r["finish_s"]), int(r["rank"])))
        else:
            values.append((0, 0, 150, 5))
    return np.asarray(values, float).reshape(
        len(arms), len(inits), len(epochs), 2, n, 4
    )


def summary(arms, inits, epochs, races):
    for arm, group in zip(arms, races, strict=True):
        for i, init in enumerate([*inits, "pooled"]):
            runs = group if init == "pooled" else group[i : i + 1]
            for j, epoch in enumerate(epochs):
                for d in (1, 2, "pooled"):
                    x = runs[:, j] if d == "pooled" else runs[:, j, d - 1]
                    win, done, time, rank = x.reshape(-1, 4).T
                    yield {
                        "arm": arm,
                        "init": init,
                        "epoch": epoch,
                        "difficulty": d,
                        "starts": len(win),
                        "completed": int(done.sum()),
                        "wins": int(win.sum()),
                        "win_rate": rounded(win.mean()),
                        "finish_s": rounded(time.mean()),
                        "rank": rounded(rank.mean()),
                    }


def metrics(curves):
    """Compute per-initialization statistics along the checkpoint axis."""
    drops = np.maximum.accumulate(curves, axis=-1) - curves
    values = curves.mean(-1), curves[..., -1], curves.min(-1), drops.max(-1)
    return np.stack(values, axis=-1), drops


def stability(arms, inits, epochs, curves):
    values, drops = metrics(curves)
    for i, arm in enumerate(arms):
        for j, init in enumerate(inits):
            curve = curves[i, j]
            # First trough and earliest matching peak. Leave both blank for no decline.
            low = drops[i, j].argmax()
            high = curve[: low + 1].argmax()
            yield {
                "arm": arm,
                "init": init,
                **dict(zip(METRICS, map(rounded, values[i, j]), strict=True)),
                "min_epoch": epochs[curve.argmin()],
                "peak_epoch": epochs[high] if low else "",
                "trough_epoch": epochs[low] if low else "",
            }


def paired(cfg, arms, wins):
    """Draw one multiplicity per engine and share it across every fitted policy."""
    n = wins.shape[-1]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    counts = rng.multinomial(n, np.full(n, 1 / n), size=cfg["resamples"])
    # Matrix multiplication avoids expanding races into a bootstrap-by-race tensor.
    draws = (counts @ wins.reshape(-1, n).T).reshape(-1, *wins.shape[:-1]) / n
    points = metrics(wins.mean(-1))[0].mean(axis=1)
    samples = metrics(draws)[0].mean(axis=2)
    for a, b in PAIRS:
        i, j = arms.index(a), arms.index(b)
        lo, hi = np.quantile(samples[:, i] - samples[:, j], [0.025, 0.975], axis=0)
        for k, name in enumerate(METRICS):
            primary = (a, b) == ("blend", "world") and name == "mean_win_rate"
            yield {
                "a": a,
                "b": b,
                "metric": name,
                "role": "primary" if primary else "secondary",
                "seed_pairs": n,
                "a_value": rounded(points[i, k]),
                "b_value": rounded(points[j, k]),
                "difference": rounded(points[i, k] - points[j, k]),
                "low_95": rounded(lo[k]),
                "high_95": rounded(hi[k]),
            }


def tables(cfg, training, rows):
    arms = cfg["variants"] + cfg["controls"]
    inits, epochs = training["seeds"], training["checkpoints"]
    if epochs != sorted(set(epochs)):
        raise ValueError("Checkpoints must be in increasing order")
    races = panel(arms, inits, epochs, cfg["panel"], rows)
    wins = races[..., 0].mean(axis=3)  # Pool the two levels within each engine.
    return {
        "summary": list(summary(arms, inits, epochs, races)),
        "stability": list(stability(arms, inits, epochs, wins.mean(-1))),
        "paired": list(paired(cfg, arms, wins)),
    }


def report(root, out, dest=None):
    cfg = load(root / "configs/guarded.json")
    training = load(root / "configs/imagination.json")
    result = tables(cfg, training, guarded_eval.verify(root, out))
    dest = dest or out
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        write(dest / f"{name}.csv", rows)
    print(result["paired"][0])
    return result


def verify(root, out, dest=None):
    """Recompute and compare all three tables without changing the originals."""
    with TemporaryDirectory() as tmp:
        for name in report(root, out, Path(tmp)):
            path = (dest or out) / f"{name}.csv"
            if path.read_bytes() != (Path(tmp) / path.name).read_bytes():
                raise ValueError(f"Rebuild {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("runs/guarded-eval"))
    parser.add_argument("--dest", type=Path, help="Table folder. Defaults to --out")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else report)(args.root, args.out, args.dest)

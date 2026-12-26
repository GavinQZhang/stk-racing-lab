"""Compare frozen policies on matched starts and inspect the requested line.

Win fractions include all starts. The two pooled arms average individual runs
within each engine seed, excluding the separately raced mean lines. Paired
times require all drivers in that contrast to finish. Pointwise bootstrap
intervals condition on the fitted policies. McNemar p-values are unadjusted.

Corrections are relative to Safe, before dynamic guards, road limits, slew and
steering. The hand-coded window enters this offline comparison only.
"""

import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import free_eval
from scripts.analyze import NAMES, features, read, write
from scripts.sector_analysis import paired_rows, rounded
from src.free_line import DIM, ablate
from src.race import race_seed
from src.sectors import _shift

KNOTS = np.arange(DIM) * 20
WINDOW = np.array([300, 314, 338, 377])
MANUAL = np.array([_shift(x, [0, 0, 0, 2, 0, 0, 0, 0]) for x in WINDOW])
PLANNED = {"safe": "primary", "ablated": "secondary", "context": "secondary"}
CONTROLS = (*PLANNED, "static", "specialist", "ai")


def _rms(x, z):
    # A linear segment has an exactly integrable quadratic squared error.
    a, b = z[:-1], z[1:]
    return np.sqrt(np.diff(x) @ (a * a + a * b + b * b) / (3 * (x[-1] - x[0])))


def corner(method, residual):
    """Integrate on the union of breakpoints of both piecewise-linear curves."""
    breaks = np.union1d(KNOTS, WINDOW)
    for start, end in (WINDOW[1:3], WINDOW[::3]):
        x = breaks[(breaks >= start) & (breaks <= end)]
        y = np.interp(x, KNOTS, residual)
        ref = np.interp(x, WINDOW, MANUAL)

        requested = np.trapezoid(y, x) / (end - start)
        manual = np.trapezoid(ref, x) / (end - start)
        yield {
            "method": method,
            "start_m": int(start),
            "end_m": int(end),
            "mean_m": rounded(requested),
            "manual_m": rounded(manual),
            "difference_m": rounded(requested - manual),
            "rmse_m": rounded(_rms(x, y - ref)),
            "safe_rmse_m": rounded(_rms(x, ref)),
        }


def tables(cfg, frozen, rows, lines):
    """Align every method by test seed and keep qualification selection fixed."""
    methods = [*frozen["members"], *free_eval.BASELINES, "ablated"]
    seeds = sorted(frozen["split"]["test"], key=race_seed)
    data = {(r["method"], int(r["seed"])): r for r in rows}
    if (
        not seeds
        or len(set(map(race_seed, seeds))) != len(seeds)
        or len(data) != len(rows)
        or data.keys() != set(product(methods, seeds))
        or any(int(r["engine_seed"]) != race_seed(s) for (_, s), r in data.items())
    ):
        raise ValueError("Expected one race per method and distinct test engine seed")
    winners = frozen["winners"]
    selected = winners["overall"]
    summary, scores = [], {}
    for name in methods:
        x = np.array([features(data[name, s]) for s in seeds], float)
        scores[name] = x
        means = np.ma.masked_invalid(x).mean(axis=0).filled(np.nan)
        summary.append(
            dict(
                difficulty=2,
                method=name,
                selected=int(name in (winners["race"], winners["win"])),
                overall=int(name == selected),
                n=len(x),
                wins=int(x[:, 1].sum()),
                finishes=int(x[:, 0].sum()),
                **dict(zip(NAMES, map(rounded, means), strict=True)),
            )
        )
    for arm in cfg["arms"]:
        scores[arm + "-pooled"] = np.mean(
            [scores[f"{arm}-{s}"] for s in cfg["seeds"]], axis=0
        )
    comparisons = [
        *((selected, other) for other in CONTROLS),
        (winners["win"], winners["race"]),
        ("win-pooled", "race-pooled"),
    ]
    planned = {(selected, other): role for other, role in PLANNED.items()}
    profiles, windows = [], []
    for name, residual in {**lines, "ablated": ablate(lines[selected])}.items():
        for k, offset in enumerate(residual):
            profiles.append(
                {
                    "method": name,
                    "knot": k,
                    "distance_m": int(KNOTS[k]),
                    "residual_m": float(offset),
                }
            )
        windows.extend(corner(name, residual))
    return {
        "summary": summary,
        "paired": paired_rows(scores, methods, planned, comparisons),
        "profiles": profiles,
        "corner": windows,
    }


def report(root, out, dest=None):
    cfg = json.loads((root / "configs/free_line.json").read_text())
    frozen = free_eval.verify(root, out, cfg)
    lines = free_eval.residuals(out / "lines.npz", frozen["members"])
    result = tables(cfg, frozen, read(out / "test.csv"), lines)
    dest = dest or out
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        write(dest / f"{name}.csv", rows)
    for row in result["paired"][:3]:
        print(row)
    for row in result["corner"]:
        if row["method"] == frozen["winners"]["overall"]:
            print(row)
    return result


def verify(root, out, dest=None):
    """Replay qualification and regenerate all four tables without overwriting."""
    with TemporaryDirectory() as tmp:
        for name in report(root, out, Path(tmp)):
            path = (dest or out) / f"{name}.csv"
            if path.read_bytes() != (Path(tmp) / path.name).read_bytes():
                raise ValueError(f"Rebuild {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results/free"))
    parser.add_argument("--dest", type=Path, help="Table folder. Defaults to --out")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else report)(args.root, args.out, args.dest)

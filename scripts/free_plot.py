"""Show the qualification winner's requested line and matched win effects."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from scripts.analyze import read
from scripts.free_analysis import CONTROLS, KNOTS, MANUAL, PLANNED, WINDOW, corner
from scripts.plots import AMBER, BLUE, MUTED, TEAL, canvas, save
from scripts.sector_plot import _forest
from scripts.study_plots import indexed, win_rate
from src.free_line import ablate


def _profile(ax, rows, selected):
    points = indexed(rows, "method", "knot")

    def offsets(name):
        line = [points[name, str(k)] for k in range(len(KNOTS))]
        if [int(r["distance_m"]) for r in line] != KNOTS.tolist():
            raise ValueError("Incorrect knot spacing")
        return np.array([float(r["residual_m"]) for r in line])

    learned = offsets(selected)
    removed = offsets("ablated")
    if not np.array_equal(removed, ablate(learned)):
        raise ValueError("Wrong ablation for qualification winner")
    span = (260 <= KNOTS) & (KNOTS <= 400)
    ax.set_title("Requested correction relative to Safe (m)", loc="left", pad=35)
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.axvspan(314, 338, color=AMBER, alpha=0.08, lw=0)
    ax.plot(KNOTS[span], learned[span], "o-", lw=2.4, ms=5, color=TEAL, label="Learned")
    ax.plot(WINDOW, MANUAL, "--", lw=2, color=AMBER, label="Hand target")
    ax.plot(KNOTS[span], removed[span], ":", lw=2.4, color=BLUE, label="Ablated")
    ax.set(xlim=(260, 400), xticks=KNOTS[span], xlabel="Distance along track (m)")
    ax.margins(y=0.14)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.015),
        borderaxespad=0,
        ncol=3,
        columnspacing=1.4,
        fontsize=10,
    )
    plateau, _ = corner(selected, learned)
    mean = plateau["mean_m"]
    value = f"{mean:+.2f}".replace("-", "−") if abs(mean) >= 0.005 else "0.00"
    ax.text(
        0.5,
        -0.30,
        f"Mean at 314–338 m     Learned  {value} m     Hand  +{plateau['manual_m']:.2f} m",
        transform=ax.transAxes,
        ha="center",
        size=10,
    )


def _effects(ax, stats, paired, selected, n):
    scores = indexed(stats, "method")
    pairs = indexed(paired, "a", "b", "metric")

    def rate(method):
        row = scores[method,]
        if int(row["n"]) != n or int(row["difficulty"]) != 2:
            raise ValueError("Expected all level 2 test starts")
        return win_rate(row)

    win = rate(selected)
    points = []
    for other in CONTROLS:
        row = pairs[selected, other, "win"]
        pct = rate(other)
        diff, lo, hi = (
            100 * float(row[key]) for key in ("difference", "low_95", "high_95")
        )
        if (
            int(row["seed_pairs"]) != n
            or row["role"] != PLANNED.get(other, "exploratory")
            or not -100 <= lo <= diff <= hi <= 100
            or not abs(win - pct - diff) <= 1e-4
        ):
            raise ValueError(f"Inconsistent paired wins for {other}")
        label = "Native AI" if other == "ai" else other.title()
        points.append((label, pct, diff, lo, hi))

    ax.set_axis_off()
    _forest(ax, win, points, policy="Learned", planned_count=len(PLANNED))
    ax.text(
        0.493,
        -0.17,
        "Win-rate difference (percentage points)",
        transform=ax.transAxes,
        size=11,
        color=MUTED,
        ha="center",
    )
    ax.text(
        0.493,
        -0.30,
        "Filled points mark the primary and secondary comparisons.",
        transform=ax.transAxes,
        size=10,
        ha="center",
    )


def build(root, dest, out=None):
    folder = out or root / "results/free"
    frozen = json.loads((folder / "frozen.json").read_text())
    selected = frozen["winners"]["overall"]
    n = len(frozen["split"]["test"])
    fig, (left, right) = canvas(
        "Whole-lap learning at the Lighthouse switchback",
        f"Level 2   /   {n:,} paired test seeds   /   {selected} selected before testing   /   Positive corrections point right",
        wh=(13, 6.8),
    )
    left.set_position([0.061, 0.29, 0.386, 0.39])
    right.set_position([0.50, 0.29, 0.475, 0.39])
    _profile(left, read(folder / "profiles.csv"), selected)
    _effects(
        right, read(folder / "summary.csv"), read(folder / "paired.csv"), selected, n
    )
    fig.text(
        0.038,
        0.099,
        "Target shifts precede safety checks, rate limits and steering. Resetting four knots at 300–360 m changes interpolation over 280–380 m.",
        color=MUTED,
        size=10,
    )
    fig.text(
        0.038,
        0.045,
        "Training excluded the hand target at gate 4 (option 2). Pointwise 95% bootstrap intervals resample paired test seeds with policies fixed.",
        color=MUTED,
        size=10,
    )
    dest.mkdir(parents=True, exist_ok=True)
    save(fig, dest, "free-line")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--out", type=Path, help="Result folder. Defaults to ROOT/results/free"
    )
    parser.add_argument("--dest", type=Path, default=Path("media"))
    args = parser.parse_args()
    build(args.root, args.dest, args.out)

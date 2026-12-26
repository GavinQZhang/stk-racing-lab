"""Plot the frozen Lighthouse test contrasts and observed gate choices offline."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from scripts.analyze import read
from scripts.plots import BLUE, GRID, INK, MUTED, TEAL, canvas, save
from scripts.study_plots import indexed, win_rate
from src.sectors import GATE_NAMES, N_OPTIONS, STAGES


def contrasts(summary, paired, context, static, n):
    """Keep the two planned contrasts first regardless of the observed ranks."""
    scores = indexed(summary, "method")
    pairs = indexed(paired, "a", "b", "metric")

    def rate(name):
        row = scores[name,]
        if int(row["n"]) != n or int(row["difficulty"]) != 2:
            raise ValueError("Expected all held-out level 2 starts")
        return win_rate(row)

    base = rate(context)
    others = {
        "safe": "Safe",
        static: "Static",
        "arc": "ARC",
        "specialist": "Specialist",
        "sprint-rule": "Sprint rule",
        "ai": "Native AI",
    }
    points = []
    for method, label in others.items():
        other = rate(method)
        row = pairs[context, method, "win"]
        role = {"safe": "primary", static: "secondary"}.get(method, "exploratory")
        delta, low, high = (
            100 * float(row[k]) for k in ("difference", "low_95", "high_95")
        )
        if (
            int(row["seed_pairs"]) != n
            or row["role"] != role
            or not abs(base - other - delta) <= 1e-4
            or not -100 <= low <= delta <= high <= 100
        ):
            raise ValueError(f"Invalid paired comparison against {method}")
        points.append((label, other, delta, low, high))
    return base, points


def shares(rows, context, static, n):
    """Use only visits to each gate. A missing gate has no observed shares."""
    data = indexed(
        [
            dict(r, gate=int(r["gate"]), option=int(r["option"]))
            for r in rows
            if r["method"] in (context, static) and r["gate"] != "all"
        ],
        "method",
        "gate",
        "option",
    )
    result = np.full((2, len(STAGES), N_OPTIONS), np.nan)
    if set(data) != {
        (m, g, k)
        for m in (context, static)
        for g in range(1, len(STAGES) + 1)
        for k in range(N_OPTIONS)
    }:
        raise ValueError("Incomplete gate counts")
    for i, method in enumerate((context, static)):
        previous = n
        for j, gate in enumerate(result[i]):
            options = [data[method, j + 1, k] for k in range(N_OPTIONS)]
            counts = np.array([int(r["count"]) for r in options])
            visits = counts.sum()
            if (
                (counts < 0).any()
                or visits > previous
                or any(int(r["decisions"]) != visits for r in options)
                or (method == static and np.count_nonzero(counts) > 1)
            ):
                raise ValueError(f"Inconsistent gate counts for {method}")
            previous = visits
            if visits:
                gate[:] = counts / visits
                if not np.allclose(
                    gate, [float(r["frequency"]) for r in options], atol=1e-6, rtol=0
                ):
                    raise ValueError("Invalid option frequency")
    return result


def signed(x):
    return f"{x:+.1f}".replace("-", "−") if abs(x) >= 0.05 else "0.0"


def _forest(ax, base, points, *, policy="Context", planned_count=2):
    ax.set_title(f"Paired win rates    /    {policy} {base:.1f}%", loc="left", pad=35)
    ax.set(xlim=(0, 1), ylim=(5.8, -0.55))
    for x, label, align in (
        (0, "Policy", "left"),
        (0.277, "Win rate", "right"),
        (0.493, f"{policy} − policy", "center"),
        (0.759, "Diff.", "right"),
        (0.886, "95% interval", "center"),
    ):
        ax.text(x, 1.024, label, transform=ax.transAxes, size=10, color=MUTED, ha=align)
    # Include zero even if all six differences have the same sign.
    lo = min(0, *(row[3] for row in points))
    hi = max(0, *(row[4] for row in points))
    ticks = MaxNLocator(4).tick_values(lo, hi) if hi > lo else [-1, 0, 1]

    def xloc(value):
        return np.interp(value, [ticks[0], ticks[-1]], [0.33, 0.65])

    for t in ticks:
        x = xloc(t)
        ax.axvline(x, lw=1, color=MUTED if t == 0 else GRID)
        ax.text(
            x,
            -0.067,
            f"{t:g}".replace("-", "−"),
            transform=ax.transAxes,
            ha="center",
            size=9.5,
            color=MUTED,
        )
    ax.axhline(planned_count - 0.375, color=GRID, lw=1)
    for i, (label, win, delta, low, high) in enumerate(points):
        planned = i < planned_count
        y = i if planned else i + 0.25
        color = TEAL if planned else MUTED
        weight = "bold" if planned else "normal"
        ax.text(0, y, label, va="center", weight=weight)
        ax.text(0.277, y, f"{win:.1f}%", va="center", ha="right")
        endpoints = xloc([low, high])
        ax.hlines(y, *endpoints, color=color, lw=1.8)
        ax.vlines(endpoints, y - 0.065, y + 0.065, color=color, lw=1.3)
        ax.scatter(
            xloc(delta),
            y,
            s=30,
            color=color if planned else "white",
            edgecolor=color,
            lw=1.4,
            zorder=3,
        )
        ax.text(
            0.759, y, signed(delta), color=color, weight="bold", ha="right", va="center"
        )
        ax.text(
            0.886,
            y,
            f"[{signed(low)}, {signed(high)}]",
            ha="center",
            color=color,
            va="center",
            size=10,
        )


def _gates(ax, frequencies):
    context, static = frequencies
    ax.set_title("Option choices by gate", loc="left", pad=35)
    ax.set(xlim=(-1.42, N_OPTIONS), ylim=(len(STAGES) - 0.5, -0.5))
    for j, label in enumerate(["Gate", *(f"Option {k}" for k in range(N_OPTIONS))]):
        ax.text(
            -1.42 if not j else j - 0.5,
            1.024,
            label,
            color=MUTED,
            size=10,
            ha="center" if j else "left",
            transform=ax.get_xaxis_transform(),
        )
    for i, name in enumerate(GATE_NAMES):
        ax.text(-1.42, i, f"{i + 1}   {name}", va="center", size=10.5)
        for j, fraction in enumerate(context[i]):
            x = j + 0.5
            if np.isfinite(fraction):
                ax.barh(
                    i,
                    0.94,
                    0.86,
                    left=j + 0.03,
                    color=TEAL,
                    alpha=0.06 + 0.94 * fraction,
                )
                label = f"{fraction:.1%}" if 0 < fraction < 1 else f"{fraction:.0%}"
                ax.text(
                    x,
                    i,
                    label,
                    ha="center",
                    va="center",
                    size=10.5,
                    color="white" if fraction > 0.78 else INK,
                )
            else:
                ax.text(x, i, "—", ha="center", va="center", color=MUTED)
            if static[i, j] == 1:
                for border, width in (("white", 4.4), (BLUE, 2.2)):
                    ax.barh(
                        i,
                        0.94,
                        0.86,
                        left=j + 0.03,
                        color="none",
                        edgecolor=border,
                        lw=width,
                    )
    ax.text(
        0,
        -0.07,
        "■  Context share of visits",
        color=TEAL,
        weight="bold",
        size=10,
        transform=ax.transAxes,
    )
    ax.text(
        0.56,
        -0.07,
        "□  Static choice",
        color=BLUE,
        weight="bold",
        size=10,
        transform=ax.transAxes,
    )


def build(root, dest):
    folder = root / "results/sectors"
    frozen = json.loads((folder / "frozen.json").read_text())
    winners = frozen["winners"]
    n = len(frozen["split"]["test"])
    args = winners["context"], winners["static"], n
    base, points = contrasts(
        read(folder / "summary.csv"), read(folder / "paired.csv"), *args
    )
    frequencies = shares(read(folder / "options.csv"), *args)
    fig, (left, right) = canvas(
        "Race results and tactics at eight gates",
        f"Lighthouse   /   Level 2   /   {n:,} paired test seeds   /   Starting fourth of four   /   Policies fixed before testing",
        wh=(12.8, 6.6),
    )
    left.set_position([0.038, 0.24, 0.49, 0.46])
    right.set_position([0.57, 0.24, 0.395, 0.46])
    for ax in (left, right):
        ax.set_axis_off()
    _forest(left, base, points)
    _gates(right, frequencies)
    fig.text(
        0.038,
        0.099,
        "Differences are in percentage points. Lines show pointwise 95% bootstrap intervals over paired test seeds.",
        size=10,
        color=MUTED,
    )
    fig.text(
        0.038,
        0.045,
        "Filled dots mark planned comparisons. Shares include only races that reached each gate. Option numbers are gate-specific.",
        size=10,
        color=MUTED,
    )
    dest.mkdir(exist_ok=True, parents=True)
    save(fig, dest, "sectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("media"))
    opts = parser.parse_args()
    build(opts.root, opts.dest)

"""Show every learned correction and the paired effect of resetting four knots."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from scripts import line_probe
from scripts.free_analysis import KNOTS, MANUAL, WINDOW
from scripts.held_plot import signed
from scripts.plots import AMBER, BLUE, GRID, INK, MUTED, TEAL, plt
from scripts.sector_analysis import BOOTSTRAPS
from scripts.study_plots import indexed, win_rate
from src.free_line import ablate

WIDTH, HEIGHT = 1200, 908
DRIVERS = {
    "trained": ("Learned", TEAL),
    "safe": ("Safe", INK),
    "reset_300": ("Reset", BLUE),
}


def _measurements(data, spec):
    rows = data["profiles"]
    if [r["distance_m"] for r in rows] != KNOTS.tolist():
        raise ValueError("Expected the 44 registered knots in distance order")
    learned, safe, reset = (
        np.array([row[key] for row in rows], float) for key in DRIVERS
    )
    if safe.any() or not np.array_equal(reset, ablate(learned)):
        raise ValueError("Expected Safe and the exact four-knot reset")
    means = indexed(data["corner"], "method", "start_m", "end_m")
    plateau = means["trained", *WINDOW[1:3]]
    stats = indexed(data["summary"], "method")
    rows = indexed(data["paired"], "a", "b", "metric")
    n = spec["n"]
    if any(stats[name,]["n"] != n for name in DRIVERS):
        raise ValueError("The three drivers must share the test panel")
    rates = {name: win_rate(stats[name,]) for name in DRIVERS}
    effects = []
    for role in ("primary", "secondary"):
        a, b = spec[role]
        row = rows[a, b, "win"]
        d, lo, hi = (row[key] * 100 for key in ("difference", "low_95", "high_95"))
        if (
            row["seed_pairs"] != n
            or row["role"] != role
            or not -100 <= lo <= d <= hi <= 100
            or not abs(rates[a] - rates[b] - d) <= 1e-4
        ):
            raise ValueError(f"Inconsistent paired results for {b}")
        effects.append((b, d, lo, hi))
    return learned, reset, plateau, stats, rates, effects


def _line_axes(fig, x, y, width, height, lo, hi, step, extent):
    ax = fig.add_axes(
        (x / WIDTH, 1 - (y + height) / HEIGHT, width / WIDTH, height / HEIGHT)
    )
    ax.set_xticks(np.arange(lo, hi + 1, step))
    ax.set_xlim(lo - step * 0.12, hi + step * 0.12)
    ticks = range(-extent, extent + 1)
    ax.set_yticks(list(ticks), [signed(v, 0) for v in ticks])
    ax.set_ylim(-extent - 0.2, extent + 0.2)
    ax.tick_params(pad=7, labelsize=10)
    ax.spines["bottom"].set_visible(False)
    ax.grid(color=GRID, lw=0.85, axis="y")
    ax.set_axisbelow(True)
    ax.axhline(0, color=MUTED, lw=1)
    return ax


def figure(data, spec):
    learned, reset, plateau, stats, rates, effects = _measurements(data, spec)
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100))

    def text(x, y, label, size=11, color=INK, bold=False, align="left"):
        fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            label,
            size=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    def rule(x, end, y):
        fig.add_artist(
            Line2D(
                [x / WIDTH, end / WIDTH],
                [1 - y / HEIGHT] * 2,
                color=GRID,
                linewidth=0.9,
            )
        )

    text(38, 43, "Learning a racing line from lap rewards", 22, INK, True)
    text(
        1162, 43, "LIGHTHOUSE    /    LEVEL 2    /    P4 OF 4", 11, MUTED, True, "right"
    )
    text(
        39,
        83,
        f"One training run (seed {spec['seeds'][0]})   ·   Final update {spec['checkpoint']}   ·   Training used whole-lap scores without a target for this turn.",
        12,
        MUTED,
    )
    rule(38, 1162, 108)
    text(38, 139, "44 learned offsets along the lap", 14, INK, True)
    text(
        1162,
        139,
        "Distance along track (m)     /     Offset from Safe (m)     /     + right, − left",
        11,
        MUTED,
        False,
        "right",
    )

    extent = max(2, int(np.ceil(np.abs(learned).max())))
    top = _line_axes(fig, 75, 161, 1078, 177, 0, 860, 100, extent)
    top.set_xticks([*range(0, 801, 100), 860])
    top.axvspan(280, 380, color="#e0edf9", lw=0, zorder=0)
    top.fill_between(KNOTS, learned, 0, color=TEAL, alpha=0.085)
    top.plot(KNOTS, learned, "o-", color=TEAL, lw=2.2, ms=5.8, mec="white", mew=0.8)
    top.scatter(KNOTS[15:19], learned[15:19], s=64, fc="none", ec=BLUE, zorder=3)
    rule(38, 1162, 387)
    text(38, 420, "The 300 m turn", 14, INK, True)
    text(581, 420, "Reset returns four offsets to zero", 11, MUTED, False, "right")
    left = _line_axes(fig, 75, 491, 500, 189, 260, 400, 20, extent)
    zoom = (260 <= KNOTS) & (KNOTS <= 400)
    left.axvspan(314, 338, color="#fff1de", lw=0, zorder=0)
    left.plot(
        KNOTS[zoom], learned[zoom], "o-", lw=2.6, ms=6, color=TEAL, label="Learned"
    )
    left.plot(WINDOW, MANUAL, "--", lw=2.1, color=AMBER, label="Manual target")
    region = slice(14, 20)
    left.plot(
        KNOTS[region],
        reset[region],
        "s:",
        lw=2.3,
        ms=6,
        color=BLUE,
        mfc="white",
        markevery=[1, 2, 3, 4],
        label="Reset",
    )
    left.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.025, 1, 0.1),
        mode="expand",
        ncol=3,
        borderaxespad=0,
        borderpad=0.3,
        fontsize=10.5,
    )
    text(38, 738, "Learned (m)", 10.5, TEAL, True)
    for i, k in enumerate(range(15, 19)):
        x = 214 + 110 * i
        text(x, 738, f"{KNOTS[k]} m", 10.5, MUTED, False, "center")
        text(x, 763, signed(learned[k], 2), 12, TEAL, True, "center")
    text(38, 799, "314–338 m mean", 11, MUTED)
    text(191, 799, f"Learned  {signed(plateau['mean_m'], 2)} m", 11, TEAL, True)
    text(
        581,
        799,
        f"Manual target  {signed(plateau['manual_m'], 2)} m",
        11,
        AMBER,
        True,
        "right",
    )

    text(630, 420, f"{spec['n']:,} matched starts per driver", 14, INK, True)
    for x, name in (
        (630, "Driver"),
        (862, "Wins"),
        (1016, "Win rate"),
        (1162, "Finishes"),
    ):
        text(x, 460, name, 11, MUTED, True, "left" if x == 630 else "right")
    rule(630, 1162, 478)
    for i, (name, (label, color)) in enumerate(DRIVERS.items()):
        y = 503 + 36 * i
        s = stats[name,]
        text(630, y, label, 12, color, True)
        text(862, y, str(s["wins"]), 12, color, False, "right")
        text(1016, y, f"{rates[name]:.1f}%", 12, color, True, "right")
        text(1162, y, str(s["finishes"]), 12, color, False, "right")
    rule(630, 1162, 599)
    text(630, 631, "Learned minus each reference", 12, INK, True)
    text(1162, 631, "Percentage points", 10.5, MUTED, False, "right")
    limit = max(1.0, *(abs(v) for _, _, lo, hi in effects for v in (lo, hi))) * 1.1
    forest = fig.add_axes([713 / WIDTH, 1 - 762 / HEIGHT, 206 / WIDTH, 100 / HEIGHT])
    forest.set(xlim=(-limit, limit), ylim=(1.5, -0.5))
    forest.set_axis_off()
    forest.axvline(0, color=MUTED, lw=1.2, linestyle="--")
    for j, (name, delta, lo, hi) in enumerate(effects):
        label, color = DRIVERS[name]
        y = 687 + 50 * j
        text(630, y, label, 11, color, True)
        forest.hlines(j, lo, hi, color=color, lw=2.2)
        forest.vlines([lo, hi], j - 0.10, j + 0.10, color=color, lw=1.4)
        forest.plot(delta, j, "o", color=color, ms=8, mec="white", mew=0.9)
        text(
            1162,
            y,
            f"{signed(delta, 1)}   [{signed(lo, 1)}, {signed(hi, 1)}]",
            11,
            color,
            True,
            "right",
        )
    text(816, 778, "0", 10, MUTED, False, "center")
    text(1162, 778, "Difference  [95% paired CI]", 10, MUTED, False, "right")
    rule(38, 1162, 824)
    text(
        38,
        850,
        "The curves show requested corrections before steering limits. Actual kart positions can differ. The reset also affects adjacent intervals.",
        10.5,
        MUTED,
    )
    text(
        38,
        877,
        f"Intervals use {BOOTSTRAPS:,} paired bootstrap draws of test seeds, conditional on this training run. The Safe comparison is primary.",
        10.5,
        MUTED,
    )
    return fig


def build(root, dest):
    data = line_probe.evaluate(root, root / "results/line-probe")
    _, spec, _ = line_probe.protocol(root)
    fig = figure(data, spec)
    try:
        dest.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest / "line-probe.png", dpi=200, facecolor="white")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("media"))
    args = parser.parse_args()
    build(args.root, args.dest)

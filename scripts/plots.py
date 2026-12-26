"""Generate public figures from the saved race tables. No simulator is needed."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.analyze import read

INK = "#0d2234"
MUTED = "#476479"
TEAL = "#007f73"
BLUE = "#2358a4"
AMBER = "#b86014"
RED = "#a24660"
GRID = "#dae6eb"
STYLES = {
    "full": ("Full · 1 step", TEAL, "-"),
    "masked": ("Masked · 1 step", TEAL, "--"),
    "full5": ("Full · 5 steps", BLUE, "-"),
    "masked5": ("Masked · 5 steps", BLUE, "--"),
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlepad": 13,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)


def canvas(title, sub, rows=1, cols=2, wh=(12, 5.6)):
    fig, axes = plt.subplots(rows, cols, figsize=wh, squeeze=False)
    fig.subplots_adjust(
        left=0.078, right=0.966, wspace=0.26, hspace=0.46, bottom=0.195, top=0.73
    )
    fig.text(0.037, 0.915, title, weight="bold", size=20)
    fig.text(0.038, 0.85, sub, color=MUTED, size=11)
    for ax in axes.flat:
        ax.grid(color=GRID, lw=0.8, axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(pad=7)
    return fig, axes.flat


def save(fig, dest, name):
    fig.savefig(
        dest / (name + ".png"),
        dpi=170,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.close(fig)


def learning(root, dest, meta):
    fig, (ax, bx) = canvas(
        "Learning on Lighthouse",
        "Each curve averages three training seeds. Dashed lines hide nearby rivals. Validation is separate from testing.",
    )
    ax.set_title("Greedy validation rank  /  lower is better", loc="left")
    bx.set_title("Training win rate  /  includes exploration", loc="left")
    for v, (label, color, ls) in STYLES.items():
        va = []
        tr = []
        grid = np.arange(5000, 90001, 1000)
        for name in meta["models"]:
            if name.split("-")[0] != v:
                continue
            source = root / "results/training" / name
            data = read(source / "validation.csv")
            checkpoints = sorted({int(x["decisions"]) for x in data})
            va.append(
                [
                    np.mean([int(x["rank"]) for x in data if int(x["decisions"]) == d])
                    for d in checkpoints
                ]
            )
            data = [x for x in read(source / "train.csv") if int(x["complete"])]
            steps = np.array([int(x["decisions"]) for x in data])
            wins = np.array([int(x["win"]) for x in data])
            tr.append([wins[(steps > g - 5000) & (steps <= g)].mean() for g in grid])
        ax.plot(
            np.arange(10, 91, 10),
            np.mean(va, 0),
            marker="o",
            ms=4,
            color=color,
            ls=ls,
            lw=2,
            label=label,
        )
        bx.plot(grid / 1000, np.mean(tr, 0), color=color, ls=ls, lw=1.8)
    ax.set_ylim(3.3, 1.0)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    bx.set_ylim(0, 1.01)
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    for a in (ax, bx):
        a.set_xlim(0, 92)
        a.set_xticks([0, 15, 30, 45, 60, 75, 90])
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.036),
        ncol=4,
    )
    fig.text(
        0.5,
        0.017,
        "Thousands of tactical decisions   ·   validation at race boundaries   ·   win rate over trailing 5k decisions",
        ha="center",
        size=9,
        color=MUTED,
    )
    save(fig, dest, "learning")


def leaderboard(root, dest, meta):
    data = read(root / "results/summary.csv")
    methods = [
        ("pursuit", "Center pursuit"),
        ("random", "Random tactics"),
        ("ai", "Native AI"),
        ("rule", "Tuned rule"),
        (meta["deployed"], "Selected DDQN"),
    ]
    colors = [MUTED, MUTED, MUTED, AMBER, TEAL]
    sel = {
        x["method"]: x for x in data if x["split"] == "test" and x["difficulty"] == "1"
    }
    fig, (ax, bx) = canvas(
        "From fourth on the grid",
        "Lighthouse   /   Level 1   /   30 paired races per policy   /   All methods start behind three native opponents",
    )
    fig.subplots_adjust(left=0.18, wspace=0.22)
    for a, key, title in (
        (ax, "win", "Wins  /  30 starts"),
        (bx, "rank", "Mean rank  /  lower is better"),
    ):
        a.grid(False)
        vals = [float(sel[m][key]) for m, _ in methods]
        a.set_title(title, loc="left")
        a.barh(np.arange(len(vals)), vals, color=colors, height=0.54)
        a.invert_yaxis()
        a.set_xlim(0, 1.23 if key == "win" else 4.8)
        a.xaxis.set_visible(False)
        a.spines["bottom"].set_visible(False)
        a.set_yticks(
            np.arange(len(vals)),
            [t[1] for t in methods] if key == "win" else [""] * len(vals),
        )
        for i, val in enumerate(vals):
            label = (
                f"{int(sel[methods[i][0]]['wins'])}/30"
                if key == "win"
                else f"{val:.2f}"
            )
            a.text(
                val + (0.035 if key == "win" else 0.09),
                i,
                label,
                va="center",
                color=colors[i],
                weight="bold",
            )
    fig.text(
        0.038,
        0.077,
        "Random tactics and DDQN use the same steering controller as the tuned rule. One selected checkpoint is shown.",
        color=MUTED,
        size=10,
    )
    save(fig, dest, "race-results")


def ablation(root, dest):
    table = read(root / "results/paired.csv")
    keys = [
        ("full", "masked", "Full vs masked  ·  1 step"),
        ("full5", "masked5", "Full vs masked  ·  5 steps"),
        ("full5", "full", "5 vs 1 step  ·  full"),
        ("masked5", "masked", "5 vs 1 step  ·  masked"),
    ]
    fig, (ax, bx) = canvas(
        "What changes when rivals are visible?",
        "Level 1   /   150 paired race seeds   /   Three training seeds per variant   /   95% paired bootstrap intervals",
        wh=(12.5, 5.5),
    )
    fig.subplots_adjust(left=0.245, right=0.968, wspace=0.26, bottom=0.22)
    for a, key, sign, title in (
        (ax, "rank", -1, "Positions gained"),
        (bx, "win", 100, "Win-rate change  /  points"),
    ):
        rows = [
            next(
                r
                for r in table
                if r["a"] == u
                and r["b"] == v
                and r["split"] == "pooled"
                and r["metric"] == key
            )
            for u, v, _ in keys
        ]
        a.set_title(title, loc="left")
        a.axvline(0, color=INK, lw=1)
        a.grid(False)
        mx = 0.001
        for i, r in enumerate(rows):
            lo, hi = sorted([float(r[f]) * sign for f in ("low_95", "high_95")])
            value = float(r["difference"]) * sign
            color = TEAL if i < 2 else BLUE
            mx = max(mx, abs(lo), abs(hi))
            a.plot([lo, hi], [i, i], color=color, lw=3, solid_capstyle="round")
            a.scatter([value], [i], s=70, c=color, edgecolors="white", zorder=5)
            a.text(
                value,
                i - 0.23,
                f"{value:+.2f}" if key == "rank" else f"{value:+.1f}",
                color=color,
                ha="center",
                size=10,
            )
        a.set_xlim(-1.2 * mx, 1.2 * mx)
        a.set_ylim(3.5, -0.6)
        a.set_yticks(range(4), [k[2] for k in keys] if key == "rank" else [""] * 4)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    fig.text(
        0.038,
        0.07,
        "Positive favors the first policy. Intervals describe variation over race seeds, conditional on the fitted models.",
        color=MUTED,
        size=10,
    )
    save(fig, dest, "ablation")


def telemetry(source, dest):
    rows = read(source)
    info = json.loads(source.with_suffix(".json").read_text())
    t = np.array([float(r["t"]) for r in rows])
    fig, (ax, bx) = canvas(
        "Anatomy of a race",
        f"Recorded run   /   Seed {info['seed']}   /   {info['fps']} Hz   /   {info['method']}   /   Lines mark confirmed passes",
        2,
        1,
        (12, 7),
    )
    s = np.array([[float(r[f"s{i}"]) for i in range(4)] for r in rows])
    for i, (color, label) in enumerate(
        ((AMBER, "GNU"), (TEAL, "Konqi"), (BLUE, "Xue"))
    ):
        ax.plot(t, s[:, 3] - s[:, i], lw=1.9, color=color, label=label)
    ax.axhline(0, color=INK, lw=0.7)
    ax.legend(loc="upper left", ncol=3, fontsize=10)
    ax.set_title("Lead over each opponent  /  m", loc="left")
    bx.set_title(
        "Speed  /  km/h      •      shaded intervals indicate drift input", loc="left"
    )
    bx.plot(t, [float(r["v"]) for r in rows], lw=1.75, color=BLUE)
    bx.fill_between(
        t,
        0,
        1,
        where=[int(r["drift"]) == 1 for r in rows],
        color=TEAL,
        alpha=0.15,
        transform=bx.get_xaxis_transform(),
    )
    for a in (ax, bx):
        a.set_xlim(0, t.max())
        for event in info["events"]:
            a.axvline(event["confirmed_s"], color=RED, lw=1, ls="--")
    bx.set_xlabel("Simulation time  /  s")
    save(fig, dest, "telemetry")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--dest", type=Path, default=Path("runs/figures"))
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.root / "checkpoints/manifest.json").read_text())
    learning(args.root, args.dest, meta)
    leaderboard(args.root, args.dest, meta)
    ablation(args.root, args.dest)
    if args.trace:
        telemetry(args.trace, args.dest)

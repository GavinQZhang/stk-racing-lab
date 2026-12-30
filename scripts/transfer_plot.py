"""Plot held-out adaptation, retention and paired level-2 contrasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.analyze import read
from scripts.plots import BLUE, GRID, INK, MUTED, TEAL, canvas, save
from scripts.sprint_eval import load
from scripts.study_plots import _note, _rate_bar, _strip, indexed, win_rate
from scripts.transfer_eval import CONTRASTS, groups

STAGES = (("early", TEAL, -0.19), ("final", BLUE, 0.19))
NAMES = {
    "source": "Source",
    "fresh": "Fresh PPO",
    "stay": "Stay",
    "tune": "Tune",
    "assist": "Assist",
    "soft": "SAC",
}


def plot_data(cfg, summary, paired):
    scores = indexed(summary, "difficulty", "method")
    rates = {}
    for stage, arm, epoch, labels in groups(cfg):
        if stage == "baseline":
            continue
        for d in ("1", "2"):
            rows = [scores[d, m] for m in labels]
            if any(
                int(r["n"]) != cfg["test"]
                or int(r["extra_races"]) != epoch * cfg["races_per_epoch"]
                or r["stage"] != stage
                or r["arm"] != arm
                for r in rows
            ):
                raise ValueError("Incomplete transfer test or inconsistent budget")
            rates[stage, arm, d] = [win_rate(r) for r in rows]

    pairs = indexed(
        [r for r in paired if r["difficulty"] == "2" and r["metric"] == "win"],
        "stage",
        "a",
        "b",
    )
    effects = {}
    for stage, _, _ in STAGES:
        for a, b in CONTRASTS:
            r = pairs[stage, a, b]
            point, low, high = (
                100 * float(r[k]) for k in ("difference", "low_95", "high_95")
            )
            observed = np.mean(rates[stage, a, "2"]) - np.mean(rates[stage, b, "2"])
            if (
                int(r["seed_pairs"]) != cfg["test"]
                or not -100 <= low <= high <= 100
                or not np.isclose(point, observed, rtol=0, atol=1e-4)
            ):
                raise ValueError("Paired effect disagrees with test results")
            effects[stage, a, b] = (point, low, high)
    return rates, effects


def plot_level(axis, rates, d):
    _strip(axis)
    axis.set_title(
        f"Level {d}   /   {'Retention' if d == '1' else 'Adaptation'}", loc="left"
    )
    axis.set(xlim=(-1, 129), ylim=(5.55, -0.50))
    axis.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    axis.xaxis.tick_top()
    axis.tick_params(axis="x", labelsize=10, pad=4)
    axis.grid(axis="x", color=GRID)
    if d == "1":
        axis.set_yticks(range(len(NAMES)), NAMES.values())
        axis.tick_params(axis="y", labelcolor=INK, pad=13)
    _rate_bar(axis, 0, rates["source", "source", d], INK, height=0.40)
    for y, arm in enumerate(NAMES):
        if arm == "source":
            continue
        axis.axhline(y - 0.5, color=GRID, lw=0.8)
        for stage, color, dy in STAGES:
            _rate_bar(axis, y + dy, rates[stage, arm, d], color, height=0.285)


def plot_comparisons(axis, effects):
    _strip(axis)
    axis.set_title("Level 2   /   Win-rate change", loc="left")
    limit = max(5, 5 * np.ceil(np.max(np.abs(list(effects.values()))) / 5))
    axis.set(xlim=(-1.04 * limit, 1.68 * limit), ylim=(3.60, -0.50))
    axis.set_xticks([-limit, 0, limit], [f"−{limit:g}", "0", f"+{limit:g} pp"])
    axis.xaxis.tick_top()
    axis.tick_params(axis="x", labelsize=10, pad=4)
    for i, (a, b) in enumerate(CONTRASTS):
        if i:
            axis.axhline(i - 0.47, color=GRID, lw=0.8)
        axis.text(
            -limit,
            i - 0.31,
            f"{NAMES[a]} − {NAMES[b]}",
            size=10.5,
            weight="bold",
            va="center",
        )
        axis.vlines(0, i - 0.16, i + 0.43, color=MUTED, lw=0.9)
        for stage, color, dy in STAGES:
            y = i + 0.12 + 0.83 * dy
            point, low, high = effects[stage, a, b]
            axis.plot([low, high], [y, y], lw=2.3, color=color, solid_capstyle="round")
            axis.scatter(
                point, y, color=color, s=52, zorder=3, edgecolor="white", linewidth=0.85
            )
            axis.text(
                1.67 * limit,
                y,
                f"{point:+.1f}" if point else "0.0",
                color=color,
                weight="bold",
                ha="right",
                va="center",
                size=11,
            )


def build(root: Path, dest: Path):
    cfg = load(root / "configs/transfer.json")
    base = load(root / "configs/sprint.json")
    folder = root / "results/transfer"
    rates, effects = plot_data(
        cfg, read(folder / "summary.csv"), read(folder / "paired.csv")
    )
    prefix = cfg["source_epoch"] * base["races_per_epoch"]
    fig, (ax, bx, cx) = canvas(
        "Adapting from level 1 to level 2",
        f"Lighthouse   /   Win rates on {cfg['test']} paired test starts per level   /   White dots show {len(cfg['seeds'])} training runs. Bars show their means.",
        cols=3,
        wh=(13.5, 7.45),
    )
    fig.subplots_adjust(top=0.696, bottom=0.18, left=0.126, wspace=0.14, right=0.968)
    fig.text(
        0.038,
        0.787,
        f"■  Source trained on {prefix:,} level-1 races",
        color=INK,
        weight="bold",
    )
    for x, (_, color, _), epoch in zip(
        (0.374, 0.660), STAGES, cfg["checkpoints"], strict=True
    ):
        fig.text(
            x,
            0.787,
            f"■  After {epoch * cfg['races_per_epoch']:,} extra races",
            color=color,
            weight="bold",
        )
    plot_level(ax, rates, "1")
    plot_level(bx, rates, "2")
    plot_comparisons(cx, effects)
    _note(
        fig,
        0.111,
        "Stay continues PPO on level 1. Tune, Assist and SAC start from Source on level 2. Fresh PPO starts from scratch on level 2.",
    )
    _note(
        fig,
        0.057,
        "Assist uses a one-step model as a PPO control variate. Lines show paired 95% bootstrap intervals over test seeds, in percentage points.",
    )
    dest.mkdir(parents=True, exist_ok=True)
    save(fig, dest, "transfer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()
    build(args.root, args.dest)

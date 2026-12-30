"""Show all matched starts for the post hoc lift / cruise follow-through."""

import argparse
from pathlib import Path

from matplotlib.patches import Rectangle

from scripts import held_analysis
from scripts.plots import INK, MUTED, TEAL, canvas, save
from scripts.sprint_eval import load
from scripts.study_plots import indexed

OUTCOMES = {
    "lift_only": ("L", "Lift only"),
    "cruise_only": ("C", "Cruise only"),
    "both": ("B", "Both"),
    "neither": ("N", "Neither"),
}
PALE, SAND = "#e5edf1", "#ffd399"


def grid(ax, contexts):
    """Each letter describes two separate races after a reversal."""
    by_split = indexed(contexts, "seed", "difficulty", "prefix")
    seeds, splits = (sorted({c[k] for c in contexts}) for k in ("seed", "prefix"))
    if (len(seeds), len(splits), len(by_split)) != (12, 8, 192):
        raise ValueError("Expected 12 seeds at two levels and eight split points")
    ax.set_position([0.095, 0.438, 0.427, 0.316])
    ax.set_frame_on(False)
    ax.grid(False)
    ax.set(xlim=(-0.5, 16.5), ylim=(11.5, -0.5))
    ax.set_yticks(range(12), seeds, size=10.5)
    ax.set_xticks([*range(8), *range(9, 17)], splits * 2, size=10.5)
    for y, seed in enumerate(seeds):
        for d in (1, 2):
            for j, prefix in enumerate(splits):
                x = j + 9 * (d - 1)
                r = by_split[seed, d, prefix]
                if r["reversal"]:
                    color, mark = TEAL, OUTCOMES[r["finish"]][0]
                else:
                    color, mark = (SAND, "−") if r["behind"] else (PALE, "")
                ax.add_patch(
                    Rectangle((x - 0.46, y - 0.45), 0.92, 0.9, facecolor=color)
                )
                if mark:
                    ax.text(
                        x,
                        y,
                        mark,
                        ha="center",
                        va="center",
                        size=10,
                        weight="bold",
                        color="white" if color == TEAL else INK,
                    )
    for x, name in ((-1.85, "Seed"), (3.5, "Level 1"), (12.5, "Level 2")):
        ax.text(x, -1.46, name, weight="bold", ha="center", va="center")
    ax.set_xlabel("Policy decisions before the split", labelpad=7)


def fraction(r):
    return f"{r['count']}/{r['denominator']}" if r["denominator"] else "—"


def counts(fig, rows):
    stats = indexed(rows, "difficulty", "group", "event")
    columns = [(1, 0.772, "Level 1"), (2, 0.854, "Level 2"), ("pooled", 0.936, "All")]
    fig.text(0.564, 0.78, "Lift vs cruise", va="center", weight="bold")
    for _, x, label in columns:
        fig.text(x, 0.78, label, va="center", ha="center", weight="bold")

    def row(y, label, group, event, color, x_label=0.564):
        fig.text(x_label, y, label, color=color, va="center")
        for d, x, _ in columns:
            fig.text(
                x,
                y,
                fraction(stats[d, group, event]),
                va="center",
                ha="center",
                color=color,
                weight="bold" if d == "pooled" else "normal",
            )

    row(0.737, "Deficit at 1.2 s", "all", "behind", INK)
    row(0.696, "Reversal at 3.0 s", "all", "reversal", TEAL)
    row(0.655, "Among deficits", "behind", "reversal", MUTED, x_label=0.576)
    r = stats["pooled", "all", "reversal"]
    fig.text(
        0.564,
        0.607,
        f"Reversals across all splits   {r['rate']:.1%}   "
        f"[{r['low_95']:.1%}, {r['high_95']:.1%}]",
        color=MUTED,
        size=10.5,
        va="center",
    )
    fig.text(
        0.564, 0.555, "Which runs won after a reversal?", weight="bold", va="center"
    )
    for i, (key, (letter, label)) in enumerate(OUTCOMES.items()):
        y = 0.51 - i * 0.041
        row(y, label, "reversal", key, INK, x_label=0.588)
        fig.text(0.564, y, letter, color=TEAL, weight="bold", va="center")


def signed(value, digits):
    """Preserve the sign of a small bound near the no-effect point."""
    if value == 0:
        return f"{abs(value):.{digits}f}"
    precision = ".1g" if abs(value) < 10**-digits else f".{digits}f"
    return f"{value:+{precision}}".replace("-", "−")


def comparison(fig, rows):
    gains = indexed(rows, "difficulty", "method", "reference", "metric")
    fig.text(
        0.038,
        0.262,
        "Choosing one of nine tactics by predicted 1.2 s return",
        size=13,
        weight="bold",
    )
    fig.text(0.038, 0.213, "Model minus", color=MUTED, weight="bold")
    alternatives = (
        ("uniform", "Uniform choice"),
        ("fixed5", "Fixed attack (5)"),
        ("actor", "Actor choice"),
    )
    for i, (_, label) in enumerate(alternatives):
        fig.text(0.038, 0.169 - 0.04 * i, label)
    for x, metric, label, decimals in (
        (0.30, "return_4", "Return over 1.2 s", 4),
        (0.574, "tail_return", "Return to the finish", 3),
        (0.84, "win", "Win rate (percentage points)", 2),
    ):
        fig.text(x, 0.213, label, color=MUTED, ha="center", weight="bold")
        for i, (ref, _) in enumerate(alternatives):
            r = gains["pooled", "model", ref, metric]
            scale = 100 if metric == "win" else 1
            value, lo, hi = [
                signed(scale * r[k], decimals) for k in ("gain", "low_95", "high_95")
            ]
            fig.text(x, 0.169 - 0.04 * i, f"{value}    [{lo}, {hi}]", ha="center")
    fig.text(
        0.038,
        0.028,
        "Post hoc comparison at 192 matched splits. Brackets show 95% paired bootstrap "
        "intervals over 12 engine seeds for this frozen driver.",
        size=10.5,
        color=MUTED,
    )


def build(root, dest):
    folder = root / "results/held-finish"
    stats = held_analysis.verify(root, folder)
    actor = load(folder / "manifest.json")["actor"]
    fig, (ax,) = canvas(
        "How often does an early deficit turn into a lead?",
        f"Lighthouse   /   {actor}   /   Two runs hold lift or cruise on the same target line "
        "for 1.2 s. The same policy then resumes in both.",
        wh=(13.5, 9),
        cols=1,
    )
    grid(ax, stats["contexts"])
    counts(fig, stats["reversal"])
    for x, color, mark, label in (
        (0.038, PALE, "", "No deficit"),
        (0.18, SAND, "−", "Deficit only"),
        (0.35, TEAL, "L", "Reversal (see key)"),
    ):
        fig.add_artist(Rectangle((x, 0.321), 0.016, 0.024, fc=color))
        fig.text(
            x + 0.008,
            0.333,
            mark,
            size=10,
            weight="bold",
            ha="center",
            va="center",
            color="white" if color == TEAL else INK,
        )
        fig.text(x + 0.024, 0.333, label, size=10.5, va="center")
    fig.text(
        0.564,
        0.333,
        "Lift trails by >0.5 m and scores less, then leads by >0.5 m.",
        color=MUTED,
        size=10.5,
        va="center",
    )
    comparison(fig, stats["gains"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    save(fig, dest.parent, dest.stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("media/horizon.png"))
    args = parser.parse_args()
    if args.dest.suffix != ".png":
        parser.error("Specify a .png file")
    build(args.root, args.dest)

"""Plot the locked download and all held-out Lighthouse Cup results offline."""

import argparse
from pathlib import Path

from matplotlib.patches import Rectangle

from scripts import cup
from scripts.cup_analysis import RESAMPLES
from scripts.held_plot import signed
from scripts.plots import BLUE, GRID, INK, MUTED, TEAL, plt
from scripts.sprint_eval import load
from scripts.study_plots import indexed

CONTROLS = {"safe": "Safe", "sprint-rule": "Sprint rule", "ai": "Native AI"}


def grouped(meta, frozen):
    """Use qualification order, breaking exact ties in registered entry order."""
    scores = frozen["scores"]
    entries = sorted(meta["order"], key=scores.get, reverse=True)
    if entries[0] != frozen["winner"]:
        raise ValueError("Qualification order disagrees with the frozen pick")
    groups = {}
    for name in entries:
        digest = meta["drivers"][name]["zip_sha256"]
        groups.setdefault(digest, []).append(name)
    return list(groups.values())


def figure(meta, frozen, results):
    if meta["smoke"]:
        raise ValueError("Cannot publish smoke races")
    groups = grouped(meta, frozen)
    aliases = [group for group in groups if len(group) > 1]
    names = [group[0] for group in groups] + meta["controls"]
    slots = {group[0] for group in aliases}
    q, n = (len(meta["split"][key]) for key in ("qualify", "test"))
    pick = frozen["winner"]
    summary = indexed(results["summary"], "method")
    (primary,) = (row for row in results["paired"] if row["role"] == "primary")
    if (primary["winner"], primary["reference"], primary["metric"]) != (
        pick,
        "safe",
        "win",
    ) or primary["seed_pairs"] != n:
        raise ValueError("Expected the paired primary contrast against Safe")
    lo, gap, hi = (
        signed(primary[key] * 100, 1) for key in ("low_95", "difference", "high_95")
    )

    # Positions use a 100 dpi design grid. Export at twice that resolution.
    top, step, space = 267, 35, 12
    bottom = top + step * len(names) + space
    width, height = 1200, bottom + 98 + 23 * len(aliases)
    fig = plt.figure(figsize=(width / 100, height / 100))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, label, color=INK, size=11, bold=False, align="left"):
        ax.text(
            x,
            y,
            label,
            color=color,
            size=size,
            va="center",
            ha=align,
            weight="bold" if bold else "normal",
        )

    def band(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, zorder=0))

    text(35, 41, "Lighthouse Cup", INK, 23, True)
    text(
        1165,
        41,
        f"LEVEL {meta['level']}    /    1 LAP    /    START P4 OF 4",
        MUTED,
        11,
        True,
        "right",
    )
    text(
        36,
        80,
        f"{len(meta['order'])} ZIP entries   ·   {len(groups)} distinct files   ·   "
        f"{q:,} qualification seeds   ·   {n:,} fresh test seeds per driver   ·   "
        f"{len(meta['controls'])} controls",
        MUTED,
        12,
    )

    band(28, 107, 1144, 111, "#f1f6f8")
    band(28, 107, 5, 111, TEAL)
    for x in (425, 775):
        ax.vlines(x, 124, 201, colors=GRID)
    finish, wins = frozen["scores"][pick][:2]
    test = summary[pick,]
    for x, label, value, detail, color in (
        (
            51,
            "FROZEN PICK",
            pick,
            f"{finish:,} finishes and {wins:,} wins in qualifying",
            TEAL,
        ),
        (
            452,
            "HELD-OUT WIN RATE",
            f"{test['win_rate']:.1%}",
            f"{test['wins']:,} wins in {n:,} starts",
            INK,
        ),
        (
            802,
            "PICK MINUS SAFE",
            f"{gap} pp",
            f"95% paired interval [{lo}, {hi}] pp",
            BLUE,
        ),
    ):
        text(x, 131, label, MUTED, 10, True)
        text(x, 164, value, color, 19, True)
        text(x, 195, detail, MUTED, 11)

    # Keep the full probability scale even when all estimates cluster together.
    def point(p):
        return 345 + 403 * p

    text(43, 245, "Driver", MUTED, 11, True)
    for x, label in (
        (288, "Qual. wins"),
        (875, "Win rate"),
        (1037, "95% Wilson CI"),
        (1157, "Finished"),
    ):
        text(x, 245, label, MUTED, 11, True, "right")
    for tick in (0, 0.25, 0.5, 0.75, 1):
        text(point(tick), 245, f"{tick:.0%}", MUTED, 10, False, "center")
        ax.vlines(point(tick), top, bottom, color=GRID, lw=0.8)
    divider = top + step * len(groups) + space / 2
    ax.hlines([top, divider, bottom], 28, 1172, color=GRID)
    ax.vlines(
        point(summary["safe",]["win_rate"]),
        top,
        bottom,
        color=BLUE,
        linestyles=(0, (3, 3)),
        linewidth=0.9,
        alpha=0.7,
    )

    for i, name in enumerate(names):
        entry = i < len(groups)
        y = top + step * (i + 0.5) + (0 if entry else space)
        s = summary[name,]
        bold = name in (pick, "safe")
        color = TEAL if name == pick else BLUE if name == "safe" else INK
        if bold:
            band(28, y - step / 2, 1144, step, "#e5f6f2" if entry else "#ecf3ff")
        label = CONTROLS.get(name, name) + (" *" if name in slots else "")
        text(43, y, label, color, 11.5, bold)
        count = f"{frozen['scores'][name][1]:,}" if entry else "control"
        text(288, y, count, MUTED, 11, False, "right")
        left, mark, right = (
            point(s[k]) for k in ("win_low_95", "win_rate", "win_high_95")
        )
        shade = color if bold else MUTED
        ax.hlines(y, left, right, color=shade, lw=2)
        ax.vlines([left, right], y - 4, y + 4, color=shade, lw=1.3)
        marker = "D" if name == pick else "o" if entry else "s"
        ax.plot(mark, y, marker, color=shade, ms=7, mec="white", mew=0.8)
        text(875, y, f"{s['win_rate']:.1%}", color, 11.5, True, "right")
        bounds = f"{s['win_low_95']:.1%} – {s['win_high_95']:.1%}"
        text(1037, y, bounds, MUTED, 11, False, "right")
        text(1157, y, f"{s['finishes']:,}", color, 11, bold, "right")

    text(
        36,
        bottom + 26,
        "Qualification ranks drivers by finishes, wins, rank and time before testing. The dashed line marks Safe’s test win rate.",
        MUTED,
    )
    text(
        36,
        bottom + 50,
        f"Of the two, only the pick won on {primary['winner_only']:,} seeds and only Safe on "
        f"{primary['reference_only']:,}. The gap uses {RESAMPLES:,} paired bootstrap samples (pp = percentage points).",
        MUTED,
    )
    for j, group in enumerate(aliases):
        text(
            36,
            bottom + 74 + j * 23,
            "* "
            + " and ".join(group)
            + " are byte-identical. Each ran separately and produced the same results.",
            MUTED,
        )
    return fig


def build(root, dest):
    folder = root / "results/cup"
    results = cup.verify(root, folder)
    fig = figure(load(folder / "manifest.json"), load(folder / "frozen.json"), results)
    try:
        dest.mkdir(exist_ok=True, parents=True)
        fig.savefig(dest / "cup.png", dpi=200, facecolor="white")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--dest", type=Path, default=Path("media"))
    args = cli.parse_args()
    build(args.root, args.dest)

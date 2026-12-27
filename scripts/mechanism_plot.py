"""Plot the selected world-37 regression and two follow-ups from saved tables."""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator

from scripts.analyze import read
from scripts.guarded_analysis import METRICS, metrics
from scripts.pace_factors import FACTORS, decompose
from scripts.plots import AMBER, BLUE, GRID, INK, MUTED, RED, TEAL, canvas, save
from scripts.sector_plot import signed
from scripts.sprint_eval import load
from scripts.study_plots import indexed, win_rate
from scripts.world_failure import EPOCHS


def _interval(row, expected, *, factorial=False):
    """Keep the estimate and percentile bounds separate, including for drawdown."""
    fields = (
        ("win_delta", "win_delta_low_95", "win_delta_high_95")
        if factorial
        else ("difference", "low_95", "high_95")
    )
    point, low, high = (float(row[k]) for k in fields)
    if not (
        -1 <= low <= high <= 1 and -1 <= point <= 1 and abs(point - expected) <= 1e-6
    ):
        raise ValueError("Invalid paired estimate or interval")
    return 100 * np.array([point, low, high])


class Screen(NamedTuple):
    races: int
    decisions: int
    wins: list[int]
    errors: list[float]
    lift: list[float]
    swaps: np.ndarray
    effects: np.ndarray


def screen_data(root):
    """Read live race outcomes separately from decisions on the fixed inputs."""
    results = root / "results"
    traces = results / "world-failure"
    greedy = indexed(read(traces / "summary.csv"), "mode", "difficulty", "epoch")
    probes = indexed(read(traces / "counterfactual.csv"), "segment", "epoch")
    log = results / "diagnostic-source/updates.csv"
    if not log.exists():
        log = results / "efficiency/updates.csv"
    updates = indexed(read(log), "run", "epoch")
    reference = greedy["greedy", "both", "2"]
    n, decisions = int(reference["races"]), int(reference["decisions"])
    if float(reference["lift"]) != float(probes["all", "2"]["lift"]):
        raise ValueError("Reference probe does not match the screen")
    wins, errors, lift = [], [], []
    for k in EPOCHS:
        row = greedy["greedy", "both", str(k)]
        probe = probes["all", str(k)]
        # Update k+1 evaluates predictor k before fitting it to the incoming batch.
        error = float(updates["world-37", str(k + 1)]["state_mae_3"])
        if not (
            int(row["races"]) == n > 0
            and 0 <= int(row["wins"]) <= n
            and int(probe["reference_epoch"]) == 2
            and int(probe["decisions"]) == decisions > 0
            and 0 <= float(probe["lift"]) <= 1
            and np.isfinite(error)
            and error >= 0
        ):
            raise ValueError("Inconsistent screen or state probe")
        wins.append(int(row["wins"]))
        errors.append(error)
        lift.append(100 * float(probe["lift"]))

    swap = indexed(read(results / "pace-swap/swap.csv"), "method", "metric")
    counts = []
    for name in ("original2", "line2-pace8", "line8-pace2", "original8"):
        row = swap[name, "win"]
        count = float(row["mean"]) * n
        if not (
            int(row["starts"]) == n
            and 0 <= count <= n
            and abs(count - round(count)) < 1e-4
        ):
            raise ValueError("Inconsistent swap count")
        counts.append(round(count))
    if counts[::3] != [wins[EPOCHS.index(k)] for k in (2, 8)]:
        raise ValueError("Swap controls do not match the screen")

    folder = results / "pace-factors"
    masks = indexed(read(folder / "masks.csv"), "mask")
    shares = indexed(read(folder / "shapley.csv"), "mask")
    if (
        any(
            int(r["races"]) != n or 2 * int(r["engine_ids"]) != n
            for r in [*masks.values(), *shares.values()]
        )
        or int(masks["0",]["wins"]) != counts[-1]
    ):
        raise ValueError("Different factorial panel or control")
    rates = [win_rate(dict(masks[str(i),], n=n)) / 100 for i in range(8)]
    _, allocation = decompose(np.array(rates))
    effects = []
    for bit, name in FACTORS.items():
        row = shares[str(bit),]
        if row["factors"] != name:
            raise ValueError("Wrong factor name")
        effects.append(_interval(row, allocation[bit], factorial=True))
    effects.append(_interval(masks["7",], rates[7] - rates[0], factorial=True))
    return Screen(
        n, decisions, wins, errors, lift, np.reshape(counts, (2, 2)), np.array(effects)
    )


class Contrast(NamedTuple):
    label: str
    variant: float
    control: float
    by_seed: np.ndarray
    interval: np.ndarray
    weight: float | None = None


def _rates(folder, n, seeds):
    stats = indexed(read(folder / "summary.csv"), "arm", "epoch", "difficulty", "init")

    def rates(arm, epoch, weight=None):
        values = []
        for seed in [*seeds, "pooled"]:
            row = stats[arm, str(epoch), "pooled", str(seed)]
            starts = 2 * n * (len(seeds) if seed == "pooled" else 1)
            if int(row["starts"]) != starts or (
                weight is not None and float(row["tail_weight"]) != weight
            ):
                raise ValueError("Wrong panel size or tail weight")
            values.append(win_rate(dict(row, n=starts, win=row["win_rate"])) / 100)
        if abs(np.mean(values[:-1]) - values[-1]) > 1e-6:
            raise ValueError("Wrong pooled win rate")
        return np.array(values[:-1])

    return rates


def tail_data(folder, n, seeds):
    """Compare each altered coefficient with full weight at both checkpoints."""
    rates = _rates(folder, n, seeds)
    paired = indexed(read(folder / "paired.csv"), "a", "b", "epoch", "init", "metric")
    points = []
    for k in (8, 16):
        full = rates("full", k, 1.0)
        for arm, w in (("zero", 0.0), ("quarter", 0.25)):
            variant = rates(arm, k, w)
            row = paired[arm, "full", str(k), "pooled", "win_rate"]
            if int(row["engine_pairs"]) != n or int(row["primary"]) != (
                k == 8 and w == 0
            ):
                raise ValueError("Wrong tail comparison")
            delta = variant - full
            points.append(
                Contrast(
                    str(k),
                    variant.mean(),
                    full.mean(),
                    100 * delta,
                    _interval(row, delta.mean()),
                    w,
                )
            )
    return points


def guarded_data(folder, n, seeds, epochs):
    """Use the prespecified comparison across all saved checkpoints."""
    rates = _rates(folder, n, seeds)
    runs = indexed(read(folder / "stability.csv"), "arm", "init")
    paired = indexed(read(folder / "paired.csv"), "a", "b", "metric")

    # Compute drawdown for each training seed before averaging the three runs.
    def stats(arm):
        curves = np.stack([rates(arm, k) for k in epochs], axis=1)
        values, _ = metrics(curves)
        logged = [
            [float(runs[arm, str(seed)][key]) for key in METRICS] for seed in seeds
        ]
        if not np.allclose(logged, values, atol=1e-6, rtol=0):
            raise ValueError("Stability metrics disagree with the win curves")
        return values.T

    points = []
    labels = ["Mean", "Final", "Minimum", "Max. drop"]
    for key, label, a, b in zip(
        METRICS, labels, stats("blend"), stats("world"), strict=True
    ):
        row = paired["blend", "world", key]
        role = "primary" if key == "mean_win_rate" else "secondary"
        if not (
            int(row["seed_pairs"]) == n
            and row["role"] == role
            and abs(float(row["a_value"]) - a.mean()) <= 1e-6
            and abs(float(row["b_value"]) - b.mean()) <= 1e-6
        ):
            raise ValueError("Wrong stability comparison")
        points.append(
            Contrast(
                label, a.mean(), b.mean(), 100 * (a - b), _interval(row, (a - b).mean())
            )
        )
    return points


def _text(ax, x, y, label, *, color=INK, align="center", bold=False, size=12.5):
    ax.text(
        x,
        y,
        label,
        color=color,
        ha=align,
        va="center",
        size=size,
        weight="bold" if bold else "normal",
    )


def _forest(ax, estimates, left, right, change, *, total=False):
    """Paired differences in points. Always show zero and all three statistics."""
    lo, hi = min(0, estimates.min()), max(0, estimates.max())
    if lo == hi:
        lo, hi = -1, 1
        ticks = np.array([-1, 0, 1])
    else:
        ticks = MaxNLocator(3).tick_values(lo, hi)
    pad = 0.05 * (hi - lo)

    def position(x):
        return np.interp(x, [lo - pad, hi + pad], [left, right])

    for t in ticks[(ticks >= lo - pad) & (ticks <= hi + pad)]:
        x = position(t)
        ax.vlines(x, -0.45, 3.45, color=MUTED if t == 0 else GRID, lw=1.1)
        _text(ax, x, 3.81, f"{t:g}".replace("-", "−"), color=MUTED, size=12)
    _text(ax, (left + right) / 2, -0.88, "Change (pp)", color=MUTED)
    _text(ax, change, -0.88, "Δ", align="right", color=MUTED)
    _text(ax, 1, -0.88, "95% interval", align="right", color=MUTED)
    for i, (point, low, high) in enumerate(estimates):
        accent = i == (3 if total else 0)
        color = TEAL if accent else BLUE
        ends = position([low, high])
        ax.hlines(i, *ends, color=color, lw=2)
        ax.vlines(ends, i - 0.12, i + 0.12, color=color, lw=1.5)
        ax.scatter(
            position(point),
            i,
            s=56,
            edgecolor=color,
            facecolor=color if accent else "white",
            lw=1.7,
            zorder=3,
        )
        _text(ax, change, i, signed(point), color=color, bold=accent, align="right")
        _text(
            ax,
            1,
            i,
            f"[{signed(low)}, {signed(high)}]",
            color=INK,
            align="right",
            size=12,
        )


def _trend(ax, values, title, color, fmt):
    x = np.arange(len(values))
    focus = EPOCHS.index(8)
    ax.set_title(title, loc="left", size=14)
    ax.axvspan(focus - 0.37, focus + 0.37, color=AMBER, alpha=0.09, lw=0)
    ax.plot(
        x, values, "o-", lw=2.8, ms=8, color=color, mec="white", clip_on=False, zorder=3
    )
    ticks = MaxNLocator(3).tick_values(0, max(values) or 1)
    ax.set(xlim=(-0.47, x[-1] + 0.47), ylim=(0, max(ticks[-1], 1.25 * max(values))))
    ax.set_yticks(ticks)
    ax.set_xticks(x, EPOCHS)
    ax.tick_params(labelsize=12)
    for i, value in enumerate(values):
        # Move short labels away from steep neighboring segments.
        high = value + 0.32 * max(values)
        left = i > 0 and values[i - 1] > high
        right = i + 1 < len(values) and values[i + 1] > high
        offset = 11 * (int(left) - int(right))
        ax.annotate(
            fmt.format(value),
            (i, value),
            xytext=(offset, 7),
            textcoords="offset points",
            ha="center",
            color=color,
            weight="bold",
            size=12,
            path_effects=[withStroke(linewidth=2.2, foreground="white")],
        )


def _matrix(ax, screen):
    ax.set_axis_off()
    ax.set(xlim=(-0.75, 2), ylim=(1.5, -0.5))
    for j, k in enumerate((2, 8)):
        _text(ax, j + 0.5, -0.69, f"Pace {k}", color=MUTED)
        _text(ax, -0.75, j, f"Line {k}", align="left", bold=True)
    colors = LinearSegmentedColormap.from_list("wins", ["#f8edef", TEAL, INK])
    for (i, j), count in np.ndenumerate(screen.swaps):
        rate = count / screen.races
        ax.barh(
            i,
            0.97,
            left=j + 0.015,
            height=0.94,
            color=colors(rate),
        )
        ink = "white" if rate >= 0.5 else INK
        _text(ax, j + 0.5, i - 0.14, str(count), size=21, bold=True, color=ink)
        _text(ax, j + 0.5, i + 0.24, f"{rate:.1%}", color=ink)


def regression(screen, dest):
    fig, (a, b, c) = canvas(
        "A win-rate collapse during world-model training",
        f"World-37   /   Selected run   /   {screen.races // 2} screening seeds × 2 levels   /   Shading marks training batch 8",
        wh=(12.8, 8.1),
        cols=3,
    )
    fig.texts[1].set_size(13)
    fig.subplots_adjust(left=0.074, top=0.76, bottom=0.585, wspace=0.32)
    _trend(a, screen.wins, f"Greedy wins out of {screen.races}", TEAL, "{}")
    _trend(b, screen.errors, "3-step state MAE (scaled)", BLUE, "{:.3f}")
    _trend(c, screen.lift, "Lift on fixed inputs (%)", AMBER, "{:.1f}")
    fig.text(
        0.038,
        0.506,
        f"Each MAE uses the next batch before fitting. Lift rates compare greedy choices on {screen.decisions:,} fixed batch-2 inputs.",
        size=12.5,
        color=MUTED,
    )
    fig.text(0.038, 0.431, "Wins by line and pace policy", weight="bold", size=14)
    fig.text(
        0.436, 0.431, "Cruise rules on batch-8 lift requests", weight="bold", size=14
    )
    _matrix(fig.add_axes([0.038, 0.161, 0.342, 0.18]), screen)
    ax = fig.add_axes([0.436, 0.161, 0.53, 0.18])
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(3.5, -0.5))
    _text(ax, 0, -0.88, "Rule", align="left", color=MUTED)
    ax.axhline(2.5, lw=1, color=GRID)
    for i, label in enumerate(("Gas & brake", "Drift start", "Nitro", "All three")):
        _text(ax, 0, i, label, align="left", bold=i == 3)
    _forest(ax, screen.effects, 0.235, 0.535, 0.69, total=True)
    fig.text(
        0.038,
        0.075,
        "Swaps combine line and pace from the labeled batches. Cruise rules change the controls while the actor remembers lift.",
        size=12.5,
        color=MUTED,
    )
    fig.text(
        0.038,
        0.029,
        "Shapley values split the win-rate change in percentage points. Paired bootstrap intervals resample whole engine seeds.",
        size=12.5,
        color=MUTED,
    )
    save(fig, dest, "regression")


def _comparison(ax, points, seeds, *, tail):
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(3.5, -0.5))
    if tail:
        _text(ax, 0.022, -0.88, "Batch", color=MUTED)
        _text(ax, 0.096, -0.88, "Weight", color=MUTED)
    else:
        _text(ax, 0, -0.88, "Statistic", color=MUTED, align="left")
    labels = ("Variant", "Full") if tail else ("Blend", "World")
    for x, label in zip((0.184, 0.266), labels, strict=True):
        _text(ax, x, -0.88, label, color=MUTED)
    xs = [0.355, 0.442, 0.529]
    for x, seed in zip(xs, seeds, strict=True):
        _text(ax, x, -0.88, f"Δ {seed}", color=MUTED)
    for i, point in enumerate(points):
        if tail:
            _text(ax, 0.022, i, point.label, bold=i == 0)
            _text(ax, 0.096, i, f"{point.weight:g}", bold=i == 0)
        else:
            _text(ax, 0, i, point.label, align="left", bold=i == 0)
        for x, value in ((0.184, point.variant), (0.266, point.control)):
            label = f"{value:.1%}" if tail or i < 3 else f"{100 * value:.1f}"
            _text(ax, x, i, label, bold=i == 0)
        for x, d in zip(xs, point.by_seed, strict=True):
            color = BLUE if d > 0 else RED if d < 0 else MUTED
            ax.barh(
                i,
                0.083,
                height=0.91,
                left=x - 0.0415,
                color=color,
                alpha=0.055 + 0.23 * min(abs(d) / 30, 1),
            )
            _text(ax, x, i, signed(d), bold=i == 0)
    _forest(ax, np.stack([p.interval for p in points]), 0.598, 0.777, 0.85)


def stability(tail, guarded, training, panels, dest):
    seeds = training["seeds"]
    fig, (a, b) = canvas(
        "Win rates on two new race panels",
        "Lighthouse   /   Both levels   /   Shaded cells show differences by training seed   /   Primary comparisons in bold",
        wh=(12.8, 8.4),
    )
    fig.texts[1].set(size=12.5, y=0.865)
    for ax, y, points, title in (
        (
            a,
            0.538,
            tail,
            f"Tail value weight    /    {panels[0]} engine seeds    /    Δ = variant − full weight (1)",
        ),
        (
            b,
            0.194,
            guarded,
            f"Training stability    /    {panels[1]} engine seeds    /    {len(training['checkpoints'])} equally weighted checkpoints    /    Δ = Blend − World",
        ),
    ):
        fig.text(0.038, y + 0.263, title, size=14, weight="bold")
        ax.set_position([0.038, y, 0.928, 0.191])
        _comparison(ax, points, seeds, tail=ax is a)
    fig.text(
        0.038,
        0.083,
        "Differences and maximum drops use percentage points. A smaller peak-to-trough drop is better.",
        size=12.5,
        color=MUTED,
    )
    fig.text(
        0.038,
        0.031,
        "Dots average three training seeds. Pointwise 95% bootstrap intervals resample paired engine seeds with policies fixed.",
        size=12.5,
        color=MUTED,
    )
    save(fig, dest, "stability")


def build(root, dest):
    screen = screen_data(root)
    training = load(root / "configs/imagination.json")
    panels = [
        load(root / f"configs/{study}.json")["panel"] for study in ("tail", "guarded")
    ]
    seeds = training["seeds"]
    if screen.races != 2 * training["screen_per_level"] or len(set(seeds)) != 3:
        raise ValueError("Expected the complete screen and three training seeds")
    tail = tail_data(root / "results/tail", panels[0], seeds)
    guarded = guarded_data(
        root / "results/guarded", panels[1], seeds, training["checkpoints"]
    )
    dest.mkdir(exist_ok=True, parents=True)
    regression(screen, dest)
    stability(tail, guarded, training, panels, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("media"))
    parser.add_argument(
        "--regression-only",
        action="store_true",
        help="Rebuild the selected run without the follow-up panels",
    )
    opts = parser.parse_args()
    if opts.regression_only:
        opts.dest.mkdir(exist_ok=True, parents=True)
        regression(screen_data(opts.root), opts.dest)
    else:
        build(opts.root, opts.dest)

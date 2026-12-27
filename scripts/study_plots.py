"""Build the racing, timing and model figures from the public result tables.

All panels preserve the published training-seed grouping. Training curves,
checkpoint screening and the independent test use separate data sources.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.analyze import read
from scripts.efficiency import ARMS
from scripts.plots import AMBER, BLUE, GRID, INK, MUTED, RED, TEAL, canvas, save
from scripts.sprint_eval import CELLS, load

LEVELS = ("1", "2")
ARMS_TEXT = {
    "ppo": "PPO",
    "clone": "BC → PPO",
    "world": "World model",
    "warm": "Model → PPO",
}
STYLE = {
    "ppo-mixed": ("PPO · mixed", TEAL, "-"),
    "ppo-staged": ("PPO · staged", BLUE, "--"),
    "sac-mixed": ("SAC · mixed", AMBER, "-"),
    "sac-staged": ("SAC · staged", RED, "--"),
}
FAINT = "#f0f5f7"
PALE = "#e5f4f1"


def indexed(rows, *fields):
    by_key = {tuple(row[k] for k in fields): row for row in rows}
    if len(rows) != len(by_key):
        raise ValueError(f"Duplicate rows for {fields}")
    return by_key


def win_rate(row):
    n, wins = int(row["n"]), int(row["wins"])
    if n <= 0 or not 0 <= wins <= n or not abs(wins / n - float(row["win"])) <= 1e-6:
        raise ValueError("Inconsistent win count")
    return 100 * wins / n


def _note(fig, y, text):
    fig.text(0.038, y, text, color=MUTED, size=10)


def _strip(ax):
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def _rate_bar(ax, y, rates, color, height=0.58):
    """A direct label shows the mean. A dot keeps each training run visible."""
    rate = np.mean(rates)
    ax.barh(y, rate, height=height, color=color, zorder=2)
    if len(rates) > 1:
        # A slight vertical offset keeps repeated values visible.
        ax.scatter(
            rates,
            y + np.linspace(-0.3, 0.3, len(rates)) * height,
            s=23,
            facecolors="white",
            edgecolors=INK,
            linewidths=0.9,
            zorder=3,
        )
    ax.text(103, y, f"{rate:.1f}%", color=color, va="center", weight="bold", size=11)


def sprint(root, dest):
    folder = root / "results/sprint"
    cfg = load(root / "configs/sprint.json")
    frozen = load(folder / "frozen.json")
    winners = frozen["winners"]
    n = len(frozen["split"]["test"])
    scores = indexed(read(folder / "summary.csv"), "difficulty", "method")
    if any(int(r["n"]) != n for r in scores.values()):
        raise ValueError("Incomplete Sprint test")
    fig, axes = canvas(
        "Racing against stronger opponents",
        f"Lighthouse   /   Independent test   /   {n} paired starts per level   /   All drivers start fourth",
        wh=(12.8, 6.8),
    )
    fig.subplots_adjust(left=0.187, top=0.745, bottom=0.17, wspace=0.14, right=0.965)
    labels = [STYLE[cell][0] for cell in CELLS] + [
        "Overall pick",
        "Level specialist",
        "Sprint rule",
        "Original DDQN",
        "Native AI",
    ]
    ticks = [0, 1, 2, 3, 4.5, 5.5, 7, 8, 9]
    for d, ax, text in zip(LEVELS, axes, ("Medium", "Hard"), strict=True):
        _strip(ax)
        ax.set_title(f"Level {d}  /  {text}    ·    Win rate", loc="left")
        ax.set(xlim=(0, 123), ylim=(9.6, -0.65))
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", labelsize=10, pad=4)
        ax.grid(axis="x", color=GRID)
        if d == "1":
            ax.set_yticks(ticks, labels)
            ax.tick_params(axis="y", labelcolor=INK, pad=13)
        for pos in (3.75, 6.25):
            ax.axhline(pos, color=GRID, lw=1)
        for i, cell in enumerate(CELLS):
            rates = [win_rate(scores[d, f"{cell}-{s}"]) for s in cfg["seeds"]]
            _rate_bar(ax, ticks[i], rates, STYLE[cell][1])
        for y, key in zip(
            ticks[4:],
            [winners["overall"], winners[d], "sprint-rule", "deployed", "ai"],
            strict=True,
        ):
            _rate_bar(ax, y, [win_rate(scores[d, key])], INK if y < 7 else MUTED)
    _note(
        fig,
        0.095,
        "Top four bars average three training runs. Each white dot shows one run. Selections were fixed before testing.",
    )
    _note(
        fig,
        0.041,
        f"Overall pick   {winners['overall']}      /      Level 1   {winners['1']}      /      Level 2   {winners['2']}",
    )
    save(fig, dest, "sprint")


def _rates_by_batch(records, field, runs, batches, expected):
    """Compute equally weighted run means over complete bins."""
    seen = defaultdict(list)
    for row in records:
        run, epoch = field(row)
        seen[run, epoch].append(int(row["win"]))
    if seen.keys() != {(r, e) for r in runs for e in batches} or any(
        len(group) != expected or not set(group) <= {0, 1} for group in seen.values()
    ):
        raise ValueError("Incomplete or duplicate bins for learning curves")
    result = np.array([[np.mean(seen[r, e]) for e in batches] for r in runs])
    return result


def sprint_learning(root, dest):
    folder = root / "results/sprint"
    cfg = load(root / "configs/sprint.json")
    frozen = load(folder / "frozen.json")
    epochs, count = cfg["epochs"], cfg["races_per_epoch"]
    stride = cfg["checkpoint_every"]
    width = stride // 4
    screen_n = len(frozen["split"]["screen"])
    batches = np.arange(width, epochs + 1, width)
    checks = np.arange(stride, epochs + 1, stride)
    seeds = cfg["seeds"]
    runs = [f"{cell}-{s}" for cell in CELLS for s in seeds]

    def train_key(row):
        return row["run"], ((int(row["epoch"]) - 1) // width + 1) * width

    def screen_key(row):
        run, epoch = row["method"].rsplit("-", 1)
        return run, int(epoch)

    training = _rates_by_batch(
        read(folder / "train.csv"), train_key, runs, batches, count * width
    )
    screen = _rates_by_batch(
        read(folder / "screen.csv"), screen_key, runs, checks, 2 * screen_n
    )
    fig, (ax, bx) = canvas(
        "Learning across two difficulty schedules",
        f"Mean win rate across {len(seeds)} runs   /   The staged schedule raises the share of hard races from 0% to 33%, 67% and 100%.",
        wh=(12.8, 5.8),
    )
    fig.subplots_adjust(top=0.71, bottom=0.255, wspace=0.19, left=0.081)
    ax.set_title("Training  /  exploratory tactics", loc="left")
    bx.set_title("Screening  /  greedy tactics", loc="left")
    for a in (ax, bx):
        a.set(xlim=(0, epochs * count * 1.025), ylim=(0, 100))
        a.set_xticks(np.r_[0, checks] * count)
        a.set_yticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
        a.tick_params(labelsize=10)
        a.set_xlabel("Training races per run", size=10, labelpad=7)
    for edge in (0, 0.5):
        ax.axvspan(
            edge * epochs * count,
            (edge + 0.25) * epochs * count,
            color=FAINT,
            zorder=-1,
        )
    for i, cell in enumerate(CELLS):
        label, color, ls = STYLE[cell]
        sl = slice(i * len(seeds), (i + 1) * len(seeds))
        ax.plot(
            batches * count,
            100 * training[sl].mean(0),
            lw=2.2,
            ls=ls,
            color=color,
            label=label,
        )
        bx.plot(
            checks * count,
            100 * screen[sl].mean(0),
            lw=2.2,
            ls=ls,
            color=color,
            marker="o",
            ms=5,
        )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.051),
        ncol=4,
    )
    _note(
        fig,
        0.018,
        f"Training uses groups of {count * width} races. All checkpoints use the same {screen_n} screening seeds per level.",
    )
    save(fig, dest, "sprint-learning")


def timing_data(cfg, rows):
    """Split screening times from fixed-budget tests. Preserve censored runs."""
    index = indexed(rows, "stage", "run", "difficulty")
    budget = cfg["races_per_epoch"] * cfg["epochs"]
    times = {}
    tests = {}
    for arm in ARMS:
        for seed in cfg["seeds"]:
            run = f"{arm}-{seed}"
            gate = index["stop", run, "1"]
            final = index["final", run, "1"]
            for stage, source in (("stop", gate), ("final", final)):
                other = index[stage, run, "2"]
                for k in ("confirmed", "races", "total_s", "batches", "actor"):
                    if source[k] != other[k]:
                        raise ValueError("Inconsistent timing across evaluation levels")
            confirmed = gate["confirmed"]
            if confirmed and int(confirmed) not in cfg["checkpoints"][1:]:
                raise ValueError("Gate requires two saved checkpoints")
            end = int(confirmed or cfg["epochs"])
            seconds = float(gate["total_s"])
            if (
                int(gate["batches"]) != end
                or int(gate["races"]) != end * cfg["races_per_epoch"]
                or int(final["races"]) != budget
                or not 0 < seconds <= float(final["total_s"])
            ):
                raise ValueError("Timing and race counts disagree")
            times[arm, seed] = (bool(confirmed), seconds, int(gate["races"]))
        for d in LEVELS:
            res = [index["final", f"{arm}-{s}", d] for s in cfg["seeds"]]
            if any(int(r["n"]) != cfg["test_per_level"] for r in res):
                raise ValueError("Incomplete fixed-budget test")
            tests[arm, d] = [win_rate(r) for r in res]
    return times, tests


def efficiency(root, dest):
    cfg = load(root / "configs/imagination.json")
    seeds = cfg["seeds"]
    times, tests = timing_data(cfg, read(root / "results/efficiency/summary.csv"))
    goal = cfg["goal"]
    budget = cfg["epochs"] * cfg["races_per_epoch"]
    fig, (ax, bx) = canvas(
        "Training time and race performance",
        f"Two consecutive screens must reach {goal['completion']:.0%} finishes, {goal['combined']:.0%} wins overall and {goal['hard']:.0%} hard wins. Each screen uses {cfg['screen_per_level']} seeds per level.",
        wh=(12.8, 6.2),
    )
    fig.subplots_adjust(left=0.164, top=0.695, bottom=0.204, wspace=0.13, right=0.96)
    for a in (ax, bx):
        _strip(a)
        a.set_ylim(3.5, -0.5)
    ax.set_title("Time to confirmation  /  by training seed", loc="left", pad=27)
    bx.set_title(f"Test win rate after {budget:,} training races", loc="left", pad=27)
    ax.set_xlim(-0.5, len(seeds) - 0.5)
    ax.set_yticks(
        range(len(ARMS)), [ARMS_TEXT[k] for k in ARMS], color=INK, weight="bold"
    )
    ax.tick_params(axis="y", pad=14)
    bx.set_xlim(0, 122)
    for j, seed in enumerate(seeds):
        ax.text(
            j, -0.57, f"Seed {seed}", ha="center", va="bottom", size=10, color=MUTED
        )
    for i, arm in enumerate(ARMS):
        for j, seed in enumerate(seeds):
            ok, seconds, races = times[arm, seed]
            ax.fill_between(
                [j - 0.485, j + 0.485],
                i - 0.47,
                i + 0.47,
                color=PALE if ok else FAINT,
                lw=0,
            )
            ax.text(
                j,
                i - 0.125,
                f"{seconds:.1f} s" if ok else "Unreached",
                ha="center",
                va="center",
                size=12,
                weight="bold",
                color=TEAL if ok else MUTED,
            )
            ax.text(
                j,
                i + 0.165,
                f"{races:,} races" if ok else f"{seconds:.1f} s spent",
                ha="center",
                va="center",
                size=10,
                color=MUTED,
            )
        if i:
            bx.axhline(i - 0.5, color=GRID, lw=0.9)
        for d, offset, color in (("1", -0.188, TEAL), ("2", 0.188, BLUE)):
            _rate_bar(bx, i + offset, tests[arm, d], color, 0.29)
    for x, name, color in ((0, "Medium", TEAL), (36, "Hard", BLUE)):
        bx.text(
            x, -0.57, "■  " + name, color=color, va="bottom", weight="bold", size=10
        )
    bx.text(
        121,
        -0.57,
        f"{cfg['test_per_level']} seeds per level",
        ha="right",
        va="bottom",
        size=10,
        color=MUTED,
    )
    _note(
        fig,
        0.116,
        "Time includes sampling, cloning and model fitting when used. It excludes teacher development, validation and testing.",
    )
    _note(
        fig,
        0.054,
        "BC uses a frozen DDQN teacher. The test uses independent races at the full budget. White dots show individual runs.",
    )
    save(fig, dest, "efficiency")


def cost_data(cfg, rows, paired):
    """Active time once per run, paired win differences in percentage points."""
    data = indexed(
        [r for r in rows if r["stage"] == "final" and r["difficulty"] == "1"], "run"
    )
    durations = {}
    for arm in ARMS:
        final = [data[(f"{arm}-{s}",)] for s in cfg["seeds"]]
        duration = np.array(
            [
                [float(row[k]) for k in ("collect_s", "optimize_s", "total_s")]
                for row in final
            ]
        )
        if np.any(duration <= 0) or not np.allclose(
            duration[:, 0] + duration[:, 1], duration[:, 2], atol=0.00002, rtol=0
        ):
            raise ValueError("Time components do not sum to elapsed training time")
        durations[arm] = duration.mean(0)
    comparisons = indexed(
        [r for r in paired if r["metric"] == "win" and r["b"] == "ppo"],
        "stage",
        "difficulty",
        "a",
    )
    effects = {}
    for key, r in comparisons.items():
        v = np.array([float(r[k]) for k in ("difference", "low_95", "high_95")])
        if (
            not np.isfinite(v).all()
            or v[1] > v[2]
            or int(r["seed_pairs"]) != cfg["test_per_level"]
        ):
            raise ValueError("Invalid paired test estimate")
        effects[key] = 100 * v
    return durations, effects


def cost(root, dest):
    folder = root / "results/efficiency"
    cfg = load(root / "configs/imagination.json")
    duration, effects = cost_data(
        cfg, read(folder / "summary.csv"), read(folder / "paired.csv")
    )
    budget = cfg["epochs"] * cfg["races_per_epoch"]
    fig, (ax, bx, cx) = canvas(
        "What does each training method cost?",
        f"Time per {budget:,} training races   /   Test win-rate change vs PPO in percentage points   /   Means over three training seeds",
        cols=3,
        wh=(12.8, 5.7),
    )
    fig.subplots_adjust(left=0.157, top=0.704, bottom=0.213, wspace=0.21, right=0.967)
    for a in (ax, bx, cx):
        _strip(a)
        a.set_ylim(3.51, -0.56)
        for i in (0.5, 1.5, 2.5):
            a.axhline(i, color=GRID, lw=0.9)
    ax.set_yticks(
        range(len(ARMS)), [ARMS_TEXT[k] for k in ARMS], color=INK, weight="bold"
    )
    ax.tick_params(axis="y", pad=14)
    ax.set_title("Full training time", loc="left", pad=25)
    mx = max(x[2] for x in duration.values())
    ax.set_xlim(0, mx * 1.02)
    for i, arm in enumerate(ARMS):
        collect, update, total = duration[arm]
        ax.barh(i - 0.14, collect, color=MUTED, height=0.29)
        ax.barh(i - 0.14, update, color=AMBER, left=collect, height=0.29)
        ax.text(
            0,
            i + 0.19,
            f"{collect:.1f} + {update:.1f} s",
            va="center",
            size=10,
            color=MUTED,
        )
        ax.text(
            mx,
            i + 0.19,
            f"{total:.1f} s",
            ha="right",
            va="center",
            size=11,
            weight="bold",
        )
    for x, label, color in ((0, "Sampling", MUTED), (0.51, "Updates", AMBER)):
        ax.text(
            x,
            1.02,
            "■  " + label,
            transform=ax.transAxes,
            color=color,
            size=10,
            weight="bold",
        )
    limit = max(1, np.ceil(max(np.abs(v).max() for v in effects.values())))
    for a, stage, title in (
        (bx, "stop", "At the stopping point"),
        (cx, "final", "At full budget"),
    ):
        a.set_title(title, loc="left", pad=25)
        a.set_xlim(-1.1 * limit, 1.7 * limit)
        a.axvline(0, lw=1, color=GRID)
        for x, label, color in ((0, "Medium", TEAL), (0.51, "Hard", BLUE)):
            a.text(
                x,
                1.02,
                "●  " + label,
                transform=a.transAxes,
                color=color,
                size=10,
                weight="bold",
            )
        for i, arm in enumerate(ARMS):
            for d, dy, color in (("1", -0.17, TEAL), ("2", 0.17, BLUE)):
                m, lo, hi = (0.0, 0.0, 0.0) if arm == "ppo" else effects[stage, d, arm]
                y = i + dy
                a.plot([lo, hi], [y, y], color=color, lw=2.7, solid_capstyle="round")
                a.scatter(
                    [m], [y], s=57, facecolor=color, edgecolor="white", lw=0.8, zorder=3
                )
                a.text(
                    1.66 * limit,
                    y,
                    f"{m:+.1f}" if m else "0.0",
                    ha="right",
                    va="center",
                    size=10.5,
                    weight="bold",
                    color=color,
                )
    _note(
        fig,
        0.117,
        "The stopping analysis uses the second consecutive qualifying checkpoint, or the final policy if the run never qualifies.",
    )
    _note(
        fig,
        0.054,
        "Lines span paired 95% bootstrap intervals over test seeds. Positive values favor the indicated method over PPO.",
    )
    save(fig, dest, "cost")


def imagination(root, dest):
    """Evaluate the incoming batches only, before fitting to their transitions."""
    cfg = load(root / "configs/imagination.json")
    by_run = indexed(
        [
            r
            for r in read(root / "results/efficiency/updates.csv")
            if r["run"].startswith("world-")
        ],
        "run",
        "epoch",
    )
    batches = np.arange(cfg["epochs"])
    records = [
        [by_run[f"world-{s}", str(e + 1)] for e in batches] for s in cfg["seeds"]
    ]
    fig, axes = canvas(
        "Forecast errors on incoming races",
        f"World model only   /   Before fitting to each new batch of {cfg['races_per_epoch']} races   /   Lines average three runs. Bands span their range.",
        cols=3,
        wh=(12.8, 5.5),
    )
    fig.subplots_adjust(wspace=0.25, bottom=0.248, top=0.725, left=0.079)
    for a, key, title in zip(
        axes,
        ("speed", "state", "reward"),
        ("Forward speed  /  m/s", "Local state  /  scaled", "Step reward"),
        strict=True,
    ):
        a.set_title(title, loc="left")
        for t, color in ((1, TEAL), (3, BLUE)):

            def series(metric, step=t):
                values = np.array(
                    [[float(r[f"{metric}_mae_{step}"]) for r in run] for run in records]
                )
                if not np.isfinite(values).all() or np.min(values) < 0:
                    raise ValueError(f"Invalid error metric {metric}")
                return values

            y = series(key)
            a.fill_between(batches, y.min(0), y.max(0), color=color, alpha=0.10, lw=0)
            a.plot(
                batches, y.mean(0), color=color, lw=1.9, label=f"{0.3 * t:.1f} s ahead"
            )
            if key == "state":
                a.plot(batches, series("hold").mean(0), color=color, ls="--", lw=1.5)
        a.set_xlim(0, cfg["epochs"])
        a.set_ylim(bottom=0)
        a.set_xticks(np.linspace(0, cfg["epochs"], 5))
        a.tick_params(labelsize=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.089),
        ncol=2,
    )
    _note(
        fig,
        0.046,
        "Mean absolute error vs completed batches. Of the 48 local features, two copy the action directly. Dashed lines hold all 48 fixed.",
    )
    save(fig, dest, "imagination")


def branches(root, dest):
    where = root / "results/branches"
    cfg = load(where / "selection.json")
    plan = cfg["config"]
    values = read(where / "summary.csv") + read(where / "comparators.csv")
    stats = indexed(values, "step", "metric")
    states = int(values[0]["states"])
    n = len(cfg["seeds"])
    full = n * len(plan["decisions"]) * len(plan["levels"])
    excluded = len(load(where / "excluded.json"))
    if states + excluded != full or any(int(r["states"]) != states for r in values):
        raise ValueError("Inconsistent branch counts")
    steps = range(1, plan["horizon"] + 1)
    times = np.array([float(stats[str(t), "speed_mae"]["seconds"]) for t in steps])

    def series(key):
        rows = [stats[str(t), key] for t in steps]
        points = np.array(
            [[float(r[k]) for r in rows] for k in ("estimate", "low", "high")]
        )
        if not np.isfinite(points).all() or np.any(points[1] > points[2]):
            raise ValueError(f"Invalid interval for {key}")
        return points

    fig, (ax, bx, cx) = canvas(
        "Nine tactics from the same starting state",
        f"{states} starting states   /   {excluded} excluded   /   {states * plan['actions']:,} simulator branches   /   Whiskers show 95% bootstrap intervals over {n} engine seeds.",
        cols=3,
        wh=(12.8, 5.95),
    )
    fig.subplots_adjust(wspace=0.24, bottom=0.278, top=0.715, left=0.081)
    for a, title, lines in (
        (
            ax,
            "Speed error  /  m/s",
            [("speed_mae", "Model"), ("constant_speed_mae", "Hold speed")],
        ),
        (
            bx,
            "Tactic effect error",
            [("model_effect_mae", "Model"), ("blind_effect_mae", "Action blind")],
        ),
        (
            cx,
            "Measured gain by baseline",
            [("advantage_random", "Random"), ("advantage_fixed5", "Base attack*")],
        ),
    ):
        a.set_title(title, loc="left", pad=23)
        for i, (key, label) in enumerate(lines):
            mean, low, high = series(key)
            color = AMBER if i else TEAL
            x = times + (i - (len(lines) - 1) / 2) * 0.028
            a.vlines(x, low, high, color=color, lw=1.5)
            for y in (low, high):
                a.hlines(y, x - 0.018, x + 0.018, color=color, lw=1.5)
            a.plot(
                x,
                mean,
                lw=2,
                marker="o" if not i else "s",
                ms=6,
                ls="--" if i else "-",
                mec="white",
                mew=0.8,
                color=color,
                label=label,
            )
        a.set(xlim=(times[0] - 0.12, times[-1] + 0.12))
        a.set_xticks(times, [f"{t:.1f}s" for t in times])
        a.tick_params(labelsize=10)
        if a is cx:
            a.axhline(0, lw=1, color=INK)
        else:
            a.set_ylim(bottom=0)
        a.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1),
            fontsize=10,
            ncol=2,
            columnspacing=1.2,
            handletextpad=0.5,
            handlelength=1.6,
            borderaxespad=0,
            borderpad=0.28,
        )

    def final(key, digits=3):
        avg, lo, hi = series(key)[:, -1]
        return f"{avg:+.{digits}f}  [{lo:+.{digits}f}, {hi:+.{digits}f}]"

    _note(
        fig,
        0.167,
        "Errors are mean absolute differences. Tactic effects use returns centered within each state. Gain uses measured returns.",
    )
    _note(
        fig,
        0.105,
        f"At {times[-1]:.1f} s      Effect error, blind − model   {final('effect_gain')}       /       Gain over random   {final('advantage_random')}",
    )
    _note(
        fig,
        0.044,
        f"* Post hoc, same held tactics     Gain over base attack   {final('advantage_fixed5', 4)}       /       Gain over actor   {final('advantage_actor', 4)}",
    )
    save(fig, dest, "branches")


BUILDERS = {
    "sprint": (sprint, sprint_learning),
    "efficiency": (efficiency, cost, imagination),
    "branches": (branches,),
}


def build(root: Path, dest: Path, study: str | None = None) -> None:
    dest.mkdir(exist_ok=True, parents=True)
    for label in BUILDERS if study is None else [study]:
        for draw in BUILDERS[label]:
            draw(root, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("runs/figures"))
    parser.add_argument(
        "--study",
        choices=list(BUILDERS),
        help="Build only the figures for one complete study",
    )
    opts = parser.parse_args()
    build(opts.root, opts.dest, opts.study)

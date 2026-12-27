"""Small offline panels with known interactions, ties and distinct drawdowns."""

import json
from itertools import product

import numpy as np
import pytest
from PIL import Image

from scripts import guarded_analysis, pace_factors, tail_analysis
from scripts import mechanism_plot as plot
from scripts.analyze import read, write
from src.race import race_seed

SEEDS = [17, 37, 73]
EPOCHS = [1, 2, 4, 8]
PANEL = 8


def put(folder, **tables):
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(folder / f"{name}.csv", rows[::-1])


def screen(root):
    results = root / "results"
    updates = [
        {"epoch": e, "run": run, "state_mae_3": e / 100 if run == "world-37" else 0}
        for e, run in product(range(1, 34), ("world-37", "world-73"))
    ]
    put(results / "efficiency", updates=updates)
    greedy = [
        {
            "mode": "greedy",
            "difficulty": "both",
            "epoch": e,
            "races": 16,
            "wins": w,
            "decisions": 100,
            "lift": 0.02,
        }
        for e, w in zip(plot.EPOCHS, [7, 8, 2, 9, 12], strict=True)
    ]
    probes = [
        {
            "reference_epoch": 2,
            "epoch": e,
            "segment": "all",
            "decisions": 100,
            "lift": e / 100,
        }
        for e in plot.EPOCHS
    ]
    put(
        results / "world-failure",
        summary=[*greedy, dict(greedy[0], mode="sampled", wins=16)],
        counterfactual=[*probes, dict(probes[0], segment="straight", lift=1)],
    )
    swaps = {"original2": 7, "original8": 2, "line2-pace8": 3, "line8-pace2": 10}
    put(
        results / "pace-swap",
        swap=[
            {"method": m, "metric": "win", "starts": 16, "mean": w / 16}
            for m, w in swaps.items()
        ],
    )
    keys = list(product((1, 2), range(8)))
    rows = [
        dict(
            win=str(int(i < w)),
            finished=1,
            finish_s=40,
            **dict.fromkeys(pace_factors.COUNTS, 0),
        )
        for w in [2, 10, 6, 13, 1, 9, 5, 12]
        for i in range(16)
    ]
    put(results / "pace-factors", **pace_factors.report(keys, rows))


def studies(root):
    training = {"seeds": SEEDS, "checkpoints": EPOCHS, "screen_per_level": 8}
    panel = {"panel": PANEL, "resamples": 101, "bootstrap_seed": 12}
    tail = dict(
        **panel,
        variants={"full": 1, "quarter": 0.25, "zero": 0},
        switch_after=4,
        checkpoints=[8, 16],
    )
    guard = dict(
        **panel, variants=["vertices", "blend", "actor_only"], controls=["world", "ppo"]
    )
    (root / "configs").mkdir()
    for name, cfg in (("imagination", training), ("guarded", guard), ("tail", tail)):
        (root / f"configs/{name}.json").write_text(json.dumps(cfg))

    def races(arms, epochs, counts):
        for arm, j, i, d, s in product(
            arms, range(len(epochs)), range(3), (1, 2), range(PANEL)
        ):
            win = int(s < counts[arm][j][i])
            yield {
                "method": f"{arm}-{SEEDS[i]}-{epochs[j]:03d}",
                "seed": s,
                "engine_seed": race_seed(s),
                "difficulty": d,
                "win": win,
                "rank": 2 - win,
                "finish_s": 40,
                "finished": 1,
                "decisions": 1,
                "lifts": 0,
            }

    tail_counts = {
        "full": [[4, 2, 7]] * 2,
        "zero": [[5, 8, 4], [4, 2, 7]],
        "quarter": [[4, 2, 7], [3, 1, 5]],
    }
    rows = list(races(tail["variants"], tail["checkpoints"], tail_counts))
    put(root / "results/tail", **tail_analysis.tables(tail, SEEDS, rows))
    arms = guard["variants"] + guard["controls"]
    guarded_counts = {key: [[7, 1, 4], [6, 4, 4], [2, 2, 4], [4, 7, 4]] for key in arms}
    guarded_counts["blend"] = [[6, 3, 4], [3, 5, 4], [5, 4, 4], [6, 7, 4]]
    rows = list(races(arms, EPOCHS, guarded_counts))
    put(root / "results/guarded", **guarded_analysis.tables(guard, training, rows))


def test_screen_alignment_swaps_and_interaction_shares(tmp_path):
    screen(tmp_path)
    result = plot.screen_data(tmp_path)
    assert result.wins == [7, 8, 2, 9, 12]
    np.testing.assert_allclose(result.errors, [0.03, 0.05, 0.09, 0.17, 0.33])
    np.testing.assert_allclose(result.lift, [2, 4, 8, 16, 32])
    np.testing.assert_array_equal(result.swaps, [[7, 3], [10, 2]])
    # Gas and drift split their -1 win interaction. Nitro costs one win.
    np.testing.assert_allclose(
        result.effects[:, 0], np.array([7.5, 3.5, -1, 10]) * 100 / 16
    )


def test_planned_order_ties_and_drop_before_pooling(tmp_path):
    studies(tmp_path)
    tail = plot.tail_data(tmp_path / "results/tail", PANEL, SEEDS)
    assert [p.label for p in tail] == ["8", "8", "16", "16"]
    assert [p.weight for p in tail] == [0, 0.25, 0, 0.25]
    np.testing.assert_allclose(tail[0].by_seed, [12.5, 75, -37.5])
    assert tail[0].interval[0] == pytest.approx(100 * 4 / 24, abs=1e-5)
    np.testing.assert_array_equal(tail[1].interval, [0, 0, 0])
    guard = plot.guarded_data(tmp_path / "results/guarded", PANEL, SEEDS, EPOCHS)
    assert guard[0].interval[0] == pytest.approx(6.25)
    assert guard[-1].control == pytest.approx(7 / 24)
    np.testing.assert_allclose(guard[-1].by_seed, [-25, -12.5, 0])
    assert guard[-1].interval[0] == pytest.approx(-12.5)


@pytest.mark.parametrize(
    ("name", "change", "error"),
    [
        ("world-failure/counterfactual", {"reference_epoch": 8}, "screen"),
        ("pace-swap/swap", {"starts": 15}, "swap"),
        ("pace-factors/shapley", {"win_delta": 0.9}, "paired"),
        ("pace-factors/shapley", {"win_delta_low_95": "nan"}, "interval"),
    ],
)
def test_reject_stale_screen(tmp_path, name, change, error):
    screen(tmp_path)
    path = tmp_path / f"results/{name}.csv"
    rows = read(path)
    rows[-1].update(change)
    write(path, rows)
    with pytest.raises(ValueError, match=error):
        plot.screen_data(tmp_path)


def test_reject_stale_followups(tmp_path):
    studies(tmp_path)
    tail = tmp_path / "results/tail"
    rows = read(tail / "paired.csv")
    next(r for r in rows if r["primary"] == "1")["primary"] = 0
    write(tail / "paired.csv", rows)
    with pytest.raises(ValueError, match="tail"):
        plot.tail_data(tail, PANEL, SEEDS)
    guard = tmp_path / "results/guarded"
    rows = read(guard / "stability.csv")
    next(r for r in rows if r["arm"] == "blend")["max_drawdown"] = 1
    write(guard / "stability.csv", rows)
    with pytest.raises(ValueError, match="Stability"):
        plot.guarded_data(guard, PANEL, SEEDS, EPOCHS)


def test_percentile_interval_need_not_cover_drawdown_estimate():
    row = {"difference": 0, "low_95": -0.3, "high_95": -0.1}
    np.testing.assert_allclose(plot._interval(row, 0), [0, -30, -10])
    with pytest.raises(ValueError, match="interval"):
        plot._interval(dict(row, high_95=-0.4), 0)


@pytest.mark.parametrize("tied", [False, True])
def test_offline_figures(tmp_path, tied):
    screen(tmp_path)
    studies(tmp_path)
    if tied:
        # All point estimates and their limits coincide at zero.
        folder = tmp_path / "results/tail"
        rows = read(folder / "summary.csv")
        write(folder / "summary.csv", [dict(r, wins=0, win_rate=0) for r in rows])
        rows = read(folder / "paired.csv")
        write(
            folder / "paired.csv",
            [dict(r, difference=0, low_95=0, high_95=0) for r in rows],
        )
    dest = tmp_path / "media"
    plot.build(tmp_path, dest)
    for name in ("regression", "stability"):
        with Image.open(dest / f"{name}.png") as image:
            assert image.width >= 1900 and 1 < image.width / image.height < 2
            image.verify()

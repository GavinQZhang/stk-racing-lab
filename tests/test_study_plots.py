"""Figures must keep held-out outcomes and censored stopping times separate."""

import numpy as np
import pytest

from scripts.study_plots import ARMS, _rates_by_batch, cost_data, timing_data, win_rate


def timed_runs():
    cfg = {
        "seeds": [17, 37],
        "epochs": 4,
        "checkpoints": [1, 2, 4],
        "races_per_epoch": 24,
        "test_per_level": 10,
    }
    rows = []
    for arm in ARMS:
        for seed in cfg["seeds"]:
            for stage in ("stop", "final"):
                early = seed == 17 and stage == "stop"
                end = 2 if early else 4
                wins = 1 if early else seed // 10 + 2
                for d in ("1", "2"):
                    rows.append(
                        {
                            "run": f"{arm}-{seed}",
                            "difficulty": d,
                            "stage": stage,
                            "actor": f"{arm}-{seed}-{end:03d}",
                            "n": 10,
                            "wins": wins,
                            "win": wins / 10,
                            "confirmed": "2" if seed == 17 else "",
                            "batches": end,
                            "races": end * 24,
                            "collect_s": end * 7,
                            "optimize_s": end * 3,
                            "total_s": end * 10,
                        }
                    )
    return cfg, rows


def test_stopping_times_include_unconfirmed_runs_and_tests_use_final_only():
    cfg, rows = timed_runs()
    times, tests = timing_data(cfg, rows)
    assert times["ppo", 17] == (True, 20, 48)
    assert times["warm", 37] == (False, 40, 96)
    assert tests["world", "1"] == [30, 50]
    assert tests["world", "2"] == [30, 50]
    rows[0]["confirmed"] = rows[1]["confirmed"] = "1"
    with pytest.raises(ValueError, match="two saved"):
        timing_data(cfg, rows)


def test_summary_duplicate_inconsistent_or_missing_race_counts():
    cfg, rows = timed_runs()
    with pytest.raises(ValueError, match="Duplicate"):
        timing_data(cfg, rows + rows[:1])
    rows[-1]["n"] -= 1
    with pytest.raises(ValueError, match="Incomplete fixed-budget"):
        timing_data(cfg, rows)
    with pytest.raises(ValueError, match="Inconsistent"):
        win_rate(rows[-1])
    with pytest.raises(ValueError):
        win_rate({"n": 10, "wins": 5, "win": "nan"})


def test_full_budget_cost_and_paired_percentage_points():
    cfg, rows = timed_runs()
    pair = {
        "stage": "stop",
        "difficulty": "2",
        "a": "world",
        "b": "ppo",
        "metric": "win",
        "difference": -0.02,
        "low_95": -0.12,
        "high_95": 0.08,
        "seed_pairs": 10,
    }
    duration, effects = cost_data(cfg, rows, [pair])
    np.testing.assert_array_equal(duration["ppo"], [28, 12, 40])
    np.testing.assert_allclose(effects["stop", "2", "world"], [-2, -12, 8])
    with pytest.raises(ValueError, match="Invalid paired"):
        cost_data(cfg, rows, [dict(pair, seed_pairs=8)])
    rows[-2]["collect_s"] += 1
    with pytest.raises(ValueError, match="Time components"):
        cost_data(cfg, rows, [pair])


def test_learning_curve_uses_all_runs_in_requested_order():
    def aggregate(rows):
        return _rates_by_batch(
            rows, lambda r: (r["run"], r["epoch"]), ["b", "a"], [1, 2], 2
        )

    data = [
        {"run": name, "epoch": epoch, "win": win}
        for name in ("a", "b")
        for epoch in (2, 1)
        for win in (name == "a", epoch == 1)
    ]
    np.testing.assert_array_equal(aggregate(data), [[0.5, 0], [1, 0.5]])
    with pytest.raises(ValueError, match="bins"):
        aggregate(data[:-1])
    with pytest.raises(ValueError, match="bins"):
        aggregate([dict(row, run="c") if row["run"] == "a" else row for row in data])

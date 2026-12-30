"""Synthetic paired cup rows. No engine or driver archives are needed."""

import json

import numpy as np
import pytest

from scripts.cup_analysis import tables
from src.race import race_seed

WINNER = "winner.zip"
METHODS = ("safe", WINNER, "copy.zip")


def panel(seeds=(1, 2, 3, 4)):
    safe = [(1, 36, 3), (1, 36, 3), (2, 40, 1), (4, 38, 0)]
    chosen = [(1, 35.4, 3), (2, 36, 2), (1, 35.6, 3), (5, "", 1)]
    rows = []
    for method in METHODS:
        runs = safe if method == "safe" else chosen
        for seed, (rank, seconds, passes) in zip(seeds, runs, strict=True):
            rows.append(
                {
                    "method": method,
                    "seed": str(seed),
                    "engine_seed": str(race_seed(seed)),
                    "difficulty": "2",
                    "start": "4",
                    "finished": str(int(rank < 5)),
                    "truncated": str(int(rank == 5)),
                    "rank": str(rank),
                    "win": str(int(rank == 1)),
                    "finish_s": str(seconds),
                    "passes": str(passes),
                    "rescues": "2" if rank == 5 else "0",
                    "offroad": "0.08" if rank == 5 else "0",
                }
            )
    return rows


def test_wilson_limits_dnf_penalty_and_rescue_incidence():
    data = tables(panel(), WINNER, METHODS)
    assert [r["method"] for r in data["summary"]] == list(METHODS)
    assert data["summary"][1] == {
        "method": WINNER,
        "n": 4,
        "finishes": 3,
        "wins": 2,
        "win_rate": 0.5,
        "win_low_95": 0.150039,
        "win_high_95": 0.849961,
        "mean_rank": 2.25,
        "mean_s": 64.25,
        "mean_passes": 2.25,
        "any_pass_rate": 1.0,
        "three_pass_rate": 0.5,
        "rescue_rate": 0.25,
        "offroad": 0.02,
    }
    for table in data.values():
        assert all(type(v) in (int, float, str) for r in table for v in r.values())
    json.dumps(data, allow_nan=False)


def test_identical_driver_and_matched_bootstrap_agree_with_direct_draws():
    rows = tables(panel(), WINNER, METHODS)["paired"]
    assert len(rows) == 10
    assert [r["role"] for r in rows] == ["primary"] + ["descriptive"] * 9
    counts = ("both_win", "winner_only", "reference_only", "neither_win")
    assert [rows[0][k] for k in counts] == [1, 1, 1, 1]
    assert [rows[5][k] for k in counts] == [2, 0, 0, 2]
    for row in rows[5:]:
        assert row["difference"] == row["low_95"] == row["high_95"] == 0
    deltas = {
        "win": [0, -1, 1, 0],
        "rank": [0, 1, -1, 1],
        "finish_s": [-0.6, 0, -4.4, 112],
        "passes": [0, -1, 2, 1],
        "offroad": [0, 0, 0, 0.08],
    }
    draws = np.random.default_rng(70126).integers(4, size=(10_000, 4))
    for row in rows[:5]:
        assert (row["winner"], row["reference"], row["seed_pairs"]) == (
            WINNER,
            "safe",
            4,
        )
        effect = np.asarray(deltas[row["metric"]])
        lo, hi = np.quantile(effect[draws].mean(axis=1), [0.025, 0.975])
        assert row["difference"] == pytest.approx(effect.mean(), abs=1e-7)
        assert (row["low_95"], row["high_95"]) == pytest.approx((lo, hi), abs=1e-7)


@pytest.mark.parametrize(
    "field,value",
    [
        ("method", "safe"),
        ("seed", "4"),
        ("engine_seed", "0"),
        ("difficulty", "1"),
        ("start", "3"),
        ("finished", "0"),
        ("win", "0"),
        ("finish_s", "nan"),
        ("passes", "4"),
        ("offroad", "inf"),
        ("rescues", "-1"),
    ],
)
def test_reject_corrupted_pair(field, value):
    rows = panel()
    rows[4][field] = value
    with pytest.raises(ValueError):
        tables(rows, WINNER, METHODS)


def test_reject_missing_entries_duplicate_methods_or_engine_collisions():
    with pytest.raises(ValueError, match="Incomplete"):
        tables(panel()[:-1], WINNER, METHODS)
    with pytest.raises(ValueError, match="unique"):
        tables(panel(), WINNER, ("safe", WINNER, WINNER))
    with pytest.raises(ValueError, match="qualified"):
        tables(panel(), "safe", METHODS)
    assert race_seed(329) == race_seed(505)
    with pytest.raises(ValueError, match="identity"):
        tables(panel((1, 2, 329, 505)), WINNER, METHODS)


def test_win_transition_direction_and_extreme_wilson_limits():
    rows = panel()
    for row in rows[:4]:
        row.update(win="0", rank="2")
    for row in rows[4:8]:
        row.update(win="1", rank="1", finished="1", truncated="0", finish_s="37.0")
    data = tables(rows, WINNER, METHODS)
    safe, winner, _ = data["summary"]
    assert safe["win_low_95"] == 0 < safe["win_high_95"]
    assert winner["win_low_95"] < 1 == winner["win_high_95"]
    contrast = data["paired"][0]
    assert contrast["winner_only"] == 4 and contrast["reference_only"] == 0
    assert contrast["low_95"] == contrast["difference"] == contrast["high_95"] == 1

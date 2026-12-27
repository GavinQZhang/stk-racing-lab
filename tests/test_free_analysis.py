"""Offline fixtures for the learned-line tables and held-out comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import free_analysis as analysis
from scripts.analyze import NAMES, write
from scripts.free_plot import build
from src.free_line import DIM, ablate
from src.race import race_seed


def panel():
    cfg = {"arms": ["race", "win"], "seeds": [17, 37, 73]}
    seeds = list(range(8))
    members = {
        f"{arm}-{s}": [f"{arm}-{s}-032"] for s in cfg["seeds"] for arm in cfg["arms"]
    }
    for arm in cfg["arms"]:
        members[arm + "-mean"] = [f"{arm}-{s}-032" for s in cfg["seeds"]]
    frozen = {
        "split": {"test": seeds},
        "members": members,
        "winners": {"race": "race-mean", "win": "win-17", "overall": "race-mean"},
    }
    # A rejected checkpoint wins more test races. It must stay rejected.
    wins = {
        "race-mean": range(7),
        "win-17": range(3),
        "win-mean": seeds,
        "race-73": [4],
        "safe": [6],
        "ablated": [0, 7],
        "context": [1, 7],
    }
    rows = []
    for name in [*members, *analysis.free_eval.BASELINES, "ablated"]:
        for seed in seeds:
            win = seed in wins.get(name, [])
            finished = name != "ai" and (name, seed) not in {
                ("race-mean", 7),
                ("safe", 0),
                ("race-17", 6),
            }
            rows.append(
                {
                    "method": name,
                    "seed": seed,
                    "engine_seed": race_seed(seed),
                    "win": int(win),
                    "rank": 1 if win else 2 if finished else 5,
                    "finished": int(finished),
                    "finish_s": 40 + seed + int(name == "safe") if finished else "",
                    "passes": 0,
                    "late_passes": 0,
                    "offroad": 0,
                    "rescues": 0,
                }
            )
    rng = np.random.default_rng(42)
    rng.shuffle(rows)
    lines = {m: rng.uniform(-2, 2, DIM) for m in members if not m.endswith("-mean")}
    for arm in cfg["arms"]:
        lines[arm + "-mean"] = np.mean([lines[f"{arm}-{s}"] for s in cfg["seeds"]], 0)
    return cfg, frozen, rows, lines


def test_exact_area_and_squared_error():
    plateau, full = analysis.corner("zero", np.zeros(DIM))
    assert plateau["manual_m"] == plateau["rmse_m"] == 1.65
    assert plateau["difference_m"] == -1.65
    assert full["manual_m"] == round(1.65 * (24 + 53 / 2) / 77, 6)
    assert (
        full["safe_rmse_m"]
        == full["rmse_m"]
        == round(1.65 * np.sqrt((24 + 53 / 3) / 77), 6)
    )
    # Triangular peak at 320, including unequal partial segments on both sides.
    line = np.zeros(DIM)
    line[16] = 2
    plateau, full = analysis.corner("peak", line)
    assert plateau["mean_m"] == round((6 * 1.7 + 18 * 1.1) / 24, 6)
    assert full["mean_m"] == round(40 / 77, 6)
    left, _ = analysis.corner("left", -line)
    assert left["mean_m"] == -plateau["mean_m"] and left["rmse_m"] > left["safe_rmse_m"]
    # Resetting the four knots still leaves the ramp to the knot at 380 m.
    plateau, full = analysis.corner("ablated", ablate(np.ones(DIM)))
    assert plateau["mean_m"] == 0
    assert full["mean_m"] == round(17 * 0.85 / (2 * 77), 6)


def test_frozen_contrasts_and_scenario_weighting():
    cfg, frozen, rows, lines = panel()
    result = analysis.tables(cfg, frozen, rows, lines)
    stats = {row["method"]: row for row in result["summary"]}
    assert len(stats) == 14
    assert [m for m, r in stats.items() if r["overall"]] == ["race-mean"]
    assert stats["race-mean"]["win"] == 7 / 8
    assert stats["win-mean"]["win"] == 1
    assert stats["ai"]["finish_s"] == ""
    assert len(result["paired"]) == 8 * len(NAMES)
    primary, ablated, context = result["paired"][:3]
    assert (primary["a"], primary["b"], primary["role"]) == (
        "race-mean",
        "safe",
        "primary",
    )
    assert (ablated["b"], context["b"]) == ("ablated", "context")
    assert ablated["role"] == context["role"] == "secondary"
    assert primary["difference"] == 0.75 and primary["mcnemar_p"] == 0.03125
    assert primary["low_95"] > 0 and primary["high_95"] == 1
    assert ablated["b_only"] == 1
    pairs = {(r["a"], r["b"], r["metric"]): r for r in result["paired"]}
    assert pairs["win-17", "race-mean", "win"]["difference"] == -0.5
    pooled = pairs["win-pooled", "race-pooled", "win"]
    assert pooled["difference"] == round(2 / 24, 6)
    assert pooled["seed_pairs"] == 8 and pooled["mcnemar_p"] == ""
    assert pairs["win-pooled", "race-pooled", "finish_s"]["seed_pairs"] == 7
    elapsed = pairs["race-mean", "safe", "finish_s"]
    assert elapsed["seed_pairs"] == 6 and elapsed["difference"] == -1
    assert pairs["race-mean", "ai", "finish_s"]["seed_pairs"] == 0
    assert len(result["corner"]) == 18 and len(result["profiles"]) == 9 * DIM
    offsets = [r["residual_m"] for r in result["profiles"] if r["method"] == "ablated"]
    np.testing.assert_array_equal(offsets, ablate(lines["race-mean"]))


def test_complete_matched_panel_required():
    cfg, frozen, rows, lines = panel()
    bad_engine = [{**rows[0], "engine_seed": -1}, *rows[1:]]
    for bad in (rows[1:], [*rows, rows[0]], [rows[1], *rows[1:]], bad_engine):
        with pytest.raises(ValueError, match="engine seed"):
            analysis.tables(cfg, frozen, bad, lines)


def test_rebuild_and_plot(tmp_path, monkeypatch):
    _, frozen, rows, lines = panel()
    folder = tmp_path / "results/free"
    folder.mkdir(parents=True)
    (folder / "frozen.json").write_text(json.dumps(frozen))
    write(folder / "test.csv", rows)
    np.savez(folder / "lines.npz", **{m + "-032": x for m, x in lines.items()})
    monkeypatch.setattr(analysis.free_eval, "verify", lambda *_: frozen)
    analysis.report(Path("."), folder)
    write(folder / "test.csv", rows[::-1])
    analysis.verify(Path("."), folder)
    build(tmp_path, tmp_path / "media")
    with Image.open(tmp_path / "media/free-line.png") as image:
        assert image.width >= 1900 and image.height >= 900
        image.verify()
    # An alternate output folder leaves the original tables intact.
    alternate = tmp_path / "copy"
    analysis.report(Path("."), folder, alternate)
    (folder / "corner.csv").write_text("changed\n")
    analysis.verify(Path("."), folder, alternate)
    with pytest.raises(ValueError, match="corner.csv"):
        analysis.verify(Path("."), folder)

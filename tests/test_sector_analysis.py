"""Synthetic matched panels exercise the offline analysis without an engine."""

from pathlib import Path

import numpy as np
import pytest

from scripts import sector_analysis as analysis
from scripts.analyze import NAMES, write
from src.race import race_seed


def panel():
    cfg = {"seeds": [17, 37, 73], "modes": ["context", "static"]}
    seeds = list(range(8))
    members = {
        f"{mode}-{s}": [] for mode in cfg["modes"] for s in [*cfg["seeds"], "vote"]
    }
    frozen = {
        "split": {"test": seeds},
        "members": members,
        "winners": {
            "context": "context-17",
            "static": "static-vote",
            "overall": "static-vote",
        },
    }
    # The context vote wins more test races than the frozen primary entry.
    wins = {
        "context-17": range(7),
        "safe": [6],
        "static-vote": [0, 7],
        "context-vote": seeds,
    }
    rows = []
    for name in [*members, *analysis.sector_eval.BASELINES]:
        for s in seeds:
            win = s in wins.get(name, [])
            finished = name != "ai" and (name, s) not in {
                ("context-17", 7),
                ("safe", 0),
            }
            trace = "02" if name in members else "00" if name in ("arc", "safe") else ""
            rows.append(
                {
                    "method": name,
                    "seed": s,
                    "engine_seed": race_seed(s),
                    "win": int(win),
                    "rank": 1 if win else 2 if finished else 5,
                    "finished": int(finished),
                    "finish_s": 40 + s + int(name == "safe") if finished else "",
                    "passes": 0,
                    "late_passes": 0,
                    "offroad": 0,
                    "rescues": 0,
                    "options": trace if finished else trace[:1],
                }
            )
    np.random.default_rng(7).shuffle(rows)
    return cfg, frozen, rows


def test_two_sided_mcnemar():
    assert analysis.mcnemar(0, 0) == analysis.mcnemar(4, 4) == 1
    assert analysis.mcnemar(9, 1) == analysis.mcnemar(1, 9) == 22 / 1024
    assert analysis.mcnemar(1000, 0) == 2.0**-999


def test_matched_frozen_contrasts_and_denominators():
    tables = analysis.tables(*panel())
    summary = {row["method"]: row for row in tables["summary"]}
    assert len(summary) == 15 and len(tables["paired"]) == 105 * len(NAMES)
    a, b = tables["paired"][:2]
    assert (a["role"], a["a"], a["b"]) == ("primary", "context-17", "safe")
    assert (b["role"], b["a"], b["b"]) == ("secondary", "context-17", "static-vote")
    assert [a[k] for k in ("both_win", "a_only", "b_only", "neither_win")] == [
        1,
        6,
        0,
        1,
    ]
    assert a["mcnemar_p"] == 0.03125 and a["difference"] == 0.75
    assert 0 < a["low_95"] < 0.75 and a["high_95"] == 1
    assert b["b_only"] == 1 and b["difference"] == 5 / 8
    assert len(tables["gains"]) == 16
    assert sum(r["outcome"] == "b_only" for r in tables["gains"]) == 1
    assert sum(r["difference"] for r in tables["gains"] if r["role"] == "primary") == 6

    contrasts = {(row["a"], row["b"], row["metric"]): row for row in tables["paired"]}
    avg = summary["context-mean"]
    assert (avg["n"], avg["paired_seeds"], avg["wins"]) == (24, 8, 7)
    assert avg["win"] == round(7 / 24, 6) and avg["win_sd"] > 0
    macro = contrasts["context-mean", "static-mean", "win"]
    assert macro["seed_pairs"] == 8 and macro["difference"] == avg["win"]
    assert macro["mcnemar_p"] == macro["a_only"] == ""
    elapsed = contrasts["context-17", "safe", "finish_s"]
    assert elapsed["seed_pairs"] == 6
    assert elapsed["difference"] == elapsed["low_95"] == elapsed["high_95"] == -1
    assert summary["ai"]["finish_s"] == ""
    assert contrasts["context-17", "ai", "finish_s"]["seed_pairs"] == 0
    options = {
        (o["gate"], o["option"]): o
        for o in tables["options"]
        if o["method"] == "context-17"
    }
    assert options["all", 2]["decisions"] == 15
    assert options[2, 2]["count"] == 7 and options[2, 2]["frequency"] == 1
    assert options[3, 0]["frequency"] == ""


def test_exact_panel_required():
    cfg, frozen, rows = panel()
    mismatch = [dict(rows[0], seed=99), *rows[1:]]
    for bad in (rows[1:], [*rows, rows[0]], [*rows[1:], rows[1]], mismatch):
        with pytest.raises(ValueError, match="engine seed"):
            analysis.tables(cfg, frozen, bad)


def test_byte_rebuild_ignores_row_order_but_detects_table_edits(tmp_path, monkeypatch):
    _, frozen, rows = panel()
    monkeypatch.setattr(analysis.sector_eval, "verify", lambda *_: frozen)
    monkeypatch.setattr(analysis, "BOOTSTRAPS", 100)
    dst = tmp_path / "tables"
    write(tmp_path / "test.csv", rows)
    analysis.report(Path("."), tmp_path, dst)
    write(tmp_path / "test.csv", rows[::-1])
    analysis.verify(Path("."), tmp_path, dst)
    (dst / "options.csv").write_text("wrong\n")
    with pytest.raises(ValueError, match="options.csv"):
        analysis.verify(Path("."), tmp_path, dst)

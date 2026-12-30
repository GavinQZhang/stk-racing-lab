"""Synthetic complete grids for the held-action follow-through."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import scripts
from scripts import held_analysis as study
from src.race import race_seed


def grid():
    # Exactly four jointly behind and two reversals on level 1. None on level 2.
    short = [-1, -1, -1e-6, -1, -1, 1, -1, -1]
    early = [-1, -1, -1, -0.5, 1, -1, -1, -1]
    late = [1, 0.5, 1, 1, 1, 1, 1, 0]
    rows = []
    for d in (1, 2):
        for i in range(8):
            seed = i // 2 + 1
            for a in range(9):
                win = (
                    (a == 3 and i % 4 in (0, 2))
                    or (a == 4 and i % 4 in (1, 2))
                    or a == 8
                )
                rows.append(
                    {
                        "seed": seed,
                        "engine_seed": race_seed(seed),
                        "difficulty": d,
                        "prefix": 10 + i % 2,
                        "action": a,
                        "greedy": 4,
                        "digest": "prefix",
                        "metres_4": 100 + (early[i] if a == 3 else 0),
                        "metres_10": 150 + (late[i] if a == 3 else 0),
                        "return_4": 2
                        if a in (6, 8)
                        else short[i]
                        if a == 3 and d == 1
                        else 0,
                        "tail_return": a - 5,
                        "win": int(win),
                        "rank": 1 if win else 4,
                    }
                )
    predicted = np.zeros((16, 9))
    predicted[:, 2] = 0.2
    predicted[:, 7] = 0.200000001
    predicted[1, 7] = 0.2
    return rows, predicted


def test_thresholds_pooled_and_conditional_denominators():
    result = study.tables(*grid())
    rates = {(r["difficulty"], r["group"], r["event"]): r for r in result["reversal"]}
    assert len(rates) == 45
    assert [i for i, r in enumerate(result["contexts"]) if r["behind"]] == [0, 1, 6, 7]
    assert [i for i, r in enumerate(result["contexts"]) if r["reversal"]] == [0, 6]
    for key, count, n in [
        (("pooled", "all", "behind"), 4, 16),
        (("pooled", "all", "reversal"), 2, 16),
        ((1, "all", "reversal"), 2, 8),
        ((1, "behind", "reversal"), 2, 4),
        ((1, "reversal", "lift_only"), 1, 2),
        ((1, "reversal", "both"), 1, 2),
        ((2, "all", "reversal"), 0, 8),
    ]:
        r = rates[key]
        assert (r["count"], r["denominator"], r["rate"]) == (count, n, count / n)
    for kind in ["lift_only", "cruise_only", "both", "neither"]:
        assert rates["pooled", "all", kind]["count"] == 4
        empty = rates[2, "reversal", kind]
        assert empty["count"] == empty["denominator"] == empty["valid_draws"] == 0
        assert empty["rate"] == empty["low_95"] == empty["high_95"] == ""


def test_ties_and_gain_directions():
    result = study.tables(*grid())
    first, second = result["contexts"][:2]
    assert (first["model"], first["rounded_model"], first["model_top_count"]) == (
        7,
        2,
        1,
    )
    assert (second["model"], second["model_top_count"]) == (2, 2)
    assert first["measured_top"] == "6 8" and first["measured_top_count"] == 2
    rows = {
        (r["method"], r["reference"], r["metric"]): r
        for r in result["gains"]
        if r["difficulty"] == "pooled"
    }
    assert len(rows) == 24
    for metric, mean in [
        ("return_4", 2),
        ("tail_return", 2),
        ("win", 0.5),
        ("rank", 2.5),
    ]:
        assert rows["measured_top", "uniform", metric]["mean"] == mean
    assert rows["model", "fixed5", "tail_return"]["gain"] == (15 * 2 - 3) / 16
    assert rows["model", "actor", "rank"]["gain"] == -1.5
    assert rows["model", "actor", "win"]["gain"] == -0.5
    assert rows["fixed5", "uniform", "tail_return"]["gain"] == 1


def test_whole_engine_resampling_including_empty_draws():
    rows, pred = grid()
    result = study.tables(rows, pred)
    identity = np.array([r["engine_seed"] for r in result["contexts"]])
    engines = np.unique(identity)
    draws = np.random.default_rng(3112).integers(4, size=(10000, 4))
    indices = np.stack([np.flatnonzero(identity == e) for e in engines])[draws]
    behind = np.isin(indices, [0, 1, 6, 7]).sum((1, 2))
    reversal = np.isin(indices, [0, 6]).sum((1, 2))
    valid = behind > 0
    cell = next(
        r
        for r in result["reversal"]
        if (r["difficulty"], r["group"], r["event"]) == ("pooled", "behind", "reversal")
    )
    assert 0 < cell["valid_draws"] == valid.sum() < 10000
    assert cell["low_95"] == cell["high_95"] == 0.5
    assert np.all(reversal[valid] / behind[valid] == 0.5)
    delta = np.where(indices == 1, -3, 2).mean((1, 2))
    cell = next(
        r
        for r in result["gains"]
        if (r["difficulty"], r["method"], r["reference"], r["metric"])
        == ("pooled", "model", "fixed5", "tail_return")
    )
    assert [cell["low_95"], cell["high_95"]] == list(
        np.quantile(delta, [0.025, 0.975]).round(7)
    )


def test_one_eligible_engine_keeps_counts_without_confidence_interval():
    data = list(
        study.rates(
            np.array([1, 2]),
            np.array([True, False]),
            np.array([True, False]),
            np.array(["both", "neither"]),
        )
    )
    r = next(r for r in data if r["group"] == "behind" and r["event"] == "reversal")
    assert r["rate"] == 1 and r["low_95"] == r["high_95"] == ""


@pytest.mark.parametrize(
    "changed",
    ["short", "duplicate", "nonfinite", "missing", "action", "forecast", "winner"],
)
def test_invalid_grids(changed):
    rows, pred = grid()
    if changed == "short":
        rows.pop()
    if changed == "duplicate":
        rows[:9] = rows[9:18]
    if changed == "nonfinite":
        rows[2]["metres_10"] = np.nan
    if changed == "missing":
        rows, pred = rows[9:], pred[1:]
    if changed == "action":
        rows[1]["action"] = 3
    if changed == "forecast":
        pred[0, 0] = np.inf
    if changed == "winner":
        rows[0]["rank"] = 1
    with pytest.raises(ValueError):
        study.tables(rows, pred)


def test_unrounded_horizon_and_locked_outputs(monkeypatch):
    rows, pred = grid()
    real = np.zeros((len(rows), 4), dtype=np.float32)
    real[:, 0] = [r["return_4"] for r in rows]
    model = np.zeros_like(real, dtype=float)
    model[:, 0] = pred.ravel()
    model[:, 1] = 0.125
    for r, v in zip(rows, real[:, 0], strict=True):
        r["return_4"] = float(v)
    published = [
        {
            **r,
            "engine_4": round(r["return_4"], 7),
            "model_4": round(float(v) + 0.0625, 7),
        }
        for r, v in zip(rows, pred.ravel(), strict=True)
    ]
    raw = {"states": np.zeros((len(rows), 5, 92)), "rewards": real}
    controls = [
        {
            "step": 4,
            "metric": "advantage_" + name,
            "states": 16,
            "estimate": 0,
            "low": 0,
            "high": 0,
        }
        for name in ("actor", "fixed5")
    ]
    expected = study.tables(rows, pred)["gains"][0]
    uniform = {
        "step": 4,
        "metric": "advantage_random",
        "states": 16,
        "estimate": expected["gain"],
        "low": expected["low_95"],
        "high": expected["high_95"],
    }
    files = {
        "prefixes.csv": rows,
        "forecasts.csv": published,
        "comparators.csv": controls,
        "summary.csv": [uniform],
    }
    monkeypatch.setattr(
        scripts, "held_finish", SimpleNamespace(verify=lambda *_: rows), raising=False
    )
    monkeypatch.setattr(
        study,
        "load",
        lambda _: {"gamma": 0.5, "actor": "frozen", "dynamics_sha256": "hash"},
    )
    monkeypatch.setattr(study, "sha256", lambda _: "hash")
    monkeypatch.setattr(study, "read", lambda path: files[path.name])
    monkeypatch.setattr(np, "load", lambda *_, **__: nullcontext(raw))
    monkeypatch.setattr(study.branches, "load_model", lambda *_: None)
    monkeypatch.setattr(study.branches, "predict", lambda *_: (None, model))
    stored = {}
    monkeypatch.setattr(
        Path, "write_bytes", lambda path, data: stored.__setitem__(path, data)
    )
    monkeypatch.setattr(Path, "read_bytes", lambda path: stored[path])
    root = Path("example")
    report = study.report(root, root)
    assert report["contexts"][0]["model"] == 7
    assert study.verify(root, root) == report
    for file in list(stored):
        original = stored[file]
        stored[file] = b"tampered"
        with pytest.raises(ValueError, match=file.name):
            study.verify(root, root)
        assert stored[file] == b"tampered"
        stored[file] = original
    controls[0]["estimate"] = 1
    with pytest.raises(ValueError, match="comparison"):
        study.verify(root, root)
    real[0, 1] = 0.01
    with pytest.raises(ValueError, match="rewards"):
        study.verify(root, root)

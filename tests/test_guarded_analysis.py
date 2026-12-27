"""Offline checks of the fixed-checkpoint, paired engine study."""

import json
from itertools import product

import numpy as np
import pytest

from scripts import guarded_analysis as analysis
from src.race import race_seed

CFG = {
    "variants": ["vertices", "blend", "actor_only"],
    "controls": ["world", "ppo"],
    "panel": 8,
    "resamples": 201,
    "bootstrap_seed": 20261227,
}
TRAINING = {"seeds": [17, 37, 73], "checkpoints": [1, 2, 4, 8]}
BLEND = np.array([[6, 2, 7, 3], [1, 7, 2, 8], [4, 4, 4, 4]])
WORLD = np.full_like(BLEND, 3)


def panel(seeds=range(8)):
    seeds = sorted(seeds, key=race_seed)
    rows = []
    for arm in CFG["variants"] + CFG["controls"]:
        counts = BLEND if arm == "blend" else WORLD
        for (i, j), d, k in product(np.ndindex(counts.shape), (1, 2), range(8)):
            epoch, init = TRAINING["checkpoints"][j], TRAINING["seeds"][i]
            win = (k + d - 1) % 8 < counts[i, j]
            done = win or (d, k) != (2, 6)
            rows.append(
                {
                    "method": f"{arm}-{init}-{epoch:03d}",
                    "seed": seeds[k],
                    "engine_seed": race_seed(seeds[k]),
                    "difficulty": d,
                    "win": int(win),
                    "finished": int(done),
                    "finish_s": 50 if done else "",
                    "rank": 1 if win else 2 if done else 5,
                }
            )
    return rows


def test_timeout_pooling_and_drawdown():
    result = analysis.tables(CFG, TRAINING, panel())
    stats = {
        (r["arm"], r["init"], r["epoch"], r["difficulty"]): r for r in result["summary"]
    }
    assert len(stats) == 5 * 4 * 4 * 3
    first = stats["blend", 17, 1, "pooled"]
    assert (first["starts"], first["completed"], first["wins"]) == (16, 15, 12)
    assert first["finish_s"] == (15 * 50 + 150) / 16
    assert first["rank"] == (12 + 3 * 2 + 5) / 16
    assert stats["blend", 17, 1, 1]["completed"] == 8
    assert stats["blend", "pooled", 1, "pooled"]["win_rate"] == round(22 / 48, 6)
    runs = [r for r in result["stability"] if r["arm"] == "blend"]
    # Two equal drawdowns for seed 17. Keep the earlier trough.
    assert [(r["peak_epoch"], r["trough_epoch"]) for r in runs] == [
        (1, 2),
        (2, 4),
        ("", ""),
    ]
    assert [r["min_epoch"] for r in runs] == [2, 1, 1]
    assert runs[0]["mean_win_rate"] == 18 / 32
    assert runs[1]["max_drawdown"] == 5 / 8
    assert runs[1]["final_win_rate"] == 1


def score(counts, indices):
    # Independently repeat whole engines, then enumerate all peak-trough pairs.
    starts = np.concatenate((indices, (indices + 1) % 8))
    curves = (starts < counts[..., None]).mean(-1)
    return np.mean(
        [
            [x.mean(), x[-1], min(x), max(max(x[: t + 1]) - y for t, y in enumerate(x))]
            for x in curves
        ],
        axis=0,
    )


def test_bootstrap_recomputes_each_run():
    pairs = analysis.tables(CFG, TRAINING, panel())["paired"]
    assert len(pairs) == 20
    assert [r for r in pairs if r["role"] == "primary"] == [pairs[0]]
    assert (pairs[0]["a"], pairs[0]["b"], pairs[0]["metric"]) == (
        "blend",
        "world",
        "mean_win_rate",
    )
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    deltas = []
    for weights in rng.multinomial(8, [1 / 8] * 8, size=CFG["resamples"]):
        sample = np.repeat(np.arange(8), weights)
        deltas.append(score(BLEND, sample) - score(WORLD, sample))
    assert pairs[2]["a_value"] == round(7 / 24, 6)
    assert pairs[3]["difference"] == 9 / 24
    expected = np.quantile(deltas, [0.025, 0.975], axis=0)
    for i, row in enumerate(pairs[:4]):
        assert row["seed_pairs"] == 8
        assert row["low_95"] == round(expected[0, i], 6)
        assert row["high_95"] == round(expected[1, i], 6)
    for row in pairs[-4:]:
        assert row["low_95"] == row["difference"] == row["high_95"] == 0


def test_incomplete_or_unpaired_panel():
    rows = panel()
    for bad in (
        rows[1:],
        [rows[1], *rows[1:]],
        [{**rows[0], "engine_seed": -1}, *rows[1:]],
    ):
        with pytest.raises(ValueError, match="engine seed"):
            analysis.tables(CFG, TRAINING, bad)
    with pytest.raises(ValueError, match="increasing"):
        analysis.tables(CFG, {**TRAINING, "checkpoints": [1, 4, 2, 8]}, rows)


def test_distinct_wrapper_seeds_can_share_an_engine():
    assert race_seed(329) == race_seed(505)
    rows = panel([*range(6), 329, 505])
    with pytest.raises(ValueError, match="engine seed"):
        analysis.tables(CFG, TRAINING, rows)


def test_locked_rebuild(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "guarded.json").write_text(json.dumps(CFG))
    (configs / "imagination.json").write_text(json.dumps(TRAINING))
    rows = [{k: str(v) for k, v in r.items()} for r in panel()]
    monkeypatch.setattr(analysis.guarded_eval, "verify", lambda *_: rows)
    source, dest = tmp_path / "raw", tmp_path / "tables"
    analysis.report(tmp_path, source, dest)
    assert not source.exists()
    rows.reverse()
    analysis.verify(tmp_path, source, dest)
    altered = dest / "stability.csv"
    altered.write_text("tampered")
    with pytest.raises(ValueError, match="stability.csv"):
        analysis.verify(tmp_path, source, dest)
    assert altered.read_text() == "tampered"

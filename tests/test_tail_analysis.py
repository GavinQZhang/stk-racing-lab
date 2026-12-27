from itertools import product

import pytest

from scripts.tail_analysis import score, tables
from src.race import race_seed


def sample():
    cfg = {
        "variants": {"full": 1, "quarter": 0.25, "zero": 0},
        "switch_after": 4,
        "panel": 3,
        "checkpoints": [4, 8],
        "bootstrap_seed": 42,
        "resamples": 100,
    }
    inits = [17, 37, 73]
    rows = []
    for e, arm, i, d, s in product(
        [4, 8], cfg["variants"], inits, (1, 2), [42, 43, 44]
    ):
        if e == 4 and arm != "full":
            continue
        win = int(arm == "zero" or (arm == "quarter" and d == 1))
        rows.append(
            {
                "method": f"{arm}-{i}-{e:03d}",
                "difficulty": d,
                "seed": s,
                "engine_seed": race_seed(s),
                "lifts": 1,
                "decisions": d,
                "win": win,
                "finished": 1,
                "rank": 2 - win,
                "finish_s": 36 + d,
            }
        )
    return cfg, inits, rows


def test_equal_weighting_and_cluster_alignment():
    cfg, inits, rows = sample()
    t = tables(cfg, inits, list(reversed(rows)))
    assert tables(cfg, inits, rows) == t
    assert len(t["summary"]) == 48
    assert len(t["paired"]) == 40
    assert sum(r["primary"] for r in t["paired"]) == 1
    for r in t["summary"]:
        if r["difficulty"] == "pooled":
            assert r["lift_fraction"] == 0.75
    for r in t["paired"]:
        if r["metric"] == "win_rate":
            assert (
                r["low_95"]
                == r["high_95"]
                == r["difference"]
                == (0.5 if r["a"] == "quarter" else 1.0)
            )


def test_timeout_and_corruptions():
    cfg, inits, rows = sample()
    assert score(dict(rows[0], finished=0, finish_s=""))[1:] == [150.0, 1.0, 5, 0]
    for sample_rows in (
        rows[:-1],
        rows + rows[:1],
        [dict(rows[0], lifts=10), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            tables(cfg, inits, sample_rows)

"""Offline fixtures for the frozen sector figure. No game or trained actors."""

import json

import numpy as np
import pytest
from PIL import Image

from scripts.analyze import write
from scripts.sector_analysis import options
from scripts.sector_plot import build, contrasts, shares

CONTEXT = "context-vote"
STATIC = "static-73"
PANEL = (CONTEXT, STATIC, 5)


def outcomes():
    # A discarded candidate scores higher on the test. Keep the frozen selection.
    wins = {
        "context-17": 5,
        CONTEXT: 3,
        "safe": 2,
        STATIC: 4,
        "arc": 3,
        "specialist": 2,
        "sprint-rule": 1,
        "ai": 0,
    }
    summary = [
        {"method": name, "n": 5, "difficulty": 2, "wins": count, "win": count / 5}
        for name, count in wins.items()
    ]
    paired = []
    for other, count in wins.items():
        if other == CONTEXT:
            continue
        delta = (wins[CONTEXT] - count) / 5
        paired.append(
            {
                "a": CONTEXT,
                "b": other,
                "seed_pairs": 5,
                "metric": "win",
                "role": {"safe": "primary", STATIC: "secondary"}.get(
                    other, "exploratory"
                ),
                "difference": delta,
                "low_95": delta - 0.4,
                "high_95": delta + 0.4,
            }
        )
    return summary[::-1], paired[::-1]


def choices():
    return [
        row
        for name, traces in (
            (CONTEXT, ["02", "11", "21", "0", ""]),
            (STATIC, ["01", "01", "01", "01", "0"]),
        )
        for row in options(name, [{"options": t} for t in traces])
    ][::-1]


def test_frozen_policy_on_left_and_differences_in_percentage_points():
    summary, paired = outcomes()
    paired.append(dict(paired[0], metric="finish_s", difference=1.2))
    base, points = contrasts(summary, paired, *PANEL)
    assert base == 60
    assert [p[0] for p in points] == [
        "Safe",
        "Static",
        "ARC",
        "Specialist",
        "Sprint rule",
        "Native AI",
    ]
    np.testing.assert_allclose(points[0][1:], [40, 20, -20, 60])
    np.testing.assert_allclose(points[1][1:], [80, -20, -60, 20])


@pytest.mark.parametrize(
    "bad",
    [
        {"seed_pairs": 4},
        {"role": "primary"},
        {"low_95": "nan"},
        {"high_95": -0.5},
        {"difference": 0.1},
    ],
)
def test_inconsistent_test_comparison_fails(bad):
    summary, paired = outcomes()
    paired[0].update(bad)
    with pytest.raises(ValueError, match="Invalid paired"):
        contrasts(summary, paired, *PANEL)


def test_each_gate_uses_its_own_visits_and_omits_unvisited_shares():
    rows = choices()
    context, static = shares(rows, *PANEL)
    np.testing.assert_allclose(context[:2], [[0.5, 0.25, 0.25], [0, 2 / 3, 1 / 3]])
    np.testing.assert_array_equal(static[:2], [[1, 0, 0], [0, 1, 0]])
    assert np.isnan(context[2:]).all() and np.isnan(static[2:]).all()
    with pytest.raises(ValueError, match="Incomplete"):
        shares(rows[1:], *PANEL)
    with pytest.raises(ValueError, match="Duplicate"):
        shares(rows + rows[:1], *PANEL)
    with pytest.raises(ValueError, match="Inconsistent gate"):
        shares([dict(rows[0], decisions=1), *rows[1:]], *PANEL)
    row = next(r for r in rows if r["method"] == CONTEXT and r["gate"] == 1)
    row["frequency"] = 0.9
    with pytest.raises(ValueError, match="frequency"):
        shares(rows, *PANEL)


def test_reject_varying_static_action():
    rows = [r for r in choices() if r["method"] == CONTEXT]
    rows.extend(options(STATIC, [{"options": "0"}, {"options": "1"}]))
    with pytest.raises(ValueError, match="Inconsistent gate"):
        shares(rows, *PANEL)


def test_offline_png_from_published_tables(tmp_path):
    folder = tmp_path / "results/sectors"
    folder.mkdir(parents=True)
    frozen = {
        "winners": {"context": CONTEXT, "static": STATIC, "overall": STATIC},
        "split": {"test": list(range(5))},
    }
    (folder / "frozen.json").write_text(json.dumps(frozen))
    summary, paired = outcomes()
    write(folder / "summary.csv", summary)
    write(folder / "paired.csv", paired)
    write(folder / "options.csv", choices())
    build(tmp_path, tmp_path / "media")
    with Image.open(tmp_path / "media/sectors.png") as image:
        assert image.width >= 1900 and image.height >= 900
        image.verify()

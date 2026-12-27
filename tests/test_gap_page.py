"""Keep paired return diagnostics complete and in the expected sign convention."""

import pytest

from scripts.analyze import write
from scripts.failure_page import gap_data


def panel():
    terms = {
        "tree": 0.1001,
        "fixed_predicted": 0.1,
        "fixed_observed": -0.08,
        "complete": 0.0,
        "continuation_and_entropy": -0.0001,
        "reward_correction": -0.01,
        "state_correction": -0.17,
        "tail_correction": 0.08,
        "state_road": -0.1,
    }
    return [
        {
            "epoch": epoch,
            "target": "middle_lift_minus_cruise",
            "term": term,
            "states": 192,
            "clusters": 12,
            "mean": v,
            "low": v - 0.03,
            "high": v + 0.02,
        }
        for epoch in (32, 16, 8, 7, 4, 2)
        for term, v in terms.items()
    ]


def test_gap_preserves_order_and_ignores_other_objectives(tmp_path):
    rows = panel()
    rows.append({**rows[0], "target": "probability_change", "mean": 123})
    path = tmp_path / "returns.csv"
    write(path, rows)
    result = gap_data(path)
    assert list(result) == ["2", "4", "7", "8", "16", "32"]
    assert result["8"]["fixed_predicted"][0] == 0.1
    assert result["8"]["fixed_observed"][0] == -0.08


@pytest.mark.parametrize(
    "kind", ["missing", "duplicate", "reversed", "wrong_score", "wrong_panel", "nan"]
)
def test_gap_rejects_incomplete_or_corrupt_rows(tmp_path, kind):
    rows = panel()
    if kind == "missing":
        rows.pop()
    elif kind == "duplicate":
        rows.append(rows[0])
    elif kind == "reversed":
        rows[0]["high"] = -1
    elif kind == "wrong_score":
        rows[2]["mean"] += 0.0005
    elif kind == "wrong_panel":
        rows[0]["clusters"] = 192
    else:
        rows[0]["low"] = float("nan")
    path = tmp_path / "returns.csv"
    write(path, rows)
    with pytest.raises(ValueError):
        gap_data(path)

"""A selected single-gate change must keep the other seven actions fixed."""

import csv
from pathlib import Path

import pytest

from scripts import audit_release, bend, sector_eval


def pair():
    # The small development panel supplies fixtures only, never evaluation data.
    path = Path(__file__).resolve().parents[1] / "results/sector-dev.csv"
    with path.open() as src:
        examples = list(csv.DictReader(src))
    groups = [
        [
            {k: r[k] for k in sector_eval.FIELDS if k != "method"} | {"method": method}
            for r in examples
            if r["options"] == plan
        ]
        for method, plan in (("manual", "00020000"), ("safe", "00000000"))
    ]
    return [int(x["seed"]) for x in groups[0]], *groups


def test_bend_difference_has_the_sign_of_the_intervention():
    assert sector_eval.fixed_options(*bend.ENTRIES["manual"]) == "00020000"
    effects = bend.compare(*pair())
    (win,) = [r for r in effects if r["metric"] == "win"]
    assert win["a"] == "manual" and win["b"] == "safe"
    assert win["seed_pairs"] == 32
    assert win["difference"] == 7 / 32
    assert win["a_only"] - win["b_only"] == 7
    assert win["role"] == "exploratory"


@pytest.mark.parametrize("corruption", ["panel", "gate", "control", "missing"])
def test_bend_rejects_other_choices_or_misaligned_draws(corruption):
    seeds, manual, safe = pair()
    if corruption == "panel":
        manual.reverse()
    elif corruption == "gate":
        manual[5]["options"] = "00020020"
    elif corruption == "control":
        safe[1]["options"] = "00020000"
    else:
        safe.pop()
    with pytest.raises(ValueError):
        bend.compare(seeds, manual, safe)


def test_bend_is_checked_with_its_sector_reference(tmp_path):
    (tmp_path / "results/bend").mkdir(parents=True)
    assert {"bend", "sectors"} <= audit_release.release_studies(tmp_path)

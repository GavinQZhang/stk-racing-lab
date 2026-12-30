"""The explorer can launch only exact, registered rows from the held-out panel."""

import json

import pytest

from scripts import cup_rematch as replay
from scripts.analyze import write


def test_replay_has_to_match_all_fields():
    row = {"method": "safe", "seed": "9", "finish_s": "", "events": "[]"}
    live = {"method": "safe", "seed": 9, "finish_s": None, "events": "[]"}
    replay.compare(live, row)
    for changes in ({"events": "[1]"}, {"rank": 1}, {"finish_s": 123}):
        with pytest.raises(ValueError, match="differs"):
            replay.compare({**live, **changes}, row)


def test_replay_checks_inputs_before_launch(monkeypatch, tmp_path):
    calls = []
    names = ["ai", "safe", "sprint-rule"]
    seeds = [9002, 9003]
    meta = {"order": ["lighthouse.zip"], "split": {"test": seeds}}
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    (tmp_path / "frozen.json").write_text(json.dumps({"winner": "lighthouse.zip"}))
    write(
        tmp_path / "test.csv", [{"method": n, "seed": s} for n in names for s in seeds]
    )
    monkeypatch.setattr(
        replay.cup, "experiment", lambda root, out, n, smoke: calls.append((n, smoke))
    )
    with pytest.raises(ValueError, match="Unknown cup driver"):
        replay.plan(tmp_path, tmp_path, ["../other.zip"])
    with pytest.raises(ValueError, match="Unknown cup test seed"):
        replay.plan(tmp_path, tmp_path, ["ai"], [9000])
    cases = replay.plan(tmp_path, tmp_path, ["safe", "ai", "safe"], seeds, smoke=True)
    assert calls == [(0, False), (0, False), (0, True)]
    assert [(job[1], job[-1]) for job, _ in cases] == [
        (n, s) for s in seeds for n in ["safe", "ai"]
    ]
    assert all(job[1] == row["method"] for job, row in cases)

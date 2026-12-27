"""Check the edit against published telemetry without starting the simulator."""

from pathlib import Path

import pytest

from scripts import story


def test_rank_recovery_is_not_the_last_confirmed_pass(monkeypatch):
    monkeypatch.setattr(story, "inspect_video", lambda *args: None)
    (cut,) = story.edit(Path("."), "finish")
    assert cut.length == 186
    assert [cut.source(k) for k in (81, 82, 83)] == [1121, 1122, 1122]
    r = cut.cam.rows[cut.source(82)]
    assert (r["rank"], r["passes"]) == ("1", "3")
    assert round(cut.cam.meta["finish_s"] - float(r["t"]), 2) == 1.66
    assert cut.cam.meta["events"][-1]["confirmed_s"] < float(r["t"])


def test_ten_hz_replay_and_thirty_seed_test_are_distinct(monkeypatch):
    monkeypatch.setattr(story, "inspect_video", lambda *args: None)
    (clip,) = story.edit(Path("."), "setback")
    assert clip.cam.fps == 10 and clip.cam.meta["rank"] == 4
    assert [clip.source(i) for i in (86, 87, 88, 89)] == [148, 149, 149, 149]
    (chart,) = story.edit(Path("."), "test1")
    assert [r[1:] for r in chart.bars] == [(18, 30), (18, 30), (6, 30), (2, 30)]


def test_branches_freeze_at_the_last_forced_frame(monkeypatch):
    root = Path(".")
    with pytest.raises(ValueError, match="preview"):
        story.edit(root, choices_root=root)
    # Only exercise the timing here. No substitute video or score is required.
    cam = story.Camera(Path("unused"), {"end": 89}, [None] * 144)
    monkeypatch.setattr(story, "choices", lambda *args: cam)
    (grid,) = story.edit(root, "fork")
    (pair,) = story.edit(root, "pair")
    assert [grid.source(i) for i in (107, 108, 179, 180)] == [53, 54, 89, 90]
    assert [pair.source(i) for i in (71, 72, 142, 287)] == [53, 54, 89, 89]
    with pytest.raises(ValueError):
        pair.source(288)

"""Exercise the 14-shot edit with tiny test doubles, no renderer or game process."""

import json
from contextlib import nullcontext
from io import BytesIO
from itertools import repeat
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import story
from scripts.audit_release import film_timeline


@pytest.fixture
def film(tmp_path, monkeypatch):
    folder = tmp_path / "media"
    folder.mkdir()

    def race(root, key, probe):
        assert not probe
        rate = 10 if key == "benchmark" else 30
        rows = []
        for i in range(570):
            rank = 4 if i < 60 else 3 if i < 130 else 2
            if 200 <= i < 310 or i >= 520:
                rank = 1
            rows.append(
                {"t": i / rate, "rank": str(rank), "s0": 0, "s1": 2, "s2": 4, "s3": 1}
            )
        m = {
            "seed": 1,
            "method": key,
            "difficulty": 1 if key in ("full-race", "benchmark") else 2,
            "fps": rate,
            "rank": 4 if key == "benchmark" else 1,
            "events": [{}],
            "passes": 3,
        }
        return story.Camera(folder / f"{key}.mp4", m, rows, first=5)

    def choices(root, scene_id, dev, probe):
        assert not probe
        if scene_id != "fork-second":
            raise ValueError("Unlisted scene")
        meta = {
            "seed": 2,
            "difficulty": 2,
            "method": "world",
            "fps": 30,
            "greedy": 2,
            "other": 7,
            "end": 89,
        }
        return story.Camera(
            folder / f"{scene_id}.mp4", meta, [[i / 30] for i in range(144)], dev=dev
        )

    def writer(args, **kwargs):
        # Only the writer contract matters here. No video frames are synthesized.
        args[-1].write_bytes(b"moov-test-only")
        return nullcontext(SimpleNamespace(stdin=BytesIO(), wait=lambda: 0))

    bars = [("test actor", 2, 10)]
    monkeypatch.setattr(story, "race", race)
    monkeypatch.setattr(story, "choices", choices)
    monkeypatch.setattr(story, "results", lambda *args: bars)
    cuts = story.edit(tmp_path, scene_id="fork-second", probe=False)
    for c in cuts:
        c.cam.path.write_bytes(c.cam.path.name.encode())
    edl = folder / "story.json"
    with monkeypatch.context() as patch:
        patch.setattr(story.subprocess, "Popen", writer)
        patch.setattr(story, "inspect_video", lambda *args: None)
        patch.setattr(story, "frames", lambda c, start, n: repeat(memoryview(b""), n))
        story.render(cuts, folder / "story.mp4", edl=edl)
    return edl, bars


def test_audit_rebuilds_all_shots_and_binds_both_ends(tmp_path, film):
    edl, _ = film
    data = story.load(edl)
    cuts = data["cuts"]
    assert len(cuts) == 14
    assert [r["shot"] for r in cuts] == list(story.CAMERAS)
    assert [r["output_first"] for r in cuts] == [
        0,
        102,
        189,
        327,
        513,
        738,
        873,
        1098,
        1290,
        1482,
        1692,
        1980,
        2268,
        2370,
    ]
    assert data["scene_id"] == "fork-second"
    assert cuts[6]["test_wins"] == [["test actor", 2, 10]]
    assert cuts[11]["actions"] == [2, 7]
    assert cuts[11]["still_frames"] == 144
    assert data["output_sha256"] == story.digest(edl.with_suffix(".mp4"))
    assert all(r["video_sha256"] == story.digest(edl.parent / r["file"]) for r in cuts)
    assert film_timeline(tmp_path) == {"steps": 2460, "fps": 30}


@pytest.mark.parametrize(
    "shot,field,value",
    [
        ("pass", "source_first", 5000),
        ("pass", "shot", "charge"),
        ("launch", "seed", 3),
        ("policy", "method", "another"),
        ("flag", "level", 1),
        ("fork", "development", True),
        ("pair", "actions", [7, 2]),
        ("test2", "test_wins", [["test actor", 3, 10]]),
        ("finish", "race_time_s", [0, 1]),
        ("links", "still_frames", 88),
        ("links", "frames_per_sample", True),
    ],
)
def test_audit_rejects_changed_cut(tmp_path, film, shot, field, value):
    edl, _ = film
    data = story.load(edl)
    next(c for c in data["cuts"] if c["shot"] == shot)[field] = value
    edl.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match="story.json"):
        film_timeline(tmp_path)


@pytest.mark.parametrize("name", ["story.mp4", "hard.mp4", "fork-second.mp4"])
def test_audit_rejects_same_length_replacement(tmp_path, film, name):
    edl, _ = film
    clip = edl.parent / name
    clip.write_bytes(clip.read_bytes()[::-1])
    with pytest.raises(AssertionError, match="story"):
        film_timeline(tmp_path)


def test_audit_recomputes_chart_from_current_results(tmp_path, film):
    _, bars = film
    bars[0] = ("test actor", 1, 10)
    with pytest.raises(AssertionError, match="test1"):
        film_timeline(tmp_path)


def test_audit_resolves_scene_by_catalog_id(tmp_path, film):
    edl, _ = film
    data = story.load(edl)
    data["scene_id"] = "../unlisted"
    edl.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unlisted scene"):
        film_timeline(tmp_path)


def test_partial_edl_preserves_subframe_phase_and_freeze():
    meta = {"seed": 7, "method": "test", "difficulty": 2, "fps": 30}
    cam = story.Camera(Path("clip.mp4"), meta, [[i / 30] for i in range(6)])
    cut = story.Cut("finish", cam, 1, 5, 2, 4)
    plan = story.edit_list([cut], {cam.path: "abc"}, start=7, count=6)
    (span,) = plan["cuts"]
    assert (span["source_first"], span["source_last"]) == (4, 5)
    assert span["race_time_s"] == [4 / 30, 5 / 30]
    assert span["output_sample_phase"] == 1 and span["still_frames"] == 3
    with pytest.raises(ValueError, match="beyond"):
        story.edit_list([cut], None, start=7, count=8)

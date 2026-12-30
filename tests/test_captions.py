"""Captions must follow edited frames, including changes of playback speed."""

import json
from pathlib import Path

import pytest

from scripts import captions

MEDIA = Path(__file__).resolve().parents[1] / "media"


def test_vtt_outputs_can_be_rebuilt_and_track_the_final_pass(tmp_path):
    rows = captions.build(MEDIA, tmp_path, ["finish", "horizon"])
    assert rows["finish"][-1][:2] == [round(508 / 30, 3), 20]
    assert rows["horizon"][-1][:2] == [12.8, 15]
    for stem in rows:
        for lang in captions.LANGUAGES:
            name = f"{stem}.{lang}.vtt"
            raw = (tmp_path / name).read_bytes()
            assert raw == (MEDIA / name).read_bytes()
            assert raw.startswith(b"WEBVTT\n\n")
            assert raw.count(b" --> ") == len(rows[stem])
    (tmp_path / "finish.en.vtt").write_bytes(b"WEBVTT\n")
    with pytest.raises(ValueError, match="Rebuild finish.en"):
        captions.build(MEDIA, tmp_path, ["finish"], verify=True)


def test_edit_change_requires_caption_review():
    plan = json.loads((MEDIA / "horizon.json").read_text())
    plan["cuts"][1]["output_first"] += 1
    with pytest.raises(ValueError, match="overlapping"):
        captions.cues("horizon", plan)


def test_full_story_uses_verified_test_counts():
    shots = {
        "duel": {"method": "sac-mixed-vote"},
        "test1": {"test_wins": [["panel", k, 30] for k in (18, 18, 6, 2)]},
        "test2": {
            "method": "sac-mixed-vote",
            "test_wins": [["panel", k, 150] for k in (99, 75, 37)],
        },
    }
    score, baseline = captions.script("story", shots)["test2"]
    assert "99" in score[1] and "99" in score[2]
    assert "75" in baseline[1] and "37" in baseline[2]
    shots["test2"]["test_wins"][0][2] = 40
    with pytest.raises(ValueError, match="specialist"):
        captions.script("story", shots)

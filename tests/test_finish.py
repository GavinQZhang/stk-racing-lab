"""A photo finish is a single trajectory, with only marked repeats and a hold."""

import pytest

from scripts import finish
from scripts.story import Camera, edit_list


@pytest.fixture
def lap(tmp_path):
    rank = 4
    rows = []
    for i in range(1187):
        rank = finish.CHANGES.get(i, rank)
        rows.append({"rank": rank, "metres": 478.109, "t": 37.2417 + (i - 1176) / 30})
    meta = {
        "method": "world-37-064",
        "seed": 41181,
        "steps": 1187,
        "difficulty": 2,
        "start": 4,
        "rank": 1,
        "finished": 1,
        "passes": 3,
        "fps": 30,
        "finish_s": 37.5469,
    }
    return Camera(tmp_path / "world.mp4", meta, rows)


def test_unbroken_final_sequence(lap):
    cuts = finish.cuts_for(lap)
    indices = [c.source(i) for c in cuts for i in range(c.length)]
    assert len(indices) == 600
    assert indices[:415] == list(range(730, 1145))
    assert indices[415:541] == [i for i in range(1145, 1187) for _ in range(3)]
    assert indices[541:] == [1186] * 59
    assert indices[508] == 1176
    data = edit_list(cuts, {lap.path: "source"})
    assert data["frames"] == 600
    assert data["cuts"][1]["still_frames"] == 59
    assert data["cuts"][1]["frames_per_sample"] == 3


@pytest.mark.parametrize(
    "error", ["other-take", "early-rank", "late-clock", "missing-flash", "new-model"]
)
def test_captions_require_the_recorded_timing(lap, error):
    if error == "other-take":
        lap.meta["finish_s"] = 35.9031
    elif error == "early-rank":
        lap.rows[1175]["rank"] = 1
    elif error == "late-clock":
        lap.rows[1176]["t"] += 1 / 30
    elif error == "missing-flash":
        lap.rows[1108]["rank"] = 2
    else:
        lap.meta["method"] = "world-17-064"
    with pytest.raises(ValueError):
        finish.cuts_for(lap)

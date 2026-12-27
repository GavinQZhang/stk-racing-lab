"""The short edit must preserve both pace choices and every measured frame."""

import pytest

from scripts import horizon, story


@pytest.fixture
def split(tmp_path):
    actions = []
    for k in range(9):
        trace = []
        for i in range(144):
            row = [round(4.208333333 + (i - 53) / 30, 4), i, 4, 99] + [0] * 7 + [0]
            if 53 < i <= 89:
                row[11] = k
            if i == 89 and k == 3:
                row[1] -= 3.72
            if i >= 112 and k == 3:
                row[1] += 40.41
                row[2] = 2
            if i == 98 and k == 4:
                row[3] = 0
            trace.append(row)
        actions.append({"trace": trace, "actual": 0.532 if k == 3 else 0.973})
    meta = {
        "id": "fork-drift",
        "seed": 41181,
        "prefix": 14,
        "difficulty": 2,
        "method": "world-37-064",
        "split": 53,
        "end": 89,
        "greedy": 4,
        "fps": 30,
        "actions": actions,
        "trace_sha256": "trace-hash",
    }
    return story.Camera(tmp_path / "fork-drift.mp4", meta, actions[4]["trace"])


def test_edit_preserves_all_frames_and_trace_origin(split):
    cuts = horizon.cuts_for(split)
    order = [c.source(n) for c in cuts for n in range(c.length)]
    assert len(order) == 450
    assert order[:105] == list(range(54)) + [53] * 51
    assert order[105:225] == [i for i in range(54, 90) for _ in range(2)] + [89] * 48
    assert order[225:] == [i for i in range(90, 144) for _ in range(3)] + [143] * 63
    info = story.edit_list(cuts, {split.path: "grid-hash"})
    assert info["scene_id"] == "fork-drift"
    for record, cut in zip(info["cuts"], cuts, strict=True):
        assert story.source_view(cut) == ((1920, 1080), "null")
        assert record["actions"] == [3, 4]
        assert record["trace_sha256"] == "trace-hash"
        assert record["video_sha256"] == "grid-hash"


@pytest.mark.parametrize(
    ("frame", "field"), [(0, 1), (54, 11), (89, 1), (112, 2), (143, 1)]
)
def test_caption_invalidated_by_changed_trace(split, frame, field):
    split.meta["actions"][3]["trace"][frame][field] += 1
    with pytest.raises(ValueError):
        horizon.cuts_for(split)


def test_score_is_the_measured_return(split):
    split.meta["actions"][3]["actual"] = -0.573452
    with pytest.raises(ValueError):
        horizon.cuts_for(split)

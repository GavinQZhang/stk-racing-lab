"""Keep the comeback edit and its independent scorecard tied to the real data."""

from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import pytest

from scripts import podium

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def take():
    return podium.recording(ROOT)


def test_both_comebacks_keep_all_gates_and_rank_changes(take):
    clips = podium.cuts_for(take)
    assert [c.length for c in clips] == [99, 641, 162, 208, 150]
    assert sum(c.length for c in clips) == 42 * 30
    samples = [c.source(i) for c in clips[:-1] for i in range(c.length)]
    assert sorted(samples) == samples
    assert {b: b - a - 1 for a, b in pairwise(samples) if b - a > 1} == podium.SKIPS
    assert set(podium.GATES).issubset(samples)
    assert set(podium.CHANGES).issubset(samples)
    assert [samples.index(i) for i in (333, 386, 466)] == [247, 300, 380]
    assert samples[902:1085] == [i for i in range(1074, 1135) for _ in range(3)]
    assert samples[1085:] == [1134] * 25
    assert samples.index(1101) == 983
    assert samples.index(1134) == 1082
    assert clips[-1].overlay is podium.study_card


@pytest.mark.parametrize("field", ["rank", "finish", "lead", "stop", "offroad"])
def test_wrong_timing_or_missing_incident_cannot_keep_the_headline(take, field):
    lap = deepcopy(take)
    if field == "rank":
        lap.rows[662]["rank"] = "3"
    elif field == "finish":
        lap.meta["finish_s"] += 0.01
    elif field == "lead":
        lap.rows[1101]["t"] = "34.7083"
    elif field == "stop":
        lap.rows[580]["v"] = "80"
    else:
        lap.rows[477]["road"] = "1"
    with pytest.raises(ValueError, match="selected take"):
        podium.cuts_for(lap)


def test_card_separates_camera_seed_from_the_paired_panel(take):
    result = podium.panel(ROOT, take.meta)
    assert result["study"] == "sectors" and result["paired_seeds"] == 1000
    assert result["driver"]["wins"] - result["reference"]["wins"] == 53
    assert result["reference"]["low"] == 0.031
    assert result["reference"]["high"] == 0.076
    frozen = podium.load(ROOT / "results/sectors/frozen.json")
    changed = {**take.meta, "seed": frozen["split"]["test"][0]}
    with pytest.raises(ValueError, match="separate camera seed"):
        podium.panel(ROOT, changed)


def test_edited_range_and_interpolated_finish_are_explicit(take):
    plan = podium.manifest(
        ROOT, podium.cuts_for(take), podium.panel(ROOT, take.meta), take.path
    )
    assert plan["frames"] == 1260 and plan["fps"] == 30
    assert plan["retake"]["to_finish_s"] == round(35.8286 - 34.7417, 4)
    assert plan["pass_confirmations"][2] == {"source_frame": 466, "output_frame": 380}
    assert plan["cuts"][-1]["output_first"] == 1110
    assert plan["cuts"][-1]["shot"] == "study"
    assert plan["retake"]["finish_output_frame"] == 1082
    assert plan["retake"]["output_frame"] == 983
    assert all(c["file"] == "sectors.mp4" and c["seed"] == 62505 for c in plan["cuts"])


@pytest.mark.parametrize("change", ["source_first", "output_frames", "still_frames"])
def test_offline_verifier_rejects_a_modified_cut(tmp_path, take, change):
    # Only the sidecar under test changes. This fixture never decodes the video.
    import json

    target = tmp_path / "podium.mp4"
    target.write_bytes(b"invalid")
    data = podium.manifest(
        ROOT, podium.cuts_for(take), podium.panel(ROOT, take.meta), target
    )
    data["cuts"][3][change] += 1
    target.with_suffix(".json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Rebuild the Sector PPO"):
        podium.verify(ROOT, target)

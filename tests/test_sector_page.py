"""Verify the player data and file-relative HTML without running a simulator."""

import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

from scripts import sector_page as page
from src.race import race_seed
from src.sectors import GATE_NAMES, OPTION_NAMES, STAGES


@pytest.fixture
def trace():
    options = "01201201"
    decisions = [
        {"p": [0.8 if k == int(a) else 0.1 for k in range(3)], "option": int(a)}
        for a in options
    ]
    rows = []
    for i in range(80):
        gate = i // 9
        d = decisions[gate - 1] if gate else {"p": [0.0] * 3, "option": -1}
        rows.append(
            {
                "frame": i,
                "t": round(max(0, i - 3) / 30, 4),
                "gate": gate,
                "rank": 4 if i < 33 else 3,
                "passes": int(i >= 63),
                "v": 90.0,
                "mode": "context",
                "option": d["option"],
                **{f"p{k}": v for k, v in enumerate(d["p"])},
                **{f"x{k}": i + k for k in range(4)},
                **{f"z{k}": k - i for k in range(4)},
                "distance_down_track": (0, *STAGES)[(i + 1) // 9],
            }
        )
    meta = {
        "seed": 90,
        "engine_seed": race_seed(90),
        "method": "context-17",
        "mode": "context",
        "fps": 30,
        "steps": len(rows),
        "start": 4,
        "difficulty": 2,
        "rank": 3,
        "finished": 1,
        "finish_s": 2.55,
        "action_scores": "probabilities",
        "events": [{"rival": 2, "ahead_s": 1, "confirmed_s": 2}],
        "passes": 1,
        "decisions": decisions,
        "options": options,
    }
    return rows, meta


def test_gate_times_include_countdown_but_pass_events_use_race_time(trace):
    data = page.recording(*trace)
    assert data["events"] == [{"rival": 2, "ahead": 33, "confirmed": 63}]
    assert data["frames"][0][4] == 0
    assert data["frames"][63][2] == 1
    assert data["frames"][50][-1] == [[50, -50], [51, -49], [52, -48], [53, -47]]
    for i, gate in enumerate(data["gates"]):
        assert gate["frame"] == 9 * (i + 1)
        assert gate["metres"] == STAGES[i]
        assert gate["name"][1] == GATE_NAMES[i]
        assert tuple(label[1] for label in gate["labels"]) == OPTION_NAMES[i]
        assert gate["option"] == i % 3


@pytest.mark.parametrize(
    ("frame", "field", "value"),
    [
        (8, "distance_down_track", 71),
        (14, "option", 2),
        (13, "p0", 0.7),
        (18, "gate", 3),
        (62, "passes", 1),
        (52, "frame", 53),
    ],
)
def test_inconsistent_telemetry_cannot_be_published(trace, frame, field, value):
    rows, meta = trace
    rows[frame][field] = value
    with pytest.raises(ValueError):
        page.recording(rows, meta)


@pytest.mark.parametrize("p", [[0.3, 0.4, 0.3], [0.7, 0.1, 0.3], [1, -0.1, 0.1]])
def test_invalid_or_non_greedy_choice(trace, p):
    rows, meta = trace
    meta["decisions"][0]["p"] = p
    with pytest.raises(ValueError, match="greedy decision"):
        page.recording(rows, meta)


@pytest.fixture
def panel(trace):
    frozen = {
        "winners": {
            "context": "context-17",
            "static": "static-vote",
            "overall": "static-vote",
        },
        "split": {"test": list(range(4)), "camera": [90]},
    }
    summary = [
        {
            "method": m,
            "wins": w,
            "win": w / 4,
            "n": 4,
            "paired_seeds": 4,
            "difficulty": 2,
        }
        for m, w in [
            ("context-37", 4),
            ("static-vote", 3),
            ("safe", 1),
            ("ai", 0),
            ("context-17", 2),
        ]
    ]
    paired = [
        {
            "a": "context-17",
            "b": b,
            "role": role,
            "metric": "win",
            "seed_pairs": 4,
            "difference": d,
            "low_95": d - 0.5,
            "high_95": d + 0.5,
        }
        for b, role, d in [
            ("static-vote", "secondary", -0.25),
            ("ai", "exploratory", 0.5),
            ("safe", "primary", 0.25),
        ]
    ]
    return frozen, trace[1], summary, paired


def test_use_frozen_context_selection_even_when_test_winner_differs(panel):
    result = page.evidence(*panel)
    assert [s["method"] for s in result["scores"]] == [
        "context-17",
        "safe",
        "static-vote",
        "ai",
    ]
    assert [s["difference"] for s in result["scores"][1:]] == [0.25, -0.25, 0.5]
    assert result["camera"] == 1 and result["seeds"] == 4


def test_reject_overlapping_camera_seeds_and_stale_tables(panel):
    frozen, meta, summary, paired = panel
    with pytest.raises(ValueError, match="camera"):
        page.evidence(frozen, {**meta, "seed": 1}, summary, paired)
    with pytest.raises(ValueError, match="camera"):
        page.evidence(
            {**frozen, "split": {"camera": [90], "test": [1, 2, 3, 90]}},
            meta,
            summary,
            paired,
        )
    paired[0]["difference"] = 0.25
    with pytest.raises(ValueError, match="paired comparison"):
        page.evidence(*panel)
    summary[-1]["wins"] = 3
    with pytest.raises(ValueError, match="test summary"):
        page.evidence(*panel)


def test_offline_template_relative_urls_and_safe_embedded_json(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = {"method": "</script>中文"}
    dest = tmp_path / "with spaces" / "sectors.html"
    page.render(root, dest, data)
    doc = dest.read_text()
    assert "__BASE__" not in doc and "__DATA__" not in doc
    assert "fetch(" not in doc and "<script src=" not in doc
    raw = doc.split('id="recorded">', 1)[1].split("</script>", 1)[0]
    assert "<" not in raw and json.loads(raw) == data
    links = re.findall(r'(?:href|poster|src)="([^"]+)"', doc)
    for asset in (
        "media/sectors-stream.mp4",
        "media/sectors-cover.jpg",
        "media/sectors.mp4",
        "agents/sectors.zip",
        "index.html",
        "choices.html",
        "lab.html",
        "compare.html",
        "results/sectors/frozen.json",
        "results/sectors/test.csv",
        "results/sectors/summary.csv",
        "results/sectors/paired.csv",
    ):
        (link,) = {s for s in links if s.endswith(asset)}
        assert (
            not link.startswith("/")
            and (dest.parent / unquote(link)).resolve() == root / asset
        )

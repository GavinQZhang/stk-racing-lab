"""Verify viewer inputs with tiny synthetic rows, never tournament data."""

import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import lab


def write_csv(path, items):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=items[0].keys())
        out.writeheader()
        out.writerows(items)


def test_only_complete_matching_interventions_are_displayed(tmp_path):
    spec = {
        "seeds": [9],
        "config": {
            "seed_count": 1,
            "levels": [1],
            "decisions": [1, 2],
            "actions": 9,
            "horizon": 4,
        },
    }
    path = tmp_path / "forecasts.csv"
    items = []
    for a in reversed(range(9)):
        row = {
            "difficulty": 1,
            "seed": 9,
            "prefix": 1,
            "action": a,
            "engine_seed": 10,
            "rank": 2,
            "greedy": 2,
            "time_s": 0.3,
            "speed": 5.1,
            "metres": 2,
        }
        for t in range(1, 5):
            row.update(
                {
                    f"engine_{t}": t,
                    f"model_{t}": a,
                    f"speed_{t}": 10 + t,
                    f"predicted_speed_{t}": 10 + a,
                }
            )
        items.append(row)
    write_csv(path, items)
    scenes, skipped = lab.forecasts(path, spec)
    assert len(scenes) == skipped == 1
    # Input row order must not change a tactic's display position.
    assert scenes[0]["actions"][2][3] == [4.0, 2.0, 14.0, 12.0]
    write_csv(path, items[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        lab.forecasts(path, spec)
    write_csv(path, [*items, items[0]])
    with pytest.raises(ValueError, match="Repeated action"):
        lab.forecasts(path, spec)
    write_csv(path, [dict(items[0], time_s=0.4), *items[1:]])
    with pytest.raises(ValueError, match="Different starting states"):
        lab.forecasts(path, spec)


def test_post_hoc_controls_cover_both_baselines_at_all_horizons(tmp_path, monkeypatch):
    frozen = {"winners": {"world": "w"}, "actors_sha256": "abc"}
    spec = {"actor": "w", "actors_sha256": "abc"}
    (tmp_path / "selection.json").write_text(json.dumps(spec))
    monkeypatch.setattr(lab, "forecasts", lambda *_: ([{}], 0))

    def entries(names):
        return [
            {
                "step": h,
                "seconds": 0.3 * h,
                "metric": k,
                "states": 1,
                "estimate": 0,
                "low": -0.01,
                "high": 0.01,
            }
            for h in range(1, 5)
            for k in names
        ]

    write_csv(tmp_path / "summary.csv", entries(lab.BRANCH_STATS))
    path = tmp_path / "comparators.csv"
    controls = entries(lab.HELD_CONTROLS)
    write_csv(path, controls)
    data = lab.branch_data(tmp_path, frozen)
    assert data["stats"][3]["advantage_actor"] == [0, -0.01, 0.01]
    write_csv(path, controls[:-1])
    with pytest.raises(ValueError, match="held-action"):
        lab.branch_data(tmp_path, frozen)


@pytest.mark.parametrize(
    ("pattern", "gate"),
    [
        ([True, False, True, True], 8),
        ([True, False, True, False], None),
        ([True, True, False, False], 2),
    ],
)
def test_time_to_second_pass_and_unreached_run(pattern, gate):
    cfg = {
        "checkpoints": [1, 2, 4, 8],
        "epochs": 8,
        "races_per_epoch": 2,
        "screen_per_level": 10,
        "test_per_level": 10,
        "goal": {"combined": 0.5, "hard": 0.4, "completion": 0.95},
    }
    name = "test-1"
    curves = {}
    for e, qualified in zip(cfg["checkpoints"], pattern, strict=True):
        hard = 4 if qualified else 3
        curves[name, str(e)] = {
            "epoch": e,
            "label": f"{name}-{e:03d}",
            "races": 2 * e,
            "steps": e * 10,
            "total_s": e * 0.4,
            "finishes": 19,
            "wins": 7 + hard,
            "medium": 7,
            "hard": hard,
            "qualified": int(qualified),
        }
    tests = {}
    frozen = {"confirmed": {name: gate}}
    for stage, e in [("final", 8), ("stop", gate or 8)]:
        frozen[stage] = {name: f"{name}-{e:03d}"}
        for d in ["1", "2"]:
            tests[stage, d, name] = {
                "batches": e,
                "confirmed": gate or "",
                "actor": frozen[stage][name],
                "races": 2 * e,
                "total_s": e * 0.4,
                "ppo_races": e * 2,
                "collect_s": e * 0.3,
                "optimize_s": e * 0.1,
                "n": 10,
                "wins": 5,
                "finishes": 10,
                "rank": 1.8,
            }
    result = lab.single_run(cfg, frozen, curves, tests, name)
    assert result["gate"] == gate
    assert result["test"]["stop"]["epoch"] == (gate or 8)
    assert result["test"]["final"]["epoch"] == 8
    curves[name, "1"]["qualified"] = 0
    with pytest.raises(ValueError, match="Gate mismatch"):
        lab.single_run(cfg, frozen, curves, tests, name)


def test_offline_html_embeds_escaped_data_and_relative_links(tmp_path, monkeypatch):
    sample = {
        "branches": {"scenes": []},
        "timing": {"runs": {}},
        "tag": "</script><b>测试</b>",
    }
    monkeypatch.setattr(lab, "data", lambda _root: sample)
    (tmp_path / "docs").mkdir()
    shutil.copyfile(Path("docs/lab.template.html"), tmp_path / "docs/lab.template.html")
    page = tmp_path / "site/lab.html"
    lab.build(tmp_path, page)
    assert 'href="../hard.html"' not in page.read_text()
    (tmp_path / "media").mkdir()
    (tmp_path / "media/hard.mp4").touch()
    lab.build(tmp_path, page)
    assert 'href="../hard.html"' not in page.read_text()
    for stem, study in (("hard", "sprint"), ("world", "efficiency")):
        folder = tmp_path / "results" / study
        folder.mkdir(parents=True)
        for file in ("frozen.json", "summary.csv", "test.csv"):
            (folder / file).write_text("test")
        for suffix in (".mp4", ".csv", "-cover.jpg"):
            (tmp_path / "media" / (stem + suffix)).write_bytes(b"test")
        (tmp_path / "media" / (study + ".png")).write_bytes(b"test")
        (tmp_path / "media" / (stem + ".json")).write_text(
            '{"method":"sac-mixed-vote"}'
        )
    lab.build(tmp_path, page)
    text = page.read_text()
    assert "__DATA__" not in text and "__BASE__" not in text
    assert 'href="../compare.html?p=efficiency"' in text
    assert 'href="../world.html"' in text and 'href="../hard.html"' in text
    assert "Hard · SAC" in text
    assert "</script><b>" not in text
    assert (
        json.loads(text.split('id="recorded">', 1)[1].split("</script>", 1)[0])
        == sample
    )
    ids = re.findall(r' id="([^"]+)"', text)
    assert len(set(ids)) == len(ids)
    assert set(re.findall(r"el\('([^']+)'\)", text)) <= set(ids)
    if shutil.which("node"):
        source = text.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check"], input=source, text=True, check=True)

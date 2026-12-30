"""Synthetic publication states, with no simulator, browser or downloaded assets."""

import csv
import json

import pytest

from scripts import explorer, failure_page, lab, replay
from scripts.freeze import sha256
from src.race import race_seed


def put(root, path, value="fixture"):
    target = root / path
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(value if isinstance(value, str) else json.dumps(value))
    return target


def make_cup(root, n=4, q=2):
    """Create a method-major test panel including a byte-identical ZIP alias."""
    folder = root / "results/cup"
    order = list(explorer.CUP_DRIVERS)
    names = order + explorer.CUP_CONTROLS
    winner = "sectors.zip"
    seeds, seen = [], set()
    seed = 70310
    while len(seeds) < q + n:
        engine = race_seed(seed)
        if engine not in seen:
            seeds.append((seed, engine))
            seen.add(engine)
        seed += 1
    indices = {name: i for i, name in enumerate(names)}
    indices["level-1.zip"] = indices["sprint.zip"]
    drivers = {
        name: {
            "method": f"model-{indices[name]}",
            "zip_sha256": f"{indices[name]:064x}",
        }
        for name in order
    }
    put(root, "configs/cup.json", {"entrants": order, "test": n, "qualify": q})
    manifest = put(
        folder,
        "manifest.json",
        {
            "smoke": False,
            "level": 2,
            "order": order,
            "controls": explorer.CUP_CONTROLS,
            "split": {
                "test": [s for s, _ in seeds[:n]],
                "qualify": [s for s, _ in seeds[n:]],
            },
            "drivers": drivers,
        },
    )
    qualify = put(folder, "qualify.csv", "synthetic qualification")
    frozen = put(
        folder,
        "frozen.json",
        {
            "winner": winner,
            "scores": {name: [q, int(name == winner)] for name in order},
            "manifest_sha256": sha256(manifest),
            "qualify_sha256": sha256(qualify),
        },
    )
    wins = dict.fromkeys(names, 0)
    test = folder / "test.csv"
    with test.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "difficulty",
                "seed",
                "engine_seed",
                "start",
                "rank",
                "finish_s",
                "offroad",
                "events",
                "passes",
            ]
        )
        for name in names:
            for i, (seed, engine) in enumerate(seeds[:n]):
                rank = 1 + (indices[name] + i) % 4
                if name == "ai" and not i:
                    rank = 5
                wins[name] += int(rank == 1)
                events = [
                    {"rival": r, "confirmed_s": 5.0 + r}
                    for r in range(max(0, 4 - rank))
                ]
                writer.writerow(
                    (
                        name,
                        2,
                        seed,
                        engine,
                        4,
                        rank,
                        35.12 if rank < 5 else "",
                        0.01,
                        json.dumps(events),
                        len(events),
                    )
                )
    put(
        folder,
        "tested.json",
        {"frozen_sha256": sha256(frozen), "test_sha256": sha256(test)},
    )
    put(
        folder,
        "summary.csv",
        "method,n,wins\n" + "".join(f"{k},{n},{v}\n" for k, v in wins.items()),
    )
    put(
        folder,
        "paired.csv",
        "winner,reference,metric,role,seed_pairs,difference,low_95,high_95\n"
        f"{winner},safe,win,primary,{n},{(wins[winner] - wins['safe']) / n},-0.03,0.05\n",
    )
    return folder


def test_cup_explorer_keeps_all_zip_labels_and_uses_only_locked_test_seeds(tmp_path):
    assert explorer.cup_panel(tmp_path) is None
    folder = make_cup(tmp_path)
    group = explorer.cup_panel(tmp_path)
    level = group["levels"]["2"]
    assert set(group["levels"]) == {"2"}
    assert group["pair"] == ["sectors.zip", "safe"]
    assert len(level["seeds"]) == 4 and level["seeds"][0] == 70310
    assert level["inner"] == list(map(race_seed, level["seeds"]))
    assert len(level["data"]) == 15 and len(group["labels"]) == 12
    assert level["data"]["ai"][0][:2] == [5, None]
    assert level["data"]["sprint.zip"] == level["data"]["level-1.zip"]
    assert group["aliases"] == [["sprint.zip", "level-1.zip"]]
    assert all("sprint.zip = level-1.zip" in t for t in group["hint"])
    assert group["interval"] == [-0.03, 0.05]
    (folder / "paired.csv").unlink()
    assert explorer.cup_panel(tmp_path) is None


def test_cup_explorer_rejects_stale_and_mismatched_results(tmp_path):
    folder = make_cup(tmp_path)
    test = folder / "test.csv"
    test.write_text(test.read_text().replace("level-1.zip,2,70310,", "ai,2,70310,"))
    with pytest.raises(ValueError, match="after freezing"):
        explorer.cup_panel(tmp_path)
    put(
        folder,
        "tested.json",
        {"frozen_sha256": sha256(folder / "frozen.json"), "test_sha256": sha256(test)},
    )
    with pytest.raises(ValueError, match="Unmatched seeds"):
        explorer.cup_panel(tmp_path)
    put(folder, "manifest.json", {"smoke": True})
    assert explorer.cup_panel(tmp_path) is None


def test_tree_needs_frozen_actor_but_not_a_film(tmp_path):
    for name in ("challenge/plans.csv", "challenge/tree.npz", "solo.npz"):
        put(tmp_path / "results", name)
    assert not replay.challenge_ready(tmp_path)
    for name in ("actors.npz", "frozen.json"):
        put(tmp_path / "results/sectors", name)
    assert replay.challenge_ready(tmp_path)
    assert not replay.sector_ready(tmp_path)
    for name in ("paired.csv", "summary.csv", "test.csv", "takes.json"):
        put(tmp_path / "results/sectors", name)
    for suffix in (".mp4", "-stream.mp4", "-cover.jpg", ".json", ".csv"):
        put(tmp_path / "media", "sectors" + suffix)
    assert replay.sector_ready(tmp_path)
    (tmp_path / "media/sectors.csv").write_bytes(b"")
    assert not replay.sector_ready(tmp_path)
    assert replay.challenge_ready(tmp_path)


def test_story_uses_only_the_completed_render_and_embeds_both_languages(tmp_path):
    movie = put(tmp_path, "media/story.mp4")
    assert replay.reel(tmp_path)[0] == "showcase"
    put(
        tmp_path,
        "media/story.json",
        {
            "frames": 2460,
            "fps": 30,
            "output_sha256": sha256(movie),
        },
    )
    assert replay.reel(tmp_path) == ("story", "82 秒项目短片 ↗", "82 s reel ↗")
    clock = "WEBVTT\n\n00:00:00.500 --> 00:00:03.800\n"
    put(tmp_path, "media/story.zh-CN.vtt", clock + "第一行\n第二行")
    assert not replay.captions(tmp_path, "story")
    put(tmp_path, "media/story.en.vtt", clock + "Two lines")
    assert replay.captions(tmp_path, "story") == {
        "zh-CN": [[0.5, 3.8, "第一行\n第二行"]],
        "en": [[0.5, 3.8, "Two lines"]],
    }
    movie.write_bytes(b"incomplete")
    assert replay.reel(tmp_path)[0] == "showcase"


def test_cup_feature_requires_same_level_and_exact_winning_actor(tmp_path, monkeypatch):
    name, method = "sectors.zip", "context-vote"
    assert not replay.cup_recording(tmp_path, name, method)
    monkeypatch.setattr(replay, "sector_ready", lambda folder: True)
    put(tmp_path, "media/sectors.json", {"method": method, "difficulty": 2})
    assert "sectors.html" in replay.cup_recording(tmp_path, name, method)
    assert not replay.cup_recording(tmp_path, "sectors-static.zip", method)
    assert not replay.cup_recording(tmp_path, name, "context-17")
    put(tmp_path, "media/sectors.json", {"method": method, "difficulty": 1})
    assert not replay.cup_recording(tmp_path, name, method)


def test_cup_waits_for_heldout_results_and_keeps_the_qualifier(tmp_path):
    folder = tmp_path / "results/cup"
    manifest = {
        "smoke": False,
        "order": ["a.zip", "b.zip"],
        "level": 2,
        "split": {"qualify": [1, 2], "test": [3, 4, 5, 6]},
        "drivers": {"a.zip": {"method": "context-17"}},
    }
    put(folder, "manifest.json", manifest)
    put(
        folder,
        "frozen.json",
        {"winner": "a.zip", "scores": {"a.zip": [2, 1], "b.zip": [2, 0]}},
    )
    for name in ("qualify.csv", "test.csv", "tested.json"):
        put(folder, name)
    put(folder, "summary.csv", "method,n,wins\na.zip,4,2\nb.zip,4,4\nsafe,4,3\n")
    assert not replay.cup_panel(tmp_path)
    put(
        folder,
        "paired.csv",
        "winner,reference,metric,role,seed_pairs,difference,low_95,high_95\n"
        "a.zip,safe,win,primary,4,-0.25,-0.75,0.25\n",
    )
    body = replay.cup_panel(tmp_path)
    assert "agents/a.zip" in body and "agents/b.zip" not in body
    assert "50.0%" in body and "-25.0" in body and "context-17" in body
    assert "media/cup.png" not in body and "docs/cup.md" not in body
    put(tmp_path, "media/cup.png")
    put(tmp_path, "docs/cup.md")
    body = replay.cup_panel(tmp_path)
    assert "media/cup.png" in body and "docs/cup.md" in body
    put(folder, "manifest.json", dict(manifest, smoke=True))
    assert not replay.cup_panel(tmp_path)
    put(folder, "manifest.json", manifest)
    put(folder, "summary.csv", "method,n,wins\na.zip,4,3\nb.zip,4,4\nsafe,4,3\n")
    with pytest.raises(ValueError, match="held-out"):
        replay.cup_panel(tmp_path)


def test_cup_highlight_matches_the_source_take_and_digest(tmp_path, monkeypatch):
    method = "context-vote"
    monkeypatch.setattr(replay, "sector_ready", lambda folder: True)
    put(tmp_path, "media/sectors.json", {"method": method, "difficulty": 2, "seed": 93})
    put(tmp_path, "media/podium.mp4", "fixture")
    data = {
        "cuts": [{"method": method, "seed": 93}],
        "frames": 1260,
        "fps": 30,
        "output_sha256": sha256(tmp_path / "media/podium.mp4"),
    }
    put(tmp_path, "media/podium.json", data)
    text = replay.cup_recording(tmp_path, "sectors.zip", method)
    assert "media/podium.mp4" in text and "sectors.html" in text
    data["cuts"][0]["seed"] = 94
    put(tmp_path, "media/podium.json", data)
    with pytest.raises(ValueError, match="Cup highlight"):
        replay.cup_recording(tmp_path, "sectors.zip", method)


def test_optional_evidence_never_requires_a_future_study(tmp_path):
    assert not lab.held_panel(tmp_path, 0)
    assert not failure_page.tail_panel(tmp_path)
    folder = tmp_path / "results/tail"
    put(folder, "tested.json")
    summary = ["epoch,arm,init,difficulty,starts,wins"]
    for epoch in (8, 16):
        for arm, wins in (("full", 50), ("quarter", 54), ("zero", 74)):
            for seed in (17, 37, 73):
                summary.append(f"{epoch},{arm},{seed},pooled,192,{wins}")
            summary.append(f"{epoch},{arm},pooled,pooled,576,{wins * 3}")
    put(folder, "summary.csv", "\n".join(summary))
    assert not failure_page.tail_panel(tmp_path)
    put(
        folder,
        "paired.csv",
        "a,b,epoch,init,metric,primary,engine_pairs,difference,low_95,high_95\n"
        "zero,full,8,pooled,win_rate,1,96,0.125,0.08,0.19\n"
        "zero,full,16,pooled,win_rate,0,96,0.125,0.07,0.20\n",
    )
    panel = failure_page.tail_panel(tmp_path)
    assert "+12.5 [8.0, 19.0]" in panel and "24 of 72" in panel
    summary[-1] = "16,zero,pooled,pooled,576,1"
    put(folder, "summary.csv", "\n".join(summary))
    with pytest.raises(ValueError, match="individual runs"):
        failure_page.tail_panel(tmp_path)


def test_held_comparisons_reconcile_with_the_finish_and_control_logs(tmp_path):
    folder = tmp_path / "results/held-finish"
    put(folder, "tested.json")
    put(folder, "contexts.csv", "engine_seed,reversal,finish\n1,1,both\n2,0,neither\n")
    put(
        folder,
        "reversal.csv",
        "difficulty,group,event,count,contexts,engines\n"
        "pooled,all,reversal,1,2,2\npooled,reversal,both,1,2,2\n"
        "pooled,reversal,neither,0,2,2\n",
    )
    put(
        folder,
        "gains.csv",
        "difficulty,method,reference,metric,contexts,engines,gain,low_95,high_95\n"
        "pooled,model,uniform,win,2,2,0.02,-0.02,0.05\n",
    )
    panel = lab.held_panel(tmp_path, 2)
    assert "+2.00" in panel and "held-controls" not in panel
    controls = tmp_path / "results/held-controls"
    put(controls, "tested.json")
    header = "same_controls,lift_minus_cruise_engine_4,lift_minus_cruise_model_4\n"
    put(controls, "contexts.csv", header + "1,0,-1\n0,1,1\n")
    panel = lab.held_panel(tmp_path, 2)
    assert "held-controls/contexts.csv" in panel
    with pytest.raises(ValueError, match="recorded branches"):
        lab.held_panel(tmp_path, 1)
    put(controls, "contexts.csv", header + "1,1,-1\n0,1,1\n")
    with pytest.raises(ValueError, match="measured rewards"):
        lab.held_panel(tmp_path, 2)

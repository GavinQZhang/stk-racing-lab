"""Exercise free-line packaging and telemetry offline with synthetic winners."""

import csv
import importlib
import json
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import free_agent as agent
from scripts import play
from src.free_line import DIM
from src.sectors import STAGES, SectorActor
from tests.test_sector_agent import observation

LABELS = ["race-17-032", "race-37-064", "race-73-128"]


@pytest.fixture
def study(tmp_path):
    folder = tmp_path / "results/free"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(8)
    profiles = rng.normal(size=(2, 100))
    lines = rng.uniform(-3, 3, size=(len(LABELS), DIM))
    solo = folder.parent / "solo.npz"
    archive = folder / "lines.npz"
    np.savez(solo, profiles=profiles, candidates=profiles)
    np.savez(
        archive, **dict(zip(LABELS, lines, strict=True)), **{"win-17-096": -lines[0]}
    )
    lock = {
        "winners": {"overall": "race-mean", "win": "win-17", "race": "race-mean"},
        "members": {"race-mean": LABELS, "win-17": ["win-17-096"]},
        "profiles_sha256": agent.sha256(solo),
        "lines_sha256": agent.sha256(archive),
    }
    (folder / "frozen.json").write_text(json.dumps(lock))
    return tmp_path, profiles, lines


def test_baked_archive_matches_evaluation_and_resets_between_races(study, monkeypatch):
    root, profiles, lines = study
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root))
    name, labels, residual, baked = agent.selected(root)
    assert (name, labels) == ("race-mean", LABELS)
    expected = profiles.copy()
    expected[:, 12:56] += lines.mean(axis=0) / 1.25
    np.testing.assert_array_equal(residual, lines.mean(axis=0))
    np.testing.assert_array_equal(baked, expected)
    agent.main([])
    path = root / "agents/free-line.zip"
    rebuilt = root / "rebuilt.zip"
    agent.build(root, rebuilt)
    assert path.read_bytes() == rebuilt.read_bytes()

    folder = root / "isolated_line"
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert json.loads(z.read("members.json")) == {
            "name": name,
            "mode": "safe",
            "labels": LABELS,
        }
        z.extractall(folder)
    with np.load(folder / "policy.npz", allow_pickle=False) as saved:
        assert saved.files == ["profiles"]
        np.testing.assert_array_equal(saved["profiles"], expected)

    (root / "results").rename(root / "unavailable")
    entry = importlib.import_module(f"{folder.name}.pystk_actor")
    assert entry.env_name == "supertuxkart/full-v0"
    assert entry.player_name == "STK Racing Lab - Free Line"
    assert entry.SectorActor is not SectorActor
    runner = entry.get_actor(folder, None, None)
    state = entry.create_state()
    direct = SectorActor(expected, mode="safe")
    for distance in (0, *STAGES, 871):
        obs = observation(distance)
        np.testing.assert_equal(runner(state, obs), direct.act(obs))
    assert state["policy"].mode == "safe" and not state["policy"].members
    assert state["policy"].options == [0] * len(STAGES)
    fresh = entry.create_state()
    runner(fresh, observation(0))
    assert not fresh["policy"].decisions
    assert len(state["policy"].decisions) == len(STAGES)


def test_single_winner_from_alternate_folder(study):
    root, _, lines = study
    source = (root / "results/free").rename(root / "other")
    lock = source / "frozen.json"
    data = json.loads(lock.read_text())
    data["winners"]["overall"] = "win-17"
    lock.write_text(json.dumps(data))
    name, labels, residual, _ = agent.selected(root, source=source)
    assert (name, labels) == ("win-17", ["win-17-096"])
    np.testing.assert_array_equal(residual, -lines[0])


@pytest.mark.parametrize("path", ["solo.npz", "free/lines.npz"])
def test_rejects_edits_before_archiving(study, path):
    root, *_ = study
    (root / "results" / path).write_bytes(b"changed")
    dest = root / "invalid.zip"
    with pytest.raises(ValueError, match="frozen manifest"):
        agent.build(root, dest)
    assert not dest.exists()


@pytest.mark.parametrize(
    "labels", [[], LABELS * 2, ["win-17-096"], [LABELS[0], "race-17-064"]]
)
def test_rejects_invalid_ensemble(study, labels):
    root, *_ = study
    lock = root / "results/free/frozen.json"
    data = json.loads(lock.read_text())
    data["members"]["race-mean"] = labels
    lock.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid frozen"):
        agent.selected(root)


def test_play_reports_metres_without_action_probabilities(study, monkeypatch):
    root, _, lines = study
    trace = root / "trace.csv"
    kart = SimpleNamespace(
        id=0, position=1, speed=25, is_on_road=True, location=[0, 0, 2]
    )
    world = SimpleNamespace(time=10, karts=[kart])
    base = SimpleNamespace(world=world, kart_ix=0)
    audit = SimpleNamespace(prev_dist=870, length=880, events=[], s=[870])
    obs = observation(870)

    def evaluate(env, seed, actor, capture, subs):
        assert actor.mode == "safe" and not actor.members
        action = actor.act(obs)
        capture(base, obs, action, actor, audit, 1)
        panel = agent.LineDisplay.Panel("PGPE / FREE LINE", 2, seed)
        row = agent.LineDisplay(lines.mean(0)).row_data(
            base, obs, action, actor, audit, 0
        )
        image = panel.render(np.zeros((720, 1280, 3), np.uint8), obs, actor, audit, row)
        assert image.size == (1600, 900)
        return {"steps": 1}, []

    monkeypatch.setattr(
        play, "make_race", lambda *a, **kw: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(play, "evaluate", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["play", "--root", str(root), "--method", "free-line", "--trace", str(trace)],
    )
    play.main()
    meta = json.loads(trace.with_suffix(".json").read_text())
    assert (meta["method"], meta["mode"]) == ("race-mean", "free-line")
    assert not {"action_scores", "options", "decisions"} & meta.keys()
    with trace.open() as stream:
        (row,) = csv.DictReader(stream)
    assert not {"p0", "q0", "gate", "option"} & row.keys()
    assert float(row["residual_m"]) == pytest.approx(lines[:, [0, -1]].mean())

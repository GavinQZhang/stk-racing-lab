"""Exercise both competition archives on synthetic observations without STK."""

import importlib
import json
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import sector_agent as agent
from src.sectors import STAGES

CONTEXT = ["context-17-032", "context-37-064", "context-73-096"]
STATIC = ["static-17-128"]


@pytest.fixture
def trial(tmp_path):
    folder = tmp_path / "results/sectors"
    folder.mkdir(parents=True)
    solo = folder.parent / "solo.npz"
    profiles = np.random.default_rng(3).normal(size=(2, 100))
    np.savez(solo, profiles=profiles, candidates=profiles)
    weights = {}
    shapes = ((64, 64), (64,), (32, 64), (32,), (3, 32), (3,))
    for label, option in zip(CONTEXT + STATIC, (1, 2, 1, 2), strict=True):
        for i, shape in enumerate(shapes):
            weights[f"{label}.{i}"] = np.zeros(shape, np.float32)
        weights[f"{label}.5"][option] = 4
    actors = folder / "actors.npz"
    np.savez(actors, **weights)
    lock = {
        "winners": {
            "context": "context-vote",
            "static": "static-17",
            "overall": "static-17",
        },
        "members": {
            "context-vote": CONTEXT,
            "context-37": CONTEXT[1:2],
            "static-17": STATIC,
        },
        "actors_sha256": agent.sha256(actors),
        "profiles_sha256": agent.sha256(solo),
    }
    (folder / "frozen.json").write_text(json.dumps(lock))
    return tmp_path


def observation(distance):
    return {
        "phase": 3,
        "distance_down_track": np.array([distance], np.float32),
        "paths_start": np.array([[0, 0, -2]]),
        "paths_end": np.array([[0, 0, 60]]),
        "paths_width": np.array([10.0]),
        "velocity": np.array([0.0, 0.0, 25.0]),
        "energy": np.array([1.0]),
        "center_path_distance": np.array([0.0]),
        "skeed_factor": np.array([1.0]),
        "jumping": 0,
        "shield_time": np.array([0.0]),
        "attachment_time_left": np.array([0.0]),
        "powerup_type": 0,
        "attachment": 9,
        "powerup_count": 0,
        "items_position": [],
        "items_type": [],
        "karts_position": [],
    }


def test_standalone_archives_match_live_policy_and_reset_per_race(trial, monkeypatch):
    monkeypatch.chdir(trial)
    monkeypatch.syspath_prepend(str(trial))
    agent.main([])
    for tag, mode, labels, expected in (
        ("sectors", "context", CONTEXT, 1),
        ("sectors-static", "static", STATIC, 2),
    ):
        name, _, direct = agent.policy(trial, mode)
        archive = trial / "agents" / f"{tag}.zip"
        rebuilt = trial / "rebuilt.zip"
        agent.package(trial, name, rebuilt)
        assert rebuilt.read_bytes() == archive.read_bytes()
        folder = trial / f"standalone_{mode}"
        with ZipFile(archive) as zipped:
            assert zipped.testzip() is None
            assert json.loads(zipped.read("members.json")) == {
                "name": name,
                "mode": mode,
                "labels": labels,
            }
            zipped.extractall(folder)
        with np.load(folder / "policy.npz", allow_pickle=False) as saved:
            assert set(saved.files) == {"profiles"} | {
                f"{label}.{i}" for label in labels for i in range(6)
            }
        entry = importlib.import_module(f"{folder.name}.pystk_actor")
        assert entry.env_name == "supertuxkart/full-v0"
        assert entry.SectorActor is not agent.SectorActor
        play = entry.get_actor(folder, None, None)
        state = entry.create_state()
        for distance in STAGES:
            obs = observation(distance + 0.1)
            np.testing.assert_equal(play(state, obs), direct.act(obs))
        choices = state["policy"].decisions
        assert [option for _, option, _ in choices] == [expected] * len(STAGES)
        assert any(x[8:].any() for x, _, _ in choices) == (mode == "context")
        for actual, reference in zip(choices, direct.decisions, strict=True):
            np.testing.assert_equal(actual, reference)
        fresh = entry.create_state()
        play(fresh, observation(STAGES[0] + 0.1))
        assert len(fresh["policy"].decisions) == 1
        assert len(state["policy"].decisions) == len(STAGES)


def test_selection_defaults_aliases_and_pretraining_baselines(trial):
    assert agent.selected(trial)[:2] == ("context-vote", "context")
    assert agent.selected(trial, "overall")[:2] == ("static-17", "static")
    assert len(agent.selected(trial, "context-37")[2]) == 1
    with pytest.raises(ValueError, match="Unknown"):
        agent.policy(trial, "unqualified")
    (trial / "results/sectors").rename(trial / "evaluation")
    assert agent.selected(trial, source=trial / "evaluation")[0] == "context-vote"
    for kind in ("arc", "safe"):
        name, title, actor = agent.policy(trial, kind)
        assert (name, title) == (kind, kind.upper())
        actor.act(observation(STAGES[0] + 0.1))
        assert actor.decisions[0][1] == 0


@pytest.mark.parametrize("path", ["solo.npz", "sectors/actors.npz"])
def test_rejects_modified_policy_inputs_before_output(trial, path):
    (trial / "results" / path).write_bytes(b"changed")
    dest = trial / "invalid.zip"
    with pytest.raises(ValueError, match="frozen manifest"):
        agent.package(trial, "context", dest)
    assert not dest.exists()


def test_rejects_cross_mode_voting(trial):
    lock = trial / "results/sectors/frozen.json"
    meta = json.loads(lock.read_text())
    meta["members"]["context-vote"][0] = STATIC[0]
    lock.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Invalid frozen"):
        agent.selected(trial)

"""Exercise the cup worker and official loader without starting any engines."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pystk2_gymnasium.envs import kart_action_space

from scripts import check_agents, cup_race
from src.race import DT, TRACK, race_seed
from src.sectors import SectorActor
from src.sprint import SprintActor
from tests.test_check_agents import make_study
from tests.test_sector_agent import observation


@pytest.fixture
def engine(monkeypatch):
    base = SimpleNamespace(
        current_track=TRACK,
        laps=1,
        num_kart=4,
        kart_ix=3,
        max_paths=12,
        config=SimpleNamespace(difficulty=2, step_size=DT),
        agent=SimpleNamespace(use_ai=False),
    )
    env = SimpleNamespace(
        unwrapped=base,
        action_space=kart_action_space(),
        observation_space=None,
        close=Mock(),
    )

    def create(difficulty, *, ai):
        assert difficulty == 2
        base.agent.use_ai = ai
        return env

    def evaluate(race, seed, actor):
        assert race is env
        env.actor = actor
        if actor is not None:
            for phase in (0, 1, 2, 3):
                actor.act(
                    observation(80)
                    | {"phase": phase, "max_steer_angle": np.array([0.125])}
                )
        return {
            "seed": seed,
            "engine_seed": race_seed(seed),
            "steps": 4,
            "start": 4,
            "finished": 1,
            "truncated": 0,
            "rank": 1,
            "win": 1,
            "finish_s": 37.25,
        }, [{"rival": 2}, {"rival": 0}]

    monkeypatch.setattr(cup_race, "make_race", create)
    monkeypatch.setattr(cup_race, "evaluate", evaluate)
    return env


@pytest.mark.parametrize("name", check_agents.PACKAGES)
def test_zip_uses_the_cup_seed_and_course_without_changing_its_case(
    tmp_path, name, engine, monkeypatch
):
    root = Path(".") if name in check_agents.BASE else tmp_path
    if root == tmp_path:
        make_study(root, name)
    case = check_agents.prepare(root, tmp_path / name)
    original = Mock(wraps=check_agents.original)
    monkeypatch.setattr(check_agents, "original", original)
    row = cup_race.run_one((root, name, case, 23))
    original.assert_called_once_with(root, replace(case, seed=23))
    assert case.seed != 23
    assert engine.actor.steps == row["steps"] == 4
    assert row["method"] == name and row["difficulty"] == 2
    assert row["seed"] == 23 and row["engine_seed"] == race_seed(23)
    assert row["events"] == '[{"rival":2},{"rival":0}]'
    assert "options" not in row
    engine.close.assert_called_once()


@pytest.mark.parametrize("method", ["safe", "sprint-rule", "ai"])
def test_reference_selection_and_time_limit(engine, method, monkeypatch):
    evaluate = cup_race.evaluate

    def timeout(*args):
        stats, events = evaluate(*args)
        stats["truncated"] = 1
        return stats, events

    monkeypatch.setattr(cup_race, "evaluate", timeout)
    row = cup_race.run_one((Path("."), method, None, 23))
    assert engine.unwrapped.agent.use_ai == (method == "ai")
    if method == "safe":
        assert isinstance(engine.actor, SectorActor) and engine.actor.mode == "safe"
    elif method == "sprint-rule":
        assert isinstance(engine.actor, SprintActor)
    else:
        assert engine.actor is None
    assert (row["finished"], row["win"], row["rank"], row["finish_s"]) == (
        0,
        0,
        5,
        None,
    )
    engine.close.assert_called_once()


def test_wrong_grid_rejected_and_engine_closed(engine):
    engine.unwrapped.num_kart = 3
    with pytest.raises(ValueError, match="conditions"):
        cup_race.run_one((Path("."), "ai", None, 23))
    engine.close.assert_called_once()


def test_no_unverified_or_mislabeled_case_reaches_the_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cup_race, "make_race", lambda *a, **k: pytest.fail("engine opened")
    )
    case = check_agents.prepare(Path("."), tmp_path / "stk-racing-lab.zip")
    for method, sample in (("ai", case), ("world.zip", case), ("clone.zip", None)):
        with pytest.raises(ValueError):
            cup_race.run_one((Path("."), method, sample, 23))

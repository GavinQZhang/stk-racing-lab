"""ZIP import, selection, action parity and race evidence without starting STK."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pystk2_gymnasium.envs import kart_action_space

from scripts import check_agents as check
from src.sectors import STAGES
from src.sprint import DIM, HIDDEN
from tests.test_sector_agent import observation


def test_inventory_rejects_unknown_missing_and_symlinked_packages(tmp_path):
    for name in check.BASE:
        (tmp_path / name).touch()
    assert check.inventory(tmp_path, False) == list(check.BASE)
    with pytest.raises(ValueError, match="Missing required"):
        check.inventory(tmp_path, True)
    for name in check.PACKAGES:
        (tmp_path / name).touch()
    assert len(check.inventory(tmp_path, True)) == 13
    extra = tmp_path / "untested.ZIP"
    extra.touch()
    with pytest.raises(ValueError, match="Unrecognized"):
        check.inventory(tmp_path, False)
    extra.unlink()
    world = tmp_path / "world.zip"
    world.unlink()
    world.symlink_to("sprint.zip")
    with pytest.raises(ValueError, match="regular file"):
        check.inventory(tmp_path, True)


@pytest.mark.parametrize(
    "name, seed, difficulty",
    [("stk-racing-lab.zip", 9000, 1), ("lighthouse.zip", 21098, 2)],
)
def test_actual_primary_packages_pick_first_held_out_seed(
    tmp_path, name, seed, difficulty
):
    case = check.prepare(Path("."), tmp_path / name)
    assert case.payload == (Path("agents") / name).read_bytes()
    assert (case.seed, case.difficulty) == (seed, difficulty)
    assert case.expected["start"] == "4"
    assert int(case.expected["engine_seed"]) == check.race_seed(seed)


@pytest.mark.parametrize(
    "name", ["stk-racing-lab.zip", "lighthouse.zip", "level-2.zip"]
)
def test_package_sources_do_not_depend_on_launch_directory(name, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    case = check.prepare(root, tmp_path / name)
    assert case.payload == (root / "agents" / name).read_bytes()


def test_bad_rebuild_never_reaches_the_loader(tmp_path, monkeypatch):
    agent = tmp_path / "agents" / "stk-racing-lab.zip"
    agent.parent.mkdir()
    shutil.copytree("checkpoints", tmp_path / "checkpoints")
    agent.write_bytes(Path("agents/stk-racing-lab.zip").read_bytes() + b"modified")
    monkeypatch.setattr(check, "_entry", lambda *_: pytest.fail("unverified import"))
    with pytest.raises(ValueError, match="trusted rebuild"):
        check.prepare(tmp_path, tmp_path / agent.name)


def test_main_preflights_all_before_starting_any_race(monkeypatch):
    names = ["stk-racing-lab.zip", "lighthouse.zip"]

    def select(folder, complete):
        assert complete
        return names

    def prepare(root, dest):
        if dest.name == names[-1]:
            raise ValueError("changed archive")
        return object()

    monkeypatch.setattr(check, "inventory", select)
    monkeypatch.setattr(check, "prepare", prepare)
    monkeypatch.setattr(check, "isolated", lambda *_: pytest.fail("started too early"))
    with pytest.raises(SystemExit) as exit_info:
        check.main(["--complete"])
    assert exit_info.value.code == 2


def make_study(root, name):
    """Build frozen synthetic candidates for the three portable actor families."""
    study, key, d = check.PACKAGES[name]
    folder = root / "results" / study
    folder.mkdir(parents=True)
    agents = root / "agents"
    agents.mkdir()
    method = {
        "sprint": "ppo-mixed-vote",
        "efficiency": f"{key}-37-064",
        "transfer": "tune-17-032",
        "sectors": f"{key}-vote",
        "free": "race-mean",
    }[study]
    labels = (
        [method]
        if study in ("transfer", "efficiency")
        else [f"{method.split('-')[0]}-{n}-032" for n in (17, 37, 73)]
    )
    meta = {
        "winners": {key: method},
        "members": {method: labels},
        "split": {"test": [41, 40]},
    }
    if study in ("sectors", "free"):
        solo = folder.parent / "solo.npz"
        np.savez(solo, profiles=np.zeros((2, 100)))
        meta["profiles_sha256"] = check.sha256(solo)
    if study == "free":
        lines = folder / "lines.npz"
        np.savez(
            lines, **{label: np.full(44, i * 0.5) for i, label in enumerate(labels)}
        )
        meta["lines_sha256"] = check.sha256(lines)
    else:
        shapes = (
            ((64, 64), (64,), (32, 64), (32,), (3, 32), (3,))
            if study == "sectors"
            else (
                (HIDDEN, DIM),
                (HIDDEN,),
                (HIDDEN, HIDDEN),
                (HIDDEN,),
                (9, HIDDEN),
                (9,),
            )
        )
        weights = {}
        for label, choice in zip(labels, (1, 2, 2)):
            for j, shape in enumerate(shapes):
                weights[f"{label}.{j}"] = np.zeros(shape, np.float32)
            weights[f"{label}.5"][choice] = 5.0
        actors = folder / "actors.npz"
        np.savez(actors, **weights)
        meta["actors_sha256"] = check.sha256(actors)
    (folder / "frozen.json").write_text(json.dumps(meta))
    table = folder / "test.csv"
    table.write_text(
        "method,difficulty,seed,engine_seed,start\n"
        + "".join(f"{method},{d},{s},{check.race_seed(s)},4\n" for s in (40, 41))
    )
    check._rebuild(root, agents / name)
    return table


@pytest.mark.parametrize("name", [n for n in check.PACKAGES if n not in check.BASE])
def test_actual_zip_loader_matches_multistep_policy_and_reset(tmp_path, name):
    make_study(tmp_path, name)
    case = check.prepare(tmp_path, tmp_path / name)
    assert case.seed == 41
    assert case.difficulty == (1 if name == "level-1.zip" else 2)
    direct = check.original(tmp_path, case)
    # A later change of the public path cannot change the verified snapshot.
    (tmp_path / "agents" / name).write_bytes(b"changed after verification")
    env = SimpleNamespace(observation_space=None, action_space=kart_action_space())
    with check._entry(case) as entry:
        actor = check.CheckedActor(entry, env, direct)
        for i, distance in enumerate([0, 0, 0, *STAGES, 871]):
            obs = observation(distance)
            obs.update(phase=min(i, 3), max_steer_angle=np.array([0.125]))
            actor.act(obs)
            packed = actor.state["policy"]
            assert type(packed) is not type(direct)
            if case.study not in ("sectors", "free") and i >= 2:
                assert packed.left == 2 - (i - 2) % 3
                assert packed.choice == (2 if case.study == "sprint" else 1)
        actor.check_reset()
        reset = check.CheckedActor(entry, env, check.original(tmp_path, case))
        reset.act(obs | {"distance_down_track": np.array([0.0])})
        assert reset.state["policy"] is not packed
        assert reset.state["policy"].driver.ticks == 1
        assert packed.driver.ticks == 10


@pytest.mark.parametrize("problem", ["missing", "duplicate", "start", "engine"])
def test_requires_one_matching_p4_reference(tmp_path, problem):
    table = make_study(tmp_path, "sprint.zip")
    header, other, expected = table.read_text().splitlines()
    rows = {
        "missing": [],
        "duplicate": [expected] * 2,
        "start": [expected[:-1] + "1"],
        "engine": [expected.rsplit(",", 2)[0] + ",0,4"],
    }
    table.write_text("\n".join([header, other, *rows[problem]]) + "\n")
    with pytest.raises(ValueError, match="test row|starting grid"):
        check.prepare(tmp_path, tmp_path / "sprint.zip")


def test_first_disagreeing_action_fails_even_if_macro_choice_matches(tmp_path):
    case = check.prepare(Path("."), tmp_path / "stk-racing-lab.zip")
    env = SimpleNamespace(observation_space=None, action_space=kart_action_space())
    with check._entry(case) as entry:
        actor = check.CheckedActor(entry, env, check.original(Path("."), case))
        original = actor.play

        def edited(state, obs):
            return original(state, obs) | {"nitro": 1}

        actor.play = edited
        with pytest.raises(ValueError, match="nitro differs at tick 1"):
            actor.act({"phase": 0})


def test_replay_compares_every_field_and_ordered_events():
    case = SimpleNamespace(
        name="sectors.zip",
        expected={
            "options": "00001202",
            "finish_s": "38.5000",
            "events": '[{"rival":2},{"rival":1}]',
        },
    )
    row = {
        "options": "00001202",
        "finish_s": 38.5,
        "events": [{"rival": 2}, {"rival": 1}],
    }
    check.compare(case, row)
    for field, value in [
        ("options", "00001201"),
        ("events", row["events"][::-1]),
        ("finish_s", 38.5001),
        ("extra", 0),
    ]:
        with pytest.raises(ValueError, match=field):
            check.compare(case, row | {field: value})

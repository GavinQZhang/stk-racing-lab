"""Replay each published agent ZIP from P4 against its first held-out race.

Run from the trusted source checkout. Only byte-identical local rebuilds of
known packages are eligible for import. No downloaded code or remote services
are needed. Each ZIP drives one fresh headless engine at 10 Hz while the
original controller checks every command on the same observation stream.
"""

import argparse
import csv
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import free_agent, package_agent, sector_agent, sprint_agent
from scripts.evaluate import policy
from scripts.freeze import sha256
from src.isolation import isolated
from src.line import attach
from src.race import DT, TRACK, make_race, race_seed
from src.rollout import evaluate
from src.sectors import SectorActor

BASE = {
    "stk-racing-lab.zip": ("main", "deployed", 1),
    "lighthouse.zip": ("line", "line-ddqn", 2),
}
PACKAGES = {
    **BASE,
    **{
        tag + ".zip": (study, key, 1 if tag == "level-1" else 2)
        for study, packages in sprint_agent.PACKAGES.items()
        for tag, key in packages
    },
    **{tag + ".zip": ("sectors", key, 2) for tag, key in sector_agent.PACKAGES},
    "free-line.zip": ("free", "overall", 2),
}


@dataclass(frozen=True)
class Case:
    name: str
    study: str
    key: str
    difficulty: int
    method: str
    seed: int
    expected: dict = field(repr=False)
    payload: bytes = field(repr=False)


def inventory(folder, complete):
    """Fail closed before importing anything from the agent directory."""
    names = {p.name for p in folder.iterdir() if p.suffix.lower() == ".zip"}
    unknown = names - PACKAGES.keys()
    missing = (PACKAGES if complete else BASE).keys() - names
    if unknown:
        raise ValueError(f"Unrecognized agent ZIPs: {sorted(unknown)}")
    if missing:
        raise ValueError(f"Missing required agent ZIPs: {sorted(missing)}")
    for name in names:
        if (folder / name).is_symlink() or not (folder / name).is_file():
            raise ValueError(f"Expected a regular file: {name}")
    return [name for name in PACKAGES if name in names]


def _json(path):
    return json.loads(path.read_text())


def _rebuild(root, dest):
    study, key, _ = PACKAGES[dest.name]
    results = root / "results"
    folder = results / study
    if study in ("main", "line"):
        models = root / "checkpoints"
        meta = _json(models / "manifest.json")
        method = meta["deployed"]
        weights = models / f"{method}.npz"
        digest = sha256(weights)
        if digest != meta["models"][method]["sha256"]:
            raise ValueError("Weights differ from the frozen manifest")
        if study == "main":
            package_agent.package(dest, weights)
            return method, meta["test"], results / "races.csv"
        profile = folder / "profile.json"
        line = _json(profile)
        if line["base"] != method or line["sha256"] != digest:
            raise ValueError("Line profile belongs to a different model")
        package_agent.package(dest, weights, profile)
        return key, _json(folder / "search.json")["split"]["test"], folder / "test.csv"
    frozen = _json(folder / "frozen.json")
    if study == "sectors":
        sector_agent.package(root, key, dest)
    elif study == "free":
        free_agent.build(root, dest)
    else:
        sprint_agent.package(folder, key, dest)
    return frozen["winners"][key], frozen["split"]["test"], folder / "test.csv"


def prepare(root, dest):
    """Snapshot published bytes so the loader never reopens a mutable ZIP."""
    name = dest.name
    study, key, difficulty = PACKAGES[name]
    method, seeds, table = _rebuild(root, dest)
    rebuilt = dest.read_bytes()
    with (root / "agents" / name).open("rb") as stream:
        payload = stream.read(len(rebuilt) + 1)
    if (
        hashlib.sha256(payload).digest() != hashlib.sha256(rebuilt).digest()
        or payload != rebuilt
    ):
        raise ValueError(
            f"{name} differs from the trusted rebuild. Refusing to load it."
        )
    if not seeds:
        raise ValueError(f"Empty test panel for {study}")
    seed = seeds[0]
    with table.open(newline="") as source:
        rows = [
            row
            for row in csv.DictReader(source, strict=True)
            if row["method"] == method
            and int(row["seed"]) == seed
            and int(row["difficulty"]) == difficulty
            and (study != "main" or (row["split"] == "test" and row["karts"] == "4"))
        ]
    if len(rows) != 1:
        raise ValueError(f"Expected one test row for {name}, found {len(rows)}")
    expected = rows[0]
    if int(expected["start"]) != 4 or int(expected["engine_seed"]) != race_seed(seed):
        raise ValueError(f"Incorrect starting grid or engine seed for {name}")
    return Case(name, study, key, difficulty, method, seed, expected, payload)


def original(root, case):
    if case.study in ("main", "line"):
        actor = policy(root, "deployed")(case.seed)
        if case.study == "line":
            attach(actor, root / "results/line/profile.json")
        return actor
    if case.study == "sectors":
        method, _, actor = sector_agent.policy(root, case.key)
    elif case.study == "free":
        method, _, _, profiles = free_agent.selected(root)
        actor = SectorActor(profiles, mode="safe")
    else:
        method, _, actor = sprint_agent.policy(root / "results" / case.study, case.key)
    if method != case.method:
        raise ValueError(f"Winner changed during verification of {case.name}")
    return actor


@contextmanager
def _entry(case):
    """Use the pinned official ZIP loader and its relative import handling."""
    from pystk2_gymnasium.cli.race import load_agent

    if PACKAGES.get(case.name) != (case.study, case.key, case.difficulty):
        raise ValueError(f"Unrecognized agent ZIP: {case.name}")
    with TemporaryDirectory() as work:
        path = Path(work) / case.name
        path.write_bytes(case.payload)
        extractions = []
        try:
            entry = load_agent(str(path), extractions)
            if entry.env_name != "supertuxkart/full-v0" or entry.get_wrappers:
                raise ValueError(f"Unexpected observation contract for {case.name}")
            yield entry
        finally:
            for folder in extractions:
                folder.cleanup()


class CheckedActor:
    """Send only the ZIP's actions to the game, checking the original in lockstep."""

    def __init__(self, entry, env, direct):
        self.play = entry.get_actor(
            entry.module_dir, env.observation_space, env.action_space
        )
        self.create_state = entry.create_state
        self.state = self.create_state()
        self.space = env.action_space
        self.direct = direct
        self.steps = 0

    def act(self, obs):
        self.steps += 1
        expected = self.direct.act(obs)
        action = self.play(self.state, obs)
        if not self.space.contains(action) or action.keys() != expected.keys():
            raise ValueError(f"Invalid action at tick {self.steps}")
        for key, value in expected.items():
            actual = np.asarray(action[key])
            if actual.dtype != np.asarray(value).dtype or not np.array_equal(
                actual, value
            ):
                raise ValueError(
                    f"{key} differs at tick {self.steps}: {actual} vs {value}"
                )
        packed = self.state["policy"]
        if isinstance(self.direct, SectorActor):
            if packed.options != self.direct.options or len(packed.decisions) != len(
                self.direct.decisions
            ):
                raise ValueError(f"Sector decisions differ at tick {self.steps}")
        elif (packed.choice, packed.left) != (self.direct.choice, self.direct.left):
            raise ValueError(f"Macro action or hold time differs at tick {self.steps}")
        return action

    def check_reset(self):
        if self.create_state() != {} or "policy" not in self.state:
            raise ValueError("Agent state was shared across races")


def compare(case, live):
    saved = {
        key: value if key in ("method", "options") else json.loads(value or "null")
        for key, value in case.expected.items()
        if key not in ("karts", "split")
    }
    if saved != live:
        fields = sorted(
            k
            for k in saved.keys() | live.keys()
            if k not in saved or k not in live or saved[k] != live[k]
        )
        raise ValueError(
            f"{case.name} differs from the test table: {', '.join(fields)}"
        )


def race(case):
    with _entry(case) as entry:
        env = make_race(case.difficulty)
        try:
            actor = CheckedActor(entry, env, original(Path("."), case))
            stats, events = evaluate(env, case.seed, actor)
            actor.check_reset()
            base = env.unwrapped
            if (
                base.current_track != TRACK
                or base.config.difficulty != case.difficulty
                or base.max_paths != 12
                or not np.isclose(base.config.step_size, DT)
                or stats["start"] != 4
                or actor.steps != stats["steps"]
            ):
                raise ValueError(
                    f"Unexpected race configuration or tick count for {case.name}"
                )
            if case.study in ("sectors", "free"):
                if stats["truncated"]:
                    stats.update(finished=0, rank=5, win=0, finish_s=None)
                decisions = actor.state["policy"].decisions
                stats["options"] = "".join(str(option) for _, option, _ in decisions)
            live = dict(
                method=case.method, difficulty=case.difficulty, **stats, events=events
            )
            compare(case, live)
            return live
        finally:
            env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--complete", action="store_true", help="Require all study ZIPs"
    )
    args = parser.parse_args(argv)
    root = Path(".")
    if not __debug__ or root.resolve() != Path(__file__).resolve().parents[1]:
        parser.error("Run Python without -O from the trusted repository root")
    try:
        names = inventory(root / "agents", args.complete)
        # Check the complete inventory before any ZIP import or engine call.
        with TemporaryDirectory() as work:
            cases = [prepare(root, Path(work) / name) for name in names]
        print(
            f"Verified {len(cases)}/{len(PACKAGES)} local ZIPs. Starting P4 replays.",
            flush=True,
        )
        for case, row in zip(cases, isolated(race, cases, 1), strict=True):
            print(
                "MATCH",
                case.name,
                case.method,
                f"d={case.difficulty}",
                f"seed={case.seed}",
                f"engine_seed={row['engine_seed']}",
                f"ticks={row['steps']}",
                f"P4 -> P{row['rank']}",
                f"finish_s={row['finish_s']}",
                f"passes={row['passes']}",
                flush=True,
            )
    except (
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        AssertionError,
        ImportError,
        csv.Error,
    ) as e:
        parser.error(str(e) or "Agent replay failed")


if __name__ == "__main__":
    main()

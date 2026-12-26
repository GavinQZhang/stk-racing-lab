"""Evaluate all terminal-value weights on paired races with greedy pace counts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts import free_eval, guarded_eval, sector_eval, sprint_eval
from scripts.guarded_eval import digest
from scripts.sector_eval import lock
from scripts.sprint_eval import load
from src.driver import HOLD
from src.race import make_race, race_seed
from src.rollout import evaluate as rollout
from src.sprint import SprintActor, load_members

FIELDS = [*sector_eval.FIELDS[:-1], "decisions", "lifts"]


class CountedActor(SprintActor):
    """Count greedy requests once per decision, including the last partial hold."""

    def __init__(self, params):
        super().__init__(params)
        self.decisions = self.lifts = 0

    def act(self, obs):
        choose = self.left == 0 and obs["phase"] >= 2
        action = super().act(obs)
        if choose:
            self.decisions += 1
            self.lifts += int(self.choice % 3 == 0)
        return action


def run_one(job):
    _, method, archive, difficulty, seed = job
    actor = CountedActor(load_members(archive, [method])[0])
    env = make_race(difficulty)
    try:
        stats, events = rollout(env, seed, actor)
        if env.unwrapped.config.difficulty != difficulty:
            raise ValueError("Unexpected race difficulty")
        return dict(
            method=method,
            difficulty=difficulty,
            **stats,
            events=json.dumps(events, separators=(",", ":")),
            decisions=actor.decisions,
            lifts=actor.lifts,
        )
    finally:
        env.close()


def split_ids(root):
    """Exclude earlier studies and collisions within the new 16-bit panel."""
    cfg = load(root / "configs/tail.json")
    used = sector_eval.used_seeds(root)
    for panel in (
        *sector_eval.split_ids(root, load(root / "configs/sectors.json")).values(),
        *free_eval.split_ids(root, load(root / "configs/free_line.json")).values(),
        guarded_eval.split_ids(root),
    ):
        used.update(map(race_seed, panel))
    if not 0 < cfg["panel"] <= 2**16 - len(used):
        raise ValueError("Insufficient unused engine identities")
    seeds = []
    for seed in range(cfg["seed_start"], 2**32):
        engine = race_seed(seed)
        if engine not in used:
            used.add(engine)
            seeds.append(seed)
            if len(seeds) == cfg["panel"]:
                return seeds
    raise ValueError("Insufficient unused wrapper seeds")


def plan(root, out):
    cfg = load(root / "configs/tail.json")
    study = load(root / "configs/imagination.json")
    archive = out / "actors.npz"
    switch = cfg["switch_after"]
    labels = {
        f"{arm}-{seed}-{epoch:03d}": (arm, seed, epoch)
        for arm in cfg["variants"]
        for seed in study["seeds"]
        for epoch in cfg["checkpoints"]
    }
    if (
        "full" not in cfg["variants"]
        or min(cfg["checkpoints"]) != switch
        or len(labels)
        != len(cfg["variants"]) * len(study["seeds"]) * len(cfg["checkpoints"])
    ):
        raise ValueError("Invalid shared checkpoint schedule")
    actors = dict(zip(labels, load_members(archive, labels), strict=True))
    entries = {}
    for name, (arm, seed, epoch) in labels.items():
        if epoch == switch and arm != "full":
            reference = actors[f"full-{seed}-{epoch:03d}"]
            if not all(
                np.array_equal(a, b)
                for a, b in zip(actors[name], reference, strict=True)
            ):
                raise ValueError(f"Different shared checkpoint for {name}")
        else:
            entries[name] = archive
    seeds = split_ids(root)
    return entries, {
        "config_sha256": {
            name: digest(root / "configs" / name)
            for name in ("tail.json", "imagination.json", "sprint.json")
        },
        "sources_sha256": {
            name: digest(out / name)
            for name in ("actors.npz", "setup.json", "train.csv", "updates.csv")
        },
        "methods": list(entries),
        "policy": "greedy",
        "difficulties": [1, 2],
        "seeds": seeds,
        "engine_seeds": list(map(race_seed, seeds)),
    }


def checked(path, entries, seeds, partial=False):
    size = path.stat().st_size if path.exists() else 0
    if size:
        with path.open("rb") as f:
            f.seek(-1, 2)
            if f.read() != b"\n":
                raise ValueError(f"Incomplete final row in {path}")
    try:
        rows = sprint_eval.checked(path, entries, seeds, partial=partial)
        if size and not rows:
            raise ValueError("Header without races")
        for row in rows:
            done, steps = int(row["finished"]), int(row["steps"])
            decisions = int(row["decisions"])
            if not (
                list(row) == FIELDS
                and 0 < steps <= 1500
                and 0 < decisions <= math.ceil(steps / HOLD)
                and 0 <= int(row["lifts"]) <= decisions
                and done in (0, 1)
                and int(row["truncated"]) == 1 - done
                and (
                    1 <= int(row["rank"]) <= 4 and 0 < float(row["finish_s"]) <= 150
                    if done
                    else int(row["rank"]) == 5
                )
                and 0 <= float(row["offroad"]) <= 1
                and 0 <= int(row["rescues"]) <= steps
                and all(
                    math.isfinite(float(row[k]))
                    for k in ("reward", "env_return", "max_progress_m", "progress_m")
                )
                and int(row["late_passes"])
                == sum(e["ahead_s"] >= 5 for e in json.loads(row["events"]))
            ):
                raise ValueError("Invalid result or pace counts")
    except (AssertionError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid or incomplete races in {path}") from exc
    return rows


def evaluate(root, out, workers):
    manifest, tested = out / "manifest.json", out / "tested.json"
    test = out / "test.csv"
    entries, spec = plan(root, out)
    seeds = spec["seeds"]
    active = workers > 0 and not tested.exists()
    lock(manifest, spec, active and not test.exists())
    if active:
        if test.exists():
            checked(test, entries, seeds, partial=True)
        sprint_eval.collect(root, test, entries, seeds, workers, runner=run_one)
        lock(manifest, plan(root, out)[1], False)
    rows = checked(test, entries, seeds)
    lock(
        tested,
        {"manifest_sha256": digest(manifest), "test_sha256": digest(test)},
        active,
    )
    return rows


def verify(root, out):
    """Read and check the locked results without launching any races."""
    return evaluate(root, out, 0)


def run(args):
    if args.verify:
        return verify(args.root, args.out)
    if args.workers < 1:
        raise ValueError("Use at least one worker")
    return evaluate(args.root, args.out, args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("runs/tail-eval"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    print("Verified paired races", len(run(parser.parse_args())))

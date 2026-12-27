"""Find and package hard, sector and model-based races on reserved recording seeds."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from scripts.analyze import read, write
from scripts.showcase import encode, ffmpeg, web_copy
from scripts.sprint_agent import selected
from scripts.sprint_eval import load
from src.isolation import isolated
from src.race import make_race, race_seed
from src.rollout import evaluate
from src.sprint import SprintActor


def candidate(job):
    name, members, difficulty, seed = job
    if isinstance(members, dict):
        from src.sectors import SectorActor

        driver = SectorActor(**members)
    else:
        driver = SprintActor.team(members)
    env = make_race(difficulty, substeps=3)
    changes = contest = 0
    last_lead = 0.0
    rank = 4
    choices = set()

    def observe(base, obs, command, actor, audit, frame):
        nonlocal changes, contest, last_lead, rank
        t = float(base.world.time)
        if t >= 5.0:
            if hasattr(actor, "decisions"):
                if actor.decisions:
                    choices.add(actor.decisions[-1][1])
            else:
                choices.add(actor.choice)
            contest += min(abs(audit.s[3] - audit.s[k]) for k in range(3)) < 5.0
        place = base.world.karts[3].position
        if (rank == 1) != (place == 1):
            changes += 1
            if place == 1:
                last_lead = t
        rank = place

    try:
        r, events = evaluate(env, seed, driver, observe, substeps=3)
        for key in ("reward", "env_return"):
            del r[key]
        return dict(
            method=name,
            difficulty=difficulty,
            **r,
            close_s=round(contest / 30, 3),
            lead_changes=changes,
            choices=len(choices),
            last_lead=round(last_lead, 4),
            events=json.dumps(events, separators=(",", ":")),
        )
    finally:
        env.close()


def catalog(kind, root):
    if kind == "sectors":
        from scripts.sector_agent import selected as sector_selected

        name, mode, members, profiles = sector_selected(root)
        seeds = load(root / "results/sectors/frozen.json")["split"]["camera"]
        args = {"profiles": profiles, "members": members, "mode": mode}
        return "sectors", seeds, name, args
    place = "efficiency" if kind == "world" else "sprint"
    tag = "world" if kind == "world" else "2"
    folder = root / "results" / place
    seeds = load(folder / "frozen.json")["split"]["camera"]
    name, _, actors = selected(folder, tag)
    return place, seeds, name, actors


def priority(r):
    return (
        int(r["win"]),
        int(r["passes"]),
        -int(r["rescues"]),
        int(r["late_passes"]),
        int(float(r["last_lead"]) >= 25),
        min(int(r["lead_changes"]), 5),
        float(r["close_s"]),
        int(r["choices"]),
        float(r["last_lead"]),
    )


def scout(a):
    _, seeds, name, actors = catalog(a.kind, a.root)
    path = a.dest / "camera.csv"
    prior = read(path) if path.exists() else []
    assert [int(r["seed"]) for r in prior] == seeds[: len(prior)]
    assert all(
        r["method"] == name and int(r["difficulty"]) == a.difficulty for r in prior
    )
    jobs = [(name, actors, a.difficulty, s) for s in seeds[len(prior) :]]
    if jobs:
        for row in isolated(candidate, jobs, a.workers):
            prior.append(row)
            write(path.with_suffix(".tmp"), prior)
            path.with_suffix(".tmp").replace(path)
    assert len(prior) == len(seeds)
    for r in sorted(prior, key=priority, reverse=True)[:8]:
        print(
            "seed",
            r["seed"],
            "P",
            r["rank"],
            "passes",
            r["passes"],
            "lead",
            r["last_lead"],
            "close",
            r["close_s"],
            "changes",
            r["lead_changes"],
        )


def release(a):
    _, seeds, name, _ = catalog(a.kind, a.root)
    src = a.recording
    meta = load(src.with_suffix(".json"))
    assert meta["seed"] in seeds and meta["engine_seed"] == race_seed(meta["seed"])
    assert meta["method"] == name and meta["difficulty"] == a.difficulty
    assert (
        meta["start"] == 4
        and meta["fps"] == 30
        and meta["action_scores"] == "probabilities"
    )
    assert meta["steps"] == len(read(src.with_suffix(".csv")))
    for ext in (".json", ".csv"):
        shutil.copyfile(src.with_suffix(ext), a.dest / (a.kind + ext))
    full = a.dest / (a.kind + ".mp4")
    ffmpeg("-i", src, "-g", 60, *encode(3700), full)
    web_copy(src, a.dest, a.kind + "-")
    for file in (full, a.dest / (a.kind + "-stream.mp4")):
        assert file.stat().st_size < 24990000
        print(file, round(file.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--kind", choices=("hard", "world", "sectors"), required=True)
    p.add_argument("--difficulty", type=int, choices=(1, 2), default=2)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--recording", type=Path)
    args = p.parse_args()
    if args.kind in ("hard", "sectors") and args.difficulty != 2:
        p.error("Hard footage requires level 2")
    args.dest.mkdir(parents=True, exist_ok=True)
    if args.recording:
        release(args)
    else:
        scout(args)

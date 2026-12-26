"""Find compelling footage on a separate split. Never select a policy from these runs."""

import argparse
import csv
import json
from pathlib import Path

from scripts.evaluate import policy
from src.isolation import isolated
from src.race import make_race, race_seed, training_seeds
from src.rollout import evaluate


def camera_seeds(manifest, count=48):
    used = {race_seed(s) for s in training_seeds()}
    for split in ("validation", "deployment_panel", "test", "extra_medium"):
        used.update(map(race_seed, manifest[split]))
    seeds = []
    for seed in range(12000, 18000):
        engine_seed = race_seed(seed)
        if engine_seed not in used:
            seeds.append(seed)
            used.add(engine_seed)
        if len(seeds) == count:
            return seeds
    raise ValueError("Too many camera seeds")


def scout(job):
    root, seed = job
    driver = policy(root, "deployed")(seed)
    env = make_race(1, substeps=3)
    contest = lead_changes = 0
    rank = 4
    actions = set()

    def observe(base, obs, command, actor, audit, frame):
        nonlocal contest, lead_changes, rank
        if base.world.time >= 5.0:
            actions.add(actor.choice)
            contest += min(abs(audit.s[3] - audit.s[i]) for i in range(3)) < 5.0
        place = base.world.karts[3].position
        lead_changes += int((rank == 1) != (place == 1))
        rank = place

    try:
        r, events = evaluate(env, seed, driver, observe, substeps=3)
        for key in ("reward", "env_return"):
            del r[key]
        return dict(
            **r,
            close_s=round(contest / 30, 3),
            lead_changes=lead_changes,
            choices=len(actions),
            events=json.dumps(events, separators=(",", ":")),
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/camera.csv"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    manifest = json.loads((a.root / "checkpoints/manifest.json").read_text())
    jobs = [(a.root, s) for s in camera_seeds(manifest)]
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x", newline="") as f:
        writer = None
        for row in isolated(scout, jobs, a.workers):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row["seed"], row["rank"], row["passes"], row["close_s"], flush=True)

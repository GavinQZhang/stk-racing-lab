"""Cross-entropy policy search on top of a frozen tactical policy.

Training reuses simulator processes for speed. Validation and testing use one
fresh process per race. This study is separate from the original DDQN benchmark.
"""

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.evaluate import policy
from scripts.scout import camera_seeds
from src.line import SPECS, LineDriver, decode
from src.race import make_race, race_seed, training_seeds
from src.rollout import evaluate

DEFAULTS = {
    "seed": 426,
    "population": 32,
    "elite": 8,
    "solo": 12,
    "traffic": 16,
    "traffic_pairs": 3,
}


def splits(root, cfg):
    meta = json.loads((root / "checkpoints/manifest.json").read_text())
    used = {race_seed(i) for i in [*training_seeds(), *camera_seeds(meta), 20011]}
    for name in ("validation", "test", "deployment_panel", "extra_medium"):
        used.update(map(race_seed, meta[name]))
    n = cfg["solo"] + cfg["traffic"] * cfg["traffic_pairs"]
    fresh = []
    for i in range(21000, 40000):
        if race_seed(i) not in used:
            fresh.append(i)
            used.add(race_seed(i))
        if len(fresh) == n + 120:
            break
    assert len(fresh) == n + 120
    return {
        "base": meta["deployed"],
        "weight": meta["models"][meta["deployed"]]["sha256"],
        "training": fresh[:n],
        "validation": fresh[n : n + 20],
        "test": fresh[n + 20 :],
    }


def init_worker(root, karts):
    global env, new_actor
    new_actor = policy(root, "deployed")
    env = make_race(1, karts=karts)


def score_candidate(task):
    index, z, seeds = task
    profile = decode(z)
    rows = []
    for seed in seeds:
        for d in (1, 2):
            env.unwrapped.difficulty = d
            actor = new_actor(seed)
            actor.driver = LineDriver(profile)
            r, _ = evaluate(env, seed, actor)
            assert env.unwrapped.config.difficulty == d
            # Smaller is better. Both race time and terminal rank matter.
            cost = (r["finish_s"] or 150) + 8 * r["offroad"] + 4 * r["rescues"]
            if env.unwrapped.num_kart > 1:
                cost += 1.8 * (r["rank"] - 1) + 0.7 * (1 - r["win"])
            rows.append(dict(candidate=index, difficulty=d, cost=round(cost, 6), **r))
    return rows


def iteration(root, cfg, split, phase, i, rng, mean, sd, pool):
    count = cfg["population"]
    noise = rng.standard_normal((count // 2, len(mean)))
    # Antithetic candidate pairs and a measured center at every generation.
    trial = mean + sd * np.vstack([noise, -noise])
    trial[0] = mean
    trial[count // 2] = 0
    trial = np.clip(trial, -3.0, 3.0)
    if phase == "solo":
        seeds = split["training"][i : i + 1]
    else:
        start = cfg["solo"] + i * cfg["traffic_pairs"]
        seeds = split["training"][start : start + cfg["traffic_pairs"]]
    jobs = [(k, z, seeds) for k, z in enumerate(trial)]
    raw = pool.map(score_candidate, jobs, chunksize=1)
    scores = np.asarray([np.mean([r["cost"] for r in group]) for group in raw])
    best = np.argsort(scores, kind="stable")[: cfg["elite"]]
    samples = trial[best]
    mean = 0.25 * mean + 0.75 * samples.mean(axis=0)
    sd = np.clip(
        0.42 * sd + 0.58 * samples.std(axis=0), 0.20 if phase == "solo" else 0.12, 1.25
    )
    result = {
        "phase": phase,
        "generation": i + 1,
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        "elite": best.tolist(),
        "candidates": trial.tolist(),
        "rng": rng.bit_generator.state,
    }
    return result, [r for group in raw for r in group], scores


def fit(root, out, cfg, workers):
    out.mkdir(parents=True, exist_ok=True)
    spec = {"settings": cfg, "split": splits(root, cfg), "variables": list(SPECS)}
    config = out / "search.json"
    if config.exists():
        if json.loads(config.read_text()) != spec:
            raise ValueError("Mismatched checkpoint, configuration or splits")
    else:
        config.write_text(json.dumps(spec, indent=2) + "\n")
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    rng = np.random.default_rng(cfg["seed"])
    mean = np.zeros(len(SPECS))
    sd = np.ones_like(mean)
    for phase, n in [("solo", 1), ("traffic", 4)]:
        if phase == "traffic":
            sd = np.maximum(sd, 0.60)
        with ctx.Pool(workers, initializer=init_worker, initargs=(root, n)) as pool:
            for i in range(cfg[phase]):
                label = f"{phase}-{i + 1:02d}"
                checkpoint = out / (label + ".json")
                log = out / (label + ".csv")
                if checkpoint.exists() and log.exists():
                    data = json.loads(checkpoint.read_text())
                    rng.bit_generator.state = data["rng"]
                    print("Read completed generation", label, flush=True)
                else:
                    data, rows, scores = iteration(
                        root, cfg, spec["split"], phase, i, rng, mean, sd, pool
                    )
                    with log.open("w", newline="") as f:
                        writer = csv.DictWriter(
                            f, fieldnames=rows[0].keys(), lineterminator="\n"
                        )
                        writer.writeheader()
                        writer.writerows(rows)
                    temp = checkpoint.with_suffix(".tmp")
                    temp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
                    temp.replace(checkpoint)
                    print(
                        label,
                        "base {:.3f} center {:.3f} elite {:.3f} min {:.3f}".format(
                            scores[cfg["population"] // 2],
                            scores[0],
                            scores[data["elite"]].mean(),
                            scores.min(),
                        ),
                        flush=True,
                    )
                mean, sd = map(np.asarray, (data["mean"], data["sd"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/line"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    config = (
        DEFAULTS
        if not a.smoke
        else dict(DEFAULTS, population=4, elite=2, solo=1, traffic=1, traffic_pairs=1)
    )
    fit(a.root, a.out, config, a.workers)

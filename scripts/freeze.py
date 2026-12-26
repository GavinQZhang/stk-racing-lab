"""Freeze deployment using validation only. Archive the full sweep for all runs."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from src.isolation import isolated
from src.policy import Actor, load_weights
from src.race import TEST, VALID, make_race, race_seed, training_seeds
from src.rollout import evaluate


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def held_out():
    # Disjoint at engine level, even from training seeds not drawn.
    seen = {race_seed(i) for i in (*training_seeds(), *VALID, *TEST)}
    out = []
    for i in range(11000, 13000):
        if race_seed(i) not in seen:
            out.append(i)
            seen.add(race_seed(i))
        if len(out) == 160:
            return out[:40], out[40:]
    raise RuntimeError("insufficient seeds")


def selection_race(job):
    name, path, seed = job
    weights, blind = load_weights(path)
    env = make_race(1)
    try:
        result, _ = evaluate(env, seed, Actor(weights, blind))
        return dict(method=name, **result)
    finally:
        env.close()


def freeze(root, dest):
    cfg = json.loads(Path("configs/ddqn.json").read_text())
    weights = dest / "checkpoints"
    weights.mkdir(exist_ok=True, parents=True)
    panel, extra = held_out()
    manifest = {
        "validation": VALID,
        "test": TEST,
        "deployment_panel": panel,
        "extra_medium": extra,
        "models": {},
    }
    for variant in ("full", "masked", "full5", "masked5"):
        for seed in cfg["seeds"]:
            name = f"{variant}-{seed}"
            folder = root / name
            entry = json.loads((folder / "selection.json").read_text())
            if "done " not in (root / f"{name}.log").read_text():
                raise ValueError(f"{name} is incomplete")
            expected = dict(cfg, seed=seed, masked=variant.startswith("masked"))
            if "5" in variant:
                expected["n_step"] = 5
            if json.loads((folder / "config.json").read_text()) != expected:
                raise ValueError("Unexpected training config")
            target = weights / f"{name}.npz"
            shutil.copyfile(folder / "best.npz", target)
            if sha256(target) != sha256(folder / f"step-{entry['decisions']:06d}.npz"):
                raise ValueError("Checkpoint mismatch")
            manifest["models"][name] = dict(entry, sha256=sha256(target))
            logs = dest / "results" / "training" / name
            logs.mkdir(exist_ok=True, parents=True)
            for item in (
                "config.json",
                "validation.csv",
                "train.csv",
                "selection.json",
            ):
                shutil.copyfile(folder / item, logs / item)
    full = [n for n in manifest["models"] if n.startswith("full")]
    jobs = [(n, weights / f"{n}.npz", seed) for n in full for seed in panel]
    with (dest / "results" / "selection.csv").open("w", newline="") as f:
        writer = None
        rows = []
        for row in isolated(selection_race, jobs, 4):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) == len(panel):
                n = row["method"]
                score = np.mean(
                    [
                        [x["finished"], -x["rank"], x["win"], -(x["finish_s"] or 150)]
                        for x in rows
                    ],
                    axis=0,
                ).tolist()
                manifest["models"][n]["deployment_score"] = score
                print("selection", n, score, flush=True)
                rows = []
    manifest["deployed"] = max(
        full, key=lambda n: manifest["models"][n]["deployment_score"]
    )
    print("Chosen using validation:", manifest["deployed"])
    (weights / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/experiment"))
    p.add_argument("--dest", type=Path, default=Path("runs/frozen"))
    args = p.parse_args()
    freeze(args.root, args.dest)

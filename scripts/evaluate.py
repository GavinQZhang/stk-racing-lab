"""Paired, fixed-start benchmark. No learning, no policy selection."""

import argparse
import csv
import json
from pathlib import Path

from scripts.freeze import sha256
from src.isolation import isolated
from src.policy import Actor, load_weights
from src.race import make_race, race_seed
from src.rollout import evaluate


def policy(root, method):
    if method in ("ai", "pursuit", "rule", "random"):
        return lambda seed: None if method == "ai" else Actor(method=method, seed=seed)
    folder = root / "checkpoints"
    meta = json.loads((folder / "manifest.json").read_text())
    name = meta["deployed"] if method == "deployed" else method
    file = folder / f"{name}.npz"
    if sha256(file) != meta["models"][name]["sha256"]:
        raise RuntimeError("Weights differ from the frozen manifest")
    params, masked = load_weights(file)
    return lambda seed: Actor(params, masked)


def run_one(job):
    root, split, difficulty, karts, method, seed = job
    new_actor = policy(root, method)
    env = make_race(difficulty, ai=method == "ai", karts=karts)
    try:
        result, events = evaluate(env, seed, new_actor(seed))
        return dict(
            split=split,
            difficulty=difficulty,
            karts=karts,
            method=method,
            **result,
            events=json.dumps(events, separators=(",", ":")),
        )
    finally:
        env.close()


def jobs(root):
    meta = json.loads((root / "checkpoints/manifest.json").read_text())
    for d in (1, 0, 2):
        for method in ["pursuit", "rule", "random", "ai", *meta["models"]]:
            yield (root, "test", d, 4, method, meta["test"])
    yield (root, "solo", 1, 1, meta["deployed"], meta["test"])
    for method in ["rule", *meta["models"]]:
        yield (root, "extra", 1, 4, method, meta["extra_medium"])


def checked_prefix(source, work):
    """Recover a flushed prefix from the same release. Replay its last two rows."""
    if source is None:
        return []
    with source.open(newline="") as f:
        saved = list(csv.DictReader(f, strict=True))
    if not (0 < len(saved) < len(work)):
        raise ValueError("Expected a partial evaluation")
    for r, task in zip(saved, work):
        _, split, d, k, m, s = task
        key = (
            r["split"],
            int(r["difficulty"]),
            int(r["karts"]),
            r["method"],
            int(r["seed"]),
        )
        if key != (split, d, k, m, s) or int(r["engine_seed"]) != race_seed(s):
            raise ValueError("Incompatible split, row order or simulator seed")
        if int(r["start"]) != k or len(json.loads(r["events"])) != int(r["passes"]):
            raise ValueError("Incomplete evaluation row")
    return saved


def benchmark(root, out, workers, previous=None):
    if out.exists():
        raise FileExistsError(f"Use a new destination: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = [(*config, seed) for *config, seeds in jobs(root) for seed in seeds]
    saved = checked_prefix(previous, work)
    offset = max(0, len(saved) - 2)
    with out.open("x", newline="") as f:
        writer = None
        for i, row in enumerate(isolated(run_one, work[offset:], workers), 1 + offset):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(saved[:offset])
            if i <= len(saved):
                normalized = {
                    k: str(v) if v is not None else "" for k, v in row.items()
                }
                if saved[i - 1] != normalized:
                    raise ValueError(
                        f"Race {i} did not reproduce. Check engine and weights."
                    )
                print(f"Verified prefix row {i}", flush=True)
            writer.writerow(row)
            f.flush()
            if i % 30 == 0:
                print(
                    f"{i}/{len(work)}  {row['split']}  d={row['difficulty']}  {row['method']}",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/evaluation.csv"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--continue-from",
        type=Path,
        help="A partial CSV from this same frozen release. Keep --out separate.",
    )
    args = p.parse_args()
    benchmark(args.root, args.out, args.workers, args.continue_from)

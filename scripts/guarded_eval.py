"""Test every guarded checkpoint and both original controls on paired races."""

import argparse
from pathlib import Path

from scripts import free_eval, sector_eval, sprint_eval
from scripts.freeze import sha256
from scripts.sprint_eval import load
from src.race import race_seed
from src.sprint import load_members


def split_ids(root):
    """Wrapper seeds are 32-bit. Reserve the 16-bit engine identities they draw."""
    cfg = load(root / "configs/guarded.json")
    used = sector_eval.used_seeds(root)
    for panels in (
        sector_eval.split_ids(root, load(root / "configs/sectors.json")),
        free_eval.split_ids(root, load(root / "configs/free_line.json")),
    ):
        for panel in panels.values():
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


def digest(path):
    if path.stat().st_size >= 23_000_000:
        raise ValueError(f"Oversized file {path}")
    return sha256(path)


def plan(root, out):
    cfg = load(root / "configs/guarded.json")
    study = load(root / "configs/imagination.json")
    seeds = split_ids(root)
    control = "results/efficiency/actors.npz"
    sources = {
        name: digest(out / name)
        for name in ("actors.npz", "setup.json", "train.csv", "updates.csv")
    }
    sources[control] = digest(root / control)
    entries = {}
    for arms, archive in (
        (cfg["variants"], out / "actors.npz"),
        (cfg["controls"], root / control),
    ):
        labels = [
            f"{arm}-{seed}-{epoch:03d}"
            for arm in arms
            for seed in study["seeds"]
            for epoch in study["checkpoints"]
        ]
        if len(set(labels)) != len(labels) or entries.keys() & set(labels):
            raise ValueError("Duplicate checkpoint names")
        load_members(archive, labels)
        entries.update({label: (archive, [label]) for label in labels})
    return entries, {
        "config_sha256": {
            name: digest(root / "configs" / name)
            for name in ("guarded.json", "imagination.json", "sprint.json")
        },
        "sources_sha256": sources,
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
            # The shared collector writes a header whenever it sees no races.
            raise ValueError("Unexpected header without races")
        for row in rows:
            done = int(row["finished"])
            if not (
                list(row) == sector_eval.FIELDS[:-1]
                and done in (0, 1)
                and int(row["truncated"]) == 1 - done
                and (
                    1 <= int(row["rank"]) <= 4 and 0 < float(row["finish_s"]) <= 150
                    if done
                    else int(row["rank"]) == 5
                )
            ):
                raise ValueError("Invalid result")
    except (AssertionError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid or incomplete races in {path}") from exc
    return rows


def evaluate(root, out, workers):
    manifest, tested = out / "manifest.json", out / "tested.json"
    test = out / "test.csv"
    entries, spec = plan(root, out)
    seeds = spec["seeds"]
    active = workers > 0 and not tested.exists()
    sector_eval.lock(manifest, spec, active and not test.exists())
    if active:
        if test.exists():
            checked(test, entries, seeds, partial=True)
        sprint_eval.collect(root, test, entries, seeds, workers)
        # Detect a changed archive or protocol even during a long collection.
        sector_eval.lock(manifest, plan(root, out)[1], False)
    rows = checked(test, entries, seeds)
    sector_eval.lock(
        tested,
        {"manifest_sha256": digest(manifest), "test_sha256": digest(test)},
        active,
    )
    return rows


def verify(root, out):
    """Check the complete locked panel without running or repairing races."""
    return evaluate(root, out, 0)


def run(args):
    if args.workers < 1:
        raise ValueError("Use at least one worker")
    return evaluate(args.root, args.out, args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("runs/guarded-eval"))
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args())

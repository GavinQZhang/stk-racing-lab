"""Replicate one selected development change on the existing sector test grids.

This follow-up holds all seven other gates at zero. The turn probe instead lets
a contextual actor make the other seven decisions on the resulting trajectory.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import sector_eval, sector_sweep
from scripts.analyze import features, read, write
from scripts.freeze import sha256
from scripts.sector_analysis import paired_rows
from scripts.sprint_eval import load
from src.race import race_seed
from src.sectors import load_profiles

PLAN = "00020000"
ENTRIES = {"manual": ("static", sector_sweep.weights(3, 2))}


def collect(root, out, workers):
    results = root / "results"
    frozen = results / "sectors/frozen.json"
    solo = results / "solo.npz"
    seeds = load(frozen)["split"]["test"]
    grids = set(map(race_seed, seeds))
    if (
        len(seeds) != 1000
        or len(grids) != len(seeds)
        or not grids.isdisjoint(race_seed(s) for _, _, s in sector_sweep.grid())
        or sector_eval.fixed_options(*ENTRIES["manual"]) != PLAN
    ):
        raise ValueError("Unexpected bend replication design")
    manifest = out / "manifest.json"
    races = out / "races.csv"
    if workers:
        out.mkdir(parents=True, exist_ok=True)
    if races.exists() and not manifest.exists():
        raise ValueError("Bend replication is missing its input lock")
    sector_eval.lock(
        manifest,
        {
            "change": PLAN,
            "baseline": "00000000",
            "sectors_sha256": sha256(frozen),
            "profile_sha256": sha256(solo),
            "development_sha256": sha256(results / "sector-dev.csv"),
        },
        bool(workers),
    )
    rows = sector_eval.collect(
        races,
        ENTRIES,
        seeds,
        load_profiles(solo),
        0 if (out / "tested.json").exists() else workers,
    )
    sector_eval.lock(
        out / "tested.json",
        {"manifest_sha256": sha256(manifest), "races_sha256": sha256(races)},
        bool(workers),
    )
    return seeds, rows


def compare(seeds, manual, baseline):
    for name, rows, plan in (("safe", baseline, "00000000"), ("manual", manual, PLAN)):
        for seed, row in zip(seeds, rows, strict=True):
            sector_eval.validate(row, (name, seed), plan)
    values = {
        key: np.array([features(row) for row in group], dtype=float)
        for key, group in (("manual", manual), ("safe", baseline))
    }
    return paired_rows(values, values, {}, [("manual", "safe")])


def analyze(root, out, *, verify=False):
    seeds, rows = collect(root, out, 0)
    study = root / "results/sectors"
    source = study / "test.csv"
    if sha256(source) != load(study / "tested.json")["test_sha256"]:
        raise ValueError("Changed sector reference races")
    safe = [r for r in read(source) if r["method"] == "safe"]
    effects = compare(seeds, rows, safe)
    path = out / "paired.csv"
    with TemporaryDirectory(dir=None if verify else out) as folder:
        fresh = Path(folder) / path.name
        write(fresh, effects)
        if not verify and not path.exists():
            path.hardlink_to(fresh)
        if path.read_bytes() != fresh.read_bytes():
            raise ValueError("Changed bend replication comparison")
    return next(row for row in effects if row["metric"] == "win")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect-only", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    target = args.out or (args.root / ("results/bend" if args.verify else "runs/bend"))
    if not __debug__ or args.workers < 1:
        parser.error("Enable assertions and use a positive worker count")
    if not args.verify:
        collect(args.root, target, args.workers)
    if not args.collect_only:
        print(analyze(args.root, target, verify=args.verify))

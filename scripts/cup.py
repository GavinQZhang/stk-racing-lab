"""Use the downloadable ZIPs themselves for a common, held-out level-2 test.

Every ZIP is rebuilt and byte-checked before import. The first panel chooses a
download. The second panel measures all entrants with that choice locked.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import check_agents, cup_race, sector_eval
from scripts.analyze import write
from scripts.freeze import sha256
from scripts.sector_eval import lock
from scripts.sprint_eval import load
from src.isolation import isolated
from src.race import race_seed

FIELDS = sector_eval.FIELDS[:-1]
PANELS = ("qualify", "test", "camera")


def split_ids(root):
    from scripts import free_eval, guarded_eval, tail_eval

    cfg = load(root / "configs/cup.json")
    used = sector_eval.used_seeds(root)
    panels = (
        *sector_eval.split_ids(root, load(root / "configs/sectors.json")).values(),
        *free_eval.split_ids(root, load(root / "configs/free_line.json")).values(),
        guarded_eval.split_ids(root),
        tail_eval.split_ids(root),
        cfg["exclude_extra"],
    )
    for seeds in panels:
        used.update(map(race_seed, seeds))
    if sum(cfg[k] for k in PANELS) > 2**16 - len(used):
        raise ValueError("Insufficient unused engine seeds")

    def fresh():
        for seed in range(cfg["seed_start"], 2**32):
            engine = race_seed(seed)
            if engine not in used:
                used.add(engine)
                yield seed
        raise ValueError("Insufficient wrapper seeds")

    ids = fresh()
    return {panel: [next(ids) for _ in range(cfg[panel])] for panel in PANELS}


def entrants(root):
    """Require every registered entrant, even when additional ZIPs are available."""
    names = load(root / "configs/cup.json")["entrants"]
    expected = [name for name in check_agents.PACKAGES if name != "free-line.zip"]
    if names != expected:
        raise ValueError("Unexpected cup roster or tie-break order")
    found = check_agents.inventory(root / "agents", False)
    missing = set(names).difference(found)
    if missing:
        raise ValueError(f"Missing cup entrants: {sorted(missing)}")
    return names


def prepare(root, smoke):
    names = list(check_agents.BASE) if smoke else entrants(root)
    with TemporaryDirectory() as tmp:
        drivers = {n: check_agents.prepare(root, Path(tmp) / n) for n in names}
    # These two familiar test seeds never enter the final experiment.
    split = (
        {"qualify": [9000, 9001], "test": list(range(9002, 9006)), "camera": []}
        if smoke
        else split_ids(root)
    )
    meta = {
        "smoke": smoke,
        "level": 2,
        "order": names,
        "controls": list(cup_race.CONTROLS),
        "split": split,
        "drivers": {
            name: {
                "method": c.method,
                "zip_sha256": hashlib.sha256(c.payload).hexdigest(),
            }
            for name, c in drivers.items()
        },
        "inputs": {
            path: sha256(root / path)
            for path in (
                "configs/cup.json",
                "results/solo.npz",
                "src/driver.py",
                "src/sprint.py",
                "src/sectors.py",
                "src/metrics.py",
                "src/rollout.py",
                "src/race.py",
            )
        },
    }
    return drivers, meta


def validate(row, key):
    if list(row) != FIELDS or None in row.values():
        raise ValueError(f"Malformed row for {key}")
    sector_eval.validate(dict(row, options=""), key, "")
    events = json.loads(row["events"])
    if any(
        e["rival"] not in (0, 1, 2)
        or not 1 <= e["rank"] <= 3
        or not 0 <= e["ahead_s"] < e["confirmed_s"] <= 150.1
        for e in events
    ):
        raise ValueError(f"Invalid pass for {key}")


def collect(root, path, entries, seeds, workers):
    """Only a complete, ordered prefix may be continued. Zero workers is read-only."""
    keys = [(name, seed) for name in entries for seed in seeds]
    rows = []
    if path.exists():
        with path.open("rb") as raw:
            if raw.seek(0, 2) == 0:
                raise ValueError(f"Empty race log {path}")
            raw.seek(-1, 2)
            if raw.read(1) != b"\n":
                raise ValueError(f"Incomplete final row in {path}")
        with path.open(newline="") as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Unexpected columns in {path}")
            rows = list(reader)
        if len(rows) > len(keys):
            raise ValueError(f"Extra races in {path}")
        for row, key in zip(rows, keys):
            validate(row, key)
    todo = keys[len(rows) :]
    if not todo:
        return rows
    if workers < 1:
        raise ValueError(f"Missing {len(todo)} races in {path}")
    jobs = ((root, name, entries[name], seed) for name, seed in todo)
    results = isolated(cup_race.run_one, jobs, workers)
    with path.open("a" if rows else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if not rows:
            writer.writeheader()
        for key, live in zip(todo, results, strict=True):
            row = {k: "" if v is None else str(v) for k, v in live.items()}
            validate(row, key)
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(keys):
                print(path.name, len(rows), "/", len(keys), key[0], flush=True)
    return rows


def check_aliases(rows, drivers):
    """An identical pair of files gets two runs but supplies one policy."""
    by_name = {n: [] for n in drivers}
    for row in rows:
        if row["method"] in drivers:
            by_name[row["method"]].append(tuple(row[k] for k in FIELDS[1:]))
    seen = {}
    for name, meta in drivers.items():
        other = seen.setdefault(meta["zip_sha256"], name)
        if by_name[other] != by_name[name]:
            raise ValueError(f"Different outcomes from identical ZIPs {other}, {name}")


def score(rows, names):
    scores = sector_eval.scores(names, rows)
    return {"winner": max(names, key=scores.get), "scores": scores}


def experiment(root, out, workers, *, smoke=False, stage="test"):
    from scripts import cup_analysis

    if not __debug__ or workers < 0:
        raise ValueError("Enable assertions and set a nonnegative worker count")
    if workers:
        out.mkdir(exist_ok=True, parents=True)
    drivers, meta = prepare(root, smoke)
    manifest = out / "manifest.json"
    frozen = out / "frozen.json"
    tested = out / "tested.json"
    if ((out / "qualify.csv").exists() and not manifest.is_file()) or (
        (out / "test.csv").exists() and not frozen.is_file()
    ):
        raise ValueError("Refusing a race table without its prior freeze")
    lock(manifest, meta, bool(workers))
    qualify = out / "qualify.csv"
    rows = collect(
        root,
        qualify,
        drivers,
        meta["split"]["qualify"],
        0 if frozen.exists() else workers,
    )
    check_aliases(rows, meta["drivers"])
    decision = dict(
        manifest_sha256=sha256(manifest),
        qualify_sha256=sha256(qualify),
        **score(rows, drivers),
    )
    lock(frozen, decision, bool(workers))
    print("Frozen cup choice", decision["winner"], flush=True)
    if stage == "qualify":
        return decision
    methods = {**drivers, **dict.fromkeys(cup_race.CONTROLS)}
    test = out / "test.csv"
    rows = collect(
        root, test, methods, meta["split"]["test"], 0 if tested.exists() else workers
    )
    check_aliases(rows, meta["drivers"])
    lock(
        tested,
        {"frozen_sha256": sha256(frozen), "test_sha256": sha256(test)},
        bool(workers),
    )
    results = cup_analysis.tables(rows, decision["winner"], list(methods))
    with TemporaryDirectory(dir=out if workers else None) as tmp:
        for name, rows in results.items():
            path = out / f"{name}.csv"
            rebuilt = Path(tmp) / path.name
            write(rebuilt, rows)
            if workers and not path.exists():
                path.hardlink_to(rebuilt)
            if path.read_bytes() != rebuilt.read_bytes():
                raise ValueError(f"Rebuild {path.name}")
    return results


def verify(root, out):
    return experiment(root, out, 0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--stage", choices=("qualify", "test"), default="test")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    if a.workers < 1:
        cli.error("Select a positive worker count")
    if a.out is None:
        default = (
            "runs/cup-smoke" if a.smoke else ("results/cup" if a.verify else "runs/cup")
        )
        a.out = a.root / default
    experiment(
        a.root, a.out, 0 if a.verify else a.workers, smoke=a.smoke, stage=a.stage
    )

"""Replay one or more held-out cup draws using the actual registered ZIPs.

Default: recommendation vs Safe, on the first shared test seed. Run from the
repository root. Each start uses a separate process and checks every command.
"""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import check_agents, cup, cup_race
from scripts.analyze import read
from scripts.freeze import sha256
from scripts.sprint_eval import load
from src.isolation import isolated


def plan(root, out, names=None, seeds=None, *, smoke=False):
    """Verify selection and the race ledger before running the first job."""
    cup.experiment(root, out, 0, smoke=smoke)
    meta = load(out / "manifest.json")
    recommendation = load(out / "frozen.json")["winner"]
    panel = meta["split"]["test"]
    names = list(dict.fromkeys(names or [recommendation, "safe"]))
    seeds = list(dict.fromkeys(seeds or panel[:1]))
    for seed in seeds:
        if seed not in panel:
            raise ValueError(f"Unknown cup test seed {seed}. Try {panel[0]}")
    for name in names:
        if name not in meta["order"] and name not in cup_race.CONTROLS:
            raise ValueError(f"Unknown cup driver {name}. Try {recommendation}")
    data = {(r["method"], int(r["seed"])): r for r in read(out / "test.csv")}
    entries = dict.fromkeys(names)
    with TemporaryDirectory() as tmp:
        for name in names:
            if name in meta["order"]:
                case = check_agents.prepare(root, Path(tmp) / name)
                if sha256(Path(tmp) / name) != meta["drivers"][name]["zip_sha256"]:
                    raise ValueError(f"Modified driver {name}")
                entries[name] = case
    return [
        ((root, name, entries[name], seed), data[name, seed])
        for seed, name in product(seeds, names)
    ]


def compare(live, expected):
    """Use the exact serialization of cup.collect, including pass timestamps."""
    row = {key: "" if value is None else str(value) for key, value in live.items()}
    fields = sorted(
        k
        for k in row.keys() | expected.keys()
        if k not in expected or k not in row or expected[k] != row[k]
    )
    if fields:
        raise ValueError(
            f"{expected['method']} seed {expected['seed']} differs in {fields}"
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--method", nargs="+", help="ZIP basenames, safe, sprint-rule or ai"
    )
    cli.add_argument("--seed", type=int, nargs="+", help="Held-out wrapper seeds")
    cli.add_argument("--out", type=Path, help="Folder containing the recorded cup")
    cli.add_argument(
        "--smoke", action="store_true", help="Replay only the separate smoke panel"
    )
    a = cli.parse_args()
    folder = a.out or Path("runs/cup-smoke" if a.smoke else "results/cup")
    try:
        jobs = plan(Path("."), folder, a.method, a.seed, smoke=a.smoke)
        replayed = isolated(cup_race.run_one, (job for job, _ in jobs), 1)
        for result, (_, expected) in zip(replayed, jobs, strict=True):
            compare(result, expected)
            print(
                "MATCH",
                result["method"],
                "seed",
                result["seed"],
                f"P4 -> P{result['rank']}" if result["finished"] else "P4 -> DNF",
                "passes",
                result["passes"],
                "time",
                result["finish_s"],
                flush=True,
            )
    except (ValueError, FileNotFoundError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

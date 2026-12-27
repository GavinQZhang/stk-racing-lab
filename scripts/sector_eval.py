"""Screen checkpoints, freeze level-2 qualification winners and test paired races."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from scripts.sector_rollout import sample
from src.isolation import isolated
from src.race import race_seed
from src.sectors import STAGES, features, load_members, load_profiles, probabilities

BASELINES = ("arc", "safe", "ai", "sprint-rule", "specialist")
PANELS = ("screen", "qualify", "test", "camera")
FIELDS = [
    "method",
    "difficulty",
    "seed",
    "engine_seed",
    "steps",
    "start",
    "finished",
    "truncated",
    "rank",
    "win",
    "finish_s",
    "max_progress_m",
    "progress_m",
    "passes",
    "late_passes",
    "offroad",
    "rescues",
    "reward",
    "env_return",
    "events",
    "options",
]


def used_seeds(root):
    """Exclude previous development and evaluation races at engine-seed level."""
    # A fresh worker imports this module on startup. Only the parent needs
    # the earlier studies, their training utilities and the solo RNG setup.
    from scripts import branches, solo_search, sprint_eval, time_eval, transfer_eval

    used = sprint_eval.prior_engine_seeds(root)
    panels = (
        *sprint_eval.split_ids(root).values(),
        *time_eval.fresh_panel(
            root, sprint_eval.load(root / "configs/imagination.json")
        ).values(),
        branches.panel(root),
        *transfer_eval.split_ids(
            root, sprint_eval.load(root / "configs/transfer.json")
        ).values(),
        [solo_search.SEED],
    )
    for seeds in panels:
        used.update(map(race_seed, seeds))

    return used


def split_ids(root, cfg):
    used = used_seeds(root)

    def fresh():
        for seed in range(cfg["seed_start"], 65536):
            engine = race_seed(seed)
            if engine not in used:
                used.add(engine)
                yield seed
        raise ValueError("Insufficient unused sector seeds")

    stream = fresh()
    return {name: [next(stream) for _ in range(cfg[name])] for name in PANELS}


def candidates(cfg):
    """Preserve initialization, mode and checkpoint order for stable ties."""
    return {
        f"{mode}-{seed}": [f"{mode}-{seed}-{e:03d}" for e in cfg["checkpoints"]]
        for seed in cfg["seeds"]
        for mode in cfg["modes"]
    }


def lock(path, data, create):
    """Publish complete JSON once. Verification and later stages only compare."""
    from tempfile import TemporaryDirectory

    if create and not path.exists():
        with TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / path.name
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            path.hardlink_to(tmp)
    if not path.is_file() or json.loads(path.read_text()) != data:
        raise ValueError(f"Missing or changed sector record {path}")


def fixed_options(mode, members):
    """Compute the entire static vote once and compare each visited prefix."""
    if mode == "context":
        return None
    if mode != "static":
        return "0" * len(STAGES) if mode in ("arc", "safe") else ""
    trace = []
    for gate in range(len(STAGES)):
        x = features(gate, None, None, None, static=True)
        p = np.mean([probabilities(x, actor) for actor in members], axis=0)
        trace.append(str(p.argmax()))
    return "".join(trace)


def valid_options(options, finished, trace):
    """Sector finishers visit all gates. A timeout may stop at any prefix."""
    if trace == "":  # Non-sector drivers never log gate decisions.
        return options == ""
    return (
        isinstance(options, str)
        and len(options) <= len(STAGES)
        and (not finished or len(options) == len(STAGES))
        and set(options) <= set("012")
        and (trace is None or trace.startswith(options))
    )


def validate(row, expected, trace):
    from scripts.sprint_eval import check

    method, seed = expected
    try:
        check(row)
        finished = int(row["finished"])
        rank = int(row["rank"])
        options = row["options"]
        if (
            (row["method"], int(row["seed"])) == expected
            and int(row["difficulty"]) == 2
            and finished in (0, 1)
            and int(row["truncated"]) == 1 - finished
            and (
                1 <= rank <= 4 and 0 < float(row["finish_s"]) < math.inf
                if finished
                else rank == 5
            )
            and 0 <= int(row["rescues"]) <= int(row["steps"]) <= 1500
            and int(row["steps"]) > 0
            and 0 <= float(row["offroad"]) <= 1
            and all(
                math.isfinite(float(row[k]))
                for k in ("reward", "env_return", "max_progress_m", "progress_m")
            )
            and int(row["late_passes"])
            == sum(e["ahead_s"] >= 5 for e in json.loads(row["events"]))
            and valid_options(options, finished, trace)
            and None not in row
        ):
            return
    except (AssertionError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid sector race for {method} on seed {seed}") from exc
    raise ValueError(f"Unexpected sector race for {method} on seed {seed}")


def collect(path, entries, seeds, profiles, workers, *, runner=None):
    """Resume a verified prefix. A zero worker count means strictly read-only."""
    expected = [(name, seed) for name in entries for seed in seeds]
    traces = {name: fixed_options(*entry) for name, entry in entries.items()}
    rows = []
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, 2)
            if f.read() != b"\n":
                raise ValueError(f"Incomplete final row in {path}")
        with path.open(newline="") as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Unexpected columns in {path}")
            rows = list(reader)
        if len(rows) > len(expected):
            raise ValueError(f"Extra races in {path}")
        for row, key in zip(rows, expected):
            validate(row, key, traces[key[0]])
    pending = expected[len(rows) :]
    if not pending:
        return rows
    if not workers:
        raise ValueError(f"Missing {len(pending)} races in {path}")
    jobs = ((profiles, *entries[name], seed, None) for name, seed in pending)
    results = isolated(runner or sample, jobs, workers)
    with path.open("a" if rows else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if not rows:
            writer.writeheader()
        for key, (stats, _) in zip(pending, results, strict=True):
            row = dict(method=key[0], **stats)
            validate(row, key, traces[key[0]])
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(expected):
                print(path.name, len(rows), "/", len(expected), key[0], flush=True)
    return rows


def scores(entries, rows):
    from scripts.sprint_eval import measure

    grouped = {name: [] for name in entries}
    for row in rows:
        grouped[row["method"]].append(row)
    return {name: measure(group) for name, group in grouped.items()}


def evaluate(root, out, cfg, stage, workers):
    """Replay each earlier selection before permitting any later race."""
    from scripts.freeze import sha256
    from scripts.sprint_agent import selected

    screen = stage in ("screen", "all")
    qualify = stage in ("qualify", "all")
    test = stage in ("test", "all")
    screened, frozen = out / "screened.json", out / "frozen.json"
    tested = out / "tested.json"
    test_path = out / "test.csv"
    if not frozen.exists() and (test_path.exists() or tested.exists()):
        raise ValueError("Test races found without frozen qualification")
    if not screened.exists() and (frozen.exists() or (out / "qualify.csv").exists()):
        raise ValueError("Qualification found without frozen checkpoints")
    initial = screen and not screened.exists() and not (out / "screen.csv").exists()
    ids = split_ids(root, cfg)
    lock(out / "split.json", ids, initial)

    archive = out / "actors.npz"
    solo = root / "results/solo.npz"
    sprint = root / "results/sprint"
    specialist, labels, team = selected(sprint, "2")
    sources = {
        "actors_sha256": sha256(archive),
        "profiles_sha256": sha256(solo),
        "sprint_sha256": sha256(sprint / "actors.npz"),
        "specialist": {"name": specialist, "members": labels},
    }
    lock(out / "eval-inputs.json", dict(config=cfg, **sources), initial)
    profiles = load_profiles(solo)
    runs = candidates(cfg)
    names = [label for choices in runs.values() for label in choices]
    actors = dict(zip(names, load_members(archive, names), strict=True))

    def lineup(groups):
        return {
            name: (name.partition("-")[0], tuple(actors[k] for k in members))
            for name, members in groups.items()
        }

    entries = lineup({name: [name] for name in names})
    rows = collect(
        out / "screen.csv",
        entries,
        ids["screen"],
        profiles,
        workers if screen and not screened.exists() else 0,
    )
    score = scores(entries, rows)
    chosen = {run: max(choices, key=score.get) for run, choices in runs.items()}
    choice = {
        "chosen": chosen,
        "score": score,
        "screen_sha256": sha256(out / "screen.csv"),
    }
    lock(screened, choice, screen)
    if stage == "screen":
        return choice

    groups = {run: [name] for run, name in chosen.items()}
    for mode in cfg["modes"]:
        groups[mode + "-vote"] = [chosen[f"{mode}-{s}"] for s in cfg["seeds"]]
    entries = lineup(groups)
    rows = collect(
        out / "qualify.csv",
        entries,
        ids["qualify"],
        profiles,
        workers if qualify and not frozen.exists() else 0,
    )
    score = scores(entries, rows)
    ranked = {
        mode: {
            name: value for name, value in score.items() if name.startswith(mode + "-")
        }
        for mode in cfg["modes"]
    }
    ranked["overall"] = score
    decision = {
        "split": ids,
        **sources,
        "members": groups,
        "scores": ranked,
        "winners": {
            mode: max(values, key=values.get) for mode, values in ranked.items()
        },
        "inputs_sha256": {
            name: sha256(out / name)
            for name in (
                "split.json",
                "eval-inputs.json",
                "screened.json",
                "qualify.csv",
            )
        },
    }
    lock(frozen, decision, qualify)
    if qualify:
        print("Frozen by qualification", decision["winners"], flush=True)
    if stage != "qualify":
        entries.update(
            {name: (name, team if name == "specialist" else ()) for name in BASELINES}
        )
        active = test and not tested.exists()
        collect(test_path, entries, ids["test"], profiles, workers if active else 0)
        lock(
            tested,
            {"frozen_sha256": sha256(frozen), "test_sha256": sha256(test_path)},
            active,
        )
    return decision


def verify(root, out, cfg):
    """Verify all rows and reproduce both selections without running STK."""
    return evaluate(root, out, cfg, "verify", 0)


def run(args):
    if args.workers < 1:
        raise ValueError("Use at least one worker")
    return evaluate(
        args.root,
        args.out,
        json.loads((args.root / "configs/sectors.json").read_text()),
        args.stage,
        args.workers,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("runs/sectors-eval"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--stage", choices=("screen", "qualify", "test", "all"), default="all"
    )
    run(parser.parse_args())

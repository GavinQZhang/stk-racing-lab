"""Rerun archived races in headless STK at 10 Hz. Rendered replays can differ.

Default: first test seed, frozen selection vs fixed control, one process per race.
Exit 0 for exact matches at CSV precision, 1 for differences, 2 for input errors.
"""

import argparse
import json
from collections import namedtuple
from itertools import product
from pathlib import Path

from scripts import sector_agent, sector_eval, sector_rollout, sprint_agent
from scripts.analyze import read
from scripts.evaluate import policy
from scripts.freeze import sha256
from scripts.probe import UNSEEN
from scripts.sprint_eval import BASELINES, lineup, load
from src.isolation import isolated
from src.race import TRACK, make_race
from src.rollout import evaluate

WINNER = {"sprint": "overall", "efficiency": "warm", "transfer": "2"}
Sector = namedtuple("Sector", "profiles mode members")


def sector_entries(root, meta, methods):
    """Resolve the frozen sector aliases and the original level-2 Sprint team."""
    entries = {}
    for method in methods or ("context", "safe"):
        name = meta["winners"].get(method, method)
        if name in meta["members"] or name in ("arc", "safe"):
            name, mode, members, profiles = sector_agent.selected(root, method)
        elif name in sector_eval.BASELINES:
            mode, members, profiles = name, (), None
            if name == "specialist":
                sprint = root / "results/sprint"
                pilot, labels, members = sprint_agent.selected(sprint, "2")
                if (
                    sha256(sprint / "actors.npz") != meta["sprint_sha256"]
                    or {"name": pilot, "members": labels} != meta["specialist"]
                ):
                    raise ValueError("Sprint specialist differs from the sector freeze")
        else:
            raise ValueError(f"Unknown sector method {method}")
        entries[name] = Sector(profiles, mode, members)
    return entries


def plan(root, study, methods=None, seeds=None, difficulty=None, tracks=(TRACK,)):
    """Resolve every requested row before starting any engine process."""
    folder = root / "results"
    if difficulty is None:
        difficulty = 2 if study in ("transfer", "sectors") else 1
    if study == "main":
        meta = load(root / "checkpoints/manifest.json")
        winner, panel = meta["deployed"], meta["test"]
        entries = dict.fromkeys([*meta["models"], "ai", "rule", "pursuit", "random"])
        methods = [
            winner if m == "deployed" else m for m in methods or [winner, "rule"]
        ]
        rows = [
            r
            for r in read(folder / "races.csv")
            if r["split"] == "test" and r["karts"] == "4"
        ]
        if any(t != TRACK for t in tracks):
            for r in read(folder / "probes.csv"):
                if r["track"] in UNSEEN:
                    name = winner if r["method"] == "deployed" else r["method"]
                    rows.append(dict(r, method=name, difficulty="1"))
    elif study == "sectors":
        if difficulty != 2 or set(tracks) != {TRACK}:
            raise ValueError("sectors covers only Lighthouse at difficulty 2")
        folder /= study
        meta = load(folder / "frozen.json")
        panel = meta["split"]["test"]
        entries = sector_entries(root, meta, methods)
        methods = list(entries)
        rows = read(folder / "test.csv")
    else:
        if difficulty == 0 or set(tracks) != {TRACK}:
            raise ValueError(f"{study} covers only Lighthouse at difficulty 1 or 2")
        folder /= study
        meta = load(folder / "frozen.json")
        panel = meta["split"]["test"]
        winners = meta["winners"]
        methods = [winners.get(m, m) for m in methods or [WINNER[study], "sprint-rule"]]
        bundle = folder / "actors.npz"
        if sha256(bundle) != meta["actors_sha256"]:
            raise ValueError(f"{bundle} differs from the frozen manifest")
        entries = dict.fromkeys(BASELINES)
        entries.update({m: (bundle, names) for m, names in meta["members"].items()})
        rows = read(folder / "test.csv")

    seeds = seeds or panel[:1]
    if not panel:
        raise ValueError(f"Empty {study} test panel")
    for seed in seeds:
        if seed not in panel:
            raise ValueError(f"Unknown {study} test seed {seed}. Try {panel[0]}")
    requested = dict.fromkeys(product(tracks, seeds, methods))
    for row in rows:
        key = row.get("track", TRACK), int(row["seed"]), row["method"]
        if int(row["difficulty"]) == difficulty and key in requested:
            if requested[key] is not None:
                raise ValueError(f"Duplicate {study} race {key}")
            requested[key] = dict(row, track=key[0])
    pairs = []
    for (track, seed, name), row in requested.items():
        if row is None or name not in entries:
            raise ValueError(
                f"No {study} record for {name} on {track}, d={difficulty}, seed={seed}"
            )
        pairs.append(((root, name, entries[name], difficulty, seed, track), row))
    return pairs


def race(job):
    root, name, params, difficulty, seed, track = job
    if isinstance(params, Sector):
        row, _ = sector_rollout.sample((*params, seed, None))
        row["events"] = json.loads(row["events"])
        return dict(method=name, track=TRACK, **row)
    if params is None and name not in BASELINES:
        driver = policy(root, name)(seed)
    else:
        driver = lineup(root, name, params, seed)
    env = make_race(difficulty, ai=name == "ai", track=track)
    try:
        result, events = evaluate(env, seed, driver)
        base = env.unwrapped
        return dict(
            method=name,
            track=base.current_track,
            difficulty=base.config.difficulty,
            **result,
            events=events,
        )
    finally:
        env.close()


def differences(expected, actual):
    """Compare recorded numbers without extra rounding, and full ordered events."""
    # The rollout stores numbers and JSON events. An empty finish time means DNF.
    saved = {"track": expected["track"], "method": expected["method"]}
    if "options" in expected:
        saved["options"] = expected["options"]
    for k in actual:
        if k not in saved:
            saved[k] = json.loads(expected[k] or "null")
    return {k: (v, actual[k]) for k, v in saved.items() if v != actual[k]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument(
        "--study",
        choices=["main", *WINNER, "sectors"],
        default="main",
        help="Default drivers in order: deployed, overall, warm, level-2 winner, context",
    )
    p.add_argument(
        "--method",
        nargs="+",
        help="CSV names or winner keys. Sectors defaults to context safe and also "
        "accepts static, overall, named teams, arc, ai, sprint-rule and specialist.",
    )
    p.add_argument("--seed", nargs="+", type=int, help="Test seeds, default first")
    p.add_argument(
        "--difficulty",
        type=int,
        choices=(0, 1, 2),
        help="Defaults to 1, or 2 for transfer and sectors. Sectors only supports 2.",
    )
    p.add_argument(
        "--track",
        nargs="+",
        choices=[TRACK, *UNSEEN],
        default=[TRACK],
        help="Other tracks only for main, d=1, deployed and rule",
    )
    a = p.parse_args(argv)
    try:
        pairs = plan(a.root, a.study, a.method, a.seed, a.difficulty, a.track)
        jobs, rows = zip(*pairs)
        print(
            f"{a.study}: {len(jobs)} headless STK runs at 10 Hz. Rendered replays can differ.",
            flush=True,
        )
        mismatch = False
        for row, live in zip(rows, isolated(race, jobs, 1), strict=True):
            diff = differences(row, live)
            mismatch |= bool(diff)
            print(
                "DIFF" if diff else "MATCH",
                live["method"],
                live["track"],
                f"d={live['difficulty']} seed={live['seed']} engine_seed={live['engine_seed']}",
                f"rank={live['rank']} finish_s={live['finish_s']} passes={live['passes']}",
                *([f"options={live['options']!r}"] if "options" in live else []),
                flush=True,
            )
            for field, (saved, got) in diff.items():
                print(f"  {field}: archive={saved} run={got}")
        return int(mismatch)
    except FileNotFoundError as e:
        p.error(f"Missing file {e.filename}. Check --root and the {a.study} archive.")
    except (
        OSError,
        ValueError,
        KeyError,
        ImportError,
        RuntimeError,
        AssertionError,
    ) as e:
        p.error(str(e) or "Simulator or archive check failed")


if __name__ == "__main__":
    raise SystemExit(main())

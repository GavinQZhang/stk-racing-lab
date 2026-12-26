"""Qualify a level-2 racer, freeze the choice and test all adaptation arms."""

from __future__ import annotations

import argparse
import hashlib
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.analyze import NAMES, paired, read, summary, write
from scripts.branches import panel as branch_panel
from scripts.freeze import sha256
from scripts.sprint_eval import (
    checked,
    collect,
    load,
    measure,
    prior_engine_seeds,
    save_once,
)
from scripts.sprint_eval import split_ids as sprint_split
from scripts.time_eval import fresh_panel
from scripts.train_transfer import deck, source
from src.race import race_seed
from src.sprint import load_actor, load_members

BASELINES = ("ai", "deployed", "sprint-rule")
CONTRASTS = (("tune", "stay"), ("assist", "tune"), ("tune", "fresh"), ("soft", "tune"))


def split_ids(root, cfg):
    """Reserve by engine seed. Distinct wrapper seeds can map to the same race."""
    used = prior_engine_seeds(root)
    timed = fresh_panel(root, load(root / "configs/imagination.json"))
    for seeds in (*sprint_split(root).values(), *timed.values(), branch_panel(root)):
        used.update(map(race_seed, seeds))
    n = cfg["qualification"]
    chosen = []
    for seed in range(cfg["seed_start"], 65536):
        inner = race_seed(seed)
        if inner not in used:
            used.add(inner)
            chosen.append(seed)
        if len(chosen) == n + cfg["test"]:
            return {"qualify": chosen[:n], "test": chosen[n:]}
    raise ValueError("Insufficient unused transfer seeds")


def groups(cfg):
    """Stage and arm determine the complete set of test labels."""
    early, final = cfg["checkpoints"]
    if not 0 < early < final == cfg["epochs"]:
        raise ValueError("Expected an early and a final transfer checkpoint")
    yield "source", "source", 0, [f"source-{s}-000" for s in cfg["seeds"]]
    for stage, epoch in (("early", early), ("final", final)):
        for arm in cfg["arms"]:
            yield stage, arm, epoch, [f"{arm}-{s}-{epoch:03d}" for s in cfg["seeds"]]
    for label in BASELINES:
        yield "baseline", label, 0, [label]


def labels(cfg, final_only=False):
    return [
        label
        for stage, _, _, names in groups(cfg)
        if stage == "final" or (not final_only and stage != "baseline")
        for label in names
    ]


def check_training(base, cfg, train, updates):
    """Check every race in order and the lagged one-step control diagnostics."""
    n = len(cfg["arms"]) * len(cfg["seeds"]) * cfg["epochs"]
    if len(updates) != n or len(train) != n * cfg["races_per_epoch"]:
        raise ValueError("Incomplete transfer logs")
    for seed in cfg["seeds"]:
        # All arms use this exact ordering. Only stay retains level 1.
        cards = [
            (epoch, s, race_seed(s))
            for epoch, batch in enumerate(deck(base, cfg, seed, "tune"), 1)
            for _, s in batch
        ]
        for arm in cfg["arms"]:
            run = f"{arm}-{seed}"
            rows = [r for r in train if r["run"] == run]
            expected_level = 1 if arm == "stay" else 2
            if [
                (int(r["epoch"]), int(r["seed"]), int(r["engine_seed"])) for r in rows
            ] != cards:
                raise ValueError(f"Unexpected race schedule for {run}")
            for r in rows:
                finished, rank = int(r["finished"]), int(r["rank"])
                if not (
                    int(r["start"]) == 4
                    and int(r["difficulty"]) == expected_level
                    and finished in (0, 1)
                    and int(r["truncated"]) in (0, 1)
                    and (finished or int(r["truncated"]))
                    and int(r["win"]) == int(finished and rank == 1)
                    and bool(r["finish_s"]) == bool(finished)
                    and (1 <= rank <= 4 if finished else rank == 5)
                    and 0 < int(r["decisions"]) <= int(r["steps"])
                    and np.isfinite(float(r["training_return"]))
                ):
                    raise ValueError(f"Invalid training result for {run}")
            seq = [r for r in updates if r["run"] == run]
            if [int(r["epoch"]) for r in seq] != list(range(1, cfg["epochs"] + 1)):
                raise ValueError(f"Missing optimizer records for {run}")
            previous = 0
            for epoch, row in enumerate(seq, 1):
                steps = int(row["updates"])
                if not (
                    steps > previous
                    and 0 <= float(row["entropy"]) <= np.log(9) + 1e-5
                    and np.isfinite(float(row["policy_loss"]))
                    and 0 <= float(row["value_loss"]) < np.inf
                ):
                    raise ValueError(f"Invalid optimizer diagnostics for {run}")
                if arm == "soft" and steps != epoch * base["sac"]["updates_per_batch"]:
                    raise ValueError(f"Incorrect SAC budget for {run}")
                previous = steps
                if arm == "assist":
                    rms = float(row["control_rms"])
                    if not (
                        0 <= float(row["model_loss"]) < np.inf
                        and 0 <= rms <= cfg["control"]["clip"] + 1e-6
                        and (epoch > 1 or rms == 0)
                    ):
                        raise ValueError(f"Invalid model control for {run}")
                elif row["model_loss"] or row["control_rms"]:
                    raise ValueError(f"Unexpected model control for {run}")


def actor_hash(params):
    raw = io.BytesIO()
    np.savez(raw, *params)
    return hashlib.sha256(raw.getvalue()).hexdigest()


def package(folder, out, sprint, base, cfg):
    """Export array-only checkpoints. A resumed qualification cannot swap actors."""
    train, updates, actors, starts = [], [], {}, {}
    for seed in cfg["seeds"]:
        actor, digest = source(sprint, seed, cfg["source_epoch"])
        actors[f"source-{seed}-000"] = actor
        for arm in cfg["arms"]:
            run = f"{arm}-{seed}"
            here = folder / run
            if load(here / "settings.json") != {
                "seed": seed,
                "arm": arm,
                "base": base,
                "config": cfg,
                "source_sha256": digest,
            }:
                raise ValueError(f"Unexpected training settings for {run}")
            starts[run] = actor_hash(load_actor(here / "epoch-000.npz"))
            if (starts[run] == digest) != (arm != "fresh"):
                raise ValueError(f"Incorrect starting actor for {run}")
            train.extend(dict(run=run, **r) for r in read(here / "train.csv"))
            updates.extend(dict(run=run, **r) for r in read(here / "optimizer.csv"))
            for e in cfg["checkpoints"]:
                actors[f"{run}-{e:03d}"] = load_actor(here / f"epoch-{e:03d}.npz")
    check_training(base, cfg, train, updates)
    save_once(out / "setup.json", {"config": cfg, "base": base, "starts": starts})
    save_once(out / "epoch-hashes.json", {k: actor_hash(v) for k, v in actors.items()})
    for name, data in (("train", train), ("updates", updates)):
        dst = out / f"{name}.csv"
        if dst.exists():
            if read(dst) != data:
                raise ValueError(f"Previously exported {name} data changed")
        else:
            write(dst, data)
    dst = out / "actors.npz"
    if not dst.exists():
        np.savez(
            dst,
            **{
                f"{label}.{i}": a
                for label in labels(cfg)
                for i, a in enumerate(actors[label])
            },
        )


def check_package(out, sprint, base, cfg, ids):
    if load(out / "split.json") != ids:
        raise ValueError("Transfer panels differ from the protocol")
    setup = load(out / "setup.json")
    if setup["base"] != base or setup["config"] != cfg:
        raise ValueError("Transfer protocol changed")
    hashes = load(out / "epoch-hashes.json")
    names = labels(cfg)
    bundle = out / "actors.npz"
    with np.load(bundle, allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(
            f"{name}.{i}" for name in names for i in range(6)
        ):
            raise ValueError("Unexpected transfer actor bundle")
    models = load_members(bundle, names)
    if hashes != {k: actor_hash(v) for k, v in zip(names, models, strict=True)}:
        raise ValueError("Transfer actor hash mismatch")
    for seed in cfg["seeds"]:
        _, digest = source(sprint, seed, cfg["source_epoch"])
        if hashes[f"source-{seed}-000"] != digest:
            raise ValueError("Transfer source differs from the Sprint actor")
        for arm in cfg["arms"]:
            initial = setup["starts"][f"{arm}-{seed}"]
            if (initial == digest) != (arm != "fresh"):
                raise ValueError(f"Invalid starting policy for {arm}-{seed}")
    check_training(base, cfg, read(out / "train.csv"), read(out / "updates.csv"))


def freeze(out, cfg, ids, qual):
    """Only final policies on level 2 affect selection. Ties keep config order."""
    scores = {
        name: measure(
            [r for r in qual if r["method"] == name and int(r["difficulty"]) == 2]
        )
        for name in labels(cfg, final_only=True)
    }
    return {
        "split": ids,
        "actors_sha256": sha256(out / "actors.npz"),
        "members": {name: [name] for name in labels(cfg)},
        "winners": {"2": max(scores, key=scores.get)},
        "scores": {"2": scores},
        "inputs_sha256": {
            name: sha256(out / name)
            for name in (
                "setup.json",
                "epoch-hashes.json",
                "train.csv",
                "updates.csv",
                "qualify.csv",
            )
        },
    }


def decision(out, cfg, ids):
    qual = checked(out / "qualify.csv", labels(cfg, final_only=True), ids["qualify"])
    expected = freeze(out, cfg, ids, qual)
    if expected != load(out / "frozen.json"):
        raise ValueError("Frozen selection or supporting records have changed")
    return expected


def tables(cfg, frozen, test):
    """Per-training-seed scores, arm means, and paired effects over engine seeds."""
    winner = frozen["winners"]["2"]
    stats, cells, effects = [], [], []
    mapping = {(stage, arm): names for stage, arm, _, names in groups(cfg)}
    contrasts = [*CONTRASTS, *((arm, "source") for arm in cfg["arms"])]
    for d in ("1", "2"):
        matches = [r for r in test if r["difficulty"] == d]
        by_method = defaultdict(list)
        for r in matches:
            by_method[r["method"]].append(r)
        for stage, arm, epoch, methods in groups(cfg):
            extra = epoch * cfg["races_per_epoch"]
            scores = []
            for i, method in enumerate(methods):
                data = summary(by_method[method])
                scores.append(data)
                stats.append(
                    {
                        "stage": stage,
                        "difficulty": d,
                        "method": method,
                        "arm": arm,
                        "seed": "" if stage == "baseline" else cfg["seeds"][i],
                        "epoch": epoch,
                        "extra_races": extra,
                        "selected": int(method == winner),
                        **data,
                    }
                )
            cell = {
                "stage": stage,
                "difficulty": d,
                "arm": arm,
                "epoch": epoch,
                "extra_races": extra,
                "n_models": len(methods),
                "paired_seeds": scores[0]["n"],
            }
            for metric in NAMES:
                values = [r[metric] for r in scores]
                cell[metric] = round(float(np.mean(values)), 6)
                cell[metric + "_sd"] = (
                    round(float(np.std(values, ddof=1)), 6) if len(values) > 1 else ""
                )
            cells.append(cell)
        for stage in ("early", "final"):
            for a, b in contrasts:
                left = mapping[stage, a]
                right = mapping["source" if b == "source" else stage, b]
                effects.extend(
                    {"stage": stage, "difficulty": d, **e}
                    for e in paired(matches, left, right, a, b)
                )
    return stats, cells, effects


def export(out, dest, cfg, frozen):
    keys = [*frozen["members"], *BASELINES]
    test = checked(out / "test.csv", keys, frozen["split"]["test"])
    dest.mkdir(parents=True, exist_ok=True)
    stats, cells, effects = tables(cfg, frozen, test)
    write(dest / "summary.csv", stats)
    write(dest / "groups.csv", cells)
    write(dest / "paired.csv", effects)
    print("Verified", len(frozen["members"]), "actors and", len(test), "held-out races")
    for e in effects:
        if (
            e["metric"] == "win"
            and e["difficulty"] == "2"
            and (e["a"], e["b"]) in CONTRASTS
        ):
            print(
                e["stage"],
                e["a"],
                "-",
                e["b"],
                e["difference"],
                (e["low_95"], e["high_95"]),
            )


def report(root, out, dest, sprint=None):
    """Verify a published run offline and regenerate its three derived tables."""
    base = load(root / "configs/sprint.json")
    cfg = load(root / "configs/transfer.json")
    ids = split_ids(root, cfg)
    check_package(out, sprint or root / "results/sprint", base, cfg, ids)
    export(out, dest, cfg, decision(out, cfg, ids))


def run(args):
    root, out = args.root, args.out
    if args.stage == "report":
        report(root, out, args.dest or Path("runs/transfer-check"), args.sprint)
        return
    sprint = args.sprint or root / "results/sprint"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "test.csv").exists() and not (out / "frozen.json").exists():
        raise ValueError("Test races found without a frozen selection")
    base = load(root / "configs/sprint.json")
    cfg = load(root / "configs/transfer.json")
    ids = split_ids(root, cfg)
    if args.stage in ("qualify", "all"):
        save_once(out / "split.json", ids)
        package(args.source, out, sprint, base, cfg)
    check_package(out, sprint, base, cfg, ids)
    if args.stage in ("qualify", "all"):
        finalists = {
            name: (out / "actors.npz", [name]) for name in labels(cfg, final_only=True)
        }
        collect(root, out / "qualify.csv", finalists, ids["qualify"], args.workers)
        data = checked(out / "qualify.csv", finalists, ids["qualify"])
        frozen = freeze(out, cfg, ids, data)
        save_once(out / "frozen.json", frozen)
        print("Frozen level-2 racer", frozen["winners"]["2"], flush=True)
    if args.stage in ("test", "all"):
        frozen = decision(out, cfg, ids)
        entries = {
            name: (out / "actors.npz", members)
            for name, members in frozen["members"].items()
        }
        entries.update({name: None for name in BASELINES})
        collect(root, out / "test.csv", entries, ids["test"], args.workers)
        export(out, args.dest or out, cfg, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source", type=Path, default=Path("runs/transfer"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer-eval"))
    parser.add_argument(
        "--sprint", type=Path, help="Sprint bundle or private training folder"
    )
    parser.add_argument(
        "--dest", type=Path, help="Directory for the three derived tables"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--stage", choices=("qualify", "test", "report", "all"), default="all"
    )
    run(parser.parse_args())

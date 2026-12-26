"""Validate timing, freeze gate and fixed-budget exports, and run paired tests."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

from scripts.analyze import NAMES, paired, read, summary, write
from scripts.efficiency import ARMS, phase
from scripts.freeze import sha256
from scripts.sprint_eval import (
    checked,
    collect,
    load,
    measure,
    prior_engine_seeds,
    save_once,
    split_ids,
)
from scripts.train_sprint import schedule
from src.race import race_seed
from src.sprint import load_actor, load_members


def fresh_panel(root, cfg):
    used = prior_engine_seeds(root)
    for ids in split_ids(root).values():
        used.update(map(race_seed, ids))
    n = cfg["screen_per_level"]
    m = cfg["test_per_level"]
    extra = 36
    fresh = []
    for s in range(41000, 51000):
        inner = race_seed(s)
        if inner not in used:
            used.add(inner)
            fresh.append(s)
        if len(fresh) == n + m + extra:
            return {
                "screen": fresh[:n],
                "test": fresh[n : n + m],
                "camera": fresh[n + m :],
            }
    raise ValueError("Need more distinct simulator seeds")


def names(cfg):
    return {f"{arm}-{seed}": (arm, seed) for seed in cfg["seeds"] for arm in ARMS}


def candidates(cfg):
    return {
        f"{run}-{e:03d}": (run, e) for run in names(cfg) for e in cfg["checkpoints"]
    }


def passes(scores, hard, n, goal):
    return (
        scores[0] / (2 * n) >= goal["completion"]
        and scores[1] / (2 * n) >= goal["combined"]
        and hard[1] / n >= goal["hard"]
    )


def confirm(epochs, qualified):
    previous = False
    for ep, ok in zip(epochs, qualified, strict=True):
        if ok and previous:
            return ep
        previous = ok
    return None


def decision(cfg, out, ids, screen, updates):
    by_epoch = {(r["run"], int(r["epoch"])): r for r in updates}
    cand = candidates(cfg)
    curves = []
    scores = {}
    for name, (run, e) in cand.items():
        data = [r for r in screen if r["method"] == name]
        d1, d2 = [
            measure([r for r in data if int(r["difficulty"]) == d]) for d in (1, 2)
        ]
        scores[name] = measure(data)
        n = len(ids["screen"])
        assert len(data) == 2 * n
        info = by_epoch[(run, e)]
        curves.append(
            {
                "run": run,
                "epoch": e,
                "label": name,
                "races": info["races"],
                "steps": info["steps"],
                "decisions": info["decisions"],
                "total_s": info["total_s"],
                "finishes": scores[name][0],
                "wins": scores[name][1],
                "medium": d1[1],
                "hard": d2[1],
                "rank": round(-scores[name][2] / (2 * n), 5),
                "qualified": int(passes(scores[name], d2, n, cfg["goal"])),
            }
        )
    gates = {}
    final = {}
    for run in names(cfg):
        rows = [r for r in curves if r["run"] == run]
        ok = [bool(r["qualified"]) for r in rows]
        ep = confirm(cfg["checkpoints"], ok)
        gates[run] = ep
        final[run] = rows[-1]["label"]
    stops = {run: f"{run}-{ep:03d}" if ep else final[run] for run, ep in gates.items()}
    members = {
        name: [name] for name in dict.fromkeys([*final.values(), *stops.values()])
    }
    winners = {
        arm: max((final[f"{arm}-{seed}"] for seed in cfg["seeds"]), key=scores.get)
        for arm in ARMS
    }
    frozen = {
        "split": ids,
        "actors_sha256": sha256(out / "actors.npz"),
        "winners": winners,
        "members": members,
        "confirmed": gates,
        "stop": stops,
        "final": final,
        "screen_scores": scores,
    }
    return frozen, curves


def check_training(cfg, base, train, updates):
    runs = names(cfg)
    epochs, count = cfg["epochs"], cfg["races_per_epoch"]
    assert len(train) == len(runs) * epochs * count
    assert len(updates) == len(runs) * epochs
    decks = {s: schedule(base, s, "mixed")[:epochs] for s in cfg["seeds"]}
    starts = {}
    for run, (arm, seed) in runs.items():
        rows = [r for r in train if r["run"] == run]
        info = [r for r in updates if r["run"] == run]
        assert len(rows) == epochs * count and len(info) == epochs
        seconds = steps = decisions = 0
        for ep, stat in enumerate(info, 1):
            data = rows[(ep - 1) * count : ep * count]
            assert [(int(r["difficulty"]), int(r["seed"])) for r in data] == decks[
                seed
            ][ep - 1]
            assert all(
                int(x["epoch"]) == ep
                and int(x["start"]) == 4
                and int(x["engine_seed"]) == race_seed(int(x["seed"]))
                for x in data
            )
            steps += sum(int(x["steps"]) for x in data)
            decisions += sum(int(x["decisions"]) for x in data)
            seconds += float(stat["collect_s"]) + float(stat["optimize_s"])
            assert min(float(stat["collect_s"]), float(stat["optimize_s"])) > 0
            assert int(stat["epoch"]) == ep and int(stat["races"]) == ep * count
            assert int(stat["steps"]) == steps and int(stat["decisions"]) == decisions
            assert abs(float(stat["total_s"]) - seconds) < 1e-5
            expected = phase(arm, ep, cfg)
            assert stat["phase"] == expected
            assert 0 <= float(stat["entropy"]) <= np.log(9) + 0.00001
            assert (stat["bc_accuracy"] != "") == (expected == "bc")
            assert (stat["model_loss"] != "") == (expected == "world")
            assert all((x["training_return"] == "") == (expected == "bc") for x in data)
            slot = (ARMS.index(arm) - (ep - 1) - cfg["seeds"].index(seed)) % len(ARMS)
            assert int(stat["slot"]) == slot
        starts[run] = [
            {k: v for k, v in x.items() if k != "run"}
            for x in rows[: cfg["switch_after"] * count]
        ]
    for seed in cfg["seeds"]:
        assert starts[f"world-{seed}"] == starts[f"warm-{seed}"]
        assert starts[f"ppo-{seed}"][:count] == starts[f"world-{seed}"][:count]


def package(root, folder, out, cfg, entries):
    base = load(root / "configs/sprint.json")
    train, updates = [], []
    settings = {}
    workers = set()
    for run, (arm, seed) in names(cfg).items():
        spec = load(folder / run / "settings.json")
        assert (
            spec["config"] == cfg
            and spec["base"] == base
            and spec["seed"] == seed
            and spec["arm"] == arm
        )
        workers.add(spec["workers"])
        settings[run] = {k: v for k, v in spec.items() if k not in ("base", "config")}
        settings[run]["initial_sha256"] = sha256(folder / run / "epoch-000.npz")
        train.extend(dict(run=run, **row) for row in read(folder / run / "train.csv"))
        updates.extend(
            dict(run=run, **row) for row in read(folder / run / "updates.csv")
        )
    assert len(workers) == 1
    check_training(cfg, base, train, updates)
    save_once(out / "setup.json", settings)
    write(out / "train.csv", train)
    write(out / "updates.csv", updates)
    all_params = {
        f"{label}.{i}": p
        for label, path in entries.items()
        for i, p in enumerate(load_actor(path))
    }
    np.savez(out / "actors.npz", **all_params)
    return updates


def integrity(root, out, cfg, ids):
    assert load(out / "split.json") == ids
    train = read(out / "train.csv")
    updates = read(out / "updates.csv")
    setup = load(out / "setup.json")
    assert (
        set(setup) == set(names(cfg))
        and len({r["workers"] for r in setup.values()}) == 1
    )
    check_training(cfg, load(root / "configs/sprint.json"), train, updates)
    hashes = load(out / "epoch-hashes.json")
    assert set(hashes) == set(candidates(cfg))
    bundle = out / "actors.npz"
    models = load_members(bundle, tuple(hashes))
    for label, params in zip(hashes, models, strict=True):
        temp = io.BytesIO()
        np.savez(temp, *params)
        assert hashes[label] == hashlib.sha256(temp.getvalue()).hexdigest()
    for s in cfg["seeds"]:
        assert len({setup[f"{a}-{s}"]["initial_sha256"] for a in ARMS}) == 1
        teacher = setup[f"clone-{s}"]
        assert teacher["sha256"] == sha256(
            root / "checkpoints" / (teacher["teacher"] + ".npz")
        )
        for e in cfg["checkpoints"]:
            if e <= cfg["switch_after"]:
                assert hashes[f"world-{s}-{e:03d}"] == hashes[f"warm-{s}-{e:03d}"]
    screen = checked(out / "screen.csv", hashes, ids["screen"])
    frozen, curves = decision(cfg, out, ids, screen, updates)
    assert frozen == load(out / "frozen.json")
    assert read(out / "curves.csv") == [
        {k: str(v) for k, v in r.items()} for r in curves
    ]
    return frozen, updates


def screen(root, folder, out, cfg, ids, workers, partial):
    entries = {}
    cert = out / "epoch-hashes.json"
    hashes = load(cert) if cert.exists() else {}
    for label, (run, e) in candidates(cfg).items():
        path = folder / run / f"epoch-{e:03d}.npz"
        if partial and not path.exists():
            continue
        load_actor(path)
        sha = sha256(path)
        if hashes.get(label, sha) != sha:
            raise ValueError(f"Actor changed after screening began: {label}")
        hashes[label] = sha
        entries[label] = path
    assert set(entries) == set(hashes)
    import json

    cert.write_text(json.dumps(hashes, indent=2) + "\n")
    if not entries:
        return
    dst = out / "screen.csv"
    collect(root, dst, entries, ids["screen"], workers)
    table = checked(dst, entries, ids["screen"])
    if partial:
        return
    order = {k: i for i, k in enumerate(entries)}
    table.sort(key=lambda r: (order[r["method"]], int(r["difficulty"]), int(r["seed"])))
    write(dst, table)
    updates = package(root, folder, out, cfg, entries)
    frozen, curves = decision(cfg, out, ids, table, updates)
    write(out / "curves.csv", curves)
    save_once(out / "frozen.json", frozen)
    print("Confirmed on screen", frozen["confirmed"], flush=True)
    print("Playable actors", frozen["winners"], flush=True)


def tables(cfg, frozen, updates, test):
    by_epoch = {(r["run"], int(r["epoch"])): r for r in updates}
    stats = []
    effects = []
    cells = []
    for which in ("stop", "final"):
        groups = {a: [frozen[which][f"{a}-{s}"] for s in cfg["seeds"]] for a in ARMS}
        groups["sprint-rule"] = ["sprint-rule"]
        for d in ("1", "2"):
            data = [r for r in test if r["difficulty"] == d]
            for arm, labels in groups.items():
                per_seed = []
                for label in labels:
                    races = [r for r in data if r["method"] == label]
                    run, e = label.rsplit("-", 1)
                    s = summary(races)
                    per_seed.append(s)
                    if arm == "sprint-rule":
                        continue
                    u = by_epoch[(run, int(e))]
                    raw = [
                        r
                        for r in updates
                        if r["run"] == run and int(r["epoch"]) <= int(e)
                    ]
                    elapsed = round(sum(float(r["collect_s"]) for r in raw), 5)
                    fit = round(sum(float(r["optimize_s"]) for r in raw), 5)
                    uses = [r for r in raw if r["phase"] == "ppo"]
                    stats.append(
                        dict(
                            stage=which,
                            difficulty=d,
                            run=run,
                            actor=label,
                            confirmed=frozen["confirmed"][run] or "",
                            batches=int(e),
                            races=u["races"],
                            steps=u["steps"],
                            decisions=u["decisions"],
                            ppo_races=len(uses) * cfg["races_per_epoch"],
                            collect_s=elapsed,
                            optimize_s=fit,
                            total_s=u["total_s"],
                            **s,
                        )
                    )
                group = {
                    "stage": which,
                    "difficulty": d,
                    "arm": arm,
                    "models": len(labels),
                    "seeds": len(races),
                }
                for metric in NAMES:
                    group[metric] = round(
                        float(np.mean([r[metric] for r in per_seed])), 6
                    )
                cells.append(group)
            for a, b in [
                ("warm", "ppo"),
                ("world", "ppo"),
                ("clone", "ppo"),
                ("warm", "world"),
            ] + [(x, "sprint-rule") for x in ARMS]:
                effects.extend(
                    dict(stage=which, difficulty=d, **p)
                    for p in paired(data, groups[a], groups[b], a, b)
                )
    return stats, cells, effects


def report(root, out, dest):
    cfg = load(root / "configs/imagination.json")
    ids = fresh_panel(root, cfg)
    frozen, updates = integrity(root, out, cfg, ids)
    entries = [*frozen["members"], "sprint-rule"]
    data = checked(out / "test.csv", entries, ids["test"])
    print(
        "Verified",
        len(updates) * cfg["races_per_epoch"],
        "training races,",
        len(data),
        "test races",
    )
    stats, cells, effects = tables(cfg, frozen, updates, data)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "summary.csv", stats)
    write(dest / "arms.csv", cells)
    write(dest / "paired.csv", effects)
    for row in cells:
        print(row["stage"], row["difficulty"], row["arm"], row["win"], row["rank"])


def run(args):
    root, out = args.root, args.out
    cfg = load(root / "configs/imagination.json")
    ids = fresh_panel(root, cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_once(out / "split.json", ids)
    if args.stage in ("screen", "all"):
        screen(root, args.source, out, cfg, ids, args.workers, args.partial)
    if args.stage in ("test", "all"):
        frozen, _ = integrity(root, out, cfg, ids)
        entries = {
            label: (out / "actors.npz", members)
            for label, members in frozen["members"].items()
        }
        entries["sprint-rule"] = None
        collect(root, out / "test.csv", entries, ids["test"], args.workers)
        report(root, out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--source", type=Path, default=Path("runs/efficiency"))
    p.add_argument("--out", type=Path, default=Path("runs/efficiency-eval"))
    p.add_argument("--stage", choices=("screen", "test", "all"), default="all")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.partial and a.stage != "screen":
        p.error("Partial collection is for screening only")
    run(a)

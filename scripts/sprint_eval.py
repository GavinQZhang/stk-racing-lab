"""Screen, qualify, freeze and test the two-difficulty study on separate seeds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.evaluate import policy
from scripts.fit_line import DEFAULTS, splits
from scripts.freeze import sha256
from scripts.scout import camera_seeds
from scripts.train_sprint import schedule
from src.isolation import isolated
from src.line import attach
from src.race import make_race, race_seed, training_seeds
from src.rollout import evaluate
from src.sprint import SprintActor, load_actor, load_members

BASELINES = ("ai", "rule", "deployed", "line-rule", "line-ddqn", "sprint-rule")
CELLS = ("ppo-mixed", "ppo-staged", "sac-mixed", "sac-staged")


def load(path):
    return json.loads(path.read_text())


def save_once(path, data):
    if path.is_file():
        if load(path) != data:
            raise ValueError(f"Cannot override previously frozen selection at {path}")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n")


def prior_engine_seeds(root):
    original = load(root / "checkpoints/manifest.json")
    used = set(map(race_seed, [*training_seeds(), *camera_seeds(original), 20011]))
    for stage in ("validation", "deployment_panel", "test", "extra_medium"):
        used.update(map(race_seed, original[stage]))
    line = splits(root, DEFAULTS)
    for stage in ("training", "validation", "test"):
        used.update(map(race_seed, line[stage]))
    return used


def split_ids(root):
    used = prior_engine_seeds(root)
    ids = []
    for s in range(31000, 50000):
        inner = race_seed(s)
        if inner not in used:
            ids.append(s)
            used.add(inner)
        if len(ids) == 254:
            return {
                "screen": ids[:16],
                "qualify": ids[16:56],
                "test": ids[56:206],
                "camera": ids[206:],
            }
    raise RuntimeError("Insufficient fresh seeds")


def candidates(cfg):
    return {
        f"{cell}-{seed}": list(
            range(cfg["checkpoint_every"], cfg["epochs"] + 1, cfg["checkpoint_every"])
        )
        for seed in cfg["seeds"]
        for cell in CELLS
    }


def measure(rows):
    if not rows:
        raise ValueError("Cannot score a missing race group")
    return [
        sum(int(x["finished"]) for x in rows),
        sum(int(x["win"]) for x in rows),
        -sum(int(x["rank"]) for x in rows),
        -round(sum(float(x["finish_s"] or 150) for x in rows), 4),
    ]


def vote_groups(chosen):
    entries = {name: [item] for name, item in chosen.items()}
    for cell in CELLS:
        entries[cell + "-vote"] = [
            item for name, item in chosen.items() if name.startswith(cell + "-")
        ]
    entries["all-vote"] = list(chosen.values())
    return entries


def lineup(root, method, paths, seed):
    if method == "sprint-rule":
        return SprintActor()
    if method in ("line-rule", "line-ddqn"):
        pilot = policy(root, "rule" if method == "line-rule" else "deployed")(seed)
        return attach(pilot, root / "results/line/profile.json")
    if method in BASELINES:
        return policy(root, method)(seed)
    if isinstance(paths, Path):
        return SprintActor(load_actor(paths))
    archive, labels = paths
    return SprintActor.team(load_members(archive, labels))


def run_one(job):
    root, name, params, d, seed = job
    driver = lineup(root, name, params, seed)
    env = make_race(d, ai=name == "ai")
    try:
        r, events = evaluate(env, seed, driver)
        assert env.unwrapped.config.difficulty == d
        return dict(
            method=name,
            difficulty=d,
            **r,
            events=json.dumps(events, separators=(",", ":")),
        )
    finally:
        env.close()


def key(r):
    return r["method"], int(r["difficulty"]), int(r["seed"])


def check(row):
    _, _, s = key(row)
    assert int(row["engine_seed"]) == race_seed(s) and int(row["start"]) == 4
    assert int(row["finished"]) or int(row["truncated"])
    assert int(row["win"]) == int(int(row["rank"]) == 1 and int(row["finished"]))
    assert bool(row["finish_s"]) == bool(int(row["finished"]))
    events = json.loads(row["events"])
    assert int(row["passes"]) == len(events) == len({e["rival"] for e in events}) <= 3
    assert all(e["confirmed_s"] - e["ahead_s"] >= 0.9999 for e in events)


def checked(path, entries, seeds, partial=False):
    records = read(path) if path.exists() else []
    keys = {key(r) for r in records}
    required = {(name, d, s) for name in entries for d in (1, 2) for s in seeds}
    assert len(keys) == len(records) and keys <= required
    if not partial:
        assert keys == required, f"{path}: {len(required - keys)} missing races"
    for r in records:
        check(r)
    return records


def collect(root, dst, entries, seeds, workers, *, runner=None):
    prior = checked(dst, entries, seeds, partial=True)
    known = set(map(key, prior))
    jobs = [
        (root, name, params, d, s)
        for name, params in entries.items()
        for d in (1, 2)
        for s in seeds
        if (name, d, s) not in known
    ]
    if not jobs:
        return
    writer = None
    with dst.open("a", newline="") as f:
        for i, row in enumerate(isolated(runner or run_one, jobs, workers), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                if not prior:
                    writer.writeheader()
            check(row)
            writer.writerow(row)
            f.flush()
            if i % 40 == 0 or i == len(jobs):
                print(
                    dst.name,
                    len(prior) + i,
                    "/",
                    len(prior) + len(jobs),
                    row["method"],
                    flush=True,
                )


def choose_screen(cfg, rows):
    scores = {}
    chosen = {}
    for name, epochs in candidates(cfg).items():
        names = [f"{name}-{e:03d}" for e in epochs]
        for candidate in names:
            scores[candidate] = measure([r for r in rows if r["method"] == candidate])
        chosen[name] = max(names, key=scores.get)
    return {"chosen": chosen, "score": scores}


def screen(root, folder, out, cfg, ids, workers, partial=False):
    entries = {}
    cert = out / "epoch-hashes.json"
    hashes = load(cert) if cert.exists() else {}
    for name, epochs in candidates(cfg).items():
        for epoch in epochs:
            path = folder / name / f"epoch-{epoch:03d}.npz"
            label = f"{name}-{epoch:03d}"
            if partial and not path.is_file():
                continue
            load_actor(path)
            code = sha256(path)
            if hashes.get(label, code) != code:
                raise ValueError(f"Changed actor {label}")
            hashes[label] = code
            entries[label] = path
    cert.write_text(json.dumps(hashes, indent=2) + "\n")
    if not entries:
        return
    dst = out / "screen.csv"
    collect(root, dst, entries, ids["screen"], workers)
    data = checked(dst, entries, ids["screen"])
    if partial:
        return
    data.sort(
        key=lambda r: (
            list(entries).index(r["method"]),
            int(r["difficulty"]),
            int(r["seed"]),
        )
    )
    write(dst, data)
    decision = choose_screen(cfg, data)
    save_once(out / "screened.json", decision)
    package(folder, out, cfg, entries)
    print("Selected epochs", decision["chosen"], flush=True)


def package(folder, out, cfg, entries):
    train = []
    updates = []
    weights = {}
    for run in candidates(cfg):
        setting = load(folder / run / "settings.json")
        algo, order, seed = run.split("-")
        assert setting == {
            "algorithm": algo,
            "order": order,
            "seed": int(seed),
            "config": cfg,
        }
        train.extend([dict(run=run, **row) for row in read(folder / run / "train.csv")])
        updates.extend(
            [dict(run=run, **row) for row in read(folder / run / "optimizer.csv")]
        )
    check_training(cfg, train, updates)
    write(out / "train.csv", train)
    write(out / "updates.csv", updates)
    for tag, file in entries.items():
        for i, p in enumerate(load_actor(file)):
            weights[f"{tag}.{i}"] = p
    np.savez(out / "actors.npz", **weights)


def check_training(cfg, train, updates):
    assert len(updates) == len(candidates(cfg)) * cfg["epochs"]
    assert len(train) == len(updates) * cfg["races_per_epoch"]
    for name in candidates(cfg):
        algo, order, seed = name.split("-")
        expected = schedule(cfg, int(seed), order)
        data = [r for r in train if r["run"] == name]
        assert [
            (int(r["epoch"]), int(r["difficulty"]), int(r["seed"])) for r in data
        ] == [(i, d, s) for i, batch in enumerate(expected, 1) for d, s in batch]
        assert all(
            int(x["start"]) == 4 and int(x["engine_seed"]) == race_seed(int(x["seed"]))
            for x in data
        )
        seq = [r for r in updates if r["run"] == name]
        assert [int(x["epoch"]) for x in seq] == list(range(1, cfg["epochs"] + 1))
        assert all(
            0 <= float(x["entropy"]) <= np.log(9) + 1e-5
            and np.isfinite(float(x["value_loss"]))
            for x in seq
        )
        if algo == "sac":
            assert (
                int(seq[-1]["updates"])
                == cfg["epochs"] * cfg["sac"]["updates_per_batch"]
            )


def freeze(out, ids, choice, qualified):
    entries = vote_groups(choice["chosen"])
    result = {
        "split": ids,
        "actors_sha256": sha256(out / "actors.npz"),
        "members": entries,
        "winners": {},
        "scores": {},
    }
    for tag in ("overall", "1", "2"):
        data = (
            qualified
            if tag == "overall"
            else [r for r in qualified if r["difficulty"] == tag]
        )
        scores = {
            name: measure([r for r in data if r["method"] == name]) for name in entries
        }
        result["winners"][tag] = max(scores, key=scores.get)
        result["scores"][tag] = scores
    return result


def validate_choice(out, cfg, ids):
    names = [
        f"{name}-{e:03d}" for name, epochs in candidates(cfg).items() for e in epochs
    ]
    results = checked(out / "screen.csv", names, ids["screen"])
    selected = choose_screen(cfg, results)
    assert load(out / "screened.json") == selected
    return selected


def tested(out, cfg, ids):
    choice = validate_choice(out, cfg, ids)
    groups = vote_groups(choice["chosen"])
    qual = checked(out / "qualify.csv", groups, ids["qualify"])
    decision = freeze(out, ids, choice, qual)
    assert decision == load(out / "frozen.json")
    return decision


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(args.root / "configs/sprint.json")
    ids = split_ids(args.root)
    save_once(out / "split.json", ids)
    if args.stage in ("screen", "all"):
        screen(args.root, args.source, out, cfg, ids, args.workers, args.partial)
    if args.stage in ("qualify", "all"):
        choice = validate_choice(out, cfg, ids)
        entries = vote_groups(choice["chosen"])
        paths = {
            name: (out / "actors.npz", members) for name, members in entries.items()
        }
        collect(args.root, out / "qualify.csv", paths, ids["qualify"], args.workers)
        qualified = checked(out / "qualify.csv", entries, ids["qualify"])
        decision = freeze(out, ids, choice, qualified)
        save_once(out / "frozen.json", decision)
        print("Frozen by qualification", decision["winners"], flush=True)
    if args.stage in ("test", "all"):
        decision = tested(out, cfg, ids)
        paths = {
            name: (out / "actors.npz", members)
            for name, members in decision["members"].items()
        }
        paths.update({name: None for name in BASELINES})
        collect(args.root, out / "test.csv", paths, ids["test"], args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source", type=Path, default=Path("runs/sprint"))
    parser.add_argument("--out", type=Path, default=Path("runs/sprint-eval"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--stage", choices=["screen", "qualify", "test", "all"], default="all"
    )
    parser.add_argument("--partial", action="store_true")
    opts = parser.parse_args()
    if opts.partial and opts.stage != "screen":
        parser.error("Partial collection is available for screening only")
    main(opts)

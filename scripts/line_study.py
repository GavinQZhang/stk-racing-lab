"""Select a line profile on a new panel, then run a separate factorial test."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from scripts.analyze import paired, read, summary, write
from scripts.evaluate import policy
from scripts.fit_line import DEFAULTS, splits
from scripts.freeze import sha256
from src.isolation import isolated
from src.line import SPECS, LineDriver, decode
from src.race import make_race, race_seed
from src.rollout import evaluate

CANDIDATES = ("base", "solo-12", "traffic-04", "traffic-10", "traffic-16")
METHODS = ("rule", "deployed", "line-rule", "line-ddqn")


def read_json(path):
    return json.loads(path.read_text())


def export(root, source, out):
    spec = read_json(source / "search.json")
    assert spec["settings"] == DEFAULTS and spec["variables"] == list(SPECS)
    assert spec["split"] == splits(root, DEFAULTS)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "search.json", out / "search.json")
    data = {}
    logs = []
    for phase in ("solo", "traffic"):
        for i in range(DEFAULTS[phase]):
            name = f"{phase}-{i + 1:02d}"
            row = read_json(source / (name + ".json"))
            batch = read(source / (name + ".csv"))
            assert row["generation"] == i + 1 and row["phase"] == phase
            count = 2 if phase == "solo" else 2 * DEFAULTS["traffic_pairs"]
            assert len(batch) == count * DEFAULTS["population"]
            logs.extend([dict(phase=phase, generation=i + 1, **x) for x in batch])
            data[name] = row
    write(out / "search_races.csv", logs)
    (out / "generations.json").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )


def run_one(job):
    root, label, difficulty, seed, params = job
    logic = "rule" if label in ("line-rule", "rule") else "deployed"
    pilot = policy(root, logic)(seed)
    if params is not None:
        pilot.driver = LineDriver(params)
    env = make_race(difficulty)
    try:
        r, events = evaluate(env, seed, pilot)
        return dict(
            method=label,
            difficulty=difficulty,
            **r,
            events=json.dumps(events, separators=(",", ":")),
        )
    finally:
        env.close()


def collect(root, profiles, seeds, out, workers):
    jobs = [
        (root, m, d, s, profile)
        for m, profile in profiles.items()
        for d in (1, 2)
        for s in seeds
    ]
    prior = read(out) if out.exists() and out.stat().st_size > 0 else []
    assert len(prior) <= len(jobs)
    for r, (_root, m, d, s, _) in zip(prior, jobs):
        assert (r["method"], int(r["difficulty"]), int(r["seed"])) == (m, d, s)
        assert int(r["engine_seed"]) == race_seed(s) and int(r["start"]) == 4
        assert len(json.loads(r["events"])) == int(r["passes"])
    if len(prior) == len(jobs):
        return
    with out.open("a", newline="") as f:
        writer = None
        for i, r in enumerate(
            isolated(run_one, jobs[len(prior) :], workers), len(prior) + 1
        ):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=r.keys(), lineterminator="\n")
                if not prior:
                    writer.writeheader()
            writer.writerow(r)
            f.flush()
            if i % 20 == 0:
                print(
                    out.name,
                    i,
                    "/",
                    len(jobs),
                    r["method"],
                    r["difficulty"],
                    flush=True,
                )


def candidates(out):
    data = read_json(out / "generations.json")
    return {k: None if k == "base" else decode(data[k]["mean"]) for k in CANDIDATES}


def select(out):
    spec = read_json(out / "search.json")
    records = read(out / "validation.csv")
    options = candidates(out)
    scores = {}
    for name in options:
        data = [r for r in records if r["method"] == name]
        assert len(data) == 2 * len(spec["split"]["validation"])
        scores[name] = np.mean(
            [
                [
                    int(r["finished"]),
                    int(r["win"]),
                    -int(r["rank"]),
                    -float(r["finish_s"] or 150),
                ]
                for r in data
            ],
            axis=0,
        ).tolist()
    winner = max(scores, key=scores.get)
    return {
        "chosen": winner,
        "scores": scores,
        "base": spec["split"]["base"],
        "sha256": spec["split"]["weight"],
        "profile": options[winner] or decode(np.zeros(len(SPECS))),
    }


def report(root, out):
    spec = read_json(out / "search.json")
    frozen = read_json(out / "profile.json")
    assert spec["split"] == splits(root, DEFAULTS)
    assert frozen == select(out)
    assert sha256(root / "checkpoints" / (frozen["base"] + ".npz")) == frozen["sha256"]
    table = read(out / "test.csv")
    assert len(table) == len(METHODS) * 2 * len(spec["split"]["test"])
    stats = []
    effects = []
    for d in ("1", "2"):
        rows = [r for r in table if r["difficulty"] == d]
        for m in METHODS:
            group = [r for r in rows if r["method"] == m]
            assert [int(r["seed"]) for r in group] == spec["split"]["test"]
            assert all(
                int(x["start"]) == 4
                and int(x["engine_seed"]) == race_seed(int(x["seed"]))
                for x in group
            )
            row = dict(difficulty=d, method=m, **summary(group))
            print(
                d,
                m,
                row["finishes"],
                "finishes",
                row["wins"],
                "wins",
                row["rank"],
                "rank",
                row["finish_s"],
                "s",
            )
            stats.append(row)
        for x, y in [
            ("line-ddqn", "deployed"),
            ("line-ddqn", "line-rule"),
            ("line-rule", "rule"),
            ("deployed", "rule"),
            ("line-ddqn", "rule"),
        ]:
            effects.extend(
                [dict(difficulty=d, **r) for r in paired(rows, [x], [y], x, y)]
            )
    write(out / "summary.csv", stats)
    write(out / "paired.csv", effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--source", type=Path, default=Path("runs/line"))
    p.add_argument("--out", type=Path, default=Path("runs/line-eval"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--stage", choices=("validate", "test", "report", "all"), default="all"
    )
    a = p.parse_args()
    where = a.out
    if a.stage in ("validate", "all"):
        if not (where / "validation.csv").exists():
            export(a.root, a.source, where)
        spec = read_json(where / "search.json")
        assert spec["split"] == splits(a.root, DEFAULTS)
        collect(
            a.root,
            candidates(where),
            spec["split"]["validation"],
            where / "validation.csv",
            a.workers,
        )
        decision = select(where)
        dest = where / "profile.json"
        if dest.exists():
            assert read_json(dest) == decision
        else:
            dest.write_text(json.dumps(decision, indent=2) + "\n")
        print(
            "Frozen by validation:", decision["chosen"], decision["scores"], flush=True
        )
    if a.stage in ("test", "all"):
        frozen = read_json(where / "profile.json")
        assert frozen == select(where)
        spec = read_json(where / "search.json")
        assert spec["split"] == splits(a.root, DEFAULTS)
        profiles = {
            m: frozen["profile"] if m.startswith("line-") else None for m in METHODS
        }
        collect(a.root, profiles, spec["split"]["test"], where / "test.csv", a.workers)
    if a.stage != "validate":
        report(a.root, where)

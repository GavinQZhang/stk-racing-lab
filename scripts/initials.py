"""Post-hoc control: compare greedy untrained networks with their trained counterparts."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.analyze import paired, read, summary, write
from scripts.freeze import selection_race
from src.isolation import isolated


def run(root, seeds, env_seeds, dest, workers):
    # Keep torch out of the fork server. Race workers only load NumPy arrays.
    import torch

    from src.qnet import Learner

    settings = json.loads(Path("configs/ddqn.json").read_text())
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        jobs = []
        for seed in seeds:
            torch.manual_seed(seed)
            net = Learner(settings)
            path = Path(tmp) / f"initial-{seed}.npz"
            net.save(path, False)
            jobs.extend((path.stem, path, s) for s in env_seeds)
        target = dest / "initials.csv"
        prior = read(target) if target.exists() else []
        assert len(prior) <= len(jobs)
        for previous, (name, _, seed) in zip(prior, jobs):
            assert previous["method"] == name and int(previous["seed"]) == seed
            assert int(previous["start"]) == 4 and float(previous["reward"]) < 1000
        with target.open("a", newline="") as f:
            w = None
            for i, r in enumerate(
                isolated(selection_race, jobs[len(prior) :], workers), len(prior) + 1
            ):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=r.keys(), lineterminator="\n")
                    if not prior:
                        w.writeheader()
                w.writerow(r)
                f.flush()
                if i % 30 == 0:
                    print("Untrained", i, "/", len(jobs), flush=True)


def summarize(root, dest, seeds, env_seeds, chosen):
    trained = [f"full-{s}" for s in seeds]
    init = [f"initial-{s}" for s in seeds]
    assert chosen.split("-")[1] in {str(s) for s in seeds}
    rows = read(dest / "initials.csv")
    complete = [
        r
        for r in read(root / "results/races.csv")
        if r["difficulty"] == "1" and r["karts"] == "4" and r["method"] in trained
    ]
    rows = rows + complete
    assert len(rows) == len(env_seeds) * len(seeds) * 2
    table = []
    for method in trained + init:
        data = [r for r in rows if r["method"] == method]
        assert {int(r["seed"]) for r in data} == set(env_seeds)
        table.append(dict(method=method, **summary(data)))
    write(dest / "initial_summary.csv", table)
    specs = [(trained, init, "full", "initial")]
    specs.extend(([a], [b], a, b) for a, b in zip(trained, init))
    effects = [r for spec in specs for r in paired(rows, *spec)]
    write(dest / "initial_paired.csv", effects)
    for row in effects:
        if row["metric"] in ("rank", "win"):
            print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/initials"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--collect-only", action="store_true")
    a = p.parse_args()
    meta = json.loads((a.root / "checkpoints/manifest.json").read_text())
    ids = json.loads(Path("configs/ddqn.json").read_text())["seeds"]
    race_seeds = meta["test"] + meta["extra_medium"]
    if not a.summarize:
        run(a.root, ids, race_seeds, a.out, a.workers)
    if not a.collect_only:
        summarize(a.root, a.out, ids, race_seeds, meta["deployed"])

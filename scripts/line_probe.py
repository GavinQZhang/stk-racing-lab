"""One fixed whole-track search. Compare its final line to Safe and a local reset."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import free_eval, sector_eval, train_free
from scripts.analyze import NAMES, features, write
from scripts.free_analysis import corner
from scripts.freeze import sha256
from scripts.sector_analysis import paired_rows, rounded
from src.free_line import DIM, ablate, load_members
from src.race import race_seed
from src.sectors import load_profiles


def protocol(root):
    cfg = json.loads((root / "configs/free_line.json").read_text())
    spec = json.loads((root / "configs/line_probe.json").read_text())
    if spec != {
        "seeds": [17],
        "arms": ["race"],
        "checkpoint": cfg["epochs"],
        "panel": "test",
        "n": 512,
        "primary": ["trained", "safe"],
        "secondary": ["trained", "reset_300"],
    }:
        raise ValueError("Changed single-run design")
    cfg.update(seeds=spec["seeds"], arms=spec["arms"])
    panel = free_eval.split_ids(root, cfg)[spec["panel"]]
    held = set(map(race_seed, panel))
    train = [
        race_seed(seed) for batch in train_free.schedule(cfg, 17) for seed in batch
    ]
    if (
        len(held) != len(panel)
        or len(panel) != spec["n"]
        or len(set(train)) != len(train)
        or not held.isdisjoint(train)
    ):
        raise ValueError("Invalid engine identities")
    return cfg, spec, panel


def tables(spec, rows, lines, panel):
    """Use matched draws in registration order and retain every start."""
    summary, scores, windows = [], {}, []
    keys = [(name, seed) for name in lines for seed in panel]
    if keys != [(r["method"], int(r["seed"])) for r in rows]:
        raise ValueError("Incomplete or misaligned whole-line results")
    for name, line in lines.items():
        x = np.array([features(r) for r in rows if r["method"] == name], float)
        scores[name] = x
        means = np.ma.masked_invalid(x).mean(axis=0).filled(np.nan)
        summary.append(
            dict(
                method=name,
                n=len(x),
                wins=int(x[:, 1].sum()),
                finishes=int(x[:, 0].sum()),
                **dict(zip(NAMES, map(rounded, means), strict=True)),
            )
        )
        windows.extend(corner(name, line))
    planned = {tuple(spec[key]): key for key in ("primary", "secondary")}
    return {
        "summary": summary,
        "paired": paired_rows(scores, lines, planned, planned),
        "profiles": [
            dict(distance_m=20 * k, **{name: float(y[k]) for name, y in lines.items()})
            for k in range(DIM)
        ],
        "corner": windows,
    }


def evaluate(root, out, workers=0):
    cfg, spec, panel = protocol(root)
    train_free.verify(root, out, cfg)
    policy = f"race-17-{cfg['epochs']:03d}"
    (line,) = load_members(out / "lines.npz", [policy])
    lines = {"trained": line, "safe": np.zeros_like(line), "reset_300": ablate(line)}
    entries = {name: ("safe", y) for name, y in lines.items()}
    solo = root / "results/solo.npz"
    manifest = out / "frozen.json"
    tested = out / "tested.json"
    test = out / "test.csv"
    if not manifest.exists() and (test.exists() or tested.exists()):
        raise ValueError("Missing prior whole-line freeze")
    sector_eval.lock(
        manifest,
        {
            "spec": spec,
            "config": cfg,
            "policy": policy,
            "panel": panel,
            "solo_sha256": sha256(solo),
            "training": {
                p: sha256(out / p)
                for p in ("lines.npz", "means.npz", "train.csv", "updates.csv")
            },
        },
        bool(workers),
    )
    rows = sector_eval.collect(
        test,
        entries,
        panel,
        load_profiles(solo),
        0 if tested.exists() else workers,
        runner=free_eval.sample,
    )
    sector_eval.lock(
        tested,
        {"frozen_sha256": sha256(manifest), "test_sha256": sha256(test)},
        bool(workers),
    )
    data = tables(spec, rows, lines, panel)
    with TemporaryDirectory(dir=out if workers else None) as directory:
        for key, records in data.items():
            path = out / (key + ".csv")
            rebuilt = Path(directory) / path.name
            write(rebuilt, records)
            if workers and not path.exists():
                path.hardlink_to(rebuilt)
            if path.read_bytes() != rebuilt.read_bytes():
                raise ValueError(f"Stale table {path.name}")
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--source", type=Path, default=Path("runs/line-probe"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument("--train", action="store_true")
    stage.add_argument("--resume", action="store_true")
    stage.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    if a.workers < 1 or not __debug__:
        cli.error("Use a positive worker count and enable assertions")
    if a.train or a.resume:
        cfg, _, _ = protocol(a.root)
        train_free.train(a.root, a.source, cfg, a.workers, resume=a.resume)
        train_free.export(a.root, a.source, a.out or Path("runs/line-probe-eval"), cfg)
    else:
        target = "results/line-probe" if a.verify else "runs/line-probe-eval"
        data = evaluate(a.root, a.out or a.root / target, 0 if a.verify else a.workers)
        for row in data["paired"][:2]:
            print(row)


if __name__ == "__main__":
    main()

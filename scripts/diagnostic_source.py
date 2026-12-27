"""Export just the five world-37 screening panels behind the retrospective."""

import argparse
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.sprint_eval import load, save_once
from scripts.world_failure import EPOCHS, inputs, label
from scripts.world_replay import save_arrays


def export(training, screen, out):
    source = training / "world-37"
    original, _, rows, params = inputs(screen, source)
    out.mkdir(parents=True, exist_ok=True)
    save_once(out / "split.json", {"screen": original["seeds"]})
    save_once(out / "epoch-hashes.json", original["actors"])
    write(out / "screen.csv", [rows[key] for key in sorted(rows)])
    updates = read(source / "updates.csv")
    assert [int(r["epoch"]) for r in updates] == list(range(1, 65))
    write(out / "updates.csv", [{"run": "world-37", **r} for r in updates])
    write(out / "train.csv", read(source / "train.csv"))
    save_once(out / "settings.json", load(source / "settings.json"))
    save_arrays(
        out / "actors.npz",
        {
            f"{label(e)}.{i}": tensor
            for e in EPOCHS
            for i, tensor in enumerate(params[e])
        },
    )
    exported, _, check, actors = inputs(out, None)
    assert original == exported and rows == check
    for e in EPOCHS:
        for a, b in zip(params[e], actors[e], strict=True):
            np.testing.assert_array_equal(a, b)
    print(f"Verified {len(rows)} races and {len(actors)} policies")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training", type=Path, default=Path("runs/efficiency"))
    cli.add_argument("--screen", type=Path, default=Path("runs/efficiency-eval"))
    cli.add_argument("--out", type=Path, default=Path("results/diagnostic-source"))
    args = cli.parse_args()
    export(args.training, args.screen, args.out)

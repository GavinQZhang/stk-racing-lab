"""Separate the two known command channels from the final incoming-batch MAEs.

Extraction reads local checkpoints. Public verification uses just the archived
histograms, training logs and configuration, with no torch or simulator import.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

NAME = "known-actions.csv"
LOCAL, OTHER = 48, 46
BINS = tuple(f"d{i}" for i in range(5))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def write(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def config(root):
    return json.loads((root / "configs/imagination.json").read_text())


def last_batch(cfg, folder, run, *, merged):
    epoch = cfg["epochs"]
    horizon = max(cfg["model"]["horizon"], cfg["model"]["fit_horizon"])

    def matching(file):
        return [
            r
            for r in read(folder / file)
            if (not merged or r["run"] == run) and int(r["epoch"]) == epoch
        ]

    logs = matching("updates.csv")
    races = matching("train.csv")
    require(len(logs) == 1 and logs[0]["phase"] == "world", f"{run}: missing update")
    require(
        len(races) == len({r["seed"] for r in races}) == cfg["races_per_epoch"],
        f"{run}: incomplete final batch",
    )
    # src.imagination.windows excludes the transition that ends each race.
    counts = [max(0, int(r["decisions"]) - horizon) for r in races]
    require(0 < sum(counts) <= cfg["model"]["windows"], f"{run}: batch cannot fit")
    return logs[0], [
        (int(r["difficulty"]), n) for r, n in zip(races, counts, strict=True)
    ]


def row(run, log, step, windows, counts):
    """Reconstruct the two 46-channel means from the released 48-channel means."""
    require(
        len(counts) == len(BINS) and min(counts) >= 0 and sum(counts) == windows,
        f"{run}: invalid action histogram",
    )
    total = sum(i * n for i, n in enumerate(counts))
    model = Decimal(log[f"state_mae_{step}"])
    hold = Decimal(log[f"hold_mae_{step}"])
    require(0 <= model <= 4 and 0 <= hold <= 4, f"{run}: invalid logged MAE")
    action = Decimal(total) / (LOCAL * windows)
    # At zero residual, float32 reduction and eight-place rounding can make the
    # logged hold mean slightly smaller than the exact action contribution.
    require(hold + Decimal("0.0000001") >= action, f"{run}: action MAE exceeds hold")
    return {
        "run": run,
        "epoch": str(log["epoch"]),
        "step": str(step),
        "windows": str(windows),
        **dict(zip(BINS, map(str, counts), strict=True)),
        "abs_error_sum": str(total),
        "action_mae_48": f"{action:.8f}",
        "model_mae_48": f"{model:.8f}",
        "hold_mae_48": f"{hold:.8f}",
        "model_mae_46": f"{model * LOCAL / OTHER:.8f}",
        "hold_mae_46": f"{max(0, hold - action) * LOCAL / OTHER:.8f}",
    }


def extract(cfg, source, seed):
    """Use only the newly appended windows. No refitting or post-update scoring."""
    import numpy as np
    import torch

    run = f"world-{seed}"
    folder = source / run
    spec = json.loads((folder / "settings.json").read_text())
    require(
        spec["arm"] == "world" and spec["seed"] == seed and spec["config"] == cfg,
        f"{run}: incompatible run",
    )
    log, races = last_batch(cfg, folder, run, merged=False)
    n = sum(size for _, size in races)
    snap = torch.load(
        folder / "optimizer.pt", map_location="cpu", weights_only=True, mmap=True
    )
    require(
        snap["epoch"] == cfg["epochs"] and snap["decisions"] == int(log["decisions"]),
        f"{run}: wrong snapshot",
    )
    state = snap["learner"]
    x, acts, _, nxt, levels = (t[-n:].numpy() for t in state["buffer"])
    commands = np.array([(i // 3 - 1, i % 3 - 1) for i in range(9)])
    require(
        len(x) == len(nxt) == len(acts) == len(levels) == n
        and np.array_equal(state["model"]["commands"].numpy(), commands)
        and np.isin(acts, np.arange(9)).all()
        and np.array_equal(nxt[:, :, 18:20], commands[acts])
        and np.isin(x[:, 18:20], (-1, 0, 1)).all(),
        f"{run}: inconsistent recorded actions",
    )
    start = 0
    for level, size in races:
        end = start + size
        if size:
            require(
                (levels[start:end] == level).all()
                and np.array_equal(x[start, 18:20], commands[5])
                and np.array_equal(x[start + 1 : end], nxt[start : end - 1, 0]),
                f"{run}: incorrect window boundaries",
            )
        start = end

    rows = []
    for step in (1, cfg["model"]["fit_horizon"]):
        for metric in ("state", "hold"):
            key = f"{metric}_mae_{step}"
            require(
                round(state["diag"][key], 8) == float(log[key]),
                f"{run}: snapshot disagrees with {key}",
            )
        errors = np.abs(x[:, :LOCAL] - nxt[:, step - 1, :LOCAL])
        require(
            abs(errors.mean(dtype=np.float64) - float(log[f"hold_mae_{step}"])) < 2e-7,
            f"{run}: hold error disagrees with cache",
        )
        changes = errors[:, 18:20].sum(axis=1).astype(np.int64)
        counts = np.bincount(changes, minlength=len(BINS)).tolist()
        rows.append(row(run, log, step, n, counts))
    return rows


def verify(root, out):
    """Audit the public arithmetic and sample counts without optimizer snapshots."""
    cfg = config(root)
    table = list(read(out / NAME))
    entries = {(r["run"], r["step"]): r for r in table}
    require(
        len(entries) == len(table) == 2 * len(cfg["seeds"]),
        "Duplicate or incomplete known-action rows",
    )
    for seed in cfg["seeds"]:
        run = f"world-{seed}"
        log, races = last_batch(cfg, out, run, merged=True)
        n = sum(size for _, size in races)
        for step in (1, cfg["model"]["fit_horizon"]):
            recorded = entries.get((run, str(step)))
            require(recorded is not None, f"{run}: missing step {step}")
            counts = [int(recorded[k]) for k in BINS]
            require(
                recorded == row(run, log, step, n, counts),
                f"{run}: inconsistent known-action row at step {step}",
            )
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source", type=Path, default=Path("runs/efficiency"))
    parser.add_argument("--out", type=Path, default=Path("runs/efficiency-eval"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", type=int, metavar="SEED", help="Print one run only")
    mode.add_argument("--verify", action="store_true", help="Audit the published CSV")
    args = parser.parse_args()
    if args.verify:
        rows = verify(args.root, args.out)
        print("Verified", len(rows), "known-action rows")
        return
    cfg = config(args.root)
    if args.preview is not None:
        if args.preview not in cfg["seeds"]:
            parser.error("Choose a training seed listed in configs/imagination.json")
        write(sys.stdout, extract(cfg, args.source, args.preview))
        return
    rows = [r for s in cfg["seeds"] for r in extract(cfg, args.source, s)]
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / NAME).open("w", encoding="utf-8", newline="") as stream:
        write(stream, rows)
    print("Wrote", args.out / NAME)


if __name__ == "__main__":
    main()

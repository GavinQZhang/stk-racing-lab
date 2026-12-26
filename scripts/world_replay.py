"""Reconstruct intermediate world-37 weights and verify the recorded trial.

Run with python -m scripts.world_replay --workers 2. Only local replay output
is written. The 64-epoch learning-rate schedule and 192-epoch race schedule
stay intact even though this replay stops at the end of epoch 32.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np

from scripts.efficiency import ARMS, Trial
from scripts.freeze import sha256
from scripts.train_sprint import schedule

SEED = 37
EPOCHS = (1, 2, 3, 4, 7, 8, 16, 32)
TIMERS = ("collect_s", "optimize_s", "total_s")
MODULES = ("model", "critic", "actor", "reference")


def slot(epoch, seeds):
    rotation = epoch - 1 + seeds.index(SEED)
    return (ARMS.index("world") - rotation) % len(ARMS)


def check_csv(source, replay, count, skip=()):
    """Require the full replay to equal the corresponding source prefix."""
    with source.open(newline="") as a, replay.open(newline="") as b:
        expected, actual = csv.DictReader(a), csv.DictReader(b)
        fields = expected.fieldnames
        if not fields or len(fields) != len(set(fields)) or fields != actual.fieldnames:
            raise ValueError(f"{replay}: different columns")
        for i in range(1, count + 1):
            old, new = next(expected, {}), next(actual, {})
            if not old or not new or None in old or None in new:
                raise ValueError(f"{replay}: missing or malformed record {i}")
            for key in fields:
                if old[key] is None or new[key] is None:
                    raise ValueError(f"{replay}: missing field {i} {key}")
                if key not in skip and old[key] != new[key]:
                    raise ValueError(
                        f"{replay}: record {i} {key}: {new[key]!r} != {old[key]!r}"
                    )
        if next(actual, None) is not None:
            raise ValueError(f"{replay}: unexpected extra records")


def check_arrays(path, arrays):
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(arrays):
            raise ValueError(f"{path}: different keys")
        for key, expected in arrays.items():
            got = archive[key]
            if (
                got.dtype != expected.dtype
                or got.shape != expected.shape
                or got.tobytes() != expected.tobytes()
                or not np.isfinite(got).all()
            ):
                raise ValueError(f"{path}: different or nonfinite array {key}")


def save_arrays(path, arrays):
    if not path.exists():
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez(f, **arrays)
        temp.replace(path)
    check_arrays(path, arrays)


def export(trial):
    epoch = trial.epoch
    label = f"{trial.name}-{epoch:03d}"
    folder = trial.folder / "snapshots"
    folder.mkdir(exist_ok=True)
    weights = {}
    for name in MODULES:
        state = getattr(trial.learner, name).state_dict()
        values = {k: t.detach().cpu().numpy() for k, t in state.items()}
        weights.update({f"{label}.{name}.{k}": v for k, v in values.items()})
        if name != "model":
            save_arrays(folder / f"{name}-{epoch:03d}.npz", values)
    save_arrays(folder / f"{label}.npz", weights)
    if epoch == 8:
        x, *_, levels = trial.learner.buffer
        save_arrays(
            folder / "buffer-008.npz", {"x": x.numpy(), "levels": levels.numpy()}
        )
        target = folder / "optimizer-008.pt"
        if not target.exists():
            tmp = target.with_suffix(".tmp")
            shutil.copyfile(trial.state, tmp)
            tmp.replace(target)
        if sha256(target) != sha256(trial.state):
            raise ValueError("Different epoch 8 optimizer state")


def snapshot_hashes(folder, name, epoch):
    """Do not recertify changed snapshots when resuming a local run."""
    report = folder / "verification.json"
    previous = (
        json.loads(report.read_text())["snapshot_sha256"] if report.exists() else {}
    )
    hashes = {}
    for e in EPOCHS:
        if e > epoch:
            break
        path = folder / "snapshots" / f"{name}-{e:03d}.npz"
        digest = sha256(path)
        if path.name in previous and previous[path.name] != digest:
            raise ValueError(f"Previously verified snapshot changed: {path}")
        hashes[path.name] = digest
    return hashes


def verify(source, trial):
    folder, epoch = trial.folder, trial.epoch
    count = epoch * trial.cfg["races_per_epoch"]
    if epoch:
        check_csv(source / "train.csv", trial.train_log, count)
        check_csv(source / "updates.csv", trial.optim_log, epoch, TIMERS)
    actors = [e for e in [0, *trial.cfg["checkpoints"]] if e <= epoch]
    for e in actors:
        path = f"epoch-{e:03d}.npz"
        with np.load(source / path, allow_pickle=False) as archive:
            check_arrays(folder / path, dict(archive))
        if epoch == e:
            arrays = {f"arr_{i}": x for i, x in enumerate(trial.learner.arrays())}
            check_arrays(source / path, arrays)
    if epoch in EPOCHS:
        export(trial)
    report = {
        "trial": trial.name,
        "epoch": epoch,
        "train_rows": count,
        "update_rows": epoch,
        "ignored_update_columns": TIMERS,
        "exact_actor_epochs": actors,
        "snapshot_sha256": snapshot_hashes(folder, trial.name, epoch),
    }
    tmp = folder / "verification.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(folder / "verification.json")
    print(
        f"Verified epoch {epoch:02d} | {count} races | {epoch} update rows | actors {actors}",
        flush=True,
    )


def run(args):
    import torch

    torch.set_num_threads(1)
    source = args.source / f"world-{SEED}"
    if (args.out / source.name).resolve().is_relative_to(source.resolve()):
        raise ValueError("Replay output would overwrite the source trial")
    cfg = json.loads((args.root / "configs/imagination.json").read_text())
    base = json.loads((args.root / "configs/sprint.json").read_text())
    settings = json.loads((source / "settings.json").read_text())
    if settings != {
        "arm": "world",
        "seed": SEED,
        "workers": args.workers,
        "config": cfg,
        "base": base,
    }:
        raise ValueError("Original trial settings differ from the requested replay")
    decks = schedule(base, SEED, "mixed")
    trial = Trial("world", SEED, cfg, base, args)
    verify(source, trial)
    if trial.epoch >= max(EPOCHS):
        return
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        for epoch in range(trial.epoch + 1, max(EPOCHS) + 1):
            deck = decks[epoch - 1][: cfg["races_per_epoch"]]
            trial.run(epoch, deck, pool, slot(epoch, cfg["seeds"]))
            verify(source, trial)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--source", type=Path, default=Path("runs/efficiency"))
    p.add_argument("--out", type=Path, default=Path("runs/world-replay"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="Resume a local replay")
    run(p.parse_args())

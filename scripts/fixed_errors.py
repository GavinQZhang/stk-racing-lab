"""Score reconstructed world-37 predictors on fixed screen trajectories.

Each model starts with the same measured features and uses the recorded
action sequence. It propagates its own states up to 1.2 seconds. All three
horizons use the same nonterminal four-decision windows as training. No
simulator, policy rollouts or refitting are required.

local46 averages absolute errors across the 48 local features except the
known previous commands at 18 and 19. It is dimensionless. speed_clipped_mps
uses the speed target the network sees, limited to [5, 41] m/s. The raw
forward_mps target can include stalls and reversals. Its hold baseline
retains the raw starting velocity. All other hold baselines retain the
starting features. Predictions are scored against both velocity targets.

Pool windows within a panel. Resample the 48 engine identities with replacement,
keeping both difficulties, every window, all models and hold paired. Intervals
are pointwise 95% percentile ranges conditional on this selected training run.
They do not quantify uncertainty across new training seeds or tracks. A negative
delta means lower error. A lower factual error does not establish better
action rankings on alternative branches.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze import read, write
from scripts.branches import load_model
from scripts.freeze import sha256
from scripts.sprint_eval import load, save_once
from scripts.world_directions import EPOCHS
from scripts.world_failure import PANEL, RUNS, label, load_trace
from src.driver import HOLD, N_ACTIONS
from src.imagination import LOCAL, position
from src.race import race_seed

STEPS = (1, 3, 4)
H = max(STEPS)
METRICS = ("local46", "speed_clipped_mps", "forward_mps")
DRAWS = 10000
SEED = 3702


def windows(records):
    """A race of D decisions has D-4 starts. Its terminal transition is absent."""
    indices, levels, engines = [], [], []
    offset = 0
    for row, ticks, x, _ in records:
        choice = ticks["choice"][::HOLD].astype(int)
        prev = np.r_[5, choice[:-1]]
        if not (
            len(choice) == len(x)
            and np.all((0 <= choice) & (choice < N_ACTIONS))
            and np.array_equal(ticks["choice"], np.repeat(choice, HOLD)[: len(ticks)])
            and np.array_equal(x[:, 18], prev // 3 - 1)
            and np.array_equal(x[:, 19], prev % 3 - 1)
            and np.allclose(
                x[:, 0], np.clip((ticks["speed"][::HOLD] - 23) / 9, -2, 2), atol=1e-6
            )
        ):
            raise ValueError("Misaligned observations, velocities or commands")
        count = max(0, len(x) - H)
        indices.append(offset + np.arange(count))
        levels.extend([int(row["difficulty"])] * count)
        engines.extend([int(row["engine_seed"])] * count)
        offset += len(x)
    ids = np.concatenate(indices)[:, None] + np.arange(H + 1)
    states = np.concatenate([x for _, _, x, _ in records])
    starts = np.concatenate([t[::HOLD] for _, t, _, _ in records])
    return (
        torch.from_numpy(states[ids]),
        torch.from_numpy(starts["choice"][ids[:, :-1]].astype(np.int64)),
        torch.from_numpy(starts["speed"][ids]),
        torch.tensor(levels, dtype=torch.float32),
        np.asarray(engines),
    )


@torch.no_grad()
def errors(model, states, actions, speeds, levels):
    """Return [windows, horizons, metrics]. None denotes the hold baseline."""
    x = states[:, 0]
    distance = position(x)
    rows = []
    for step in range(1, H + 1):
        if model is not None:
            command = F.one_hot(actions[:, step - 1], N_ACTIONS).float()
            x, distance, _ = model(x, distance, command, levels)
        if step in STEPS:
            diff = (x[:, :LOCAL] - states[:, step, :LOCAL]).abs().double()
            other = torch.cat([diff[:, :18], diff[:, 20:]], dim=1)
            v = (
                23 + 9 * x[:, 0].double()
                if model is not None
                else speeds[:, 0].double()
            )
            rows.append(
                torch.stack(
                    [other.mean(1), 9 * diff[:, 0], (v - speeds[:, step]).abs()], dim=1
                )
            )
    return torch.stack(rows, dim=1).numpy()


def intervals(values, identities):
    """Keep the window-weighted estimand when resampling unequal-length races."""
    unique, index, counts = np.unique(
        identities, return_inverse=True, return_counts=True
    )
    if len(values) != len(index) or not len(index) or not np.isfinite(values).all():
        raise ValueError("Invalid error matrix or cluster IDs")
    totals = np.zeros((len(unique), *values.shape[1:]))
    np.add.at(totals, index, values)
    n = len(unique)
    ids = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    weights = np.bincount(
        (ids + np.arange(DRAWS)[:, None] * n).ravel(), minlength=DRAWS * n
    ).reshape(DRAWS, n)
    samples = (weights @ totals.reshape(n, -1)) / (weights @ counts)[:, None]
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return np.stack(
        (
            values.mean(axis=0),
            lo.reshape(values.shape[1:]),
            hi.reshape(values.shape[1:]),
        ),
        axis=-1,
    )


def summarize(mode, epoch, records, models):
    x, a, speed, level, ids = windows(records)
    hold = errors(None, x, a, speed, level)
    estimates = {k: errors(v, x, a, speed, level) for k, v in models.items()}
    rows = []
    for k, e in estimates.items():
        values = np.stack((e, hold, e - estimates[2], e - hold), axis=-1)
        bounds = intervals(values, ids)
        for i, step in enumerate(STEPS):
            for j, metric in enumerate(METRICS):
                rows.append(
                    {
                        "mode": mode,
                        "panel_epoch": epoch,
                        "model_epoch": k,
                        "step": step,
                        "metric": metric,
                        "races": len(records),
                        "engine_ids": len(np.unique(ids)),
                        "windows": len(x),
                        **{
                            key + suffix: round(float(bounds[i, j, u, v]), 8)
                            for u, key in enumerate(
                                ("mae", "hold_mae", "vs_2", "vs_hold")
                            )
                            for v, suffix in enumerate(("", "_low_95", "_high_95"))
                        },
                    }
                )
    return rows


def checked_table(path, rows):
    for got, expected in zip(read(path), rows, strict=True):
        if got.keys() != expected.keys():
            raise ValueError("Wrong columns in fixed errors")
        for key, value in expected.items():
            if isinstance(value, float):
                np.testing.assert_allclose(float(got[key]), value, rtol=1e-6, atol=2e-7)
            elif got[key] != str(value):
                raise ValueError(f"Wrong {key} in fixed errors")


def run(root, snapshots, out, verify=False):
    torch.set_num_threads(1)
    source = root / "results/world-failure"
    manifest = load(source / "manifest.json")
    seeds = manifest["source"]["seeds"]
    cfg = load(root / "configs/imagination.json")["model"]
    if (
        len(seeds) != PANEL
        or len(set(map(race_seed, seeds))) != PANEL
        or (cfg["fit_horizon"], cfg["horizon"]) != STEPS[1:]
        or LOCAL != 48
    ):
        raise ValueError("Unexpected study configuration or seed panel")
    paths = {k: snapshots / f"{label(k)}.npz" for k in EPOCHS}
    models = {k: load_model(path, label(k)) for k, path in paths.items()}
    traces = {}
    rows = []
    for mode, epoch in RUNS:
        path = source / f"{mode}-{epoch:03d}.npz"
        traces[path.name] = sha256(path)
        if traces[path.name] != manifest["sha256"][path.name]:
            raise ValueError(f"Changed trace {path}")
        records = load_trace(path, (mode, epoch) == ("greedy", 2))
        keys = [(d, s) for d in (1, 2) for s in seeds]
        for (r, _, x, _), (d, s) in zip(records, keys, strict=True):
            if not (
                (
                    r["method"],
                    int(r["difficulty"]),
                    int(r["seed"]),
                    int(r["engine_seed"]),
                )
                == (label(epoch), d, s, race_seed(s))
                and int(r["finished"]) + int(r["truncated"]) == 1
                and len(x) > H
            ):
                raise ValueError(f"Wrong screen assignment or trace in {path}")
        rows.extend(summarize(mode, epoch, records, models))
    table, spec = out / "errors.csv", out / "manifest.json"
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
        write(table, rows)
    checked_table(table, rows)
    audit = {
        "reference_model_epoch": 2,
        "steps": list(STEPS),
        "metrics": list(METRICS),
        "bootstrap": {"seed": SEED, "draws": DRAWS, "cluster": "engine_seed"},
        "traces": traces,
        "snapshots": {p.name: sha256(p) for p in paths.values()},
        "errors_sha256": sha256(table),
    }
    if not verify:
        save_once(spec, audit)
    if load(spec) != audit:
        raise ValueError("Inconsistent fixed-error audit")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--snapshots", type=Path)
    cli.add_argument("--out", type=Path, default=Path("runs/fixed-errors"))
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    rows = run(
        args.root,
        args.snapshots or args.root / "results/world-directions",
        args.out,
        args.verify,
    )
    print(
        f"Verified {len(rows)} matched error rows across {len(RUNS)} trajectory panels."
    )

"""Matched sector PPO runs. Each completed epoch is one atomic replay record."""

import argparse
import json
import tempfile
import time
from itertools import islice
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.freeze import sha256
from scripts.sector_eval import valid_options
from scripts.sprint_eval import check
from src.isolation import isolated
from src.race import training_seeds
from src.sectors import FEATURES, N_OPTIONS, STAGES, load_profiles, probabilities

GATES = len(STAGES)
TAPE = {
    "states": (np.float32, GATES, FEATURES),
    "actions": (np.int64, GATES),
    "oldp": (np.float32, GATES),
    "valid": (np.bool_, GATES),
    "seeds": (np.int64,),
    "win": (np.uint8,),
    "baseline": (np.uint8,),
}


def schedule(cfg, init=None):
    n = cfg["epochs"] * cfg["races_per_epoch"]
    start = cfg["training_offset"]
    seeds = list(islice(training_seeds(), start, start + n))
    if len(seeds) != n or not n:
        raise ValueError("Invalid training deck size")
    if init is not None:
        np.random.default_rng(init).shuffle(seeds)
    width = cfg["races_per_epoch"]
    return [seeds[i : i + width] for i in range(0, n, width)]


def runs(cfg):
    yield "baseline", "safe", None
    for init in cfg["seeds"]:
        for mode in cfg["modes"]:
            yield f"{mode}-{init}", mode, init


def learner_for(init, cfg):
    import torch

    from src.sector_ppo import SectorPPO

    torch.set_num_threads(1)
    return SectorPPO(init, cfg)


def targets(past, win, baseline):
    """Estimate the control coefficient from earlier races in this run only."""
    beta = mean = 0.0
    if len(past) >= 128:
        y, control = np.asarray(past, dtype=np.float64).T
        mean = control.mean()
        if 0 < mean < 1:
            # For binary W0, cov(W,W0)/var(W0) is a difference of means.
            diff = y[control == 1].mean() - y[control == 0].mean()
            beta = float(np.clip(diff, 0, 1))
    return beta, (win - beta * (baseline.astype(np.float64) - mean)).astype(np.float32)


def pack(rows, decisions, safe):
    tape = {
        k: np.zeros((len(rows), *dims), dtype=dtype)
        for k, (dtype, *dims) in TAPE.items()
    }
    for i, (row, choices) in enumerate(zip(rows, decisions, strict=True)):
        seed = row["seed"]
        tape["seeds"][i] = seed
        tape["win"][i] = row["win"]
        tape["baseline"][i] = safe[seed]
        for j, (x, a, p) in enumerate(choices):
            tape["states"][i, j] = x
            tape["actions"][i, j] = a
            tape["oldp"][i, j] = p[a]
            tape["valid"][i, j] = True
    return tape


def check_rows(rows, seeds, mode):
    # Static policies also sample during training. Only safe is deterministic.
    trace = "0" * GATES if mode == "safe" else None
    for row, seed in zip(rows, seeds, strict=True):
        check(dict(method=mode, **row))
        finished = int(row["finished"])
        if (
            int(row["difficulty"]) != 2
            or int(row["seed"]) != seed
            or finished not in (0, 1)
            or int(row["truncated"]) != 1 - finished
            or int(row["win"]) not in (0, 1)
            or (int(row["truncated"]) and int(row["win"]))
            or not valid_options(row["options"], finished, trace)
        ):
            raise ValueError(f"Invalid {mode} training race for seed {seed}")


def check_tape(tape, n):
    if set(tape) != set(TAPE):
        raise ValueError("Unexpected tape fields")
    for k, (dtype, *dims) in TAPE.items():
        if tape[k].shape != (n, *dims) or tape[k].dtype != dtype:
            raise ValueError(f"Invalid tape array {k}")
    valid = tape["valid"]
    if not np.isfinite(tape["states"]).all() or any(
        tape[k][~valid].any() for k in ("states", "actions", "oldp")
    ):
        raise ValueError("Invalid state or nonzero tape padding")


def advance(learner, mode, init, epoch, rows, tape, safe, past):
    """Verify the behavior policy, then replay just the visited gates in order."""
    params = learner.arrays()
    states, actions, oldp, valid = (
        tape[k] for k in ("states", "actions", "oldp", "valid")
    )
    if mode == "static" and states[:, :, GATES:].any():
        raise ValueError("Static policy saw contextual features")
    for i, row in enumerate(rows):
        seed = int(row["seed"])
        options = row["options"]
        if (
            tape["seeds"][i] != seed
            or tape["win"][i] != int(row["win"])
            or tape["baseline"][i] != safe[seed]
            or not np.array_equal(valid[i], np.arange(GATES) < len(options))
        ):
            raise ValueError(f"Race and tape disagree for seed {seed}")
        rng = np.random.default_rng([init, seed])
        for j, option in enumerate(options):
            x = states[i, j]
            if x[j] != 2.5 or np.count_nonzero(x[:GATES]) != 1:
                raise ValueError("Invalid gate encoding")
            p = probabilities(x, params)
            a = min(N_OPTIONS - 1, int((np.cumsum(p) < rng.random()).sum()))
            if str(a) != option or actions[i, j] != a or oldp[i, j] != p[a]:
                raise ValueError(f"Behavior policy mismatch for seed {seed} gate {j}")
    win, baseline = tape["win"], tape["baseline"]
    beta, returns = targets(past, win, baseline)
    past.extend(zip(win, baseline, strict=True))
    metrics = learner.update(
        states[valid],
        actions[valid],
        oldp[valid],
        np.repeat(returns, valid.sum(axis=1)),
        epoch,
    )
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Non-finite PPO update")
    return dict(beta=beta, **metrics)


def collect(profiles, mode, learner, init, seeds, safe, workers):
    from scripts.sector_rollout import sample

    members = (learner.arrays(),) if learner else ()
    jobs = [(profiles, mode, members, s, init) for s in seeds]
    rows, decisions = zip(*isolated(sample, jobs, workers), strict=True)
    return rows, pack(rows, decisions, safe) if learner else {}


def settings(root, source, cfg, create=False):
    spec = {"config": cfg, "profiles_sha256": sha256(root / "results/solo.npz")}
    path = source / "settings.json"
    if create and not path.exists() and not any(source.glob("*/*.npz")):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(spec, indent=2) + "\n")
        tmp.replace(path)
    if not path.exists() or json.loads(path.read_text()) != spec:
        raise ValueError(f"Missing or mismatched settings in {source}")


def save_batch(path, rows, tape, update, params):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            *params,
            rows=json.dumps(rows, allow_nan=False),
            update=json.dumps(update, allow_nan=False),
            **tape,
        )
    tmp.replace(path)


def load_batch(path):
    with np.load(path) as data:
        rows, update = (json.loads(data[k].item()) for k in ("rows", "update"))
        tape = {k: data[k] for k in TAPE} if update else {}
        params = tuple(data[f"arr_{i}"] for i in range(6)) if update else ()
    return rows, tape, update, params


def check_weights(expected, saved):
    for x, y in zip(expected, saved, strict=True):
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            raise ValueError("Replay did not reproduce actor bytes")


def train(root, out, cfg, workers, resume=False):
    out.mkdir(parents=True, exist_ok=resume)
    settings(root, out, cfg, create=True)
    paths = [
        out / name / f"{epoch:03d}.npz"
        for name, _, _ in runs(cfg)
        for epoch in range(1, cfg["epochs"] + 1)
    ]
    saved = set(out.glob("*/*.npz"))
    # A smoke run can have a separate, verified public export underneath it.
    saved = {p for p in saved if p.parent.name != "export"}
    if set(paths[: len(saved)]) != saved:
        raise ValueError("Training records must form an uninterrupted prefix")
    profiles = load_profiles(root / "results/solo.npz")
    safe = {}
    start = time.monotonic()
    for name, mode, init in runs(cfg):
        learner = learner_for(init, cfg) if init is not None else None
        past = []
        for epoch, seeds in enumerate(schedule(cfg, init), 1):
            path = out / name / f"{epoch:03d}.npz"
            if path in saved:
                rows, tape, recorded, weights = load_batch(path)
            else:
                rows, tape = collect(
                    profiles, mode, learner, init, seeds, safe, workers
                )
            check_rows(rows, seeds, mode)
            if learner:
                check_tape(tape, len(seeds))
                update = advance(learner, mode, init, epoch, rows, tape, safe, past)
                params = learner.arrays()
            else:
                safe.update((r["seed"], r["win"]) for r in rows)
                update, params = {}, ()
            if path in saved:
                if recorded != update:
                    raise ValueError(f"Replay mismatch at {path}")
                check_weights(params, weights)
                continue
            save_batch(path, rows, tape, update, params)
            if epoch == 1 or epoch % 4 == 0 or epoch == cfg["epochs"]:
                print(
                    name,
                    f"{epoch}/{cfg['epochs']}",
                    f"{sum(r['win'] for r in rows)}/{len(rows)} wins",
                    f"beta={update.get('beta', 0):.3f}",
                    f"{time.monotonic() - start:.1f}s",
                    flush=True,
                )


def export(root, source, out, cfg):
    """Stage and replay the complete export before adding any public files."""
    settings(root, source, cfg)
    out.mkdir(parents=True, exist_ok=True)
    train_rows, updates, actors = [], [], {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for name, mode, init in runs(cfg):
            batches, races = [], []
            for epoch in range(1, cfg["epochs"] + 1):
                rows, tape, update, params = load_batch(
                    source / name / f"{epoch:03d}.npz"
                )
                if mode == "safe":
                    races.extend(rows)
                    continue
                batches.append(tape)
                train_rows.extend(dict(run=name, epoch=epoch, **r) for r in rows)
                updates.append(dict(run=name, epoch=epoch, **update))
                if epoch in cfg["checkpoints"]:
                    for i, w in enumerate(params):
                        actors[f"{name}-{epoch:03d}.{i}"] = w
            if mode == "safe":
                write(stage / "baseline.csv", races)
            else:
                tape = {k: np.concatenate([b[k] for b in batches]) for k in TAPE}
                np.savez_compressed(stage / f"{name}.npz", **tape)
        write(stage / "train.csv", train_rows)
        write(stage / "updates.csv", updates)
        np.savez(stage / "actors.npz", **actors)
        verify(root, stage, cfg)
        for p in stage.iterdir():
            dst = out / p.name
            if dst.exists() and sha256(dst) != sha256(p):
                raise ValueError(f"Refusing to replace different data at {dst}")
        for p in stage.iterdir():
            if not (out / p.name).exists():
                p.replace(out / p.name)


def verify(root, out, cfg):
    """Reconstruct every SGD step from public tapes without starting STK."""
    load_profiles(root / "results/solo.npz")
    baseline = read(out / "baseline.csv")
    check_rows(baseline, [s for batch in schedule(cfg) for s in batch], "safe")
    safe = {int(r["seed"]): int(r["win"]) for r in baseline}
    train_rows, updates = read(out / "train.csv"), read(out / "updates.csv")
    width = cfg["races_per_epoch"]
    n = cfg["epochs"] * width
    index = 0
    expected_keys = set()
    with np.load(out / "actors.npz") as actors:
        for name, mode, init in runs(cfg):
            if mode == "safe":
                continue
            learner, past = learner_for(init, cfg), []
            with np.load(out / f"{name}.npz") as saved:
                tape = dict(saved)
            check_tape(tape, n)
            for epoch, seeds in enumerate(schedule(cfg, init), 1):
                rows = train_rows[index * width : (index + 1) * width]
                check_rows(rows, seeds, mode)
                if any((r["run"], r["epoch"]) != (name, str(epoch)) for r in rows):
                    raise ValueError("Out-of-order training log")
                batch = {
                    k: v[(epoch - 1) * width : epoch * width] for k, v in tape.items()
                }
                metrics = advance(learner, mode, init, epoch, rows, batch, safe, past)
                update = dict(run=name, epoch=epoch, **metrics)
                if updates[index] != {k: str(v) for k, v in update.items()}:
                    raise ValueError(f"Update mismatch in {name} epoch {epoch}")
                if epoch in cfg["checkpoints"]:
                    keys = [f"{name}-{epoch:03d}.{i}" for i in range(6)]
                    expected_keys.update(keys)
                    check_weights(learner.arrays(), [actors[k] for k in keys])
                index += 1
        if set(actors.files) != expected_keys:
            raise ValueError("Unexpected actor entries")
    if len(updates) != index or len(train_rows) != index * width:
        raise ValueError("Incorrect training log length")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--export", type=Path, metavar="DEST")
    mode.add_argument("--verify", type=Path, metavar="DIR")
    args = parser.parse_args()
    root = args.root
    cfg = json.loads((root / "configs/sectors.json").read_text())
    default = Path("runs/sectors")
    out = args.out or (Path("runs/sectors-smoke") if args.smoke else default)
    if args.verify:
        verify(root, args.verify, cfg)
        print("Verified sector training", args.verify)
    elif args.export:
        export(root, out, args.export, cfg)
        print("Verified sector export", args.export)
    else:
        if args.smoke:
            if out.resolve() in {default.resolve(), (root / default).resolve()}:
                parser.error("Use a separate output directory for smoke runs")
            cfg.update(
                epochs=2, races_per_epoch=4, checkpoints=[1, 2], seeds=cfg["seeds"][:1]
            )
        train(root, out, cfg, args.workers, args.resume)
        if args.smoke:
            export(root, out, out / "export", cfg)
            print("Verified smoke export", out / "export")


if __name__ == "__main__":
    main()

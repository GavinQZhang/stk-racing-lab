"""Train matched pairs of whole-track perturbations and replay them offline."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from scripts import sector_eval, train_sectors
from scripts.analyze import read, write
from scripts.freeze import sha256
from src.free_line import Search, reward
from src.isolation import isolated
from src.sectors import load_profiles


def schedule(cfg, init):
    """Draw one distinct engine seed per direction, shared by both signs."""
    return train_sectors.schedule(dict(cfg, races_per_epoch=cfg["pairs"]), init)


def runs(cfg):
    for init in cfg["seeds"]:
        for arm in cfg["arms"]:
            yield f"{arm}-{init}", arm, init


def strings(row):
    return {k: "" if v is None else str(v) for k, v in row.items()}


def label(run, arm, epoch, i, race):
    return {
        "run": run,
        "epoch": epoch,
        "pair": i // 2,
        "sign": 1 if i % 2 == 0 else -1,
        "objective": float(reward(race, arm)),
    }


def collect(profiles, run, arm, epoch, seeds, candidates, workers):
    from scripts.free_rollout import sample

    jobs = [
        (profiles, residual, seed)
        for seed, pair in zip(seeds, candidates, strict=True)
        for residual in pair
    ]
    return [
        dict(**label(run, arm, epoch, i, row), **row)
        for i, row in enumerate(isolated(sample, jobs, workers))
    ]


def advance(spec, search, run, arm, epoch, seeds, candidates, rows):
    trace = sector_eval.fixed_options("safe", ())
    scores = np.empty((len(seeds), 2))
    for i, row in zip(range(scores.size), rows, strict=True):
        sector_eval.validate(dict(method=run, **row), (run, seeds[i // 2]), trace)
        expected = label(run, arm, epoch, i, row)
        if any(str(row[k]) != str(v) for k, v in expected.items()):
            raise ValueError(
                f"Incorrect training pair or objective in {run} epoch {epoch}"
            )
        scores.flat[i] = expected["objective"]
    metrics = search.update(epoch, scores)
    mean = search.residual()
    if not np.isfinite(list(metrics.values())).all() or not np.isfinite(mean).all():
        raise ValueError("Non-finite search update")
    # Bind both sampled policies and the resulting mean to every logged field.
    payload = json.dumps([spec, list(map(strings, rows))], sort_keys=True)
    digest = hashlib.sha256(payload.encode())
    digest.update(candidates.tobytes())
    digest.update(mean.tobytes())
    return dict(run=run, epoch=epoch, **metrics, batch_sha256=digest.hexdigest()), mean


def records(out, cfg, spec, create):
    paths = [
        out / run / f"{epoch:03d}.json"
        for run, _, _ in runs(cfg)
        for epoch in range(1, cfg["epochs"] + 1)
    ]
    saved = {p for p in out.glob("*/*.json") if p.parent.name != "export"}
    sector_eval.lock(out / "settings.json", spec, create and not saved)
    if saved != set(paths[: len(saved)]) or (not create and len(saved) != len(paths)):
        raise ValueError("Missing or out-of-order training records")
    return saved


def replay(root, out, cfg, *, workers=0, public=False):
    """Rebuild every optimizer state from scores. Only train may add new races."""
    solo = root / "results/solo.npz"
    profiles = load_profiles(solo)
    spec = {"config": cfg, "profiles_sha256": sha256(solo)}
    width = 2 * cfg["pairs"]
    saved = set()
    if public:
        races, updates = read(out / "train.csv"), read(out / "updates.csv")
        n = cfg["epochs"] * len(cfg["arms"]) * len(cfg["seeds"])
        if len(races) != n * width or len(updates) != n:
            raise ValueError("Incorrect training log length")
    else:
        saved = records(out, cfg, spec, workers > 0)
        races, updates = [], []
    means, lines = {}, {}
    index = 0
    for run, arm, init in runs(cfg):
        search = Search(arm, init, cfg)
        history = [search.residual()]
        for epoch, seeds in enumerate(schedule(cfg, init), 1):
            candidates = search.ask(epoch)
            path = out / run / f"{epoch:03d}.json"
            if public:
                rows = races[index * width : (index + 1) * width]
                recorded = updates[index]
            elif path in saved:
                batch = json.loads(path.read_text())
                rows, recorded = batch["rows"], batch["update"]
            else:
                rows = collect(profiles, run, arm, epoch, seeds, candidates, workers)
            update, mean = advance(
                spec, search, run, arm, epoch, seeds, candidates, rows
            )
            if public or path in saved:
                if recorded != (strings(update) if public else update):
                    raise ValueError(f"Update mismatch in {run} epoch {epoch}")
            else:
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps({"rows": rows, "update": update}, allow_nan=False)
                )
                tmp.replace(path)
                wins = sum(int(row["win"]) for row in rows)
                print(
                    run, f"{epoch}/{cfg['epochs']}", f"{wins}/{width} wins", flush=True
                )
            if not public:
                races.extend(rows)
                updates.append(update)
            history.append(mean)
            if epoch in cfg["checkpoints"]:
                lines[f"{run}-{epoch:03d}"] = mean
            index += 1
        means[run] = np.stack(history)
    return races, updates, lines, means


def train(root, out, cfg, workers, resume=False):
    if workers < 1:
        raise ValueError("Use at least one worker")
    out.mkdir(parents=True, exist_ok=resume)
    replay(root, out, cfg, workers=workers)


def verify(root, out, cfg):
    """Check all updates, checkpoint offsets and every intervening policy byte."""
    _, _, lines, means = replay(root, out, cfg, public=True)
    for file, expected in (("lines.npz", lines), ("means.npz", means)):
        with np.load(out / file) as saved:
            if saved.files != list(expected):
                raise ValueError(f"Unexpected keys in {file}")
            for key, x in expected.items():
                y = saved[key]
                if (
                    x.shape != y.shape
                    or x.dtype != y.dtype
                    or x.tobytes() != y.tobytes()
                ):
                    raise ValueError(f"Policy mismatch in {file} for {key}")


def export(root, source, out, cfg):
    races, updates, lines, means = replay(root, source, cfg)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write(stage / "train.csv", races)
        write(stage / "updates.csv", updates)
        np.savez(stage / "lines.npz", **lines)
        np.savez(stage / "means.npz", **means)
        verify(root, stage, cfg)
        for p in stage.iterdir():
            dst = out / p.name
            if dst.exists() and sha256(dst) != sha256(p):
                raise ValueError(f"Refusing to replace different data at {dst}")
        for p in stage.iterdir():
            if not (out / p.name).exists():
                p.replace(out / p.name)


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
    cfg = json.loads((root / "configs/free_line.json").read_text())
    default = Path("runs/free")
    out = args.out or (Path("runs/free-smoke") if args.smoke else default)
    if args.verify:
        verify(root, args.verify, cfg)
        print("Verified free-line training", args.verify)
    elif args.export:
        export(root, out, args.export, cfg)
        print("Verified free-line export", args.export)
    else:
        if args.smoke:
            if any(
                out.resolve().is_relative_to(d.resolve())
                for d in (default, root / default)
            ):
                parser.error("Use a separate output directory for smoke runs")
            cfg.update(epochs=2, pairs=2, seeds=cfg["seeds"][:1], checkpoints=[1, 2])
        train(root, out, cfg, args.workers, args.resume)
        if args.smoke:
            export(root, out, out / "export", cfg)
            print("Verified smoke export", out / "export")


if __name__ == "__main__":
    main()

"""Matched level-1 retention and level-2 adaptation after a common PPO prefix."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.train_sprint import append, collect, load_snapshot, resume_logs, schedule
from src.sprint import load_actor, load_members


def deck(base, cfg, seed, arm):
    """Disjoint from the source actor. An arm only changes the difficulty."""
    assignments = schedule(base, seed, "staged")
    n = cfg["source_epoch"]
    assert all(d == 1 for group in assignments[:n] for d, _ in group)
    # A deterministic slice of the remaining training deck is enough for
    # adaptation. Shuffle this slice to avoid copying a previous batch order.
    choices = [s for group in assignments[n:] for _, s in group]
    np.random.default_rng([seed, 926]).shuffle(choices)
    batches = cfg["epochs"]
    count = cfg["races_per_epoch"]
    assert len(choices) >= batches * count
    level = 1 if arm == "stay" else 2
    return [
        [(level, s) for s in choices[j : j + count]]
        for j in range(0, batches * count, count)
    ]


def source(path, seed, epoch):
    """Accept the released bundle or the corresponding private trainer output."""
    label = f"ppo-staged-{seed}"
    tag = f"{label}-{epoch:03d}"
    if (path / "actors.npz").is_file():
        actor = load_members(path / "actors.npz", [tag])[0]
    else:
        actor = load_actor(path / label / f"epoch-{epoch:03d}.npz")
    raw = io.BytesIO()
    np.savez(raw, *actor)
    digest = hashlib.sha256(raw.getvalue()).hexdigest()
    cert = path / "epoch-hashes.json"
    if cert.is_file() and digest != json.loads(cert.read_text())[tag]:
        raise ValueError("Source actor bytes do not match the Sprint manifest")
    return actor, digest


def initialize(base, cfg, seed, arm, actor):
    import torch

    from src.actor_critic import PPO, SAC
    from src.control_variate import AssistedPPO

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if arm == "soft":
        learner = SAC(base["sac"], base["gamma"])
    elif arm == "assist":
        learner = AssistedPPO(base["ppo"], base["gamma"], cfg["control"])
    elif arm in ("fresh", "stay", "tune"):
        learner = PPO(base["ppo"], base["gamma"])
    else:
        raise ValueError(arm)
    if arm != "fresh":
        with torch.no_grad():
            for current, prior in zip(learner.actor.parameters(), actor, strict=True):
                current.copy_(torch.from_numpy(prior))
    return learner


def train(base, cfg, seed, arm, args, pool):
    import torch

    actor, code = source(args.source, seed, cfg["source_epoch"])
    learner = initialize(base, cfg, seed, arm, actor)
    name = f"{arm}-{seed}"
    path = args.out / name
    path.mkdir(exist_ok=args.resume, parents=True)
    spec = {
        "arm": arm,
        "seed": seed,
        "config": cfg,
        "base": base,
        "source_sha256": code,
    }
    settings = path / "settings.json"
    if settings.is_file() and json.loads(settings.read_text()) != spec:
        raise ValueError(f"Incompatible prior run at {settings}")
    snapshot = path / "optimizer.pt"
    logs = path / "train.csv"
    metrics = path / "optimizer.csv"
    epoch = 0
    saved = load_snapshot(snapshot, cfg["epochs"]) if args.resume else None
    if saved is not None:
        learner.restore(saved["learner"])
        epoch = saved["epoch"]
        del saved
        resume_logs(logs, metrics, epoch, cfg["races_per_epoch"])
    if not settings.exists():
        settings.write_text(json.dumps(spec, indent=2) + "\n")
    initial = path / "epoch-000.npz"
    if epoch == 0 and not initial.exists():
        np.savez(initial, *learner.arrays())
    plan = deck(base, cfg, seed, arm)
    for j in range(epoch, cfg["epochs"]):
        cards = plan[j]
        weights = learner.arrays()
        jobs = [(weights, cards[k : k + 4], seed) for k in range(0, len(cards), 4)]
        parts = pool.map(collect, jobs, chunksize=1)
        batch = [np.concatenate(v) for v in zip(*(p[1] for p in parts), strict=True)]
        torch.manual_seed(200000 + seed * 1000 + j)
        loss = learner.learn(batch, j / (cfg["epochs"] - 1))
        records = [dict(epoch=j + 1, **row) for rows, _ in parts for row in rows]
        assert [(r["difficulty"], r["seed"]) for r in records] == cards
        assert np.isfinite(loss).all()
        data = {
            "epoch": j + 1,
            "updates": learner.updates,
            "policy_loss": round(float(loss[0]), 7),
            "value_loss": round(float(loss[1]), 7),
            "entropy": round(float(loss[2]), 7),
            "model_loss": "",
            "control_rms": "",
        }
        if arm == "assist":
            data.update(
                model_loss=round(learner.model_loss, 7),
                control_rms=round(learner.control_rms, 7),
            )
        append(logs, records)
        append(metrics, [data])
        if j + 1 in cfg["checkpoints"]:
            np.savez(path / f"epoch-{j + 1:03d}.npz", *learner.arrays())
        if (j + 1) % 4 == 0 or j + 1 == cfg["epochs"]:
            tmp = snapshot.with_suffix(".tmp")
            torch.save({"learner": learner.checkpoint(), "epoch": j + 1}, tmp)
            tmp.replace(snapshot)
            print(
                name,
                j + 1,
                "/",
                cfg["epochs"],
                "wins",
                sum(r["win"] for r in records),
                "entropy",
                data["entropy"],
                "model",
                data["model_loss"],
                flush=True,
            )


def run(args):
    base = json.loads((args.root / "configs/sprint.json").read_text())
    cfg = json.loads((args.root / "configs/transfer.json").read_text())
    if args.smoke:
        cfg.update(seeds=[17], races_per_epoch=4, epochs=3, checkpoints=[1, 3])
        base["sac"].update(capacity=2500, updates_per_batch=5)
        cfg["control"].update(capacity=2500, model_updates=8)
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    pool = ctx.Pool(args.workers, maxtasksperchild=1)
    try:
        for seed in args.seeds or cfg["seeds"]:
            for arm in cfg["arms"]:
                train(base, cfg, seed, arm, args, pool)
    finally:
        pool.close()
        pool.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--source", type=Path, default=Path("results/sprint"))
    p.add_argument("--out", type=Path, default=Path("runs/transfer"))
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Restore local training snapshots you produced",
    )
    run(p.parse_args())

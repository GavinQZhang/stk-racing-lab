"""Matched trials for the nine-action model, real correction and real-only control."""

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.efficiency import AUX, Trial
from scripts.freeze import sha256
from scripts.sprint_eval import load, save_once
from scripts.train_sprint import schedule
from src.race import race_seed
from src.sprint import load_actor, load_members


class GuardTrial(Trial):
    """Reuse the timed rollout, log and checkpoint code without changing its arms."""

    diagnostics = AUX + ("kl", "q_rms", "gae_rms", "residual_rms")

    @staticmethod
    def phase(arm, epoch, cfg):
        # All three use the same learn(batch,progress,levels) interface.
        return "world"

    @staticmethod
    def factory(arm, seed, cfg, base, epoch):
        import torch

        from src.guarded import Guarded

        torch.manual_seed(seed)
        return Guarded(cfg["model"], cfg["gamma"], arm)


def settings(root, smoke=False):
    cfg = load(root / "configs/imagination.json")
    arms = load(root / "configs/guarded.json")["variants"]
    base = load(root / "configs/sprint.json")
    if (
        base["gamma"] != cfg["gamma"]
        or base["races_per_epoch"] != cfg["races_per_epoch"]
    ):
        raise ValueError("Expected a shared training schedule")
    if smoke:
        cfg.update(epochs=2, checkpoints=[1, 2], seeds=[37], races_per_epoch=4)
        cfg["model"].update(model_updates=4, actor_updates=3)
    return cfg, base, arms


def train(args):
    import torch

    torch.set_num_threads(1)
    cfg, base, arms = settings(args.root, args.smoke)
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        for i, seed in enumerate(cfg["seeds"]):
            decks = schedule(base, seed, "mixed")
            trials = [GuardTrial(arm, seed, cfg, base, args) for arm in arms]
            for e in range(cfg["epochs"]):
                k = (e + i) % len(arms)
                for slot, t in enumerate(trials[k:] + trials[:k]):
                    if t.epoch <= e:
                        t.run(e + 1, decks[e][: cfg["races_per_epoch"]], pool, slot)


def names(cfg, arms):
    return {f"{a}-{s}": (a, s) for s in cfg["seeds"] for a in arms}


def export(root, source, out, *, smoke=False):
    cfg, base, arms = settings(root, smoke)
    out.mkdir(exist_ok=True, parents=True)
    train_rows, update_rows, actors, setup = [], [], {}, {}
    for run, (arm, seed) in names(cfg, arms).items():
        folder = source / run
        info = load(folder / "settings.json")
        if (
            info["config"] != cfg
            or info["base"] != base
            or (info["arm"], info["seed"]) != (arm, seed)
        ):
            raise ValueError(f"Changed training config for {run}")
        setup[run] = {
            "arm": arm,
            "seed": seed,
            "workers": info["workers"],
            "initial_sha256": sha256(folder / "epoch-000.npz"),
        }
        for path, rows in [("train.csv", train_rows), ("updates.csv", update_rows)]:
            rows.extend(dict(run=run, **r) for r in read(folder / path))
        for epoch in cfg["checkpoints"]:
            label = f"{run}-{epoch:03d}"
            for j, p in enumerate(load_actor(folder / f"epoch-{epoch:03d}.npz")):
                actors[f"{label}.{j}"] = p
    save_once(out / "setup.json", setup)
    write(out / "train.csv", train_rows)
    write(out / "updates.csv", update_rows)
    np.savez(out / "actors.npz", **actors)
    verify(root, out, smoke=smoke)


def verify(root, out, *, smoke=False):
    cfg, base, arms = settings(root, smoke)
    specs = names(cfg, arms)
    info = load(out / "setup.json")
    data, stats = read(out / "train.csv"), read(out / "updates.csv")
    n, k = cfg["epochs"], cfg["races_per_epoch"]
    if (
        set(specs) != set(info)
        or len(data) != len(specs) * n * k
        or len(stats) != len(specs) * n
        or len({r["workers"] for r in info.values()}) != 1
    ):
        raise ValueError("Incomplete or mixed training runs")
    labels = [f"{run}-{e:03d}" for run in specs for e in cfg["checkpoints"]]
    with np.load(out / "actors.npz", allow_pickle=False) as z:
        if len(z.files) != 6 * len(labels):
            raise ValueError("Unexpected actor archive")
    load_members(out / "actors.npz", labels)
    if not smoke:
        orig = root / "results/efficiency"
        old_info = load(orig / "setup.json")
        reference = read(orig / "train.csv")
    for i, seed in enumerate(cfg["seeds"]):
        decks = schedule(base, seed, "mixed")
        key = f"world-{seed}"
        if smoke:
            key = f"{arms[0]}-{seed}"
            old_info, reference = info, data
        first = [r for r in reference if r["run"] == key][:k]
        for j, arm in enumerate(arms):
            run = f"{arm}-{seed}"
            spec = info[run]
            if (spec["arm"], spec["seed"]) != (arm, seed) or spec[
                "initial_sha256"
            ] != old_info[key]["initial_sha256"]:
                raise ValueError("Different initialization")
            rows = [r for r in data if r["run"] == run]
            updates = [r for r in stats if r["run"] == run]
            if rows[:k] != [dict(r, run=run) for r in first]:
                raise ValueError(f"Initial rollout mismatch in {run}")
            if len(rows) != n * k or len(updates) != n:
                raise ValueError(f"Missing rows for {run}")
            seconds = steps = decisions = 0
            for ep, u in enumerate(updates, 1):
                b = rows[(ep - 1) * k : ep * k]
                if [(int(r["difficulty"]), int(r["seed"])) for r in b] != decks[ep - 1][
                    :k
                ]:
                    raise ValueError("Training schedule changed")
                for r in b:
                    if (
                        int(r["epoch"]) != ep
                        or int(r["start"]) != 4
                        or int(r["engine_seed"]) != race_seed(int(r["seed"]))
                        or not np.isfinite(float(r["training_return"]))
                    ):
                        raise ValueError("Invalid training race")
                steps += sum(int(r["steps"]) for r in b)
                decisions += sum(int(r["decisions"]) for r in b)
                seconds += float(u["collect_s"]) + float(u["optimize_s"])
                actual = tuple(
                    int(u[f])
                    for f in ("epoch", "races", "steps", "decisions", "slot", "updates")
                )
                expected = (
                    ep,
                    k * ep,
                    steps,
                    decisions,
                    (j - i - ep + 1) % len(arms),
                    ep * cfg["model"]["actor_updates"],
                )
                if actual != expected or abs(float(u["total_s"]) - seconds) > 1e-5:
                    raise ValueError("Invalid trial counters")
                if (
                    u["phase"] != "world"
                    or (u["model_loss"] == "") != (arm == "actor_only")
                    or not 0 <= float(u["entropy"]) <= np.log(9) + 1e-5
                    or float(u["kl"]) < -1e-6
                    or any(
                        not np.isfinite(float(u[f]))
                        for f in ("kl", "q_rms", "gae_rms", "residual_rms")
                    )
                    or (
                        arm == "actor_only"
                        and (float(u["q_rms"]) or u["residual_rms"] != u["gae_rms"])
                    )
                ):
                    raise ValueError("Inconsistent update diagnostics")
    return len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/guarded"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--verify", type=Path)
    stage.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.verify:
        print("Verified training starts", verify(args.root, args.verify))
    elif args.export:
        export(args.root, args.out, args.export)
    else:
        if args.smoke:
            args.out = args.out.with_name(args.out.name + "-smoke")
        train(args)
        if args.smoke:
            export(args.root, args.out, args.out / "export", smoke=True)


if __name__ == "__main__":
    main()

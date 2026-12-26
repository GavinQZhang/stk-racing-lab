"""Time matched racing policies on a shared CPU worker pool.

Use an existing frozen Double DQN actor for teacher labels. All other arms
train without demonstrations. Every engine interaction counts toward budget.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from scripts.evaluate import policy
from scripts.train_sprint import append, collect, load_snapshot, resume_logs, schedule
from src.driver import HOLD
from src.race import make_race
from src.rollout import evaluate
from src.sprint import SprintDriver, features

ARMS = ("ppo", "clone", "world", "warm")
AUX = (
    "state_mae_1",
    "hold_mae_1",
    "reward_mae_1",
    "speed_mae_1",
    "state_mae_3",
    "hold_mae_3",
    "reward_mae_3",
    "speed_mae_3",
    "model_loss",
    "bc_accuracy",
)


class Demonstrator:
    """Collect aligned labels from the DDQN tactic head on the shared driver."""

    def __init__(self, teacher):
        self.teacher = teacher
        self.teacher.driver = SprintDriver()
        self.x, self.y = [], []

    def act(self, obs):
        t = self.teacher
        decision = t.left == 0 and obs["phase"] >= 2
        if decision:
            self.x.append(features(obs, t.prev, t.choice, t.driver))
        cmd = t.act(obs)
        if decision:
            self.y.append(t.choice)
            assert t.left == HOLD - 1
        return cmd


def examples(task):
    root, races = task
    new_teacher = policy(root, "deployed")
    env = make_race()
    rows, inputs, targets = [], [], []
    try:
        for d, s in races:
            env.unwrapped.difficulty = d
            demo = Demonstrator(new_teacher(s))
            row, _ = evaluate(env, s, demo)
            assert env.unwrapped.config.difficulty == d and row["start"] == 4
            rows.append(
                dict(
                    difficulty=d,
                    seed=row.pop("seed"),
                    engine_seed=row.pop("engine_seed"),
                    steps=row.pop("steps"),
                    decisions=len(demo.y),
                    training_return="",
                    **row,
                )
            )
            inputs.extend(demo.x)
            targets.extend(demo.y)
        return rows, [np.stack(inputs), np.array(targets, dtype=np.int64)]
    finally:
        env.close()


def imitate(learner, batch, cfg):
    import torch
    from torch.nn import functional as F

    from src.actor_critic import categorical, step

    x, y = [torch.from_numpy(a) for a in batch]
    optimizer = torch.optim.Adam(learner.actor.parameters(), lr=cfg["lr"])
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(len(x)).split(cfg["batch"]):
            loss = F.cross_entropy(learner.actor(x[idx]), y[idx])
            step(learner.actor, optimizer, loss)
            learner.updates += 1
    with torch.no_grad():
        logits = learner.actor(x)
        p, lp = categorical(logits)
        accuracy = (logits.argmax(1) == y).float().mean().item()
        entropy = -(p * lp).sum(1).mean().item()
        return [F.cross_entropy(logits, y).item(), None, entropy], {
            "bc_accuracy": accuracy
        }


def phase(arm, epoch, cfg):
    if arm == "clone" and epoch == 1:
        return "bc"
    if arm == "world" or arm == "warm" and epoch <= cfg["switch_after"]:
        return "world"
    return "ppo"


def build(arm, seed, cfg, base, epoch):
    import torch

    from src.actor_critic import PPO
    from src.imagination import Imagination

    torch.manual_seed(seed)
    if phase(arm, max(1, epoch), cfg) == "world":
        return Imagination(cfg["model"], cfg["gamma"])
    return PPO(base["ppo"], cfg["gamma"])


def handoff(model, actor):
    """Start a fresh PPO optimizer with both fitted function approximators."""
    actor.actor.load_state_dict(model.actor.state_dict())
    actor.critic.load_state_dict(model.critic.state_dict())
    actor.updates = model.updates
    return actor


def number(x):
    if x is None:
        return ""
    if not np.isfinite(float(x)):
        raise ValueError("Nonfinite update")
    return round(float(x), 8)


class Trial:
    factory = staticmethod(build)
    phase = staticmethod(phase)
    diagnostics = AUX

    def __init__(self, arm, seed, cfg, base, args):
        self.arm, self.seed = arm, seed
        self.cfg, self.base, self.root = cfg, base, args.root
        self.name = f"{arm}-{seed}"
        self.folder = args.out / self.name
        self.folder.mkdir(parents=True, exist_ok=args.resume)
        settings = {
            "arm": arm,
            "seed": seed,
            "workers": args.workers,
            "config": cfg,
            "base": base,
        }
        if arm == "clone":
            manifest = json.loads((args.root / "checkpoints/manifest.json").read_text())
            settings["teacher"] = manifest["deployed"]
            settings["sha256"] = manifest["models"][settings["teacher"]]["sha256"]
        spec = self.folder / "settings.json"
        if spec.exists() and json.loads(spec.read_text()) != settings:
            raise ValueError("Different timing conditions or configuration")
        self.train_log = self.folder / "train.csv"
        self.optim_log = self.folder / "updates.csv"
        self.state = self.folder / "optimizer.pt"
        self.epoch, self.seconds, self.decisions, self.steps = 0, 0.0, 0, 0
        counters = ("seconds", "decisions", "steps")
        snap = (
            load_snapshot(self.state, cfg["epochs"], *counters) if args.resume else None
        )
        if snap is not None:
            for attr in ("epoch", *counters):
                setattr(self, attr, snap[attr])
        self.learner = self.factory(arm, seed, cfg, base, self.epoch)
        if snap is not None:
            self.learner.restore(snap["learner"])
            resume_logs(
                self.train_log, self.optim_log, self.epoch, cfg["races_per_epoch"]
            )
        if not spec.exists():
            spec.write_text(json.dumps(settings, indent=2) + "\n")
        initial = self.folder / "epoch-000.npz"
        if not self.epoch and not initial.exists():
            np.savez(initial, *self.learner.arrays())

    def run(self, epoch, deck, pool, slot):
        import torch

        assert epoch == self.epoch + 1
        cfg = self.cfg
        kind = self.phase(self.arm, epoch, cfg)
        start = time.perf_counter()
        demos = kind == "bc"
        params = self.learner.arrays()
        chunks = [deck[j : j + 4] for j in range(0, len(deck), 4)]
        jobs = [
            (self.root, group) if demos else (params, group, self.seed)
            for group in chunks
        ]
        result = pool.map(examples if demos else collect, jobs, chunksize=1)
        batch = [
            np.concatenate(parts) for parts in zip(*(x[1] for x in result), strict=True)
        ]
        stop = time.perf_counter()
        if self.arm == "warm" and epoch == cfg["switch_after"] + 1:
            self.learner = handoff(
                self.learner, build(self.arm, self.seed, cfg, self.base, epoch)
            )
        torch.manual_seed(1000 * self.seed + epoch)
        progress = (epoch - 1) / (cfg["epochs"] - 1)
        if demos:
            metrics, aux = imitate(self.learner, batch, cfg["cloning"])
        elif kind == "world":
            metrics = self.learner.learn(batch, progress, [d for d, _ in deck])
            aux = self.learner.diag
        else:
            metrics = self.learner.learn(batch, progress)
            aux = {}
        end = time.perf_counter()
        self.epoch = epoch
        self.seconds += end - start
        rows = [dict(epoch=epoch, **row) for logs, _ in result for row in logs]
        assert [(r["difficulty"], r["seed"]) for r in rows] == deck
        assert len(batch[0]) == sum(r["decisions"] for r in rows)
        self.decisions += len(batch[0])
        self.steps += sum(r["steps"] for r in rows)
        record = dict(
            epoch=epoch,
            phase=kind,
            slot=slot,
            races=epoch * len(deck),
            decisions=self.decisions,
            steps=self.steps,
            collect_s=number(stop - start),
            optimize_s=number(end - stop),
            total_s=number(self.seconds),
            updates=self.learner.updates,
            policy_loss=number(metrics[0]),
            value_loss=number(metrics[1]),
            entropy=number(metrics[2]),
            **{k: number(aux.get(k)) for k in self.diagnostics},
        )
        append(self.train_log, rows)
        append(self.optim_log, [record])
        if epoch in cfg["checkpoints"]:
            np.savez(self.folder / f"epoch-{epoch:03d}.npz", *self.learner.arrays())
        if epoch % 4 == 0 or epoch in cfg["checkpoints"]:
            tmp = self.state.with_suffix(".tmp")
            torch.save(
                {
                    "epoch": epoch,
                    "seconds": self.seconds,
                    "steps": self.steps,
                    "decisions": self.decisions,
                    "learner": self.learner.checkpoint(),
                },
                tmp,
            )
            tmp.replace(self.state)
            print(
                f"{self.name} {kind:5s} {epoch:02d} {self.steps} ticks |"
                f" {sum(r['win'] for r in rows)}/{len(deck)} wins | H={metrics[-1]:.2f}"
                f" | {stop - start:.2f}+{end - stop:.2f}s | {self.seconds:.1f}s",
                flush=True,
            )


def run(args):
    import torch

    torch.set_num_threads(1)
    cfg = json.loads((args.root / "configs/imagination.json").read_text())
    base = json.loads((args.root / "configs/sprint.json").read_text())
    assert (
        cfg["races_per_epoch"] == base["races_per_epoch"]
        and cfg["gamma"] == base["gamma"]
    )
    if args.smoke:
        cfg.update(
            epochs=4,
            checkpoints=[1, 2, 4],
            switch_after=2,
            seeds=[17],
            races_per_epoch=8,
        )
        cfg["model"].update(model_updates=8, actor_updates=3)
        cfg["cloning"]["epochs"] = 3
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    pool = ctx.Pool(args.workers, maxtasksperchild=1)
    try:
        for seed in cfg["seeds"]:
            decks = schedule(base, seed, "mixed")
            trials = [Trial(arm, seed, cfg, base, args) for arm in ARMS]
            for i in range(cfg["epochs"]):
                k = (i + cfg["seeds"].index(seed)) % len(trials)
                for slot, t in enumerate(trials[k:] + trials[:k]):
                    if t.epoch <= i:
                        t.run(i + 1, decks[i][: cfg["races_per_epoch"]], pool, slot)
    finally:
        pool.close()
        pool.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/efficiency"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--resume", action="store_true", help="Continue own local optimizer snapshots"
    )
    run(p.parse_args())

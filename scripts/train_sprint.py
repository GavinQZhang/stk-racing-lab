"""Train on exactly the same race multiset in mixed or progressive order."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from src.driver import HOLD
from src.metrics import Audit
from src.race import command, make_race, reset, training_seeds
from src.sprint import SprintDriver, features, probabilities


def schedule(cfg, seed, order):
    epochs = cfg["epochs"]
    count = cfg["races_per_epoch"]
    if epochs % 4 or count % 6 or order not in ("mixed", "staged"):
        raise ValueError("Use four equal quarters and batches divisible by six")
    seeds = np.array(list(training_seeds()))
    rng = np.random.default_rng(seed)
    rng.shuffle(seeds)
    pairs = epochs * count // 2
    if 2 * pairs > len(seeds):
        raise ValueError("Insufficient unique training seeds")
    deck = {d: iter(seeds[(d - 1) * pairs : d * pairs].tolist()) for d in (1, 2)}
    result = []
    for e in range(epochs):
        stage = 4 * e // epochs
        hard = count // 2 if order == "mixed" else stage * count // 3
        levels = [1] * (count - hard) + [2] * hard
        rng.shuffle(levels)
        result.append([(d, next(deck[d])) for d in levels])
    return result


def sample_race(env, params, pair, seed):
    d, race_id = pair
    rng = np.random.default_rng([seed, race_id])
    b = env.unwrapped
    b.difficulty = d
    obs = reset(env, race_id)
    audit = Audit(b)
    assert audit.start == 4 and b.config.difficulty == d and not b.agent.use_ai
    driver = SprintDriver()
    steps = 0
    while obs["phase"] < 2:
        obs, r, term, trunc, info = env.step(command(gas=0))
        audit.step(b, info, r)
        steps += 1
        assert not (term or trunc)
    prev = None
    a = 5
    x = features(obs, prev, a, driver)
    batch = []
    while True:
        probs = probabilities(x, params)
        a = min(len(probs) - 1, int((np.cumsum(probs) < rng.random()).sum()))
        prev, reward = obs, 0.0
        for _ in range(HOLD):
            cmd = driver.drive(obs, a)
            prev_d, rank, off, rescues = (
                audit.prev_dist,
                audit.prev_rank,
                audit.off,
                audit.rescues,
            )
            obs, raw, term, trunc, info = env.step(cmd)
            steps += 1
            audit.step(b, info, raw, cmd["rescue"])
            # Time-relative progress and actual finishing position. No reward for
            # recycled overtakes. Keep the shared audit reward as a separate field.
            ds = max(-4.0, min(4.0, audit.prev_dist - prev_d))
            reward += 0.12 * (ds - 2.45) + 0.25 * (rank - audit.prev_rank)
            reward -= 0.10 * (audit.off - off) + 2.0 * (audit.rescues - rescues)
            if term or trunc:
                if term and b.world.karts[b.kart_ix].has_finished_race:
                    reward += 1.5 * (4 - audit.prev_rank) + 1.5 * (audit.prev_rank == 1)
                break
        after = features(obs, prev, a, driver)
        batch.append(
            (
                x,
                a,
                reward,
                after,
                term,
                term or trunc,
                float(np.log(max(1e-30, probs[a]))),
            )
        )
        x = after
        if term or trunc:
            stats = dict(
                difficulty=d,
                seed=race_id,
                engine_seed=b.config.seed,
                steps=steps,
                decisions=len(batch),
                training_return=round(sum(t[2] for t in batch), 5),
                **audit.result(b, term, trunc),
            )
            return stats, batch


def collect(task):
    params, races, seed = task
    env = make_race()
    try:
        rows = []
        buffer = []
        for pair in races:
            row, transitions = sample_race(env, params, pair, seed)
            rows.append(row)
            buffer.extend(transitions)
        arrays = [
            np.asarray(col, dtype=np.int64 if i == 1 else np.float32)
            for i, col in enumerate(zip(*buffer, strict=True))
        ]
        return rows, arrays
    finally:
        env.close()


def append(path, rows):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def truncate_log(path, epoch):
    if not path.is_file():
        return
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= epoch]
    if not rows:
        path.unlink()
    else:
        tmp = path.with_suffix(".restore")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)


def train(cfg, algorithm, order, seed, folder, pool, resume=False):
    import torch

    from src.actor_critic import PPO, SAC

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    settings = {"algorithm": algorithm, "order": order, "seed": seed, "config": cfg}
    folder.mkdir(parents=True, exist_ok=resume)
    spec = folder / "settings.json"
    if spec.exists():
        if json.loads(spec.read_text()) != settings:
            raise ValueError("Cannot combine different training configurations")
    else:
        spec.write_text(json.dumps(settings, indent=2) + "\n")
    learner = {"ppo": PPO, "sac": SAC}[algorithm](cfg[algorithm], cfg["gamma"])
    decks = schedule(cfg, seed, order)
    state = folder / "optimizer.pt"
    train_log, optim_log = folder / "train.csv", folder / "optimizer.csv"
    start = 0
    if resume and state.is_file():
        snap = torch.load(state, map_location="cpu", weights_only=True)
        learner.restore(snap["learner"])
        torch.set_rng_state(snap["rng"])
        start = snap["epoch"]
        del snap
    if resume:
        for path in (train_log, optim_log):
            truncate_log(path, start)
    if not start:
        np.savez(folder / "epoch-000.npz", *learner.arrays())
    label = f"{algorithm}-{order}-{seed}"
    begin = time.monotonic()
    for epoch in range(start + 1, cfg["epochs"] + 1):
        deck = decks[epoch - 1]
        params = learner.arrays()
        # Fixed-size chunks limit process history, independently of worker count.
        jobs = [(params, deck[j : j + 4], seed) for j in range(0, len(deck), 4)]
        outcomes = pool.map(collect, jobs, chunksize=1)
        batch = [
            np.concatenate(parts)
            for parts in zip(*(x[1] for x in outcomes), strict=True)
        ]
        metrics = learner.learn(batch, (epoch - 1) / (cfg["epochs"] - 1))
        rows = [dict(epoch=epoch, **row) for logs, _ in outcomes for row in logs]
        assert [(x["difficulty"], x["seed"]) for x in rows] == deck
        assert np.isfinite(metrics).all() and sum(r["decisions"] for r in rows) == len(
            batch[0]
        )
        info = {
            "epoch": epoch,
            "updates": learner.updates,
            "policy_loss": round(float(metrics[0]), 7),
            "value_loss": round(float(metrics[1]), 7),
            "entropy": round(float(metrics[2]), 7),
        }
        append(train_log, rows)
        append(optim_log, [info])
        if epoch % cfg["checkpoint_every"] == 0 or epoch == cfg["epochs"]:
            np.savez(folder / f"epoch-{epoch:03d}.npz", *learner.arrays())
        if epoch % 8 == 0 or epoch == cfg["epochs"]:
            tmp = folder / "optimizer.tmp"
            torch.save(
                {
                    "epoch": epoch,
                    "rng": torch.get_rng_state(),
                    "learner": learner.checkpoint(),
                },
                tmp,
            )
            tmp.replace(state)
        if epoch % 4 == 0 or epoch == start + 1:
            wins = sum(x["win"] for x in rows)
            print(
                label,
                f"{epoch}/{cfg['epochs']}",
                f"{wins}/{len(rows)} wins",
                "rank",
                round(np.mean([x["rank"] for x in rows]), 2),
                "entropy",
                round(info["entropy"], 3),
                f"{time.monotonic() - begin:.1f}s",
                flush=True,
            )


def run(args):
    cfg = json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(epochs=4, races_per_epoch=6, checkpoint_every=2)
        cfg["sac"].update(capacity=4000, updates_per_batch=8)
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    pool = ctx.Pool(args.workers, maxtasksperchild=1)
    try:
        for seed in args.seeds or cfg["seeds"]:
            for algorithm in args.algorithms:
                for order in args.orders:
                    path = args.out / f"{algorithm}-{order}-{seed}"
                    train(cfg, algorithm, order, seed, path, pool, args.resume)
    finally:
        pool.close()
        pool.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/sprint.json"))
    p.add_argument("--out", type=Path, default=Path("runs/sprint"))
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument(
        "--algorithms", nargs="+", choices=["ppo", "sac"], default=["ppo", "sac"]
    )
    p.add_argument(
        "--orders", nargs="+", choices=["mixed", "staged"], default=["mixed", "staged"]
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Read local optimizer snapshots from a run you created",
    )
    run(p.parse_args())

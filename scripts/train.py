"""Train a single Double DQN run. Use separate processes for independent runs."""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from src.driver import HOLD, N_ACTIONS, Driver, tactical_state
from src.metrics import Audit
from src.policy import Actor, forward, load_weights
from src.qnet import Learner, Returns
from src.race import VALID, command, make_race, reset, training_seeds
from src.rollout import evaluate


def append_csv(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def validate(env, net, masked, decisions, out):
    checkpoint = out / f"step-{decisions:06d}.npz"
    net.save(checkpoint, masked)
    params, blind = load_weights(checkpoint)
    results = []
    for seed in VALID:
        row, _ = evaluate(env, seed, Actor(params, blind))
        append_csv(out / "validation.csv", dict(decisions=decisions, **row))
        results.append(row)
    win, rank, finish, t = np.mean(
        [[x["win"], x["rank"], x["finished"], x["finish_s"] or 150] for x in results],
        axis=0,
    )
    score = (float(finish), -float(rank), float(win), -float(t))
    print(
        f"validation {decisions:>7d} | rank {rank:.2f} | wins {win:.0%} | time {t:.2f}",
        flush=True,
    )
    return score, checkpoint


def train(cfg, seed, masked, out):
    out.mkdir(exist_ok=False, parents=True)
    (out / "config.json").write_text(
        json.dumps(dict(cfg, seed=seed, masked=masked), indent=2) + "\n"
    )
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng, exploration, replay = [
        np.random.default_rng(r) for r in np.random.SeedSequence(seed).spawn(3)
    ]
    pool = np.array(list(training_seeds()))
    rng.shuffle(pool)
    net = Learner(cfg)
    env = make_race(cfg["difficulty"])
    b = env.unwrapped
    total = cfg["decisions"]
    actions = steps = episode = 0
    begin = time.monotonic()
    work = 0.0
    best = None
    try:
        while actions < total:
            started = time.monotonic()
            env_seed = int(pool[episode % len(pool)])
            obs = reset(env, env_seed)
            driver = Driver()
            audit = Audit(b)
            assert audit.start == 4 and not b.agent.use_ai
            while obs["phase"] < 2:
                obs, r, term, trunc, info = env.step(command(gas=0.0))
                audit.step(b, info, r)
                steps += 1
                if term or trunc:
                    raise RuntimeError("Race ended before GO")
            state = tactical_state(obs, None, 5, driver, masked)
            losses = []
            returns = Returns(net.memory, cfg["gamma"], cfg.get("n_step", 1))
            while not (term or trunc) and actions < total:
                eps = max(
                    cfg["epsilon_end"],
                    1.0 - (1.0 - cfg["epsilon_end"]) * actions / cfg["epsilon_steps"],
                )
                prev = obs
                if exploration.random() < eps:
                    a = int(exploration.integers(N_ACTIONS))
                else:
                    a = int(forward(state, net.arrays()).argmax())
                reward = 0.0
                for _ in range(HOLD):
                    cmd = driver.drive(obs, a)
                    obs, r, term, trunc, info = env.step(cmd)
                    steps += 1
                    reward += audit.step(b, info, r, cmd["rescue"])
                    if term or trunc:
                        break
                after = tactical_state(obs, prev, a, driver, masked)
                # Truncation has a real next observation. Never join two races.
                returns.push(
                    state, a, reward, after, term, trunc or actions + 1 == total
                )
                state = after
                actions += 1
                if actions >= cfg["warmup"]:
                    losses.append(net.update(replay))
            work += time.monotonic() - started
            episode += 1
            stats = dict(
                episode=episode,
                seed=env_seed,
                engine_seed=b.config.seed,
                decisions=actions,
                steps=steps,
                epsilon=round(eps, 6),
                updates=net.updates,
                loss=round(float(np.mean(losses)), 6) if losses else None,
                train_s=round(work, 3),
                complete=int(term or trunc),
                **audit.result(b, term, trunc),
            )
            append_csv(out / "train.csv", stats)
            if episode % 20 == 0 or episode == 1:
                print(
                    f"episode {episode} | decisions {actions} | {steps / work:.0f} env steps/s | loss {stats['loss']}",
                    flush=True,
                )
            if actions == total or actions // cfg["validate_every"] >= 1 + getattr(
                net, "last_validation", 0
            ):
                net.last_validation = actions // cfg["validate_every"]
                score, file = validate(env, net, masked, actions, out)
                if best is None or score > best:
                    best = score
                    shutil.copyfile(file, out / "best.npz")
                    (out / "selection.json").write_text(
                        json.dumps({"decisions": actions, "score": score}, indent=2)
                        + "\n"
                    )
        elapsed = time.monotonic() - begin
        print(
            f"done {steps} steps {net.updates} updates {elapsed:.2f}s, best {best}",
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/ddqn.json"))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--masked", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--decisions", type=int)
    p.add_argument("--n-step", type=int, choices=(1, 5), default=1)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.n_step > 1:
        cfg["n_step"] = args.n_step
    if args.decisions:
        cfg["decisions"] = args.decisions
    train(cfg, args.seed, args.masked, args.out)

"""Check learned racing dynamics against nine matched simulator interventions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.freeze import sha256
from scripts.sprint_agent import selected
from scripts.sprint_eval import load, prior_engine_seeds, save_once, split_ids
from scripts.time_eval import fresh_panel
from src.driver import HOLD, N_ACTIONS
from src.isolation import isolated
from src.metrics import Audit
from src.race import command, make_race, race_seed, reset
from src.sprint import SprintDriver, features, load_members, probabilities


def panel(root):
    used = prior_engine_seeds(root)
    study = load(root / "configs/imagination.json")
    for sets in (split_ids(root), fresh_panel(root, study)):
        for seeds in sets.values():
            used.update(map(race_seed, seeds))
    cfg = load(root / "configs/branches.json")
    chosen = []
    for s in range(cfg["seed_start"], 65536):
        identity = race_seed(s)
        if identity not in used:
            used.add(identity)
            chosen.append(s)
        if len(chosen) == cfg["seed_count"]:
            return chosen
    raise ValueError("Engine seed pool exhausted")


def export(source, bundle, dest, study):
    """Extract weights from local training snapshots. Never release pickle files."""
    import torch

    models = {}
    for seed in study["seeds"]:
        run = f"world-{seed}"
        label = f"{run}-{study['epochs']:03d}"
        path = source / run / "optimizer.pt"
        snap = torch.load(path, map_location="cpu", weights_only=True)
        assert snap["epoch"] == study["epochs"]
        data = snap["learner"]
        actor = load_members(bundle / "actors.npz", [label])[0]
        for par, item in zip(data["actor"].values(), actor, strict=True):
            np.testing.assert_array_equal(par.numpy(), item)
        for module in ("model", "critic"):
            for key, t in data[module].items():
                arr = t.numpy()
                assert np.isfinite(arr).all()
                models[f"{label}.{module}.{key}"] = arr
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **models)
    if dest.exists() and sha256(tmp) != sha256(dest):
        raise ValueError("Existing dynamics bundle differs from the trained model")
    tmp.replace(dest)


def load_model(bundle, label):
    import torch

    from src.imagination import Dynamics

    model = Dynamics()
    with np.load(bundle, allow_pickle=False) as archive:
        params = {
            k: torch.from_numpy(archive[f"{label}.model.{k}"])
            for k in model.state_dict()
        }
    model.load_state_dict(params)
    return model.eval().requires_grad_(False)


def advance(env, obs, driver, audit, act):
    """One macro-action using the training progress and cost definitions."""
    b = env.unwrapped
    reward = 0.0
    for _ in range(HOLD):
        d, rank, off, rescues = (
            audit.prev_dist,
            audit.prev_rank,
            audit.off,
            audit.rescues,
        )
        action = driver.drive(obs, act)
        obs, raw, term, trunc, info = env.step(action)
        audit.step(b, info, raw, action["rescue"])
        ds = max(-4.0, min(4.0, audit.prev_dist - d))
        reward += 0.12 * (ds - 2.45) + 0.25 * (rank - audit.prev_rank)
        reward -= 0.10 * (audit.off - off) + 2.0 * (audit.rescues - rescues)
        if term or trunc:
            return obs, reward, True
    return obs, reward, False


def branch(job, *, wrap_steps=None):
    """Optionally observe Gym steps during the intervention only."""
    params, d, seed, start, chosen, h = job
    env = make_race(d)
    try:
        obs = reset(env, seed)
        b = env.unwrapped
        audit = Audit(b)
        assert audit.start == 4 and b.config.difficulty == d and not b.agent.use_ai
        driver = SprintDriver()
        digest = hashlib.sha256()
        while obs["phase"] < 2:
            obs, r, term, trunc, info = env.step(command(gas=0))
            audit.step(b, info, r)
            assert not (term or trunc)
        x = features(obs, None, 5, driver)
        summary = {
            "difficulty": d,
            "seed": seed,
            "engine_seed": b.config.seed,
            "prefix": start,
            "action": chosen,
        }
        for i in range(start):
            a = int(probabilities(x, params).argmax())
            digest.update(x.tobytes())
            digest.update(bytes([a]))
            prev = obs
            obs, reward, boundary = advance(env, obs, driver, audit, a)
            if boundary:
                return summary, None
            x = features(obs, prev, a, driver)
        digest.update(x.tobytes())
        summary.update(
            digest=digest.hexdigest(),
            time_s=round(b.world.time, 4),
            metres=round(audit.prev_dist, 3),
            rank=audit.prev_rank,
            greedy=int(probabilities(x, params).argmax()),
        )
        states = [x]
        rewards = []
        steps = env if wrap_steps is None else wrap_steps(env)
        for _ in range(h):
            prev = obs
            obs, reward, boundary = advance(steps, obs, driver, audit, chosen)
            if boundary:
                return summary, None
            states.append(features(obs, prev, chosen, driver))
            rewards.append(reward)
        return summary, (np.stack(states), np.array(rewards, dtype=np.float32))
    finally:
        env.close()


def jobs(cfg, seeds):
    assert N_ACTIONS == cfg["actions"] and cfg["horizon"] == 4
    return [
        (d, s, k, a)
        for d in cfg["levels"]
        for s in seeds
        for k in cfg["decisions"]
        for a in range(N_ACTIONS)
    ]


def collect(cfg, seeds, actor, out, workers):
    work = jobs(cfg, seeds)
    cache = out / "parts"
    cache.mkdir(exist_ok=True)
    todo = []
    for d, s, k, a in work:
        if not (cache / f"{d}-{s}-{k}-{a}.npz").exists():
            todo.append((actor, d, s, k, a, cfg["horizon"]))
    if todo:
        for count, (row, data) in enumerate(isolated(branch, todo, workers), 1):
            tag = "-".join(
                str(row[k]) for k in ("difficulty", "seed", "prefix", "action")
            )
            path = cache / (tag + ".npz")
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez(
                    f,
                    info=json.dumps(row),
                    states=data[0] if data else [],
                    rewards=data[1] if data else [],
                )
            temp.replace(path)
            if count % 72 == 0 or count == len(todo):
                print(
                    "Interventions",
                    len(work) - len(todo) + count,
                    "/",
                    len(work),
                    flush=True,
                )
    metadata = []
    states = []
    rewards = []
    excluded = []
    for i in range(0, len(work), N_ACTIONS):
        group = []
        for d, s, k, a in work[i : i + N_ACTIONS]:
            with np.load(cache / f"{d}-{s}-{k}-{a}.npz", allow_pickle=False) as f:
                r = json.loads(f["info"].item())
                group.append((r, f["states"], f["rewards"]))
        if any(not len(y) for _, _, y in group):
            excluded.append(list(work[i][:3]))
            continue
        assert len({row["digest"] for row, _, _ in group}) == 1
        for row, x, y in group:
            np.testing.assert_array_equal(x[0], group[0][1][0])
            metadata.append(row)
            states.append(x)
            rewards.append(y)
    save_once(out / "excluded.json", excluded)
    write(out / "prefixes.csv", metadata)
    np.savez_compressed(
        out / "engine.npz", states=np.stack(states), rewards=np.stack(rewards)
    )


def predict(model, initial, actions, levels, h):
    import torch
    from torch.nn import functional as F

    from src.imagination import position

    torch.set_num_threads(1)
    forecasts = []
    scores = []
    with torch.no_grad():
        x = torch.from_numpy(initial)
        distance = position(x)
        a = F.one_hot(torch.as_tensor(actions), N_ACTIONS).float()
        d = torch.as_tensor(levels, dtype=torch.float32)
        for _ in range(h):
            x, distance, r = model(x, distance, a, d)
            forecasts.append(x.numpy())
            scores.append(r.numpy())
    return np.stack(forecasts, axis=1), np.stack(scores, axis=1)


def action_metrics(real, pred):
    """Arrays indexed by state then action. One output per starting state."""
    yt = real - real.mean(axis=1, keepdims=True)
    yp = pred - pred.mean(axis=1, keepdims=True)
    chosen = pred.argmax(1)
    result = real[np.arange(len(real)), chosen]
    return {
        "return_mae": np.abs(real - pred).mean(1),
        "blind_effect_mae": np.abs(yt).mean(1),
        "model_effect_mae": np.abs(yt - yp).mean(1),
        "effect_gain": (np.abs(yt) - np.abs(yt - yp)).mean(1),
        "advantage_random": result - real.mean(1),
        "regret": real.max(1) - result,
        "oracle_headroom": real.max(1) - real.mean(1),
    }


def comparators(real, pred, greedy):
    """Post hoc checks against two stronger decisions, held for the same horizon."""
    assert real.shape == pred.shape == (len(greedy), N_ACTIONS)
    assert np.all((0 <= greedy) & (greedy < N_ACTIONS))
    rows = np.arange(len(greedy))
    chosen = real[rows, pred.argmax(axis=1)]
    return {
        "advantage_fixed5": chosen - real[:, 5],
        "advantage_actor": chosen - real[rows, greedy],
    }


def interval(values, identities):
    unique = np.unique(identities)
    means = np.array([values[identities == seed].mean() for seed in unique])
    counts = np.array([np.sum(identities == seed) for seed in unique])
    indices = np.random.default_rng(3112).integers(
        len(unique), size=(10000, len(unique))
    )
    samples = (means * counts)[indices].sum(1) / counts[indices].sum(1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return [round(float(x), 7) for x in (np.mean(values), low, high)]


def compute(root, out, dest, *, bundle=None):
    cfg = load(root / "configs/branches.json")
    study = load(root / "configs/imagination.json")
    spec = load(out / "selection.json")
    assert spec["config"] == cfg and spec["seeds"] == panel(root)
    assert spec["dynamics_sha256"] == sha256(out / "dynamics.npz")
    model = load_model(out / "dynamics.npz", spec["actor"])
    meta = read(out / "prefixes.csv")
    removed = load(out / "excluded.json")
    work = jobs(cfg, spec["seeds"])
    wanted = [row for row in work if list(row[:3]) not in removed]
    assert len(wanted) + N_ACTIONS * len(removed) == len(work)
    assert [
        (int(r["difficulty"]), int(r["seed"]), int(r["prefix"]), int(r["action"]))
        for r in meta
    ] == wanted
    assert all(int(r["engine_seed"]) == race_seed(int(r["seed"])) for r in meta)
    n, h = len(meta), cfg["horizon"]
    with np.load(out / "engine.npz", allow_pickle=False) as f:
        x, y = f["states"], f["rewards"]
    assert x.shape == (n, h + 1, 92) and y.shape == (n, h)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    weights = (bundle or root / "results/efficiency") / "actors.npz"
    assert spec["actors_sha256"] == sha256(weights)
    actor = load_members(weights, [spec["actor"]])[0]
    greedy = np.array(
        [probabilities(state, actor).argmax() for state in x[::N_ACTIONS, 0]]
    )
    np.testing.assert_array_equal(
        np.repeat(greedy, N_ACTIONS), [int(r["greedy"]) for r in meta]
    )
    for i in range(0, n, N_ACTIONS):
        assert len({r["digest"] for r in meta[i : i + N_ACTIONS]}) == 1
        assert np.all(x[i : i + N_ACTIONS, 0] == x[i, 0])
    levels = [int(r["difficulty"]) for r in meta]
    actions = [int(r["action"]) for r in meta]
    simulated, r = predict(model, x[:, 0], actions, levels, h)
    assert np.isfinite(simulated).all() and np.isfinite(r).all()
    discounts = study["gamma"] ** np.arange(h)
    actual = np.cumsum(y * discounts, axis=1)
    pred = np.cumsum(r * discounts, axis=1)
    initial = x[:, 0, 0] * 9 + 23
    reported = x[:, 1:, 0] * 9 + 23
    forecast = simulated[:, :, 0] * 9 + 23
    records = []
    for i, info in enumerate(meta):
        row = {k: v for k, v in info.items() if k != "digest"}
        row["speed"] = round(float(initial[i]), 4)
        for t in range(h):
            row[f"engine_{t + 1}"] = round(float(actual[i, t]), 7)
            row[f"model_{t + 1}"] = round(float(pred[i, t]), 7)
            row[f"speed_{t + 1}"] = round(float(reported[i, t]), 5)
            row[f"predicted_speed_{t + 1}"] = round(float(forecast[i, t]), 5)
        records.append(row)
    rows, posthoc = [], []
    seeds = np.array([int(r["engine_seed"]) for r in meta[::N_ACTIONS]])
    for t in range(h):

        def group(a, t=t):
            return a[:, t].reshape(-1, N_ACTIONS)

        metrics = action_metrics(group(actual), group(pred))
        metrics["speed_mae"] = np.abs(group(reported) - group(forecast)).mean(1)
        metrics["constant_speed_mae"] = np.abs(
            group(reported) - initial[::N_ACTIONS, None]
        ).mean(1)
        controls = comparators(group(actual), group(pred), greedy)
        for k, values in (metrics | controls).items():
            point, low, high = interval(values, seeds)
            target = posthoc if k in controls else rows
            target.append(
                {
                    "step": t + 1,
                    "seconds": round(0.3 * (t + 1), 1),
                    "metric": k,
                    "states": len(values),
                    "estimate": point,
                    "low": low,
                    "high": high,
                }
            )
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "forecasts.csv", records)
    write(dest / "summary.csv", rows)
    write(dest / "comparators.csv", posthoc)
    print("Prefix sets", n // N_ACTIONS, "excluded", len(removed))
    for row in rows + posthoc:
        if row["step"] == h:
            print(row["metric"], row["estimate"], row["low"], row["high"])


def run(a):
    cfg = load(a.root / "configs/branches.json")
    study = load(a.root / "configs/imagination.json")
    seeds = panel(a.root)
    a.out.mkdir(parents=True, exist_ok=True)
    name, labels, actors = selected(a.bundle, cfg["policy"])
    assert len(actors) == 1 and labels == [name]
    export(a.source, a.bundle, a.out / "dynamics.npz", study)
    save_once(
        a.out / "selection.json",
        {
            "config": cfg,
            "seeds": seeds,
            "actor": name,
            "dynamics_sha256": sha256(a.out / "dynamics.npz"),
            "actors_sha256": sha256(a.bundle / "actors.npz"),
        },
    )
    collect(cfg, seeds, actors[0], a.out, a.workers)
    compute(a.root, a.out, a.out, bundle=a.bundle)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--source", type=Path, default=Path("runs/efficiency"))
    p.add_argument(
        "--bundle",
        type=Path,
        help="Actor directory. Collect from runs/efficiency-eval or analyze "
        "against results/efficiency by default.",
    )
    p.add_argument("--out", type=Path, default=Path("runs/branches"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--analyze",
        type=Path,
        help="Recompute metrics from --out, writing to a separate directory",
    )
    args = p.parse_args(argv)
    if args.analyze:
        compute(args.root, args.out, args.analyze, bundle=args.bundle)
    else:
        if args.bundle is None:
            args.bundle = Path("runs/efficiency-eval")
        run(args)


if __name__ == "__main__":
    main()

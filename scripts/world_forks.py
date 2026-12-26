"""Force one decision on world-37 epoch 2 screen runs, then resume its greedy policy."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.branches import advance, jobs
from scripts.sprint_eval import check, load, save_once
from scripts.time_eval import fresh_panel
from src.driver import HOLD, N_ACTIONS
from src.isolation import isolated
from src.metrics import Audit
from src.race import command, make_race, reset
from src.sprint import (
    DIM,
    SprintDriver,
    features,
    load_actor,
    load_members,
    probabilities,
)

LABEL = "world-37-002"
KEY = ("difficulty", "seed", "prefix", "action")


def inputs(root, source, screen):
    cfg = load(root / "configs/branches.json")
    study = load(root / "configs/imagination.json")
    seeds = fresh_panel(root, study)["screen"][:12]
    assert len(seeds) == 12 and cfg["levels"] == [1, 2] and HOLD == 3
    assert cfg["decisions"] == list(range(10, 95, 12)) and study["gamma"] == 0.993
    path = source / "epoch-002.npz"
    actor = (
        load_actor(path)
        if path.exists()
        else load_members(source / "actors.npz", [LABEL])[0]
    )
    archive = io.BytesIO()
    np.savez(archive, *actor)
    sha = hashlib.sha256(archive.getvalue()).hexdigest()
    hashes = screen.with_name("epoch-hashes.json")
    if hashes.exists() and load(hashes)[LABEL] != sha:
        raise ValueError("Actor differs from the screened epoch 2 checkpoint")
    reference = {}
    for row in read(screen):
        if row["method"] == LABEL and int(row["seed"]) in seeds:
            check(row)
            key = int(row["difficulty"]), int(row["seed"])
            assert key not in reference
            reference[key] = row
    assert set(reference) == {(d, s) for d in cfg["levels"] for s in seeds}
    spec = {
        "actor": LABEL,
        "actor_sha256": sha,
        "gamma": study["gamma"],
        "seeds": seeds,
        "levels": cfg["levels"],
        "decisions": cfg["decisions"],
        "horizon": cfg["horizon"],
        "actions": cfg["actions"],
        "hold": HOLD,
        "forced_decisions": 1,
    }
    return spec, actor, reference


class Steps:
    """Keep both Gym boundary flags since advance returns their logical OR."""

    def __init__(self, env):
        self.env, self.unwrapped, self.n = env, env.unwrapped, 0

    def step(self, cmd):
        result = self.env.step(cmd)
        self.n += 1
        self.term, self.trunc = result[2:4]
        return result


def branch(job):
    params, gamma, h, d, seed, start, forced = job
    env = make_race(d)
    try:
        obs = reset(env, seed)
        steps = Steps(env)
        b = env.unwrapped
        audit = Audit(b)
        assert audit.start == 4 and b.config.difficulty == d and not b.agent.use_ai
        driver = SprintDriver()
        row = {
            "difficulty": d,
            "seed": seed,
            "engine_seed": b.config.seed,
            "prefix": start,
            "action": forced,
        }
        while obs["phase"] < 2:
            obs, raw, term, trunc, info = steps.step(command(gas=0))
            audit.step(b, info, raw)
            assert not (term or trunc)
        row["warmup_steps"] = steps.n
        digest = hashlib.sha256()
        x = features(obs, None, 5, driver)
        for _ in range(start):
            a = int(probabilities(x, params).argmax())
            digest.update(x.tobytes())
            digest.update(bytes([a]))
            prev = obs
            obs, _, done = advance(steps, obs, driver, audit, a)
            if done:
                return row, None
            x = features(obs, prev, a, driver)
        digest.update(x.tobytes())
        row.update(
            digest=digest.hexdigest(),
            metres=round(audit.prev_dist, 3),
            time_s=round(b.world.time, 4),
            prefix_rank=audit.prev_rank,
            greedy=int(probabilities(x, params).argmax()),
        )
        states, rewards, actions = [x], [], []
        while True:
            a = forced if not rewards else int(probabilities(x, params).argmax())
            prev = obs
            obs, r, done = advance(steps, obs, driver, audit, a)
            x = features(obs, prev, a, driver)
            if len(actions) < h:
                actions.append(a)
                states.append(x)
            if done:
                result = audit.result(b, steps.term, steps.trunc)
                # The terminal part of train_sprint.sample_race, absent from advance.
                if result["finished"]:
                    r += 1.5 * (4 - result["rank"]) + 1.5 * result["win"]
            rewards.append(r)
            if done:
                break
        if len(actions) != h:
            return row, None
        row.update(
            tail_return=sum(gamma**i * r for i, r in enumerate(rewards)),
            tail_decisions=len(rewards),
            steps=steps.n,
            **result,
            events=json.dumps(audit.events, separators=(",", ":")),
        )
        return row, (np.stack(states), np.array(rewards), np.array(actions))
    finally:
        env.close()


def key(row):
    return tuple(int(row[k]) for k in KEY)


def collect(spec, actor, out, workers):
    work = jobs(spec, spec["seeds"])
    cache = out / "parts"
    cache.mkdir(exist_ok=True)

    def part(k):
        return cache / ("-".join(map(str, k)) + ".npz")

    todo = [
        (actor, spec["gamma"], spec["horizon"], *k)
        for k in work
        if not part(k).exists()
    ]
    if todo:
        for i, (row, data) in enumerate(isolated(branch, todo, workers), 1):
            path = part(key(row))
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, *(data or ()), info=json.dumps(row))
            tmp.replace(path)
            if i % 72 == 0 or i == len(todo):
                print("Forks", len(work) - len(todo) + i, "/", len(work), flush=True)
    records, excluded = [], []
    for i in range(0, len(work), N_ACTIONS):
        group = []
        for k in work[i : i + N_ACTIONS]:
            with np.load(part(k), allow_pickle=False) as f:
                row = json.loads(f["info"].item())
                assert key(row) == k
                if "tail_return" in row:
                    group.append((row, f["arr_0"], f["arr_1"], f["arr_2"]))
        if len(group) == N_ACTIONS:
            records.extend(group)
        else:
            excluded.append(list(work[i][:3]))
    save_once(out / "excluded.json", excluded)
    rows, states, tails, actions = zip(*records, strict=True)
    write(out / "prefixes.csv", rows)
    rewards = np.array([r[: spec["horizon"]] for r in tails], dtype=np.float32)
    np.savez_compressed(
        out / "engine.npz",
        states=np.stack(states),
        rewards=rewards,
        actions=np.stack(actions),
    )
    np.savez_compressed(out / "tails.npz", rewards=np.concatenate(tails))


def verify(root, out, source, screen):
    """Recheck alignment, policy, full discounted tails and all unforced screen outcomes."""
    spec, actor, reference = inputs(root, source, screen)
    assert load(out / "selection.json") == spec
    work = jobs(spec, spec["seeds"])
    excluded = load(out / "excluded.json")
    wanted = [k for k in work if list(k[:3]) not in excluded]
    rows = read(out / "prefixes.csv")
    n, h = len(rows), spec["horizon"]
    assert n and n + len(excluded) * N_ACTIONS == len(work)
    assert list(map(key, rows)) == wanted
    with np.load(out / "engine.npz", allow_pickle=False) as f:
        x, r, a = f["states"], f["rewards"], f["actions"]
    with np.load(out / "tails.npz", allow_pickle=False) as f:
        tails = f["rewards"]
    assert x.shape == (n, h + 1, DIM) and r.shape == a.shape == (n, h)
    assert x.dtype == r.dtype == np.float32 and np.issubdtype(a.dtype, np.integer)
    assert tails.ndim == 1 and np.isfinite(tails).all() and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:, 1:, 18:20], np.stack(divmod(a, 3), -1) - 1)
    offset, controls = 0, {}
    for i, row in enumerate(rows):
        d, seed, start, forced = wanted[i]
        check(dict(method=LABEL, **row))
        first = i - forced
        for field in (
            "digest",
            "metres",
            "time_s",
            "prefix_rank",
            "greedy",
            "warmup_steps",
        ):
            assert row[field] == rows[first][field]
        assert len(bytes.fromhex(row["digest"])) == 32 and np.array_equal(
            x[i, 0], x[first, 0]
        )
        greedy = int(row["greedy"])
        assert a[i, 0] == forced
        for j in range(h):
            expected = greedy if j == 0 else a[i, j]
            assert expected == probabilities(x[i, j], actor).argmax()
        count = int(row["tail_decisions"])
        ticks = int(row["steps"]) - int(row["warmup_steps"]) - start * HOLD
        assert count >= h and (count - 1) * HOLD < ticks <= count * HOLD
        tail = tails[offset : offset + count]
        offset += count
        np.testing.assert_array_equal(tail[:h].astype(np.float32), r[i])
        q = tail @ (spec["gamma"] ** np.arange(count))
        assert np.isclose(q, float(row["tail_return"]), rtol=0, atol=1e-10)
        if forced == greedy:
            for field, value in reference[d, seed].items():
                if field != "method" and row[field] != value:
                    raise ValueError(
                        f"Screen mismatch {key(row)} {field}: {row[field]} != {value}"
                    )
            if (d, seed) in controls:
                k, previous = controls[d, seed]
                np.testing.assert_array_equal(previous[start - k :], tail)
            controls[d, seed] = start, tail
    assert offset == len(tails)
    print(
        f"Verified {n} forks, {n // N_ACTIONS} controls, {len(excluded)} excluded sets"
    )
    return rows


def run(args):
    if not args.verify:
        spec, actor, _ = inputs(args.root, args.source, args.screen)
        args.out.mkdir(parents=True, exist_ok=True)
        save_once(args.out / "selection.json", spec)
        collect(spec, actor, args.out, args.workers)
    verify(args.root, args.out, args.source, args.screen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--source", type=Path, default=Path("runs/efficiency/world-37"))
    p.add_argument(
        "--screen", type=Path, default=Path("runs/efficiency-eval/screen.csv")
    )
    p.add_argument("--out", type=Path, default=Path("runs/world-forks"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--verify", action="store_true", help="Check archived files without simulation"
    )
    run(p.parse_args())

"""Follow the published four-decision interventions to the finish.

The input is the exact panel in results/branches. A failed match is an error,
never an exclusion. Each trace file is ordered like the corresponding level in
races.csv. Per row there are tail_decisions rewards and actions, five initial
states in the original engine.npz, then tail_decisions - 5 further actor inputs.
Telemetry includes the starting sample and every subsequent 100 ms engine tick.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import branches
from scripts.analyze import read, write
from scripts.freeze import sha256
from scripts.sector_eval import lock
from scripts.sprint_eval import check, load
from scripts.world_forks import Steps, key
from src.driver import HOLD, N_ACTIONS
from src.isolation import isolated
from src.metrics import Audit
from src.race import command, make_race, race_seed, reset
from src.sprint import DIM, SprintDriver, features, load_members, probabilities

FORCED = 4
MODEL = "world-37-064"
TICKS = ["clock_s", "metres", "rank", "kmh", "off_steps", "rescues"]
ARRAYS = ("states", "actions", "rewards", "ticks")
FILES = ("races.csv", "trace-1.npz", "trace-2.npz")


def inputs(root, smoke):
    src = root / "results/branches"
    folder = root / "results/efficiency"
    selection = load(src / "selection.json")
    cfg = load(root / "configs/branches.json")
    gamma = load(root / "configs/imagination.json")["gamma"]
    weights = folder / "actors.npz"
    assert (
        MODEL == selection["actor"] == load(folder / "frozen.json")["winners"]["world"]
    )
    assert sha256(weights) == selection["actors_sha256"]
    assert selection["config"] == cfg and selection["seeds"] == branches.panel(root)
    assert cfg["horizon"] == FORCED and HOLD == 3 and gamma == 0.993
    assert load(src / "excluded.json") == []
    work = branches.jobs(cfg, selection["seeds"])
    rows = read(src / "prefixes.csv")
    assert len(work) == 1728 and list(map(key, rows)) == work
    with np.load(src / "engine.npz", allow_pickle=False) as f:
        x, r = f["states"], f["rewards"]
    assert x.shape == (len(work), FORCED + 1, DIM) and r.shape == (len(work), FORCED)
    assert (
        x.dtype == r.dtype == np.float32
        and np.isfinite(x).all()
        and np.isfinite(r).all()
    )
    batch = []
    for i, row in enumerate(rows):
        _d, s, _p, a = work[i]
        first = i - a
        assert int(row["engine_seed"]) == race_seed(s)
        assert row["digest"] == rows[first]["digest"]
        assert x[i, 0].tobytes() == x[first, 0].tobytes()
        if not smoke or (a in (3, 4) and first in (0, len(work) - N_ACTIONS)):
            batch.append((row, x[i], r[i]))
    spec = {
        "actor": MODEL,
        "gamma": gamma,
        "forced_decisions": FORCED,
        "continuation": "greedy",
        "hold_ticks": HOLD,
        "tick_fields": TICKS,
        "smoke": smoke,
        "races": len(batch),
        "sources_sha256": {
            f.name: sha256(f)
            for f in (
                src / "selection.json",
                src / "prefixes.csv",
                src / "engine.npz",
                weights,
            )
        },
    }
    return spec, load_members(weights, [MODEL])[0], batch


class Recorder(Audit):
    tape = None

    def sample(self, b):
        kart = b.world.karts[b.kart_ix]
        return (
            b.world.time,
            self.prev_dist,
            self.prev_rank,
            kart.speed * 3.6,
            self.off,
            self.rescues,
        )

    def step(self, base, info, raw, rescue=False):
        result = super().step(base, info, raw, rescue)
        if self.tape is not None:
            self.tape.append(self.sample(base))
        return result


def match(info, reference):
    for name, value in reference.items():
        if str(info["prefix_rank" if name == "rank" else name]) != value:
            raise ValueError(f"Prefix mismatch {key(reference)} field {name}")


def checksum(x, r):
    return hashlib.sha256(x.tobytes() + r.tobytes()).hexdigest()


def compare(archived, states, rewards):
    ref, x, r = archived
    for source, actual, name in (
        (x, np.stack(states), "states"),
        (r, np.asarray(rewards, dtype=np.float32), "rewards"),
    ):
        if actual.shape != source.shape or actual.tobytes() != source.tobytes():
            raise ValueError(f"Mismatch in held {name} at {key(ref)}")
    return checksum(x, r)


def outcomes(gamma, y, ticks):
    # Use the original float32 archive convention for comparisons to the short
    # study. Keep native double rewards to avoid quantizing the remaining lap.
    weights = gamma ** np.arange(len(y))
    cumulative = np.cumsum(y * weights)
    scores = {}
    for h in (4, 10):
        _, metres, rank, kmh = ticks[h * HOLD, :4]
        scores[f"metres_{h}"] = float(metres)
        scores[f"rank_{h}"] = int(rank)
        scores[f"kmh_{h}"] = float(kmh)
        scores[f"return_{h}"] = float(cumulative[h - 1])
    scores["return_4_native"] = scores["return_4"]
    scores["return_4"] = float(np.cumsum(y[:4].astype(np.float32) * weights[:4])[-1])
    scores["tail_return"] = float(cumulative[-1])
    return scores


def run_one(job):
    actor, gamma, archived = job
    ref = archived[0]
    d, seed, prefix, forced = key(ref)
    env = make_race(d)
    try:
        obs = reset(env, seed)
        b = env.unwrapped
        steps, audit, driver = Steps(env), Recorder(b), SprintDriver()
        assert audit.start == 4 and b.config.difficulty == d and not b.agent.use_ai
        while obs["phase"] < 2:
            obs, raw, term, trunc, info = steps.step(command(gas=0))
            audit.step(b, info, raw)
            assert not (term or trunc)
        warmup = steps.n
        x = features(obs, None, 5, driver)
        digest = hashlib.sha256()
        for _ in range(prefix):
            a = int(probabilities(x, actor).argmax())
            digest.update(x.tobytes())
            digest.update(bytes([a]))
            previous = obs
            obs, _, done = branches.advance(steps, obs, driver, audit, a)
            if done:
                raise ValueError(f"Race ended before {key(ref)}")
            x = features(obs, previous, a, driver)
        digest.update(x.tobytes())
        row = {
            "difficulty": d,
            "seed": seed,
            "engine_seed": b.config.seed,
            "prefix": prefix,
            "action": forced,
            "digest": digest.hexdigest(),
            "time_s": round(b.world.time, 4),
            "metres": round(audit.prev_dist, 3),
            "prefix_rank": audit.prev_rank,
            "greedy": int(probabilities(x, actor).argmax()),
            "warmup_steps": warmup,
        }
        match(row, ref)
        audit.tape = [audit.sample(b)]
        states, actions, rewards = [], [], []
        while True:
            states.append(x)
            if len(actions) == FORCED:
                row["held_sha256"] = compare(archived, states, rewards)
            a = (
                forced
                if len(actions) < FORCED
                else int(probabilities(x, actor).argmax())
            )
            actions.append(a)
            previous = obs
            obs, reward, done = branches.advance(steps, obs, driver, audit, a)
            if done:
                result = audit.result(b, steps.term, steps.trunc)
                if (
                    not result["finished"]
                    or len(actions) * HOLD < 30
                    or len(audit.tape) <= 30
                ):
                    raise ValueError(f"Missing 3.0 s or finish at {key(ref)}")
                # train_sprint.sample_race adds this only on the finishing tick.
                reward += 1.5 * (4 - result["rank"]) + 1.5 * result["win"]
            rewards.append(reward)
            if done:
                break
            x = features(obs, previous, a, driver)
        y = np.array(rewards, dtype=np.float64)
        ticks = np.asarray(audit.tape, dtype=np.float64)
        row.update(
            **outcomes(gamma, y, ticks),
            tail_decisions=len(actions),
            steps=steps.n,
            **result,
            events=json.dumps(audit.events, separators=(",", ":")),
        )
        return row, (
            np.stack(states[FORCED + 1 :]),
            np.array(actions, dtype=np.uint8),
            y,
            ticks,
        )
    finally:
        env.close()


def replay_rewards(ticks):
    """Rebuild the training objective from tick measurements, including a short last action."""
    delta = np.diff(ticks, axis=0)
    gain = 0.12 * (np.clip(delta[:, 1], -4, 4) - 2.45) - 0.25 * delta[:, 2]
    cost = 0.10 * delta[:, 4] + 2.0 * delta[:, 5]
    y = np.zeros((len(delta) + HOLD - 1) // HOLD)
    for j in range(HOLD):
        terms = gain[j::HOLD]
        y[: len(terms)] += terms
        y[: len(terms)] -= cost[j::HOLD]
    rank = int(ticks[-1, 2])
    y[-1] += 1.5 * (4 - rank) + 1.5 * (rank == 1)
    return y


def check_one(row, arrays, archived, actor, gamma):
    ref, x, r = archived
    _, _, prefix, forced = key(ref)
    match(row, ref)
    check(dict(method=MODEL, **row))
    assert int(row["finished"]) == 1 and int(row["truncated"]) == 0
    n = int(row["tail_decisions"])
    t = int(row["steps"]) - int(row["warmup_steps"]) - prefix * HOLD
    assert 30 <= t <= 1500 and (n - 1) * HOLD < t <= n * HOLD
    extra, a, y, ticks = arrays
    assert (
        extra.shape == (n - FORCED - 1, DIM)
        and a.shape == y.shape == (n,)
        and ticks.shape == (t + 1, len(TICKS))
    )
    assert (
        extra.dtype == np.float32
        and a.dtype == np.uint8
        and y.dtype == ticks.dtype == np.float64
    )
    assert all(np.isfinite(z).all() for z in arrays)
    assert (
        checksum(x, r) == row["held_sha256"]
        and y[:FORCED].astype(np.float32).tobytes() == r.tobytes()
    )
    use = np.concatenate([x, extra])
    assert int(probabilities(x[0], actor).argmax()) == int(row["greedy"])
    assert (a[:FORCED] == forced).all()
    assert all(
        int(probabilities(z, actor).argmax()) == b
        for z, b in zip(use[FORCED:], a[FORCED:], strict=True)
    )
    np.testing.assert_array_equal(
        use[1:, 18:20], np.stack(divmod(a[:-1].astype(int), 3), axis=1) - 1
    )
    assert round(float(ticks[0, 1]), 3) == float(row["metres"]) and ticks[0, 2] == int(
        row["prefix_rank"]
    )
    assert round(float(ticks[0, 0]), 4) == float(row["time_s"]) and np.allclose(
        np.diff(ticks[:, 0]), 0.1, atol=1e-4
    )
    assert (
        np.isin(ticks[:, 2], (1, 2, 3, 4)).all()
        and np.isin(np.diff(ticks[:, 4:], axis=0), (0, 1)).all()
    )
    assert ticks[-1, 2] == int(row["rank"]) and ticks[-1, 5] == int(row["rescues"])
    assert round(float(ticks[-1, 1]), 3) == float(row["progress_m"])
    assert abs(ticks[-1, 0] - float(row["finish_s"])) < 0.2
    np.testing.assert_array_equal(replay_rewards(ticks), y)
    for name, value in outcomes(gamma, y, ticks).items():
        assert value == float(row[name]), (name, key(row))


def seal(out):
    return {name: sha256(out / name) for name in ("manifest.json", *FILES)}


def verify(root, out, *, smoke=False):
    """Offline audit. No simulation, files generated or skipped rows."""
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable trace checks")
    spec, actor, work = inputs(root, smoke)
    lock(out / "manifest.json", spec, False)
    lock(out / "tested.json", seal(out), False)
    rows = read(out / "races.csv")
    assert len(rows) == len(work)
    for d in (1, 2):
        with np.load(out / f"trace-{d}.npz", allow_pickle=False) as f:
            assert set(f.files) == set(ARRAYS)
            data = [f[name] for name in ARRAYS]
        pos = [0] * len(data)
        for row, archived in zip(rows, work, strict=True):
            if int(archived[0]["difficulty"]) != d:
                continue
            n = int(row["tail_decisions"])
            t = int(row["steps"]) - int(row["warmup_steps"]) - int(row["prefix"]) * HOLD
            sizes = [n - FORCED - 1, n, n, t + 1]
            arrays = [
                v[i : i + size] for v, i, size in zip(data, pos, sizes, strict=True)
            ]
            check_one(row, arrays, archived, actor, spec["gamma"])
            pos = [i + size for i, size in zip(pos, sizes, strict=True)]
        assert pos == list(map(len, data))
    print("Verified", len(rows), "held-action continuations through the finish")
    return rows


def collect(root, out, workers, *, smoke=False):
    if not __debug__ or workers < 1:
        raise ValueError("Enable assertions and select at least one worker")
    spec, actor, work = inputs(root, smoke)
    out.mkdir(parents=True, exist_ok=True)
    lock(out / "manifest.json", spec, True)
    if (out / "tested.json").exists():
        return verify(root, out, smoke=smoke)
    cache = out / "parts"
    cache.mkdir(exist_ok=True)

    def part(row):
        return cache / ("-".join(map(str, key(row))) + ".npz")

    todo = [(actor, spec["gamma"], w) for w in work if not part(w[0]).exists()]
    if todo:
        for i, (row, arrays) in enumerate(isolated(run_one, todo, workers), 1):
            path = part(row)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f, info=json.dumps(row), **dict(zip(ARRAYS, arrays, strict=True))
                )
            tmp.replace(path)
            if i % 36 == 0 or i == len(todo):
                print("Held", len(work) - len(todo) + i, "/", len(work), flush=True)
    with TemporaryDirectory(dir=out) as folder:
        dest = Path(folder)
        rows = []
        for d in (1, 2):
            chunks = []
            for w in work:
                if int(w[0]["difficulty"]) != d:
                    continue
                with np.load(part(w[0]), allow_pickle=False) as f:
                    row = json.loads(f["info"].item())
                    arrays = tuple(f[name] for name in ARRAYS)
                check_one(row, arrays, w, actor, spec["gamma"])
                rows.append(row)
                chunks.append(arrays)
            groups = zip(*chunks, strict=True)
            np.savez_compressed(
                dest / f"trace-{d}.npz",
                **{k: np.concatenate(v) for k, v in zip(ARRAYS, groups, strict=True)},
            )
        write(dest / "races.csv", rows)
        lock(out / "manifest.json", inputs(root, smoke)[0], False)
        for name in FILES:
            if (dest / name).stat().st_size >= 24_000_000:
                raise ValueError(f"Trace exceeds release limit: {name}")
            (dest / name).replace(out / name)
    lock(out / "tested.json", seal(out), True)
    return verify(root, out, smoke=smoke)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--smoke", action="store_true", help="Two fixed pace pairs only")
    p.add_argument("--verify", action="store_true", help="Check saved traces offline")
    a = p.parse_args()
    if a.out is None:
        if a.smoke:
            a.out = a.root / "runs/held-smoke"
        else:
            a.out = a.root / ("results/held-finish" if a.verify else "runs/held-finish")
    if a.verify:
        verify(a.root, a.out, smoke=a.smoke)
    else:
        collect(a.root, a.out, a.workers, smoke=a.smoke)


if __name__ == "__main__":
    main()

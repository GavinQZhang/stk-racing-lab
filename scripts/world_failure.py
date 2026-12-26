"""Trace world-37's screening dip. This is a retrospective, single-run diagnostic.

Run with --source runs/efficiency-eval --actors runs/efficiency/world-37, or
supply a completed efficiency directory with actors.npz as --source. --verify
needs the same source and the saved traces, no simulator or PyTorch.

Each trace NPZ covers one policy and deployment mode. For race i, slice the
steps and states using (a,b),(c,d) = bounds[i:i+2] as steps[a:c], states[b:d].
Steps begin at the first active control. Time, progress from the grid, rank
and offroad are post-step. Distance down track, local forward speed in m/s,
center displacement and energy precede each control. Offset, steering, gas,
brake, drift and nitro are requests, not measurements of tire slip or boost.
Every third control starts a decision. Epoch 2 greedy also stores probe[b:d]
with five immediate driver responses in EPOCHS order, using copies of the
same pre-decision driver and the same observation. No alternate future is
simulated for those responses.

Segment rows use first crossings of unwrapped progress (metres from grid).
Crossing times use the next engine tick, with official times at the finish.
Control and decision means pool their respective observations. Race outcomes,
sector times and paired differences weight races equally. A stop means
|forward speed| < 2 m/s after 30 active controls. A bend uses the driver's 26 m
threshold. Repeats exclude the first decision of each race. Sampled races
use the training sampler with common uniforms between checkpoints. Paired
percentile intervals resample whole engine seeds across both difficulties.
In counterfactual.csv, drift_starts count only decision instants where the
copied driver starts drifting. An active drift continues even on lift.
In trajectory summaries drift_starts count every rising edge at 10 Hz.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from copy import copy
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.freeze import sha256
from src import sprint
from src.driver import HOLD, N_ACTIONS
from src.isolation import isolated
from src.race import TRACK, make_race, race_seed
from src.rollout import evaluate

EPOCHS = (2, 4, 8, 16, 32)
RUNS = [("greedy", e) for e in EPOCHS] + [("sampled", e) for e in (2, 8)]
PANEL = 48
CUTS = tuple(range(100, 801, 100))
CONTROL = np.dtype(
    [("steer", "<f4"), ("offset", "<f4")]
    + [(k, "i1") for k in ("gas", "brake", "drift", "nitro", "rescue")]
)
STEP = np.dtype(
    [(k, "<f4") for k in ("time", "progress", "distance", "speed", "center", "energy")]
    + [(k, "i1") for k in ("rank", "offroad", "choice")]
    + CONTROL.descr
)


def label(epoch):
    return f"world-37-{epoch:03d}"


def strings(row):
    return {k: "" if v is None else str(v) for k, v in row.items()}


def inputs(source, actors):
    """Hash the five complete screen panels, allowing other runs to be appended."""
    seeds = json.loads((source / "split.json").read_text())["screen"]
    if len(seeds) != PANEL or len(set(map(race_seed, seeds))) != PANEL:
        raise ValueError("Expected the full distinct screen seed list")
    keys = [(d, s) for d in (1, 2) for s in seeds]
    names = {label(e): e for e in EPOCHS}
    screen = {}
    for r in read(source / "screen.csv"):
        if r["method"] not in names:
            continue
        key = names[r["method"]], int(r["difficulty"]), int(r["seed"])
        if key in screen or int(r["engine_seed"]) != race_seed(key[-1]):
            raise ValueError(f"Duplicate race or wrong engine seed {key}")
        screen[key] = r
    order = [(e, d, s) for e in EPOCHS for d, s in keys]
    if set(screen) != set(order):
        raise ValueError("Incomplete world-37 screen")
    selected = json.dumps([screen[k] for k in order], sort_keys=True).encode()
    hashes = json.loads((source / "epoch-hashes.json").read_text())
    if actors is None:
        params = sprint.load_members(source / "actors.npz", tuple(names))
    else:
        params = [sprint.load_actor(actors / f"epoch-{e:03d}.npz") for e in EPOCHS]
    for name, weights in zip(names, params, strict=True):
        archive = io.BytesIO()
        np.savez(archive, *weights)
        if hashlib.sha256(archive.getvalue()).hexdigest() != hashes[name]:
            raise ValueError(f"Wrong actor for {name}")
    origin = {
        "actors": {name: hashes[name] for name in names},
        "screen_subset_sha256": hashlib.sha256(selected).hexdigest(),
        "seeds": seeds,
    }
    return origin, keys, screen, dict(zip(EPOCHS, params, strict=True))


def draw(p, rng):
    # Same inverse CDF and random number generator as train_sprint.sample_race.
    return min(len(p) - 1, int((np.cumsum(p) < rng.random()).sum()))


def controls(cmd, driver):
    return (
        cmd["steer"][0],
        driver.offset,
        cmd["acceleration"][0],
        cmd["brake"],
        cmd["drift"],
        cmd["nitro"],
        cmd["rescue"],
    )


class Recorder(sprint.SprintActor):
    def __init__(self, weights, seed, mode, alternatives):
        super().__init__(weights)
        self.rng = np.random.default_rng([37, seed]) if mode == "sampled" else None
        self.alternatives = alternatives
        self.steps, self.states, self.probe = [], [], []
        self.before = None

    def act(self, obs):
        if obs["phase"] >= 2:
            self.before = (
                obs["distance_down_track"][0],
                obs["velocity"][2],
                obs["center_path_distance"][0],
                obs["energy"][0],
            )
            if self.left == 0:
                x = sprint.features(obs, self.prev, self.choice, self.driver)
                self.states.append(x)
                if self.alternatives:
                    commands = []
                    for weights in self.alternatives:
                        driver = copy(self.driver)
                        choice = int(sprint.probabilities(x, weights).argmax())
                        commands.append(controls(driver.drive(obs, choice), driver))
                    self.probe.append(commands)
                if self.rng is not None:
                    self.q = sprint.vote(x, self.members)
                    self.choice = draw(self.q, self.rng)
                    self.prev, self.left = obs, HOLD
        return super().act(obs)

    def after(self, base, obs, cmd, actor, audit, steps):
        if self.before is not None:
            self.steps.append(
                (
                    base.world.time,
                    audit.prev_dist,
                    *self.before,
                    audit.prev_rank,
                    not base.world.karts[base.kart_ix].is_on_road,
                    self.choice,
                    *controls(cmd, self.driver),
                )
            )


def race(job):
    mode, epoch, d, seed, weights, alternatives = job
    actor = Recorder(weights, seed, mode, alternatives)
    env = make_race(d)
    try:
        stats, events = evaluate(env, seed, actor, actor.after)
        base = env.unwrapped
        if (
            base.config.difficulty != d
            or base.current_track != TRACK
            or base.num_kart != 4
        ):
            raise ValueError("Wrong simulator settings")
        row = strings(
            dict(
                method=label(epoch),
                difficulty=d,
                **stats,
                events=json.dumps(events, separators=(",", ":")),
            )
        )
        return (
            row,
            np.array(actor.steps, STEP),
            np.stack(actor.states),
            np.array(actor.probe, CONTROL).reshape(-1, len(EPOCHS)),
        )
    finally:
        env.close()


def pack(records):
    rows, steps, states, probe = zip(*records, strict=True)
    sizes = [(len(a), len(b)) for a, b in zip(steps, states, strict=True)]
    return {
        "races": json.dumps(rows, separators=(",", ":")),
        "bounds": np.cumsum([(0, 0), *sizes], axis=0, dtype=np.int32),
        "steps": np.concatenate(steps),
        "states": np.concatenate(states),
        "probe": np.concatenate(probe),
    }


def load_trace(path, has_probe):
    with np.load(path, allow_pickle=False) as z:
        rows = json.loads(z["races"].item())
        bounds, t, x, p = (z[k] for k in ("bounds", "steps", "states", "probe"))
    if not (
        bounds.shape == (len(rows) + 1, 2)
        and bounds.dtype == np.int32
        and np.all(bounds[0] == 0)
        and np.all(np.diff(bounds, axis=0) > 0)
        and tuple(bounds[-1]) == (len(t), len(x))
        and t.ndim == 1
        and t.dtype == STEP
        and x.shape == (len(x), sprint.DIM)
        and x.dtype == np.float32
        and p.shape == (len(x) if has_probe else 0, len(EPOCHS))
        and p.dtype == CONTROL
        and np.isfinite(x).all()
        and all(np.isfinite(t[k]).all() for k in STEP.names)
        and all(np.isfinite(p[k]).all() for k in CONTROL.names)
    ):
        raise ValueError(f"Malformed trace {path}")
    records = []
    for i, row in enumerate(rows):
        (a, b), (c, d) = bounds[i : i + 2]
        records.append((row, t[a:c], x[b:d], p[b:d]))
    return records


def predictions(x, weights):
    # Match deployment's single-state matrix-vector order, including close ties.
    return np.stack([sprint.probabilities(state, weights) for state in x])


def replay(t, x, probe, p, seed, mode):
    starts = t[::HOLD]
    if len(starts) != len(x):
        return False
    if mode == "sampled":
        rng = np.random.default_rng([37, seed])
        a = np.array([draw(q, rng) for q in p])
    else:
        a = p.argmax(1)
    prev = np.r_[5, a[:-1]]
    targets = np.array([24, 31, 50])[t["choice"] % 3]
    return (
        np.array_equal(t["choice"], np.repeat(a, HOLD)[: len(t)])
        and np.array_equal(x[:, 18], prev // 3 - 1)
        and np.array_equal(x[:, 19], prev % 3 - 1)
        and np.allclose(x[:, 0], np.clip((starts["speed"] - 23) / 9, -2, 2), atol=1e-6)
        and np.all(np.diff(t["time"]) > 0)
        and np.all(np.abs(t["steer"]) <= 1)
        and np.array_equal(t["gas"], t["speed"] <= targets)
        and np.array_equal(t["brake"], t["speed"] > targets + 5)
        and all(np.isin(t[k], (0, 1)).all() for k in ("offroad", *CONTROL.names[2:]))
        and (
            not len(probe)
            or all(np.array_equal(starts[k], probe[k][:, 0]) for k in CONTROL.names)
        )
    )


def validate(run, records, keys, screen, params):
    mode, epoch = run
    if len(records) != len(keys):
        raise ValueError(f"Incomplete races for {run}")
    probs = []
    for (d, seed), (r, t, x, probe) in zip(keys, records, strict=True):
        if mode == "greedy" and r != screen[epoch, d, seed]:
            mismatch = [k for k, v in screen[epoch, d, seed].items() if r.get(k) != v]
            raise ValueError(f"{run} {d}/{seed} differs from screen in {mismatch}")
        p = predictions(x, params[epoch])
        if not (
            r["method"] == label(epoch)
            and (int(r["difficulty"]), int(r["seed"])) == (d, seed)
            and int(r["engine_seed"]) == race_seed(seed)
            and int(r["start"]) == 4
            and 0 <= int(r["steps"]) - len(t) < 50
            and int(r["finished"]) + int(r["truncated"]) == 1
            and bool(r["finish_s"]) == bool(int(r["finished"]))
            and int(r["win"]) == int(r["rank"] == "1" and r["finished"] == "1")
            and (not r["finish_s"] or int(r["rank"]) == t["rank"][-1])
            and abs(float(r["progress_m"]) - float(t["progress"][-1])) < 0.001
            and replay(t, x, probe, p, seed, mode)
        ):
            raise ValueError(f"Invalid race or decision trace for {run} {d}/{seed}")
        probs.append(p)
    return np.concatenate(probs)


def avg(values):
    return round(float(np.mean(values, dtype=float)), 6) if len(values) else ""


def spans(t, r):
    """Segment index uses progress before a control and never rewinds."""
    farthest = np.maximum.accumulate(t["progress"])
    bins = np.searchsorted(CUTS, np.r_[0, farthest[:-1]], side="right")
    times, ranks = [], []
    for i in np.searchsorted(farthest, CUTS):
        times.append(float(t["time"][i]) if i < len(t) else None)
        ranks.append(int(t["rank"][i]) if i < len(t) else None)
    times.append(float(r["finish_s"]) if r["finish_s"] else None)
    ranks.append(int(r["rank"]) if r["finish_s"] else None)
    return bins, times, ranks


def lock(a):
    cuts = np.r_[0, np.flatnonzero(np.diff(a)) + 1, len(a)]
    return int(np.diff(cuts).max())


def choices(a, bend):
    line, pace = a // 3, a % 3
    turning = np.abs(bend) > 0.17
    return dict(
        decisions=len(a),
        left=avg(line == 0),
        center=avg(line == 1),
        right=avg(line == 2),
        lift=avg(pace == 0),
        cruise=avg(pace == 1),
        attack=avg(pace == 2),
        turn_decisions=int(turning.sum()),
        turn_lift=avg(pace[turning] == 0),
        turn_inside=avg((line[turning] - 1) * bend[turning] > 0),
        **{f"a{i}_n": int((a == i).sum()) for i in range(N_ACTIONS)},
    )


def uncertainty(p):
    top = np.sort(p.astype(float), axis=1)
    return dict(
        entropy_nats=avg(-(top * np.log(top.clip(min=1e-30))).sum(1)),
        top_p=avg(top[:, -1]),
        margin=avg(top[:, -1] - top[:, -2]),
        p_lift=avg(p[:, 0::3].sum(1)),
        p_cruise=avg(p[:, 1::3].sum(1)),
        p_attack=avg(p[:, 2::3].sum(1)),
        **{f"p{i}": avg(p[:, i]) for i in range(N_ACTIONS)},
    )


def driving(t):
    return {
        "controls": len(t),
        "speed_mps": avg(t["speed"]),
        "above_24": avg(t["speed"] > 24),
        "above_29": avg(t["speed"] > 29),
        "abs_center_m": avg(np.abs(t["center"])),
        "abs_steer": avg(np.abs(t["steer"])),
        "gas": avg(t["gas"]),
        "gas_ticks": int(t["gas"].sum()),
        "brake": avg(t["brake"]),
        "drift": avg(t["drift"]),
        "drift_ticks": int(t["drift"].sum()),
        "nitro": avg(t["nitro"]),
    }


def observed(run, records, p):
    mode, epoch = run
    races, bins, times, ranks, repeat, starts = [], [], [], [], [], []
    new_drifts = []
    for r, t, x, _ in records:
        b, sec, pos = spans(t, r)
        bins.append(b)
        times.append(sec)
        ranks.append(pos)
        a = t["choice"][::HOLD]
        starts.append(np.arange(len(t)) % HOLD == 0)
        repeat.append(np.r_[-1, np.diff(a) == 0])
        new_drifts.append(np.diff(t["drift"], prepend=0) > 0)
        races.append(
            dict(
                mode=mode,
                epoch=epoch,
                **r,
                **driving(t),
                drift_starts=int(new_drifts[-1].sum()),
                stop_ticks=int((np.abs(t["speed"][30:]) < 2).sum()),
                slow_ticks=int((t["speed"][30:] < 12).sum()),
                decisions=len(a),
                longest_run=lock(a),
                longest_lift_run=lock_binary(a % 3 == 0),
                **{
                    f"reach_{m}_s": "" if v is None else round(v, 4)
                    for m, v in zip(CUTS, sec[:-1], strict=True)
                },
                **{
                    f"rank_{m}": "" if v is None else v
                    for m, v in zip(CUTS, pos[:-1], strict=True)
                },
            )
        )
    t = np.concatenate([rec[1] for rec in records])
    x = np.concatenate([rec[2] for rec in records])
    bins, starts, repeat = map(np.concatenate, (bins, starts, repeat))
    new_drifts = np.concatenate(new_drifts)
    time = np.array(times, float)
    pos = np.array(ranks, float)
    levels = np.array([int(r["difficulty"]) for r in races])
    level_tick = np.repeat(levels, [r["controls"] for r in races])
    summary, segments = [], []
    for d in (0, 1, 2):
        group = {"mode": mode, "epoch": epoch, "difficulty": d or "both"}
        selected = (levels == d) | (d == 0)
        rows = [r for r, ok in zip(races, selected, strict=True) if ok]
        tick = (level_tick == d) | (d == 0)

        def metrics(mask):
            m = mask[starts]
            return dict(
                **driving(t[mask]),
                drift_starts=int(new_drifts[mask].sum()),
                **choices(t["choice"][starts][m], x[m, 42]),
                repeat=avg(repeat[m & (repeat >= 0)]),
                **uncertainty(p[m]),
            )

        summary.append(
            dict(
                **group,
                races=len(rows),
                wins=sum(int(r["win"]) for r in rows),
                finishes=sum(int(r["finished"]) for r in rows),
                finish_s=avg([float(r["finish_s"]) for r in rows if r["finish_s"]]),
                rank=avg([int(r["rank"]) for r in rows]),
                passes=avg([int(r["passes"]) for r in rows]),
                offroad=avg([float(r["offroad"]) for r in rows]),
                rescues=sum(int(r["rescues"]) for r in rows),
                stopped_races=sum(r["stop_ticks"] > 0 for r in rows),
                stop_ticks=sum(r["stop_ticks"] for r in rows),
                slow_ticks=sum(r["slow_ticks"] for r in rows),
                mean_longest_run=avg([r["longest_run"] for r in rows]),
                mean_longest_lift_run=avg([r["longest_lift_run"] for r in rows]),
                **metrics(tick),
            )
        )
        for i, end in enumerate((*CUTS, "finish")):
            reached = selected & np.isfinite(time[:, i])
            elapsed = time[reached, i]
            duration = elapsed - time[reached, i - 1] if i else elapsed
            segments.append(
                dict(
                    **group,
                    from_m=(0, *CUTS)[i],
                    to_m=end,
                    reached=int(reached.sum()),
                    reach_s=avg(elapsed),
                    segment_s=avg(duration),
                    rank=avg(pos[reached, i]),
                    **metrics(tick & (bins == i)),
                )
            )
    return races, summary, segments, bins[starts]


def lock_binary(on):
    edges = np.flatnonzero(np.diff(np.r_[False, on, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def counterfactual(records, params, bins):
    x = np.concatenate([rec[2] for rec in records])
    c = np.concatenate([rec[3] for rec in records])
    starts = np.concatenate([rec[1][::HOLD] for rec in records])
    ref = starts["choice"]
    bend = x[:, 42]
    groups = {
        "all": np.ones(len(ref), bool),
        "straight": np.abs(bend) <= 0.17,
        "left_turn": bend < -0.17,
        "right_turn": bend > 0.17,
    }
    for i, end in enumerate((*CUTS, "finish")):
        groups[f"{(0, *CUTS)[i]}-{end}"] = bins == i
    rows = []
    for j, e in enumerate(EPOCHS):
        p = predictions(x, params[e])
        a = p.argmax(1)
        if not j and not np.array_equal(a, ref):
            raise ValueError("The reference choices must replay exactly")
        target = np.array([24, 31, 50])[a % 3]
        active = x[:, 21] != 0  # signed remaining skid ticks / 11
        if not (
            np.array_equal(c["gas"][:, j], starts["speed"] <= target)
            and np.array_equal(c["brake"][:, j], starts["speed"] > target + 5)
            and np.all(c["drift"][active, j] == 1)
            and np.all(c["drift"][~active & (a % 3 == 0), j] == 0)
            and np.all(c["nitro"][a % 3 == 0, j] == 0)
        ):
            raise ValueError(f"Invalid immediate controller response for epoch {e}")
        for segment, m in groups.items():
            u, v = a[m], ref[m]
            cmd, base = c[m, j], c[m, 0]
            removed = (cmd["gas"] == 0) & (base["gas"] == 1)
            center_change = (v == 4) & (u == 3)
            rows.append(
                dict(
                    reference_epoch=2,
                    epoch=e,
                    segment=segment,
                    **choices(u, bend[m]),
                    **uncertainty(p[m]),
                    flips=int((u != v).sum()),
                    flip_rate=avg(u != v),
                    line_flip=avg(u // 3 != v // 3),
                    pace_flip=avg(u % 3 != v % 3),
                    to_lift=int(((u % 3 == 0) & (v % 3 != 0)).sum()),
                    from_lift=int(((u % 3 != 0) & (v % 3 == 0)).sum()),
                    center_cruise_to_lift=int(center_change.sum()),
                    lift_below_half_mass=int(
                        ((u % 3 == 0) & (p[m, 0::3].sum(1) < 0.5)).sum()
                    ),
                    gas=avg(cmd["gas"]),
                    brake=avg(cmd["brake"]),
                    nitro=avg(cmd["nitro"]),
                    drift=avg(cmd["drift"]),
                    gas_removed=int(removed.sum()),
                    gas_removed_center_cruise_to_lift=int(
                        (removed & center_change).sum()
                    ),
                    gas_added=int(((cmd["gas"] == 1) & (base["gas"] == 0)).sum()),
                    nitro_requests=int(cmd["nitro"].sum()),
                    drift_starts=int(cmd["drift"][~active[m]].sum()),
                    drift_inherited=int(active[m].sum()),
                    drift_removed=int(
                        ((cmd["drift"] == 0) & (base["drift"] == 1)).sum()
                    ),
                    drift_added=int(((cmd["drift"] == 1) & (base["drift"] == 0)).sum()),
                    abs_steer_change=avg(np.abs(cmd["steer"] - base["steer"])),
                )
            )
    return rows


def paired(groups):
    """Resample engine IDs, keeping both levels together in the combined row."""
    pairs = [(run, (run[0], 2)) for run in RUNS if run[1] != 2]
    pairs += [(("sampled", e), ("greedy", e)) for e in (2, 8)]
    pairs.append((("greedy", 32), ("greedy", 8)))
    rows = []
    for a, b in pairs:
        for d in ("both", "1", "2"):
            sample = [
                (r, s)
                for r, s in zip(groups[a], groups[b], strict=True)
                if d == "both" or r["difficulty"] == d
            ]
            for metric in (
                "win",
                "rank",
                "finish_s",
                "speed_mps",
                "above_24",
                "drift",
                "drift_starts",
                "gas",
                "nitro",
                "offroad",
                "passes",
                *(f"reach_{m}_s" for m in CUTS),
            ):
                clusters = {}
                for r, s in sample:
                    if (r["difficulty"], r["engine_seed"]) != (
                        s["difficulty"],
                        s["engine_seed"],
                    ):
                        raise ValueError("Unpaired engine seeds")
                    if r[metric] != "" and s[metric] != "":
                        delta = float(r[metric]) - float(s[metric])
                        clusters.setdefault(r["engine_seed"], []).append(delta)
                totals = np.array([sum(g) for g in clusters.values()])
                counts = np.array([len(g) for g in clusters.values()])
                n = len(totals)
                lo = hi = mean = ""
                if n:
                    idx = np.random.default_rng(37).integers(n, size=(5000, n))
                    boot = totals[idx].sum(1) / counts[idx].sum(1)
                    lo, hi = np.round(np.quantile(boot, [0.025, 0.975]), 6)
                    mean = round(float(totals.sum() / counts.sum()), 6)
                rows.append(
                    {
                        "mode": a[0],
                        "epoch": a[1],
                        "reference_mode": b[0],
                        "reference_epoch": b[1],
                        "difficulty": d,
                        "metric": metric,
                        "races": int(counts.sum()),
                        "seeds": n,
                        "difference": mean,
                        "low_95": lo,
                        "high_95": hi,
                        "higher": sum(
                            v > 0 for values in clusters.values() for v in values
                        ),
                        "lower": sum(
                            v < 0 for values in clusters.values() for v in values
                        ),
                        "wins_gained": sum(r["win"] > s["win"] for r, s in sample)
                        if metric == "win"
                        else "",
                        "wins_lost": sum(r["win"] < s["win"] for r, s in sample)
                        if metric == "win"
                        else "",
                    }
                )
    return rows


def run(source, actors, out, workers, verify=False):
    origin, keys, screen, params = inputs(source, actors)
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    tables = {"races": [], "summary": [], "segments": []}
    groups, files = {}, []
    for mode, e in RUNS:
        baseline = (mode, e) == ("greedy", 2)
        path = out / f"{mode}-{e:03d}.npz"
        if not verify and not path.exists():
            alternatives = tuple(params.values()) if baseline else ()
            jobs = [(mode, e, d, s, params[e], alternatives) for d, s in keys]
            records = list(isolated(race, jobs, workers))
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **pack(records))
            tmp.replace(path)
        files.append(path)
        records = load_trace(path, baseline)
        p = validate((mode, e), records, keys, screen, params)
        races, summary, segments, bins = observed((mode, e), records, p)
        groups[mode, e] = races
        tables["races"].extend(races)
        tables["summary"].extend(summary)
        tables["segments"].extend(segments)
        if baseline:
            tables["counterfactual"] = counterfactual(records, params, bins)
        s = summary[0]
        print(
            f"{mode} epoch {e}: {s['wins']}/{len(races)} wins, {s['finish_s']} s,"
            f" lift={s['lift']} drift={s['drift']}",
            flush=True,
        )
    tables["paired"] = paired(groups)
    for name, rows in tables.items():
        path = out / f"{name}.csv"
        if not verify:
            write(path, rows)
        if read(path) != [strings(r) for r in rows]:
            raise ValueError(f"Changed or incomplete table {path}")
        files.append(path)
    manifest = {
        "source": origin,
        "probe_epochs": list(EPOCHS),
        "greedy_rows_matched": len(screen),
        "sampled_rng": "numpy.default_rng([37, seed])",
        "sha256": {path.name: sha256(path) for path in files},
    }
    dst = out / "manifest.json"
    if not verify:
        dst.write_text(json.dumps(manifest, indent=2) + "\n")
    if json.loads(dst.read_text()) != manifest:
        raise ValueError("Trace or source manifest mismatch")
    print(
        f"Verified {len(screen)} exact screen matches and {len(tables['races'])} traces."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=Path("runs/efficiency-eval"))
    parser.add_argument(
        "--actors", type=Path, help="world-37 folder if source lacks actors.npz"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/world-failure"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.source, args.actors, args.out, args.workers, args.verify)

"""Frozen level-2 switchback diagnostic. Every arm runs in a fresh process.

`races.csv` includes the usual race fields and one row per method and seed.
Use `(i,j),(k,l) = npz["bounds"][trace:trace+2]` to read `steps[i:k]` and
`states[j:l]` from steps.npz. Unchanged interventions reuse the context slice
only after comparing both independent executions. Tick zero is the reset
observation. Prefix hashes include observations through gate 4 and commands
strictly before it. Race hashes cover all actor inputs and output commands.
Hashes in race rows are the first 24 hexadecimal characters of SHA-256.
Launch is the first active tick. At gate_tick, x_sha and p_sha identify the
gate-4 features and probability vector (p0..p2), greedy4 is their argmax,
and changed marks disagreement with the executed option4. Missing decisions
leave these fields empty.

Steps include only controls from launch until first reaching 377 m with
300 <= distance_down_track < 377. Distance, center_path_distance, speed
(local forward velocity in m/s) and offset_before precede the action. Offset
is the driver's new target in metres. Steer and drift are commands. Tactic
6..8 requests a rightward shift relative to the old controller's nominal line.
The observed line is center_path_distance. Macro marks a new DDQN or Sprint
decision. Option4 is the executed sector option. -1 means unused.
States hold one row per in-window macro start (DDQN first 40, Sprint all 92)
or per visited sector gate (64 features then 3 probabilities), zero padded.

Summary rows use half-open distance windows. Control and decision fractions
pool observations or new decisions respectively. Races_any_right counts races
with a new right request inside the window. Two right requests require
both decision starts in the window exactly three ticks apart. Telemetry means
weight races with samples equally. Race outcomes and gate-4 counts refer to
the whole panel in both window rows. Option rates divide by gate visits.
Paired rows subtract context from the intervention, once over all seeds and
once restricted to changed choices. Rank 5 is a timeout. Only finish_s uses
joint finishers. A_only and b_only are discordant wins. The pointwise 95%
intervals use 10,000 paired engine seed bootstrap draws.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import sector_agent, sector_eval, sprint_agent
from scripts.analyze import read, write
from scripts.evaluate import policy
from scripts.freeze import sha256
from scripts.sector_analysis import intervals, rounded
from src import driver, sectors, sprint
from src import policy as ddqn
from src.isolation import isolated
from src.race import TRACK, make_race, race_seed
from src.rollout import evaluate

LEGACY = ("ddqn", "sprint-ppo")
INTERVENTIONS = ("no-option2", "force-option2")
METHODS = (*LEGACY, "context", *INTERVENTIONS)
GATE = 3  # Zero-based
PANEL = 1000
CHUNK = 40  # Complete sets of five independent races
STEP = np.dtype(
    [
        ("tick", "<i2"),
        ("distance_down_track", "<f4"),
        ("center_path_distance", "<f4"),
        ("speed", "<f4"),
        ("offset_before", "<f4"),
        ("offset", "<f4"),
        ("steer", "<f4"),
        ("drift", "i1"),
        ("tactic", "i1"),
        ("macro", "i1"),
        ("option4", "i1"),
    ]
)


def inputs(root):
    """Select using previously frozen records before loading any test outcomes."""
    sector_dir = root / "results/sectors"
    sprint_dir = root / "results/sprint"
    ddqn_lock = root / "checkpoints/manifest.json"
    name = json.loads(ddqn_lock.read_text())["deployed"]
    deployed = policy(root, "deployed")(0)
    scores = json.loads((sprint_dir / "frozen.json").read_text())["scores"]["2"]
    best = max((k for k in scores if k.startswith("ppo-")), key=scores.get)
    _, _, team = sprint_agent.selected(sprint_dir, best)
    context, _, models, profiles = sector_agent.selected(root)
    frozen = json.loads((sector_dir / "frozen.json").read_text())
    seeds = frozen["split"]["test"]
    if len(seeds) != PANEL or len(set(map(race_seed, seeds))) != PANEL:
        raise ValueError("Expected the complete distinct sector test panel")
    if frozen["sprint_sha256"] != sha256(sprint_dir / "actors.npz"):
        raise ValueError("Changed Sprint archive")
    path = sector_dir / "test.csv"
    reference = [r for r in read(path) if r["method"] == context]
    ref = {int(r["seed"]): r for r in reference}
    if len(reference) != PANEL or set(ref) != set(seeds):
        raise ValueError("Incomplete or duplicated context test races")
    sources = {
        "ddqn": name,
        "sprint-ppo": best,
        "context": context,
        "ddqn_manifest_sha256": sha256(ddqn_lock),
        "sprint_frozen_sha256": sha256(sprint_dir / "frozen.json"),
        "sectors_frozen_sha256": sha256(sector_dir / "frozen.json"),
        "test_sha256": sha256(path),
    }
    params = {
        "ddqn": (deployed.params, deployed.masked),
        "sprint-ppo": (team,),
        **{m: (profiles, models) for m in METHODS[2:]},
    }
    return sources, params, seeds, ref


class Intervention(sectors.SectorActor):
    def select(self, gate, x, p):
        greedy = super().select(gate, x, p)
        if gate == GATE:
            if self.method == "force-option2":
                return 2
            if greedy == 2:
                return int(p[:2].argmax())
        return greedy


def fingerprint(digest, fields):
    """Hash numeric and text fields by value, including variable-length lists."""
    for key in sorted(fields):
        value = np.asarray(fields[key])
        if value.dtype.hasobject:
            raise ValueError(f"Unexpected non-numeric observation {key}")
        digest.update(f"{key}/{value.dtype.str}/{value.shape}".encode())
        digest.update(value.tobytes())


def short(x):
    return hashlib.sha256(x.tobytes()).hexdigest()[:24]


class Recorder:
    def __init__(self, actor, method):
        self.actor, self.method = actor, method
        self.steps, self.states = [], []
        self.tick, self.launch, self.past = 0, None, False
        self.digest = hashlib.sha256()
        self.prefix = self.gate_tick = ""

    def act(self, obs):
        a = self.actor
        old = self.method in LEGACY
        active = obs["phase"] >= 2
        d = float(obs["distance_down_track"][0])
        if active and self.launch is None:
            self.launch = self.tick
        self.past |= active and d >= 377
        capture = active and not self.past and 300 <= d < 377
        fingerprint(self.digest, obs)
        if active and not old and len(a.decisions) <= GATE and d >= 300:
            self.prefix, self.gate_tick = self.digest.hexdigest()[:24], self.tick
        macro = old and active and a.left == 0
        if capture and macro:
            args = (obs, a.prev, a.choice, a.driver)
            self.states.append(
                driver.tactical_state(*args, a.masked)
                if self.method == "ddqn"
                else sprint.features(*args)
            )
        before = a.driver.offset
        cmd = a.act(obs)
        fingerprint(self.digest, cmd)
        if capture:
            self.steps.append(
                (
                    self.tick,
                    d,
                    obs["center_path_distance"][0],
                    obs["velocity"][2],
                    before,
                    a.driver.offset,
                    cmd["steer"][0],
                    cmd["drift"],
                    a.choice if old else -1,
                    int(macro),
                    -1 if old else a.options[GATE],
                )
            )
        self.tick += 1
        return cmd

    def result(self, stats, events):
        decisions = getattr(self.actor, "decisions", [])
        states = np.zeros((len(decisions) + len(self.states), sprint.DIM), np.float32)
        for i, x in enumerate(self.states):
            states[i, : len(x)] = x
        for i, (x, _, p) in enumerate(decisions):
            states[i, :67] = np.concatenate((x, p))
        row = dict(
            method=self.method,
            difficulty=2,
            **stats,
            events=json.dumps(events, separators=(",", ":")),
            options="".join(str(a) for _, a, _ in decisions),
            launch=self.launch,
            gate_tick=self.gate_tick,
            prefix_sha=self.prefix,
            race_sha=self.digest.hexdigest()[:24],
            x_sha="",
            p_sha="",
            p0="",
            p1="",
            p2="",
            greedy4="",
            option4="",
            changed="",
        )
        if len(decisions) > GATE:
            x, a, p = decisions[GATE]
            greedy = int(p.argmax())
            row.update(
                x_sha=short(x),
                p_sha=short(p),
                p0=float(p[0]),
                p1=float(p[1]),
                p2=float(p[2]),
                greedy4=greedy,
                option4=a,
                changed=int(a != greedy),
            )
        return (
            {k: "" if v is None else str(v) for k, v in row.items()},
            np.array(self.steps, STEP),
            states,
        )


def sample(job):
    method, seed, params = job
    if method == "ddqn":
        actor = ddqn.Actor(*params)
    elif method == "sprint-ppo":
        actor = sprint.SprintActor.team(*params)
    elif method == "context":
        actor = sectors.SectorActor(*params)
    else:
        actor = Intervention(*params)
        actor.method = method
    recorder = Recorder(actor, method)
    env = make_race(2)
    try:
        stats, events = evaluate(env, seed, recorder)
        base = env.unwrapped
        if (
            base.config.difficulty != 2
            or base.current_track != TRACK
            or base.num_kart != 4
        ):
            raise ValueError("Wrong level, track or field size")
        if stats["truncated"]:
            stats.update(finished=0, rank=5, win=0, finish_s=None)
        return recorder.result(stats, events)
    finally:
        env.close()


def replay(row, steps, states, params):
    """Verify macro timing, recompute choices, and allow one specified override."""
    method = row["method"]
    tick, d = steps["tick"], steps["distance_down_track"]
    launch = int(row["launch"])
    consecutive = np.diff(tick) == 1
    if not (
        0 <= launch < int(row["steps"])
        and all(np.isfinite(steps[k]).all() for k in STEP.names)
        and np.isfinite(states).all()
        and np.all((launch <= tick) & (tick < int(row["steps"])))
        and np.all(np.diff(tick) > 0)
        and np.array_equal(
            steps["offset_before"][1:][consecutive], steps["offset"][:-1][consecutive]
        )
        and np.all((300 <= d) & (d < 377))
        and np.all(np.abs(steps["steer"]) <= 1)
        and np.isin(steps["drift"], (0, 1)).all()
        and len(row["race_sha"]) == 24
    ):
        return False
    if method in LEGACY:
        group, remainder = np.divmod(tick - launch, driver.HOLD)
        t = steps["tactic"]
        starts = remainder == 0
        return (
            not row["option4"]
            and np.all(steps["option4"] == -1)
            and np.all((t >= 0) & (t < driver.N_ACTIONS))
            and np.array_equal(steps["macro"], starts)
            and np.all((np.diff(group) != 0) | (np.diff(t) == 0))
            and len(states) == starts.sum()
            and all(
                a
                == (
                    ddqn.forward(x[: driver.N_FEATURES], params[0])
                    if method == "ddqn"
                    else sprint.vote(x, params[0])
                ).argmax()
                for x, a in zip(states, t[starts], strict=True)
            )
        )
    options = row["options"]
    if (
        len(states) != len(options)
        or steps["macro"].any()
        or (steps["tactic"] != -1).any()
    ):
        return False
    for i, state in enumerate(states):
        x, p = state[:64], state[64:67]
        expected = np.mean([sectors.probabilities(x, m) for m in params[1]], axis=0)
        if not (
            x[i] == 2.5
            and np.count_nonzero(x[:8]) == 1
            and np.allclose(expected, p, atol=1e-6, rtol=1e-6)
        ):
            return False
        choice = greedy = int(p.argmax())
        if i == GATE:
            if method == "no-option2" and greedy == 2:
                choice = int(p[:2].argmax())
            if method == "force-option2":
                choice = 2
            if not (
                row["x_sha"] == short(x)
                and row["p_sha"] == short(p)
                and len(row["prefix_sha"]) == 24
                and all(float(row[f"p{j}"]) == float(p[j]) for j in range(3))
                and int(row["greedy4"]) == greedy
                and int(row["option4"]) == choice
                and int(row["changed"]) == int(choice != greedy)
                and launch <= int(row["gate_tick"]) < int(row["steps"])
                and np.all(steps["option4"] == choice)
                and (not len(tick) or int(row["gate_tick"]) == tick[0])
            ):
                return False
        if int(options[i]) != choice:
            return False
    return len(options) > GATE or (not len(steps) and not row["option4"])


def validate(records, params, seeds, reference):
    if len(records) != len(METHODS) * len(seeds):
        raise ValueError("Incomplete turn panel")
    pre_action = [
        "tick",
        "distance_down_track",
        "center_path_distance",
        "speed",
        "offset_before",
    ]
    keys = ((s, m) for s in seeds for m in METHODS)
    for (seed, method), (row, steps, states) in zip(keys, records, strict=True):
        sector_eval.validate(row, (method, seed), "" if method in LEGACY else None)
        if not replay(row, steps, states, params[method]):
            raise ValueError(f"Bad trace or choices for {method} seed {seed}")
        if method == "context":
            mismatch = [
                k for k in sector_eval.FIELDS[1:] if row[k] != reference[seed][k]
            ]
            if mismatch:
                raise ValueError(
                    f"Context differs from test.csv on seed {seed} in {mismatch}"
                )
            base, controls, gates = row, steps, states
        elif method in INTERVENTIONS:
            if not (
                row["prefix_sha"] == base["prefix_sha"]
                and row["gate_tick"] == base["gate_tick"]
                and row["options"][:GATE] == base["options"][:GATE]
                and np.array_equal(states[: GATE + 1], gates[: GATE + 1])
                and np.array_equal(steps[:1][pre_action], controls[:1][pre_action])
            ):
                raise ValueError(
                    f"Unmatched pre-action prefix for {method} seed {seed}"
                )
            if row["changed"] != "1" and not (
                row == dict(base, method=method)
                and np.array_equal(steps, controls)
                and np.array_equal(states, gates)
            ):
                raise ValueError(f"Unchanged arm diverged for {method} seed {seed}")


def fraction(x, n):
    return rounded(x / n) if n else ""


def summarize(method, records, lo, hi):
    rows = [r for r, _, _ in records]
    samples = []
    for _, steps, _ in records:
        d = steps["distance_down_track"]
        samples.append(steps[(lo <= d) & (d < hi)])
    present = [s for s in samples if len(s)]
    count = sum(map(len, present))
    visits = [r["option4"] for r in rows if r["option4"]]
    result = {
        "method": method,
        "from_m": lo,
        "to_m": hi,
        "races": len(rows),
        "wins": sum(int(r["win"]) for r in rows),
        "finishes": sum(int(r["finished"]) for r in rows),
        "mean_rank": rounded(np.mean([int(r["rank"]) for r in rows])),
        "sampled_races": len(present),
        "controls": count,
        "gate4_visits": len(visits) if method not in LEGACY else "",
        "option2": visits.count("2") if method not in LEGACY else "",
        "option2_fraction": fraction(visits.count("2"), len(visits)),
        "changed": sum(r["changed"] == "1" for r in rows)
        if method in INTERVENTIONS
        else "",
    }
    for field in ("center_path_distance", "offset", "speed", "steer", "drift"):
        result["mean_" + field] = (
            rounded(np.mean([s[field].mean(dtype=float) for s in present]))
            if present
            else ""
        )
    starts = [s[s["macro"] == 1] for s in present]
    right = [s[s["tactic"] >= 6] for s in starts]
    n, k = sum(map(len, starts)), sum(map(len, right))
    frames = sum(int((s["tactic"] >= 6).sum()) for s in present)

    def two(traces):
        return sum(int(np.any(np.diff(s["tick"]) == driver.HOLD)) for s in traces)

    tactics = {
        "decisions": n,
        "right_decisions": k,
        "right_fraction": fraction(k, n),
        "right_controls": frames,
        "right_control_fraction": fraction(frames, count),
        "races_any_right": sum(bool(len(s)) for s in right),
        "races_two_decisions": two(starts),
        "races_two_right": two(right),
    }
    result.update(tactics if method in LEGACY else dict.fromkeys(tactics, ""))
    return result


def tables(records):
    groups = {m: records[i :: len(METHODS)] for i, m in enumerate(METHODS)}
    summary = [
        summarize(m, group, lo, hi)
        for m, group in groups.items()
        for lo, hi in ((300, 377), (314, 338))
    ]
    effects = []
    for method in INTERVENTIONS:
        pairs = sorted(
            (
                (r, b)
                for (r, _, _), (b, _, _) in zip(
                    groups[method], groups["context"], strict=True
                )
            ),
            key=lambda pair: int(pair[0]["engine_seed"]),
        )
        for subset in ("all", "changed"):
            sample = [
                (r, b) for r, b in pairs if subset == "all" or r["changed"] == "1"
            ]
            for metric in ("win", "rank", "finished", "finish_s"):
                delta = np.array(
                    [
                        float(r[metric]) - float(b[metric])
                        for r, b in sample
                        if r[metric] != "" and b[metric] != ""
                    ]
                )
                row = {
                    "a": method,
                    "b": "context",
                    "subset": subset,
                    "metric": metric,
                    "seed_pairs": len(delta),
                    "difference": rounded(delta.mean()) if len(delta) else "",
                    "low_95": "",
                    "high_95": "",
                    "a_only": int((delta > 0).sum()) if metric == "win" else "",
                    "b_only": int((delta < 0).sum()) if metric == "win" else "",
                }
                effects.append((row, delta))
    intervals(effects)
    return {"summary": summary, "paired": [row for row, _ in effects]}


def pack(records):
    """Deduplicate only independently matched, unmodified context trials."""
    rows, controls, states = [], [], []
    bounds = [(0, 0)]
    base = None
    for row, steps, decisions in records:
        if row["method"] in INTERVENTIONS and row["changed"] != "1":
            index = base
        else:
            index = len(controls)
            controls.append(steps)
            states.append(decisions)
            i, j = bounds[-1]
            bounds.append((i + len(steps), j + len(decisions)))
        if row["method"] == "context":
            base = index
        rows.append(dict(row, trace=index))
    return rows, {
        "bounds": np.array(bounds, np.int32),
        "steps": np.concatenate(controls),
        "states": np.concatenate(states),
    }


def unpack(rows, archive):
    bounds, steps, states = (archive[k] for k in ("bounds", "steps", "states"))
    if not (
        bounds.ndim == 2
        and bounds.shape[1] == 2
        and bounds.dtype == np.int32
        and np.all(bounds[0] == 0)
        and np.all(np.diff(bounds, axis=0) >= 0)
        and tuple(bounds[-1]) == (len(steps), len(states))
        and steps.ndim == 1
        and steps.dtype == STEP
        and states.shape == (len(states), sprint.DIM)
        and states.dtype == np.float32
        and {int(r["trace"]) for r in rows} == set(range(len(bounds) - 1))
    ):
        raise ValueError("Malformed turn trace archive")
    result = []
    for row in rows:
        t = int(row.pop("trace"))
        (i, j), (k, l) = bounds[t : t + 2]
        result.append((row, steps[i:k], states[j:l]))
    return result


def manifest(sources, out):
    return {
        "sources": sources,
        "sha256": {
            name: sha256(out / name)
            for name in ("races.csv", "steps.npz", "summary.csv", "paired.csv")
        },
    }


def verify(root, out):
    """Check the frozen model identities, aligned raw traces and statistics offline."""
    sources, params, seeds, reference = inputs(root)
    with np.load(out / "steps.npz", allow_pickle=False) as archive:
        records = unpack(read(out / "races.csv"), archive)
    validate(records, params, seeds, reference)
    result = tables(records)
    for name, rows in result.items():
        if read(out / f"{name}.csv") != [
            {k: str(v) for k, v in row.items()} for row in rows
        ]:
            raise ValueError(f"Rebuild turn {name}.csv")
    sector_eval.lock(out / "manifest.json", manifest(sources, out), False)
    return result


def run(root, out, workers):
    if workers < 1:
        raise ValueError("Use at least one worker")
    partial = out / ".turn-progress.npz"
    if (out / "manifest.json").exists():
        result = verify(root, out)
        partial.unlink(missing_ok=True)
        return result
    sources, params, seeds, reference = inputs(root)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    if partial.exists():
        with np.load(partial, allow_pickle=False) as saved:
            if json.loads(saved["sources"].item()) != sources:
                raise ValueError("Changed turn inputs since last chunk")
            records = unpack(json.loads(saved["rows"].item()), saved)
    done = len(records) // len(METHODS)
    validate(records, params, seeds[:done], reference)
    if done < len(seeds):
        jobs = ((m, seed, params[m]) for seed in seeds[done:] for m in METHODS)
        results = isolated(sample, jobs, workers)
        while done < len(seeds):
            batch = seeds[done : done + CHUNK]
            block = [next(results) for _ in range(len(batch) * len(METHODS))]
            validate(block, params, batch, reference)
            records.extend(block)
            rows, raw = pack(records)
            temp = out / ".turn-next.npz"
            np.savez_compressed(
                temp,
                sources=json.dumps(sources).encode(),
                rows=json.dumps(rows).encode(),
                **raw,
            )
            temp.replace(partial)
            done += len(batch)
            print("Turn seeds", done, "/", len(seeds), flush=True)
        if next(results, None) is not None:
            raise ValueError("Extra turn trials")
    rows, raw = pack(records)
    write(out / "races.csv", rows)
    np.savez_compressed(out / "steps.npz", **raw)
    for name, group in tables(records).items():
        write(out / f"{name}.csv", group)
    sector_eval.lock(out / "manifest.json", manifest(sources, out), True)
    result = verify(root, out)
    partial.unlink()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("runs/turn"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.root, args.out)
    else:
        run(args.root, args.out, args.workers)
    print("Verified turn diagnostics", args.out)

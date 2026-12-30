"""Check whether lift and cruise actually sent different controls to Gym.

Post hoc replay of two tactics on every held-action prefix. controls.npz uses
contexts.csv order, then actions 3 and 4, then 12 ticks, then the seven fields
in tested.json. The gaps subtract cruise from lift using the published 1.2 s
scores rounded to seven places. Equal controls describe this window only.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import branches, held_finish
from scripts.analyze import read, write
from scripts.freeze import sha256
from scripts.held_finish import FORCED
from scripts.sector_eval import lock
from scripts.world_forks import key
from src.driver import HOLD
from src.isolation import isolated

FIELDS = ("steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue")
ACTIONS = (3, 4)
SHAPE = (FORCED * HOLD, len(FIELDS))


class Recorder:
    def __init__(self, env, tape):
        self.env, self.unwrapped, self.tape = env, env.unwrapped, tape

    def step(self, cmd):
        if cmd.keys() != set(FIELDS):
            raise ValueError("Unexpected Gym control fields")
        self.tape.append([np.asarray(cmd[k]).item() for k in FIELDS])
        return self.env.step(cmd)


def replay(job):
    actor, archived = job
    ref = archived[0]
    tape = []
    row, data = branches.branch(
        (actor, *key(ref), FORCED), wrap_steps=lambda env: Recorder(env, tape)
    )
    if data is None or {k: str(v) for k, v in row.items()} != ref:
        raise ValueError(f"Prefix mismatch or early end at {key(ref)}")
    held_finish.compare(archived, *data)
    if len(tape) != FORCED * HOLD:
        raise ValueError(f"Incomplete trace at {key(ref)}")
    return np.array(tape, dtype=np.float32)


def inputs(root, smoke):
    spec, actor, work = held_finish.inputs(root, smoke)
    work = [w for w in work if key(w[0])[-1] in ACTIONS]
    forecasts = root / "results/branches/forecasts.csv"
    predictions = read(forecasts)
    index = {key(f): f for f in predictions}
    if len(index) != len(predictions):
        raise ValueError("Duplicate forecast")
    scores = []
    discount = spec["gamma"] ** np.arange(FORCED)
    for ref, _, rewards in work:
        f = index[key(ref)]
        if any(v != f[k] for k, v in ref.items() if k != "digest"):
            raise ValueError(f"Different forecast context at {key(ref)}")
        actual = round(float(np.cumsum(rewards * discount)[-1]), 7)
        if actual != float(f["engine_4"]) or not np.isfinite(float(f["model_4"])):
            raise ValueError(f"Invalid forecast scores at {key(ref)}")
        scores.append((actual, float(f["model_4"])))
    meta = {
        "actor": spec["actor"],
        "smoke": smoke,
        "actions": list(ACTIONS),
        "fields": list(FIELDS),
        "contexts": len(work) // 2,
        "ticks": FORCED * HOLD,
        "sources_sha256": {**spec["sources_sha256"], forecasts.name: sha256(forecasts)},
    }
    return meta, actor, work, np.asarray(scores)


def contexts(work, scores, controls):
    n = len(work) // 2
    if (
        controls.shape != (n, 2, *SHAPE)
        or controls.dtype != np.float32
        or not np.all(np.abs(controls[..., 0]) <= 1)
        or not np.isin(controls[..., 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid Gym controls")
    rows = []
    for i, ((a, x, r), (b, y, s)) in enumerate(zip(work[::2], work[1::2], strict=True)):
        if key(a)[:-1] != key(b)[:-1] or (key(a)[-1], key(b)[-1]) != ACTIONS:
            raise ValueError("Unexpected lift/cruise order")
        changed = controls[i, 0] != controls[i, 1]
        # Previous line and pace are explicit tactic history, not observations.
        obs_equal = np.array_equal(x[:, :18], y[:, :18]) and np.array_equal(
            x[:, 20:], y[:, 20:]
        )
        engine, model = scores[2 * i] - scores[2 * i + 1]
        rows.append(
            {
                **{k: a[k] for k in ("difficulty", "seed", "engine_seed", "prefix")},
                "same_controls": int(not changed.any()),
                "different_ticks": int(changed.any(axis=1).sum()),
                "different_fields": " ".join(
                    FIELDS[j] for j in np.flatnonzero(changed.any(axis=0))
                ),
                "same_obs90": int(obs_equal),
                "same_rewards": int(np.array_equal(r, s)),
                "lift_minus_cruise_engine_4": round(float(engine), 7),
                "lift_minus_cruise_model_4": round(float(model), 7),
            }
        )
    return rows


def seal(out, meta):
    files = ("controls.npz", "contexts.csv")
    return {**meta, "sha256": {k: sha256(out / k) for k in files}}


def verify(root, out, *, smoke=False):
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable input checks")
    meta, _, work, scores = inputs(root, smoke)
    lock(out / "tested.json", seal(out, meta), False)
    with np.load(out / "controls.npz", allow_pickle=False) as data:
        if data.files != ["controls"]:
            raise ValueError("Unexpected control archive")
        rows = contexts(work, scores, data["controls"])
    if read(out / "contexts.csv") != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("Control comparisons differ from recorded commands")
    same = [r for r in rows if r["same_controls"]]
    print(f"Verified {len(rows)} lift/cruise pairs. Identical commands in {len(same)}.")
    if same:
        gaps = np.array([r["lift_minus_cruise_model_4"] for r in same])
        print(
            "Mean absolute model gap",
            abs(gaps).mean(),
            "favor cruise",
            int((gaps < 0).sum()),
        )
    return rows


def collect(root, out, workers, *, smoke=False):
    if not __debug__ or workers < 1:
        raise ValueError("Enable assertions and select at least one worker")
    if (out / "tested.json").exists():
        return verify(root, out, smoke=smoke)
    meta, actor, work, scores = inputs(root, smoke)
    traces = []
    for trace in isolated(replay, [(actor, w) for w in work], workers):
        traces.append(trace)
        if len(traces) % 48 == 0 or len(traces) == len(work):
            print("Controls", len(traces), "/", len(work), flush=True)
    data = np.stack(traces).reshape(len(work) // 2, 2, *SHAPE)
    rows = contexts(work, scores, data)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        dest = Path(folder)
        np.savez_compressed(dest / "controls.npz", controls=data)
        write(dest / "contexts.csv", rows)
        for name in ("controls.npz", "contexts.csv"):
            (out / name).hardlink_to(dest / name)
    lock(out / "tested.json", seal(out, meta), True)
    return verify(root, out, smoke=smoke)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="Two matched pairs only")
    p.add_argument("--verify", action="store_true", help="Check released files offline")
    a = p.parse_args()
    if a.out is None:
        a.out = (
            a.root
            / ("results" if a.verify and not a.smoke else "runs")
            / ("held-controls-smoke" if a.smoke else "held-controls")
        )
    if a.verify:
        verify(a.root, a.out, smoke=a.smoke)
    else:
        collect(a.root, a.out, a.workers, smoke=a.smoke)


if __name__ == "__main__":
    main()

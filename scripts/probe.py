"""Measure sensitivity to opponent inputs and frozen-policy transfer to two tracks."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.analyze import read, summary, write
from scripts.evaluate import policy
from src.driver import tactical_state
from src.isolation import isolated
from src.policy import forward
from src.race import TRACK, make_race
from src.rollout import evaluate

UNSEEN = ("hacienda", "snowtuxpeak")


class Shadow:
    """Compute an alternative argmax without feeding it back to the vehicle."""

    def __init__(self, actor, seed):
        self.actor = actor
        self.seed = seed
        self.rows = []
        self.tick = 0
        assert not actor.masked

    def act(self, obs):
        a = self.actor
        decide = a.left == 0 and obs["phase"] >= 2
        if decide:
            state = tactical_state(obs, a.prev, a.choice, a.driver, masked=True)
            q = forward(state, a.params)
            closest = min(
                (math.hypot(float(x), float(z)) for x, _, z in obs["karts_position"]),
                default=math.inf,
            )
        cmd = a.act(obs)
        if decide:
            other = int(q.argmax())
            self.rows.append(
                {
                    "seed": self.seed,
                    "tick": self.tick,
                    "closest_m": round(closest, 3),
                    "within_10m": int(closest <= 10.0),
                    "choice": a.choice,
                    "erased_choice": other,
                    "changed": int(other != a.choice),
                    "margin": round(float(a.q.max() - np.partition(a.q, -2)[-2]), 5),
                }
            )
        self.tick += 1
        return cmd


def run(job):
    root, track, method, seed = job
    actor = policy(root, "rule" if method == "rule" else "deployed")(seed)
    if method == "erased":
        actor.masked = True
    if method == "deployed" and track == TRACK:
        actor = Shadow(actor, seed)
    env = make_race(1, track=track)
    try:
        out, events = evaluate(env, seed, actor)
        return (
            dict(
                track=track,
                method=method,
                **out,
                events=json.dumps(events, separators=(",", ":")),
            ),
            getattr(actor, "rows", []),
        )
    finally:
        env.close()


def summarize(root, dest):
    meta = json.loads((root / "checkpoints/manifest.json").read_text())
    ref = {
        int(x["seed"]): x
        for x in read(root / "results/races.csv")
        if x["split"] == "test"
        and x["difficulty"] == "1"
        and x["method"] == meta["deployed"]
    }
    rows = read(dest / "probes.csv")
    log = read(dest / "decisions.csv")
    groups = defaultdict(list)
    for r in rows:
        key = r["track"], r["method"]
        groups[key].append(r)
        assert r["start"] == "4"
    assert len(rows) == len(ref) * 6 and len(groups) == 6
    assert all({int(x["seed"]) for x in g} == set(ref) for g in groups.values())
    # The shadow forward pass must have no impact on the recorded outcomes.
    for x in groups[(TRACK, "deployed")]:
        prev = ref[int(x["seed"])]
        for k in x.keys() - {"track", "method"}:
            assert prev[k] == x[k], (x["seed"], k, prev[k], x[k])
    ticksets = defaultdict(list)
    for r in log:
        ticksets[int(r["seed"])].append(int(r["tick"]))
        assert int(r["changed"]) == (r["choice"] != r["erased_choice"])
    assert set(ticksets) == set(ref)
    for seed, ticks in ticksets.items():
        assert ticks == list(range(ticks[0], int(ref[seed]["steps"]), 3))
    results = [dict(track=k, method=m, **summary(g)) for (k, m), g in groups.items()]
    write(dest / "probe_summary.csv", results)
    for group in ("all", "near", "far"):
        sub = [
            r
            for r in log
            if group == "all" or (r["within_10m"] == "1") == (group == "near")
        ]
        print(
            group,
            "changed",
            sum(int(r["changed"]) for r in sub),
            "/",
            len(sub),
            "actions",
            sorted(Counter(x["choice"] for x in sub).items()),
        )
    for r in results:
        print(r["track"], r["method"], r["finishes"], r["wins"], r["rank"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/diagnostics"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if not a.summarize:
        if any((a.out / f).exists() for f in ("probes.csv", "decisions.csv")):
            raise FileExistsError(
                "Use a new folder, or --summarize to audit existing logs"
            )
        a.out.mkdir(exist_ok=True, parents=True)
        test = json.loads((a.root / "checkpoints/manifest.json").read_text())["test"]
        jobs = [
            (a.root, track, method, seed)
            for track in (TRACK, *UNSEEN)
            for method in ("deployed", "erased" if track == TRACK else "rule")
            for seed in test
        ]
        races, logs = [], []
        for r, obs in isolated(run, jobs, a.workers):
            races.append(r)
            logs.extend(obs)
        write(a.out / "probes.csv", races)
        write(a.out / "decisions.csv", logs)
    summarize(a.root, a.out)

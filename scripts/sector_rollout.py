"""Common race worker for training, selection, and tests on level 2."""

import json

import numpy as np

from src.race import TRACK, make_race
from src.rollout import evaluate
from src.sectors import SectorActor
from src.sprint import SprintActor


def sample(job):
    """Run one fresh engine. The training RNG and the engine RNG are separate."""
    profiles, mode, members, seed, init = job
    if mode == "ai":
        actor = None
    elif mode == "sprint-rule":
        actor = SprintActor()
    elif mode == "specialist":
        actor = SprintActor.team(members)
    else:
        rng = None if init is None else np.random.default_rng([init, seed])
        actor = SectorActor(profiles, members, mode, rng)
    env = make_race(2, ai=actor is None)
    try:
        result, events = evaluate(env, int(seed), actor)
        if env.unwrapped.config.difficulty != 2 or env.unwrapped.current_track != TRACK:
            raise RuntimeError("Wrong race difficulty or track")
        if result["truncated"]:
            result.update(finished=0, rank=5, win=0, finish_s=None)
        decisions = actor.decisions if isinstance(actor, SectorActor) else []
        row = dict(
            difficulty=2,
            **result,
            events=json.dumps(events, separators=(",", ":")),
            options="".join(str(a) for _, a, _ in decisions),
        )
        return row, decisions
    finally:
        env.close()

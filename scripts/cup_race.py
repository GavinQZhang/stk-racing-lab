"""One isolated level-2 race for a verified download or a fixed control.

The parent must call check_agents.prepare before sending a Case to the worker.
The official ZIP entry drives the kart. Its source equivalent observes every
tick through CheckedActor, including countdown and the final partial decision.
"""

import json
import math
from contextlib import closing, nullcontext
from dataclasses import replace

from scripts import check_agents, sector_agent
from src.race import DT, TRACK, make_race, race_seed
from src.rollout import evaluate
from src.sprint import SprintActor

CONTROLS = ("safe", "sprint-rule", "ai")


def run_one(job):
    """Run (root, filename or control, prepared Case or None, wrapper seed)."""
    root, method, case, seed = job
    if not __debug__:
        raise RuntimeError("Run without -O to enforce simulator checks")
    if method in CONTROLS:
        if case is not None:
            raise ValueError("A fixed control cannot take a ZIP")
        loader = nullcontext()
    else:
        if not isinstance(case, check_agents.Case) or case.name != method:
            raise ValueError(f"Missing or mismatched prepared ZIP for {method}")
        # Keep the archive's original study difficulty for _entry validation.
        # Only the seed supplied to the source policy changes for this race.
        case = replace(case, seed=seed)
        loader = check_agents._entry(case)

    ai = method == "ai"
    with loader as entry, closing(make_race(2, ai=ai)) as env:
        if case is not None:
            actor = check_agents.CheckedActor(
                entry, env, check_agents.original(root, case)
            )
        elif method == "safe":
            actor = sector_agent.policy(root, "safe")[2]
        else:
            actor = None if ai else SprintActor()

        stats, events = evaluate(env, seed, actor)
        if case is not None:
            actor.check_reset()
            if actor.steps != stats["steps"]:
                raise ValueError(f"Unchecked control ticks for {method}")
        base = env.unwrapped
        if (
            base.current_track != TRACK
            or base.laps != 1
            or base.num_kart != 4
            or base.kart_ix != 3
            or base.agent.use_ai != ai
            or base.max_paths != 12
            or base.config.difficulty != 2
            or not math.isclose(base.config.step_size, DT, abs_tol=1e-7)
            or stats["start"] != 4
            or stats["seed"] != seed
            or stats["engine_seed"] != race_seed(seed)
        ):
            raise ValueError(f"Unexpected cup conditions for {method} at {seed}")
        if stats["truncated"] or not stats["finished"]:
            stats.update(finished=0, rank=5, win=0, finish_s=None)
        return dict(
            method=method,
            difficulty=2,
            **stats,
            events=json.dumps(events, separators=(",", ":")),
        )

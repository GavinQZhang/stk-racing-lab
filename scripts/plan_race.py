"""Record one scripted race in a fresh engine process for the offline challenge."""

import json

import numpy as np

from src.race import TRACK, make_race
from src.rollout import evaluate
from src.sectors import FEATURES, N_OPTIONS, STAGES, SectorActor

# Equal logits let the normal context actor consume one scripted draw per gate.
_UNIFORM = tuple(
    np.zeros(shape, np.float32)
    for shape in ((64, FEATURES), (64,), (32, 64), (32,), (N_OPTIONS, 32), (N_OPTIONS,))
)


class _Draws:
    def __init__(self, code):
        if (
            not isinstance(code, str)
            or len(code) != len(STAGES)
            or any(d not in "012" for d in code)
        ):
            raise ValueError("Expected eight plan digits in 0, 1, 2")
        self.digits = iter(code)

    def random(self):
        return (int(next(self.digits)) + 0.5) / N_OPTIONS


def _frame(world, kart_ix, obs, action, passes):
    karts = world.karts
    me = karts[kart_ix]
    flags = (
        action["nitro"]
        | (action["drift"] << 1)
        | (action["fire"] << 2)
        | (action["brake"] << 3)
        | (action["rescue"] << 4)
        | ((not me.is_on_road) << 5)
    )
    points = [0.0] * 8
    for kart in karts:
        j = 2 * kart.id
        loc = kart.location
        points[j], points[j + 1] = loc[0], loc[2]
    return (
        world.time,
        me.speed * 3.6,
        me.position,
        obs["distance_down_track"][0],
        obs["energy"][0],
        flags,
        passes,
        *points,
        action["steer"][0],
    )


def sample(job):
    """Return scores, post-step frames, slice boundaries, gate states and geometry."""
    profiles, seed, code = job
    actor = SectorActor(profiles, members=(_UNIFORM,), mode="context", rng=_Draws(code))
    return record(seed, actor, code)


def greedy(job):
    profiles, seed, members = job
    return record(seed, SectorActor(profiles, members=members, mode="context"))


def record(seed, actor, code=None):
    frames = []
    cuts = [0]

    def capture(base, obs, action, actor, audit, step):
        if not frames and (obs["phase"] < 2 or base.world.time <= 0):
            return
        # The crossing observation belongs to the shared prefix. Its decision
        # first affects the next step, recorded here after the command ran.
        while len(cuts) <= len(actor.decisions):
            cuts.append(len(frames))
        frames.append(_frame(base.world, base.kart_ix, obs, action, len(audit.events)))

    env = make_race(2)
    try:
        result, events = evaluate(env, int(seed), actor, callback=capture)
        base = env.unwrapped
        if base.config.difficulty != 2 or base.current_track != TRACK:
            raise RuntimeError("Wrong race difficulty or track")
        if base.num_kart != 4 or result["start"] != 4:
            raise RuntimeError("Expected a fourth-place start in a four-kart race")
        path = base.track
        track = np.column_stack(
            (
                path.path_distance[:, 0],
                path.path_nodes[:, 0, [0, 2]],
                path.path_width[:, 0],
            )
        ).astype(np.float32, copy=False)
    finally:
        env.close()

    if result["truncated"]:
        result.update(finished=0, rank=5, win=0, finish_s=None)
    options = "".join(str(a) for _, a, _ in actor.decisions)
    if code is None:
        code = options
    if not code.startswith(options):
        raise RuntimeError("Executed choices disagree with the plan")
    row = dict(
        plan=code,
        difficulty=2,
        **result,
        events=json.dumps(events, separators=(",", ":")),
        options=options,
    )
    motion = np.asarray(frames, dtype=np.float32).reshape(-1, 16)
    cuts.extend([len(frames)] * (len(STAGES) + 2 - len(cuts)))
    states = np.zeros((len(STAGES), FEATURES), np.float32)
    for i, (x, _, _) in enumerate(actor.decisions):
        states[i] = x
    return row, motion, np.asarray(cuts, np.int32), states, track

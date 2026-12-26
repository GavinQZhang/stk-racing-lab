"""Common simulation and scoring loop for all policies and recordings."""

from .metrics import Audit
from .race import command, reset


def evaluate(env, seed, actor=None, callback=None, substeps=1):
    obs = reset(env, seed)
    b = env.unwrapped
    assert (actor is None) == b.agent.use_ai
    audit = Audit(b)
    if audit.start != b.num_kart:
        raise RuntimeError("Last place start not achieved")
    steps = 0
    while True:
        a = actor.act(obs) if actor is not None else command(gas=0.0)
        for _ in range(substeps):
            obs, r, term, trunc, info = env.step(a)
            steps += 1
            audit.step(b, info, r, a["rescue"])
            if callback:
                callback(b, obs, a, actor, audit, steps)
            if term or trunc:
                return dict(
                    seed=seed,
                    engine_seed=b.config.seed,
                    steps=steps,
                    **audit.result(b, term, trunc),
                ), audit.events

"""Single learner, up to three native opponents. One STK instance per process."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

TRACK = "lighthouse"
DT = 0.1
VALID = tuple(range(8000, 8010))
TEST = tuple(range(9000, 9030))


@lru_cache(maxsize=65536)
def race_seed(seed):
    # full-v0 with an explicit track draws one 16-bit engine seed at reset.
    return int(np.random.RandomState(seed).randint(2**16))


def training_seeds():
    used = set(map(race_seed, VALID + TEST))
    for seed in range(1, 8000):
        inner = race_seed(seed)
        if inner not in used:
            used.add(inner)
            yield seed


def make_race(
    difficulty=1,
    *,
    ai=False,
    karts=4,
    render="none",
    substeps=1,
    size=(1280, 720),
    track=TRACK,
):
    # Optional local data root contains data/, never add desktop libraries to PATH.
    local = Path(__file__).resolve().parents[2] / "SuperTuxKart-1.5-linux-x86_64"
    if (local / "data/supertuxkart.1.5").is_file():
        os.environ.setdefault("SUPERTUXKART_DATADIR", str(local))
    import gymnasium as gym
    import pystk2
    from pystk2_gymnasium import AgentSpec
    from pystk2_gymnasium.envs import STKRaceEnv

    class GridRace(STKRaceEnv):
        def warmup_race(self):
            # Fixed medium-class field. Same grid for every method, including AI.
            for i, kart in enumerate(("gnu", "konqi", "xue")[: self.num_kart - 1]):
                self.config.players[i].kart = kart
            super().warmup_race()

    gfx = pystk2.GraphicsConfig.none()
    if render != "none":
        if not pystk2.has_graphics:
            raise RuntimeError("The installed engine has no graphics support")
        gfx = pystk2.GraphicsConfig.hd()
        gfx.screen_width, gfx.screen_height = size
        gfx.display = render == "window"
    race = GridRace(
        num_kart=karts,
        track=track,
        laps=1,
        difficulty=difficulty,
        max_paths=12,
        use_subprocess=False,
        step_size=DT / substeps,
        num_cameras=0,
        graphics_config=gfx,
        agent=AgentSpec(name="", kart="tux", use_ai=ai, rank_start=karts - 1),
    )
    return gym.wrappers.TimeLimit(race, max_episode_steps=1500 * substeps)


def command(steer=0.0, gas=1.0, brake=False, nitro=False, rescue=False, fire=False):
    return {
        "steer": np.array([steer], dtype=np.float32),
        "acceleration": np.array([gas], dtype=np.float32),
        "brake": int(brake),
        "nitro": int(nitro),
        "drift": 0,
        "fire": int(fire),
        "rescue": int(rescue),
    }


def player(env):
    base = env.unwrapped
    return base.world.karts[base.kart_ix]


def reset(env, seed):
    obs, _ = env.reset(seed=int(seed))
    base = env.unwrapped
    assert base.config.seed == race_seed(seed)
    assert base.kart_ix == base.num_kart - 1
    return obs

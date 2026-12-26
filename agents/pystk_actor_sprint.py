"""Portable greedy categorical policy for the standard STK runner."""

import json
from pathlib import Path

from .sprint import SprintActor, load_members

env_name = "supertuxkart/full-v0"
player_name = "STK Racing Lab - Sprint"


def create_state():
    return {}


def get_actor(module_dir, observation_space, action_space):
    root = Path(module_dir)
    labels = json.loads((root / "members.json").read_text())
    actors = load_members(root / "policy.npz", labels)

    def play(state, obs):
        if "policy" not in state:
            state["policy"] = SprintActor.team(actors)
        return state["policy"].act(obs)

    return play

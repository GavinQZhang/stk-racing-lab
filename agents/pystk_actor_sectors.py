"""Portable greedy sector policy for the standard STK runner."""

import json
from pathlib import Path

from .sectors import SectorActor, load_members, load_profiles

env_name = "supertuxkart/full-v0"
player_name = "STK Racing Lab - Sectors"


def create_state():
    return {}


def get_actor(module_dir, observation_space, action_space):
    root = Path(module_dir)
    info = json.loads((root / "members.json").read_text())
    path = root / "policy.npz"
    profiles = load_profiles(path)
    mode = info["mode"]
    members = () if mode in ("arc", "safe") else load_members(path, info["labels"])

    def play(state, obs):
        if "policy" not in state:
            state["policy"] = SectorActor(profiles, members, mode=mode)
        return state["policy"].act(obs)

    return play

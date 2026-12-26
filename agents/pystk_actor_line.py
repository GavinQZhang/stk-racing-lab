"""Optional Lighthouse profile. The standard agent remains track independent."""

from pathlib import Path

from .line import attach
from .policy import Actor, load_weights

env_name = "supertuxkart/full-v0"
player_name = "STK Racing Lab - Lighthouse"


def create_state():
    return {}


def get_actor(module_dir, observation_space, action_space):
    folder = Path(module_dir)
    weights, masked = load_weights(folder / "policy.npz")

    def play(state, obs):
        if "policy" not in state:
            state["policy"] = attach(Actor(weights, masked), folder / "profile.json")
        return state["policy"].act(obs)

    return play

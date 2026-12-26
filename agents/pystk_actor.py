"""Official pystk2 race ABI. The build script bundles these modules and policy.npz."""

from pathlib import Path

from .policy import Actor, load_weights

env_name = "supertuxkart/full-v0"
player_name = "STK Racing Lab"


def create_state():
    return {}


def get_actor(module_dir, observation_space, action_space):
    weights, masked = load_weights(Path(module_dir) / "policy.npz")

    def play(state, obs):
        if "policy" not in state:
            state["policy"] = Actor(weights, masked)
        return state["policy"].act(obs)

    return play

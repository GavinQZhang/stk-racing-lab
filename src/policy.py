"""Small portable policy. NumPy inference also works without a PyTorch install."""

from pathlib import Path

import numpy as np

from .driver import HOLD, N_ACTIONS, N_FEATURES, Driver, tactical_state


def forward(state, params):
    w1, b1, w2, b2, w3, b3 = params
    h = np.maximum(w1 @ state + b1, 0.0)
    h = np.maximum(w2 @ h + b2, 0.0)
    return w3 @ h + b3


def load_weights(path):
    with np.load(Path(path), allow_pickle=False) as z:
        params = tuple(z[f"arr_{i}"] for i in range(6))
        if any(not np.isfinite(p).all() for p in params):
            raise ValueError("Invalid model parameters")
        if forward(np.zeros(N_FEATURES, np.float32), params).shape != (N_ACTIONS,):
            raise ValueError("Expected 9 tactical Q values")
        return params, bool(z["masked"])


class Actor:
    """One stateful actor per race, shared by evaluation and the standard agent."""

    def __init__(self, params=None, masked=False, method="ddqn", seed=0):
        if method == "ddqn" and params is None:
            raise ValueError("Missing policy weights")
        self.params, self.masked, self.method = params, masked, method
        self.rng = np.random.default_rng(seed)
        self.driver = Driver(simple=method == "pursuit")
        self.prev = self.q = None
        self.choice, self.left = 5, 0

    def act(self, obs):
        if self.left == 0 and obs["phase"] >= 2:
            state = tactical_state(
                obs, self.prev, self.choice, self.driver, self.masked
            )
            if self.method == "random":
                self.choice = int(self.rng.integers(N_ACTIONS))
            elif self.method == "ddqn":
                self.q = forward(state, self.params)
                self.choice = int(self.q.argmax())
            elif self.method not in ("pursuit", "rule"):
                raise ValueError(self.method)
            self.prev = obs
            self.left = HOLD
        self.left = max(0, self.left - 1)
        return self.driver.drive(obs, self.choice)

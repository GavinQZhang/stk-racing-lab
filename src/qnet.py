"""Replay and Double DQN updates. No game or graphics dependencies."""

from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .driver import N_ACTIONS, N_FEATURES


def model():
    return nn.Sequential(
        nn.Linear(N_FEATURES, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, N_ACTIONS),
    )


class Replay:
    def __init__(self, capacity):
        self.size = self.cursor = 0
        self.s = np.empty((capacity, N_FEATURES), np.float32)
        self.a = np.empty(capacity, np.int64)
        self.r = np.empty(capacity, np.float32)
        self.next_s = np.empty_like(self.s)
        self.terminal = np.empty(capacity, np.float32)

        self.discount = np.empty(capacity, np.float32)

    def add(self, s, a, r, next_s, terminal, discount=0.985):
        i = self.cursor
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.next_s[i], self.terminal[i] = next_s, terminal
        self.discount[i] = discount
        self.cursor = (i + 1) % len(self.s)
        self.size = min(self.size + 1, len(self.s))

    def sample(self, rng, batch):
        ids = rng.integers(self.size, size=batch)
        return tuple(
            torch.from_numpy(x[ids])
            for x in (self.s, self.a, self.r, self.next_s, self.terminal, self.discount)
        )


class Returns:
    """A race-local n-step queue. Flush partial windows before any reset."""

    def __init__(self, replay, gamma, n):
        self.replay = replay
        self.gamma = gamma
        self.n = n
        self.queue = deque()

    def push(self, s, a, r, next_s, terminal, cut):
        self.queue.append((s, a, r))
        if len(self.queue) < self.n and not (terminal or cut):
            return
        while self.queue:
            state, action, _ = self.queue[0]
            total = sum(self.gamma**i * x[2] for i, x in enumerate(self.queue))
            self.replay.add(
                state, action, total, next_s, terminal, self.gamma ** len(self.queue)
            )
            self.queue.popleft()
            if not (terminal or cut):
                break


@torch.no_grad()
def double_target(reward, terminal, online_next, target_next, gamma):
    # Online selects the action. Frozen target evaluates that same action.
    best = online_next.argmax(dim=1, keepdim=True)
    bootstrap = target_next.gather(1, best).squeeze(1)
    return reward + gamma * (1.0 - terminal) * bootstrap


class Learner:
    def __init__(self, cfg):
        self.online = model()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optim = torch.optim.Adam(self.online.parameters(), lr=cfg["lr"])
        self.memory = Replay(cfg["capacity"])
        self.updates = 0
        self.cfg = cfg

    def update(self, rng):
        s, a, r, ns, terminal, discount = self.memory.sample(rng, self.cfg["batch"])
        with torch.no_grad():
            y = double_target(r, terminal, self.online(ns), self.target(ns), discount)
        q = self.online(s).gather(1, a[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.online.parameters(), 10.0, error_if_nonfinite=True
        )
        self.optim.step()
        self.updates += 1
        if self.updates % self.cfg["sync"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()

    def arrays(self):
        return tuple(p.detach().numpy() for p in self.online.parameters())

    def save(self, path, masked):
        np.savez(path, *self.arrays(), masked=np.bool_(masked))

"""Symmetric parameter exploration of a whole lap. NumPy is sufficient."""

from __future__ import annotations

import math

import numpy as np

DIM = 44  # Same 20 m spacing for every control point.


def line(latent, cfg):
    """Map standard Gaussian coordinates to smooth, bounded lateral corrections."""
    x = np.asarray(latent, dtype=np.float64)
    if x.shape[-1] != DIM or not np.isfinite(x).all():
        raise ValueError("Expected finite line coordinates")
    h = cfg["neighbor"]
    smooth = x + h * (np.roll(x, 1, axis=-1) + np.roll(x, -1, axis=-1))
    return np.clip(smooth / math.sqrt(1 + 2 * h * h), -cfg["limit"], cfg["limit"])


def checked(residual):
    r = np.asarray(residual)
    if r.shape != (DIM,) or r.dtype != np.float64 or not np.isfinite(r).all():
        raise ValueError("Expected a finite float64 residual in metres")
    return r


def apply(profiles, residual):
    """Both profiles get the same correction, preserving their blend."""
    result = np.array(profiles, dtype=np.float64, copy=True)
    if result.shape != (2, 100):
        raise ValueError("Invalid solo profile shape")
    result[:, 12 : 12 + DIM] += checked(residual) / 1.25
    return result


def load_members(path, labels):
    if not labels:
        raise ValueError("At least one line is required")
    with np.load(path, allow_pickle=False) as z:
        return [checked(z[label]) for label in labels]


def ablate(residual):
    """Diagnostic after selection. Reset four learned knots only."""
    r = checked(residual).copy()
    r[15:19] = 0
    return r


def reward(row, arm):
    value = float(row["win"])
    if arm == "win":
        return value
    if arm != "race":
        raise ValueError("Unknown free-line objective")
    rank = int(row["rank"])
    t = float(row["finish_s"] or 150)
    return (
        value
        + 0.15 * (4 - rank)
        + 0.05 * max(-10, min(6, 36 - t))
        - 0.5 * float(row["offroad"])
    )


class Search:
    """PGPE-style Gaussian mean updates with a fixed exploration schedule.

    An epoch samples paired plans at the same engine seeds. The gradient is
    taken in the latent space before convolution and clipping.
    """

    def __init__(self, arm, init, cfg):
        if arm not in ("win", "race"):
            raise ValueError("Unknown free-line objective")
        self.cfg = cfg
        self.arm = arm
        self.rng = np.random.default_rng([init, 441])
        self.mu = np.zeros(DIM)
        self.m = np.zeros(DIM)
        self.v = np.zeros(DIM)
        self.pending = None
        self.epoch = 0

    def residual(self):
        return line(self.mu, self.cfg)

    def _rate(self, key, epoch):
        fraction = (epoch - 1) / max(self.cfg["epochs"] - 1, 1)
        return (1 - fraction) * self.cfg[key + "_start"] + fraction * self.cfg[
            key + "_end"
        ]

    def ask(self, epoch):
        if (
            self.pending is not None
            or epoch != self.epoch + 1
            or epoch > self.cfg["epochs"]
        ):
            raise ValueError("Expected exactly one draw per sequential epoch")
        self.pending = self.rng.standard_normal((self.cfg["pairs"], DIM))
        delta = self._rate("sigma", epoch) * self.pending
        return line(np.stack((self.mu + delta, self.mu - delta), axis=1), self.cfg)

    def update(self, epoch, rewards):
        cfg = self.cfg
        returns = np.asarray(rewards, dtype=np.float64)
        if self.pending is None or epoch != self.epoch + 1:
            raise ValueError("Update requires a matching draw")
        if returns.shape != (cfg["pairs"], 2) or not np.isfinite(returns).all():
            raise ValueError("Expected one finite return per rollout")
        sigma, lr = self._rate("sigma", epoch), self._rate("lr", epoch)
        grad = ((returns[:, 0] - returns[:, 1])[:, None] * self.pending).mean(0) / (
            2 * sigma
        )
        b1, b2 = cfg["beta1"], cfg["beta2"]
        self.m = b1 * self.m + (1 - b1) * grad
        self.v = b2 * self.v + (1 - b2) * grad**2
        step = (
            lr
            * (self.m / (1 - b1**epoch))
            / (np.sqrt(self.v / (1 - b2**epoch)) + cfg["eps"])
        )
        self.mu += step
        self.pending = None
        self.epoch = epoch
        return {
            "sigma": sigma,
            "lr": lr,
            "grad_norm": float(np.sqrt((grad**2).sum())),
            "update_norm": float(np.sqrt((step**2).sum())),
            "mean_reward": float(returns.mean()),
        }

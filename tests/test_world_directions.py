"""Reference checks for first-action derivatives and probability accounting."""

from itertools import product

import numpy as np
import pytest
import torch

from scripts import world_directions as wd
from scripts.pace_swap import Hybrid, swap
from src.imagination import basis
from src.sprint import DIM


class Sum:
    def __init__(self, coefficient=0.0):
        self.coefficient = coefficient

    def __call__(self, x, d, one_hot, levels):
        a = torch.arange(wd.A, dtype=x.dtype)
        # Vanishes at every legal action with a freely adjustable derivative.
        perturbation = (
            self.coefficient * (2 * one_hot**3 - 3 * one_hot**2 + one_hot) @ a
        )
        score = one_hot @ a
        y = x.clone()
        y[:, 0] = x[:, 0] + score
        return y, d, score + perturbation


def uniform(x):
    return x[:, 0:1] * 0 + torch.zeros((len(x), wd.A))


def values(x):
    return x[:, :1]


def start(n=2):
    x = torch.zeros(n, DIM)
    x[:, 48:] = basis(torch.arange(n).float())
    return x, torch.ones(n)


def cfg(h=4):
    return {"gamma": 0.8, "model": {"horizon": h, "entropy": 0.1, "temperature": 0.85}}


def test_branch_counts_and_mass():
    torch.set_num_threads(1)
    x, levels = start()
    r, v, u, t = wd.enumerate_actions((Sum(), values, uniform, None), x, levels, cfg())
    a = torch.arange(wd.A).float().repeat(len(x), 1)
    torch.testing.assert_close(r, a)
    torch.testing.assert_close(v, 0.8 * a)
    torch.testing.assert_close(u, a + (4 + 0.1 * np.log(9)) * (0.8 + 0.8**2 + 0.8**3))
    torch.testing.assert_close(t, 0.8**4 * (a + 3 * 4))


def test_identical_vertices_and_opposite_surrogate_direction():
    torch.set_num_threads(1)
    x, l = start()
    g = []
    prev = None
    for k in (0, -5):
        n = (Sum(k), values, uniform, None)
        q = wd.enumerate_actions(n, x, l, cfg(1))
        if prev is not None:
            for a, b in zip(q, prev, strict=True):
                torch.testing.assert_close(a, b)
        prev = q
        g.append(wd.st_first(n, x, l, cfg(1), 64, 0)[0].mean(1))
    assert (torch.sum(g[0] * g[1], -1) < 0).all()


def test_exact_matches_softmax_autograd_and_rotations():
    torch.set_num_threads(1)
    torch.manual_seed(20)
    z = torch.randn((6, 9), requires_grad=True)
    p = z.softmax(-1)
    q = torch.randn_like(z)
    y = (p * q).sum()
    (g,) = torch.autograd.grad(y, z)
    torch.testing.assert_close(wd.exact_gradient(p, q), g)
    torch.testing.assert_close(wd.exact_gradient(p, q + 11), g, rtol=1e-5, atol=1e-6)


def test_full_chain_smoke():
    torch.set_num_threads(1)
    x, lev = start(3)
    t = wd.probe((Sum(), values, uniform, uniform), x, lev, cfg(), draws=4)
    t.update(
        real_reward1=t["reward1"],
        real_boot1=t["boot1"],
        full=t["reward1"] + t["boot1"],
        win=np.zeros_like(t["p"]),
    )
    y = wd.derive(t)
    assert all(np.isfinite(r).all() for r in y.values())
    for key in (
        "switch",
        "engine_gain",
        "tail_correction",
        "model_correction",
        "one_step_effect_mae",
    ):
        np.testing.assert_allclose(y[key], 0)


def test_swap_exhaustive_feedback():
    for a, b in product(range(9), repeat=2):
        assert divmod(swap("line8-pace2", a, b), 3) == (b // 3, a % 3)
        assert divmod(swap("line2-pace8", a, b), 3) == (a // 3, b % 3)
        assert divmod(swap("raise-lift8", a, b), 3) == (b // 3, max(1, b % 3))
    with pytest.raises(ValueError):
        swap("bad", 2, 5)
    assert Hybrid("line2-pace8", ()).left == 0


def test_release_probe_does_not_require_training_cache(tmp_path):
    archive = tmp_path / "world-37-008.npz"
    np.savez(archive, q=np.arange(9))
    assert wd.evidence(None, 8, tmp_path, True) == archive

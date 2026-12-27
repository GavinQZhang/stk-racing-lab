"""Independent checks on the parameter-search gradient and fixed controls."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.free_line import DIM, Search, ablate, apply, line, load_members, reward
from src.sectors import load_profiles

CFG = json.loads(Path("configs/free_line.json").read_text())


def test_identical_locations_have_identical_priors():
    x = np.zeros(DIM)
    x[0] = 1
    expected = np.zeros(DIM)
    expected[[43, 0, 1]] = [0.35, 1, 0.35]
    expected /= np.linalg.norm(expected)
    for i in range(DIM):
        np.testing.assert_allclose(line(np.roll(x, i), CFG), np.roll(expected, i))
    assert (line(np.full(DIM, 100), CFG) == 3).all()
    assert (line(np.full(DIM, -100), CFG) == -3).all()


def test_only_lateral_corrections_change():
    p = load_profiles("results/solo.npz")
    old = p.copy()
    x = np.arange(DIM, dtype=float) * 0.05
    modified = apply(p, x)
    diff = modified - p
    np.testing.assert_allclose(diff[:, 12:56] * 1.25, np.stack([x, x]))
    assert not diff[:, :12].any() and not diff[:, 56:].any()
    np.testing.assert_array_equal(old, p)
    a = ablate(x)
    assert not a[15:19].any() and x[15:19].all()
    assert (np.flatnonzero(a != x) == np.arange(15, 19)).all()


def test_antithetic_gradient_and_first_adam_step():
    cfg = dict(CFG, neighbor=0.0, limit=100)
    actor = Search("win", 17, cfg)
    batch = actor.ask(1)
    np.testing.assert_array_equal(batch[:, 0], -batch[:, 1])
    z = batch[:, 0] / cfg["sigma_start"]
    values = np.stack((np.arange(cfg["pairs"]) % 2, np.zeros(cfg["pairs"])), axis=1)
    grad = np.mean(z * values[:, :1], axis=0) / (2 * cfg["sigma_start"])
    stats = actor.update(1, values)
    assert stats["grad_norm"] == pytest.approx(np.linalg.norm(grad))
    np.testing.assert_allclose(
        actor.residual(), cfg["lr_start"] * grad / (np.abs(grad) + cfg["eps"])
    )
    with pytest.raises(ValueError):
        actor.update(1, values)


def test_replay_and_matched_directions():
    cfg = dict(CFG, epochs=4)
    a, b = Search("race", 37, cfg), Search("win", 37, cfg)
    for e in range(1, 5):
        np.testing.assert_array_equal(a.ask(e), b.ask(e))
        with pytest.raises(ValueError):
            b.ask(e)
        scores = np.ones((cfg["pairs"], 2))
        u = a.update(e, scores)
        assert u == b.update(e, scores)
        assert not a.residual().any()
    assert u["sigma"] == cfg["sigma_end"] and u["lr"] == cfg["lr_end"]
    with pytest.raises(ValueError):
        a.ask(5)


def test_terminal_objectives_and_load(tmp_path):
    winner = {"win": "1", "rank": "1", "finish_s": "32", "offroad": "0.05"}
    loss = {"win": 0, "rank": 5, "finish_s": None, "offroad": 0.25}
    assert reward(winner, "win") == 1 and reward(loss, "win") == 0
    assert reward(winner, "race") == pytest.approx(1.625)
    assert reward(loss, "race") == pytest.approx(-0.775)
    path = tmp_path / "lines.npz"
    np.savez(path, correct=np.zeros(DIM), wrong=np.ones(DIM, dtype=np.float32))
    assert not load_members(path, ["correct"])[0].any()
    with pytest.raises(ValueError):
        load_members(path, ["wrong"])

"""Branch rewards, prefix identity and action sensitivity diagnostics."""

from pathlib import Path

import numpy as np

from scripts import branches
from scripts.branches import action_metrics, branch, comparators, interval
from scripts.train_sprint import sample_race
from src.isolation import isolated
from src.race import make_race
from src.sprint import DIM, HIDDEN


def test_fresh_and_archived_analysis_use_their_own_weights(monkeypatch):
    paths = []
    monkeypatch.setattr(branches, "run", lambda args: paths.append(args.bundle))
    monkeypatch.setattr(branches, "compute", lambda *a, bundle: paths.append(bundle))
    branches.main([])
    branches.main(["--analyze", "rebuild"])
    branches.main(["--bundle", "fresh", "--analyze", "rebuild"])
    assert paths == [Path("runs/efficiency-eval"), None, Path("fresh")]


def fixed_action():
    z = np.zeros
    shapes = [(HIDDEN, DIM), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,), (9, HIDDEN), (9,)]
    par = tuple(z(shape, dtype=np.float32) for shape in shapes)
    par[-1][5] = 80.0
    return par


def simulate(task):
    net = fixed_action()
    if task in (5, 6):
        return branch((net, 2, 42, 10, task, 4))
    env = make_race(2)
    try:
        _, trajectory = sample_race(env, net, (2, 42), 17)
        prefix = trajectory[10:14]
        assert all(r[1] == 5 for r in trajectory[:14])
        return np.stack([prefix[0][0], *(r[3] for r in prefix)]), np.array(
            [r[2] for r in prefix], np.float32
        )
    finally:
        env.close()


def test_independent_prefixes_and_training_reward_agreement():
    original, first, second = isolated(simulate, [0, 5, 6], 1)
    assert first[0]["digest"] == second[0]["digest"]
    np.testing.assert_array_equal(first[1][0][0], second[1][0][0])
    for x, y in zip(original, first[1], strict=True):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(first[1][0][-1], second[1][0][-1])


def test_effect_metrics_distinguish_action_blind_and_calibrated():
    y = np.array([[2, 1, 0], [3, 6, 9]], float)
    pred = y + 18
    perfect = action_metrics(y, pred)
    np.testing.assert_allclose(perfect["model_effect_mae"], 0)
    np.testing.assert_allclose(perfect["regret"], 0)
    np.testing.assert_allclose(perfect["advantage_random"], [1, 3])
    blind = action_metrics(y, np.ones_like(y))
    np.testing.assert_allclose(blind["effect_gain"], 0)
    assert interval(np.array([1, 1, 3, 3]), np.array([2, 2, 3, 3])) == [2, 1, 3]


def test_held_controls_use_real_returns_and_lowest_predicted_tie():
    real = np.array([np.arange(9), -np.arange(9)])
    pred = np.zeros_like(real)
    pred[0, [6, 8]] = 3
    result = comparators(real, pred, np.array([7, 0]))
    np.testing.assert_array_equal(result["advantage_fixed5"], [1, 5])
    np.testing.assert_array_equal(result["advantage_actor"], [-1, 0])

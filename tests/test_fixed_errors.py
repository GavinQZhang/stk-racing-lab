"""Synthetic tests for matched rollouts without a simulator or released data."""

import numpy as np
import pytest
import torch

from scripts import fixed_errors as fe
from scripts.world_failure import STEP
from src import imagination
from src.driver import HOLD
from src.sprint import DIM


def race(n, engine, difficulty, *, speed=23.0, tail=1):
    choice = (np.arange(n) + difficulty) % fe.N_ACTIONS
    prev = np.r_[5, choice[:-1]]
    steps = np.zeros(HOLD * (n - 1) + tail, STEP)
    x = np.zeros((n, DIM), np.float32)
    x[:, 0] = np.clip((speed - 23) / 9, -2, 2)
    x[:, 1] = np.arange(n) / 10
    x[:, 18], x[:, 19] = prev // 3 - 1, prev % 3 - 1
    x[:, 48:] = imagination.basis(torch.arange(n).float()).numpy()
    steps["choice"] = np.repeat(choice, HOLD)[: len(steps)]
    steps["speed"] = speed
    row = {"difficulty": difficulty, "engine_seed": engine}
    return row, steps, x, None


def test_windows_match_training_even_for_short_and_partial_races():
    records = [race(7, 99, 2), race(3, 10, 1), race(4, 11, 2), race(5, 8, 1, tail=3)]
    x, a, _, levels, ids = fe.windows(records)
    assert ids.tolist() == [99] * 3 + [8]
    sx = np.concatenate([r[2] for r in records])
    sa = np.concatenate([r[1]["choice"][::HOLD] for r in records])
    stop = np.zeros(len(sx), np.int64)
    stop[np.cumsum([len(r[2]) for r in records]) - 1] = 1
    ns = np.roll(sx, -1, axis=0)
    ns[stop == 1] = np.nan
    batch = (sx, sa, np.zeros(len(sa)), ns, stop, stop, None)
    starts, actions, _, targets, lev = imagination.windows(batch, [2, 1, 2, 1], 4)
    torch.testing.assert_close(x[:, 0], starts)
    torch.testing.assert_close(x[:, 1:], targets)
    torch.testing.assert_close(a, actions.long())
    torch.testing.assert_close(levels, lev)


@pytest.mark.parametrize("wrong", ("speed", "choice", "memory"))
def test_wrong_trace_alignment_is_rejected(wrong):
    rec = race(7, 99, 1)
    if wrong == "memory":
        rec[2][2, 18] = 99
    else:
        rec[1][wrong][0] = 0
    with pytest.raises(ValueError, match="Misaligned"):
        fe.windows([rec])


def test_autoregressive_state_excludes_known_action_and_track_basis():
    class Increment:
        def __call__(self, x, d, onehot, levels):
            y = x.clone()
            y[:, 1] += 0.2
            y[:, 18:20] = 9999
            y[:, 48:] = -9999
            assert onehot.shape == (1, 9)
            assert onehot.argmax().item() == 1 + len(actions)
            actions.append(onehot)
            return y, d, torch.zeros_like(d)

    actions = []
    x, a, speed, lev, _ = fe.windows([race(5, 10, 1)])
    x[:, 1:, 1] = 0
    e = fe.errors(Increment(), x, a, speed, lev)
    assert len(actions) == fe.H
    np.testing.assert_allclose(e[0, :, 0], np.array([0.2, 0.6, 0.8]) / 46)
    np.testing.assert_array_equal(e[0, :, 1:], 0)
    np.testing.assert_array_equal(fe.errors(None, x, a, speed, lev), 0)


def test_raw_forward_velocity_can_fall_below_train_clip():
    x, a, speed, lev, _ = fe.windows([race(5, 10, 1, speed=-1.0)])
    # Hold lateral velocity constant so only raw forward speed can differ.
    x[:, :, 1] = 0.0
    speed[:, 1:] = 0.0

    def persist(x, d, onehot, lev):
        return x, d, None

    scored = fe.errors(persist, x, a, speed, lev)
    hold = fe.errors(None, x, a, speed, lev)
    np.testing.assert_array_equal(scored[:, :, :2], 0)
    np.testing.assert_array_equal(hold[:, :, :2], 0)
    np.testing.assert_array_equal(scored[:, :, 2], 5)
    np.testing.assert_array_equal(hold[:, :, 2], 1)


def test_seed_cluster_intervals_match_direct_paired_window_resampling(monkeypatch):
    monkeypatch.setattr(fe, "DRAWS", 101)
    ids = np.array([13, 9, 9, 13, 9, 9, 9, 9, 9])
    y = np.array([[v, 7.0] for v in range(len(ids))])
    samples = np.random.default_rng(fe.SEED).choice([9, 13], (101, 2))
    simulated = [
        np.concatenate([y[ids == seed] for seed in pair]).mean(axis=0)
        for pair in samples
    ]
    result = fe.intervals(y, ids)
    np.testing.assert_allclose(result[:, 0], y.mean(axis=0))
    np.testing.assert_allclose(
        result[:, 1:], np.quantile(simulated, [0.025, 0.975], axis=0).T
    )
    np.testing.assert_array_equal(result[1], 7)
    with pytest.raises(ValueError):
        fe.intervals(np.full_like(y, np.nan), ids)


def test_paired_zero_and_table_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(fe, "DRAWS", 31)

    def persist(x, d, onehot, lev):
        return x, d, None

    records = [race(6, 10, 1), race(7, 10, 2), race(10, 11, 2)]
    rows = fe.summarize("sampled", 8, records, {2: persist, 7: persist})
    assert len(rows) == 18
    for row in rows:
        assert row["vs_2"] == row["vs_hold"] == row["vs_2_low_95"] == 0.0
        assert row["windows"] == 11 and row["engine_ids"] == 2
    table = tmp_path / "summary.csv"
    fe.write(table, rows)
    fe.checked_table(table, rows)
    with pytest.raises(ValueError):
        fe.checked_table(table, rows[:-1])
    rows[0]["mae"] = 5.0
    with pytest.raises(AssertionError):
        fe.checked_table(table, rows)

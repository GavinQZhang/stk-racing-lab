"""Numerical tests for the harder-opponent transfer experiment."""

import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_sprint import schedule
from scripts.train_transfer import deck, initialize
from src.actor_critic import PPO, categorical, clipped_objective
from src.control_variate import adjusted
from src.sprint import DIM


def cfg():
    return [
        json.loads(Path(f"configs/{name}.json").read_text())
        for name in ("sprint", "transfer")
    ]


def test_model_control_cancels_in_expectation_at_sampling_policy():
    torch.manual_seed(70)
    logits = torch.randn(5, 9, dtype=torch.float64, requires_grad=True)
    p, lp = categorical(logits)
    q = p.detach()
    old = lp.detach()
    values = torch.randn_like(logits)
    c = torch.randn_like(logits)
    base = (p * values).sum()
    corrected = 0
    for k in range(9):
        log_ratio = lp[:, k] - old[:, k]
        ls = adjusted(lp, old, log_ratio, torch.full((5,), k), values[:, k], c, 0.18)
        corrected = corrected + (q[:, k] * ls).sum()
    torch.testing.assert_close(base, corrected)
    gb = torch.autograd.grad(base, logits, retain_graph=True)[0]
    gc = torch.autograd.grad(corrected, logits)[0]
    torch.testing.assert_close(gb, gc, rtol=1e-10, atol=1e-12)


def test_zero_model_estimate_returns_ordinary_ppo_even_after_clipping():
    torch.manual_seed(3)
    lp = torch.randn(5, 9).log_softmax(1)
    old = torch.randn(5, 9).log_softmax(1)
    diff = lp[:, 2] - old[:, 2]
    adv = torch.randn(5)
    actual = adjusted(
        lp, old, diff, torch.full((5,), 2), adv, torch.zeros_like(lp), 0.18
    )
    expected = clipped_objective(diff, adv, 0.18)
    torch.testing.assert_close(actual, expected)


def test_target_seeds_identical_but_disjoint_from_source():
    base, study = cfg()
    source = {s for r in schedule(base, 17, "staged")[:32] for _, s in r}
    stay = deck(base, study, 17, "stay")
    tune = deck(base, study, 17, "tune")
    assert all(d == 1 for r in stay for d, _ in r)
    assert all(d == 2 for r in tune for d, _ in r)
    ss = [s for r in stay for _, s in r]
    assert ss == [s for r in tune for _, s in r]
    assert len(source) == len(ss) == len(set(ss)) == 768
    assert not source.intersection(ss)


def test_transfer_start_exact_first_update_and_lagged_predictions():
    base, study = cfg()
    base["ppo"].update(minibatch=16, epochs_per_batch=2)
    study["control"].update(model_updates=3, minibatch=16)
    torch.set_num_threads(1)
    torch.manual_seed(109)
    origin = PPO(base["ppo"], base["gamma"]).arrays()
    ordinary, assisted = [
        initialize(base, study, 17, arm, origin) for arm in ("tune", "assist")
    ]
    x = torch.randn(72, DIM)
    x[:, 48:] = 0
    x[:, 50] = 3
    a = torch.randint(9, (len(x),))
    lp = ordinary.actor(x).log_softmax(-1).gather(1, a[:, None]).flatten().detach()
    cut = torch.zeros(len(x))
    cut[-1] = 1
    batch = tuple(
        z.numpy() for z in [x, a, torch.randn(len(x)), x + 0.01, cut, cut, lp]
    )
    for learner in (ordinary, assisted):
        torch.manual_seed(26)
        learner.learn(batch, 0.1)
    for l, r in zip(ordinary.arrays(), assisted.arrays(), strict=True):
        np.testing.assert_array_equal(l, r)
    assert assisted.control_rms == 0 and assisted.model_loss > 0
    assert len(assisted.history[0]) == len(x) - 1
    assisted.learn(batch, 0.3)
    assert 0 < assisted.control_rms <= study["control"]["clip"]
    assert all(np.isfinite(p).all() for p in assisted.arrays())

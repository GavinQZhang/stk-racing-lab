"""Checks for algorithm semantics, engine bindings and matched curricula."""

import functools
import json
import operator
from pathlib import Path

import numpy as np
import torch

from scripts.sprint_eval import choose_screen, measure, split_ids, vote_groups
from scripts.train_sprint import schedule
from src.actor_critic import PPO, SAC, clipped_objective, expected_soft_q, gae, network
from src.race import make_race, race_seed, reset
from src.sprint import (
    DIM,
    NO_ATTACHMENT,
    SprintDriver,
    features,
    load_actor,
    load_members,
    probabilities,
    vote,
)


def config():
    return json.loads(Path("configs/sprint.json").read_text())


def test_mixed_and_staged_share_the_exact_same_races():
    mixed = schedule(config(), 17, "mixed")
    staged = schedule(config(), 17, "staged")
    assert sorted(functools.reduce(operator.iadd, mixed, [])) == sorted(
        functools.reduce(operator.iadd, staged, [])
    )
    assert len(set(functools.reduce(operator.iadd, staged, []))) == 4608
    assert all(sum(d == 2 for d, _ in r) == 12 for r in mixed)
    assert all(sum(d == 2 for d, _ in r) == 8 * (i // 48) for i, r in enumerate(staged))
    all_ids = split_ids(Path("."))
    assert [len(lst) for lst in all_ids.values()] == [16, 40, 150, 48]
    keys = {race_seed(s) for lst in all_ids.values() for s in lst}
    assert len(keys) == 254 and not keys.intersection(
        race_seed(s) for _, s in functools.reduce(operator.iadd, mixed, [])
    )


def test_nonterminal_cut_bootstraps_without_crossing_episode_boundaries():
    r = np.array([1.0, 0.0, 5.0, 15.0])
    v = np.array([4.0, 2.0, 3.0, 2.0])
    nv = np.array([2.0, 10.0, 2.0, 30.0])
    # t=1 is truncated. t=3 is terminal. t=2 cannot influence t=1.
    a = gae(
        r, v, nv, np.array([0.0, 0.0, 0.0, 1.0]), [False, True, False, True], 0.5, 0.8
    )
    np.testing.assert_allclose(a, [-0.8, 3.0, 8.2, 13.0])


def test_ppo_clip_and_exact_discrete_sac_target():
    ratio = torch.tensor([2.0, 0.6, 2.0, 0.6])
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    torch.testing.assert_close(
        clipped_objective(ratio.log(), adv, 0.2), torch.tensor([1.2, 0.6, -2.0, -0.8])
    )
    # Two equally probable actions. Per-action critic minima are 1 and 3.
    logits = torch.zeros((1, 2))
    q1 = torch.tensor([[1.0, 9.0]])
    q2 = torch.tensor([[8.0, 3.0]])
    torch.testing.assert_close(
        expected_soft_q(logits, q1, q2, 0.25),
        torch.tensor([2 + 0.25 * np.log(2)], dtype=torch.float32),
    )


def test_actor_export_and_probability_voting(tmp_path):
    torch.manual_seed(3)
    models = [network(9, actor=True) for _ in range(3)]
    arrays = [tuple(x.detach().numpy() for x in m.parameters()) for m in models]
    x = np.random.default_rng(3).normal(size=DIM).astype(np.float32)
    expected = torch.stack([m(torch.from_numpy(x)).softmax(0) for m in models])
    single, all_actors = tmp_path / "one.npz", tmp_path / "many.npz"
    np.savez(single, *arrays[0])
    np.savez(
        all_actors,
        **{f"p{j}.{i}": p for j, a in enumerate(arrays) for i, p in enumerate(a)},
    )
    members = load_members(all_actors, ["p0", "p1", "p2"])
    np.testing.assert_allclose(
        probabilities(x, load_actor(single)), expected[0].detach().numpy(), atol=1e-6
    )
    np.testing.assert_allclose(
        vote(x, members), expected.mean(0).detach().numpy(), atol=1e-6
    )


def test_weights_change_and_training_state_round_trip(tmp_path):
    torch.set_num_threads(1)
    for name, cls in [("ppo", PPO), ("sac", SAC)]:
        torch.manual_seed(7)
        cfg = dict(config()[name], capacity=48, minibatch=12, updates_per_batch=3)
        train = cls(cfg, 0.98)
        before = train.arrays()
        x = torch.randn(36, DIM)
        actions = torch.randint(9, (36,))
        lp = (
            train.actor(x).log_softmax(1).gather(1, actions[:, None]).flatten().detach()
        )
        b = torch.zeros(36)
        b[-1] = 1
        batch = tuple(
            t.numpy() for t in (x, actions, torch.randn(36), x + 0.2, b, b, lp)
        )
        metrics = train.learn(batch, 0.2)
        assert np.isfinite(metrics).all() and train.updates > 0
        assert any(not np.array_equal(a, b) for a, b in zip(before, train.arrays()))
        where = tmp_path / "state.pt"
        torch.save(train.checkpoint(), where)
        restored = cls(cfg, 0.98)
        restored.restore(torch.load(where, weights_only=True))
        assert restored.updates == train.updates
        for a, b in zip(restored.arrays(), train.arrays()):
            np.testing.assert_equal(a, b)
        rng = torch.get_rng_state()
        train.learn(batch, 0.9)
        torch.set_rng_state(rng)
        restored.learn(batch, 0.9)
        for a, b in zip(restored.arrays(), train.arrays()):
            np.testing.assert_equal(a, b)


def test_bound_attachment_constant_and_position_basis():
    import pystk2

    assert pystk2.Attachment.Type.NOTHING.value == NO_ATTACHMENT
    env = make_race(2)
    try:
        obs = reset(env, 42)
        driver = SprintDriver()
        for d in [0.0, 26.0, 440.0, 879.0, 880.0]:
            obs["distance_down_track"] = np.asarray([d], np.float32)
            x = features(obs, None, 5, driver)
            assert x.shape == (DIM,) and x[6] == 0
            np.testing.assert_allclose(x[48:].sum(), 3)
        obs["attachment"] = pystk2.Attachment.Type.PARACHUTE.value
        assert features(obs, None, 5, driver)[6] == 1
    finally:
        env.close()


def test_qualification_order_and_ensemble_membership():
    row = {"finished": 1, "win": 1, "rank": 1, "finish_s": "33.25"}
    assert measure([row]) == [1, 1, -1, -33.25]
    cfg = config()
    rows = [
        dict(method=f"{algo}-{order}-{seed}-{epoch:03d}", **row)
        for seed in cfg["seeds"]
        for algo in ("ppo", "sac")
        for order in ("mixed", "staged")
        for epoch in range(32, 193, 32)
    ]
    chosen = choose_screen(cfg, rows)["chosen"]
    assert len(chosen) == 12 and all(tag.endswith("-032") for tag in chosen.values())
    voters = vote_groups(chosen)
    assert len(voters) == 17 and len(voters["all-vote"]) == 12
    assert len(voters["sac-staged-vote"]) == 3

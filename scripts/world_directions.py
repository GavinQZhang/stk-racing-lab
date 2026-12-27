"""Compare the actor update with nine legal actions on matched engine states.

The first-logit probe holds network weights fixed. It does not reproduce an
Adam update on a shared network. See docs/guarded.md for its scope.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze import write
from scripts.branches import interval, load_model
from scripts.freeze import sha256
from scripts.sprint_eval import load, save_once
from scripts.world_failure import inputs, label
from scripts.world_forks import verify as verify_forks
from scripts.world_replay import save_arrays
from src.actor_critic import network
from src.imagination import position
from src.sprint import N_ACTIONS

EPOCHS = (2, 4, 7, 8, 16, 32)
DRAWS = 512
A = N_ACTIONS


def modules(path, epoch):
    name = label(epoch)
    model = load_model(path, name)
    nets = [network(1), network(A, actor=True), network(A, actor=True)]
    with np.load(path, allow_pickle=False) as z:
        for net, tag in zip(nets, ("critic", "reference", "actor"), strict=True):
            net.load_state_dict(
                {k: torch.from_numpy(z[f"{name}.{tag}.{k}"]) for k in net.state_dict()}
            )
            net.requires_grad_(False).eval()
    return model, *nets


def center(value, p):
    return value - (value * p).sum(-1)[..., None]


def exact_gradient(p, value):
    return p * center(value, p)


def jump(model, x, d, lev):
    choices = torch.eye(A).repeat(len(x), 1)
    return model(
        x.repeat_interleave(A, 0),
        d.repeat_interleave(A),
        choices,
        lev.repeat_interleave(A),
    )


@torch.no_grad()
def enumerate_actions(nets, x, levels, study):
    """Sum the entire 9^H probability tree. Future policy is the reference.

    Conditional on each first action, include entropy from future decisions
    only. At the frozen reference the KL and its local gradient are zero.
    """
    model, critic, ref, _ = nets
    cfg, gamma = study["model"], study["gamma"]
    h = cfg["horizon"]
    n = len(x)
    d = position(x)
    prob = x.new_ones(n)
    total = x.new_zeros((n, A))
    for t in range(h):
        if t:
            lp = ref(x).log_softmax(-1)
            p = lp.exp()
            ent = -(p * lp).sum(-1)
            total += gamma**t * cfg["entropy"] * (ent * prob).reshape(n, A, -1).sum(-1)
            prob = (prob[:, None] * p).flatten()
        x, d, r = jump(model, x, d, levels)
        levels = levels.repeat_interleave(A)
        if not t:
            prob = prob.repeat_interleave(A)
            immediate = r.reshape(n, A)
            boot = gamma * critic(x).reshape(n, A)
        total += gamma**t * (prob * r).reshape(n, A, -1).sum(-1)
    tail = gamma**h * (prob * critic(x).flatten()).reshape(n, A, -1).sum(-1)
    np.testing.assert_allclose(prob.reshape(n, A, -1).sum(-1), 1, atol=2e-6)
    return immediate, boot, total, tail


def st_first(nets, x, levels, study, draws, seed):
    """Straight-through first-logit derivatives using common first-action noise."""
    model, critic, ref, _ = nets
    gamma, cfg = study["gamma"], study["model"]
    h = cfg["horizon"]
    n = len(x)
    rng = torch.Generator().manual_seed(seed)
    x = x.repeat_interleave(draws, 0)
    lev = levels.repeat_interleave(draws)
    d = position(x)
    z = ref(x).detach().requires_grad_(True)
    total = 0
    for t in range(h):
        logits = ref(x) if t else z
        if t:
            lp = logits.log_softmax(-1)
            total = total - gamma**t * cfg["entropy"] * (lp.exp() * lp).sum(-1)
        # Same sampling law and straight-through derivative as gumbel_softmax.
        g = -torch.empty_like(logits).exponential_(generator=rng).log()
        soft = ((logits + g) / cfg["temperature"]).softmax(-1)
        a = F.one_hot(soft.argmax(-1), A).float() - soft.detach() + soft
        x, d, r = model(x, d, a, lev)
        if not t:
            first = r + gamma * critic(x).flatten()
        total = total + gamma**t * r
    tail = gamma**h * critic(x).flatten()

    def grad(t, retain):
        return torch.autograd.grad(t.sum(), z, retain_graph=retain)[0].reshape(
            n, draws, A
        )

    g1 = grad(first, True)
    direct = grad(total, True)
    gtail = grad(tail, False)
    return g1, direct, gtail


def probe(nets, features, levels, study, draws=DRAWS, base_seed=3741):
    """Enumerate reference continuations, and compare two halves of the MC run."""
    out = {}

    def add(key, y):
        out.setdefault(key, []).append(y.detach().numpy())

    if draws < 2 or draws % 2:
        raise ValueError("Use an even number of draws")
    for i in range(0, len(features), 4):
        x, lev = features[i : i + 4], levels[i : i + 4]
        p = nets[2](x).softmax(-1)
        after = nets[3](x).softmax(-1)
        add("p", p)
        add("after", after)
        immediate, boot, direct, tail = enumerate_actions(nets, x, lev, study)
        g1, gd, gt = st_first(nets, x, lev, study, draws, base_seed + i)
        for key, val in (
            ("reward1", immediate),
            ("boot1", boot),
            ("direct4", direct),
            ("boot4", tail),
        ):
            add(key, val)
        for key, g in (
            ("st1", g1),
            ("st4", gd + gt),
            ("st4_direct", gd),
            ("st4_tail", gt),
        ):
            add(key, g.mean(1))
            if key == "st4":
                add("st4_a", g[:, : draws // 2].mean(1))
                add("st4_b", g[:, draws // 2 :].mean(1))
    result = {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}
    for key in ("p", "after"):
        result[key] /= result[key].sum(-1, keepdims=True)
    return result


def dot(a, b):
    return (a * b).sum(-1)


def cosine(a, b):
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(dot(a, b), den, out=np.zeros_like(den), where=den > 1e-12)


def derive(t):
    p = t["p"]
    change = t["after"] - p
    selected = np.eye(A)[t["after"].argmax(-1)] - np.eye(A)[p.argmax(-1)]
    real = t["full"]
    q = t["reward1"] + t["boot1"]
    q4 = t["direct4"] + t["boot4"]
    engine = t["real_reward1"] + t["real_boot1"]
    g1 = exact_gradient(p, q)
    g4 = exact_gradient(p, q4)
    gr = exact_gradient(p, real)
    centered = lambda a: a - a.mean(-1, keepdims=True)
    control = abs(centered(engine))
    err = abs(centered(engine - q))
    command = np.broadcast_to(np.arange(A) % 3 == 0, p.shape)
    lift_grad = exact_gradient(p, command)
    out = {
        "return_tie": (np.ptp(real, axis=1) == 0).astype(float),
        "pace_tie": (real[:, 3] == real[:, 4]).astype(float),
        "probability_lift": dot(p, command),
        "change_lift": dot(change, command),
        "change_lift_greedy": dot(selected, command),
        "switch": np.abs(selected).sum(-1) / 2,
        "one_step_effect_mae": err.mean(-1),
        "unmodeled_effect_mae": control.mean(-1),
        "short_gain": dot(change, q),
        "short_gain_engine": dot(change, engine),
        "model_correction": dot(change, engine - q),
        "tail_correction": dot(change, real - engine),
        "engine_gain": dot(change, real),
        "greedy_gain": dot(selected, real),
        "greedy_win_delta": dot(selected, t["win"]),
        "reward_only_gain": dot(change, t["reward1"]),
        "reward_only_gain_engine": dot(change, t["real_reward1"]),
        "four_step_gain": dot(change, q4),
        "four_step_direct_gain": dot(change, t["direct4"]),
        "four_step_tail_gain": dot(change, t["boot4"]),
        "st4_half_cos": cosine(t["st4_a"], t["st4_b"]),
        "st1_exact_cos": cosine(t["st1"], g1),
        "st4_exact_cos": cosine(t["st4"], g4),
        "st4_exact_opposite": (dot(t["st4"], g4) < 0).astype(float),
        "exact4_real_cos": cosine(g4, gr),
        "st4_real_cos": cosine(t["st4"], gr),
        # Map a local ascent step in logits into probability coordinates first.
        "st4_probability_update_cos": cosine(exact_gradient(p, t["st4"]), change),
        "model4_direct_lift_minus_cruise": t["direct4"][:, 3] - t["direct4"][:, 4],
        "model4_tail_lift_minus_cruise": t["boot4"][:, 3] - t["boot4"][:, 4],
        "engine_lift_minus_cruise": real[:, 3] - real[:, 4],
        "immediate_lift_minus_cruise": t["real_reward1"][:, 3]
        - t["real_reward1"][:, 4],
        "engine1_lift_minus_cruise": engine[:, 3] - engine[:, 4],
        "model1_lift_minus_cruise": q[:, 3] - q[:, 4],
        "model4_lift_minus_cruise": q4[:, 3] - q4[:, 4],
    }
    for name, grad in (
        ("exact1", g1),
        ("st1", t["st1"]),
        ("exact4", g4),
        ("st4", t["st4"]),
        ("st4_direct", t["st4_direct"]),
        ("st4_tail", t["st4_tail"]),
        ("real", gr),
    ):
        out[f"{name}_lift_slope"] = dot(lift_grad, grad)
    np.testing.assert_allclose(
        out["short_gain"] + out["model_correction"] + out["tail_correction"],
        out["engine_gain"],
        atol=1e-12,
    )
    return out


def tensors(snapshot, epoch, x, lev, r, tail, win, study):
    nets = modules(snapshot, epoch)
    x0 = torch.from_numpy(x[::A, 0])
    data = probe(nets, x0, torch.tensor(lev, dtype=torch.float32), study)
    engine_val = nets[1](torch.from_numpy(x[:, 1])).numpy().reshape(-1, A)
    data.update(
        real_reward1=r[:, 0].reshape(-1, A).astype(np.float64),
        real_boot1=study["gamma"] * engine_val.astype(np.float64),
        full=tail,
        win=win,
    )
    return data


def evidence(path, epoch, public, verify):
    dest = public / f"{label(epoch)}.npz"
    if not verify:
        src = path / dest.name
        with np.load(src, allow_pickle=False) as z:
            save_arrays(dest, dict(z))
    return dest


def pooled_buffer(path, public, verify, params):
    filename = "buffer-008.npz"
    if not verify:
        with np.load(path / filename, allow_pickle=False) as z:
            save_arrays(public / filename, dict(z))
    with np.load(public / filename, allow_pickle=False) as z:
        x = z["x"]
        if (
            x.shape != (18000, 92)
            or z["levels"].shape != (len(x),)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Bad state buffer")
    rows = []
    for e in EPOCHS:
        _, _, _, net = modules(public / f"{label(e)}.npz", e)
        if e in params:
            for a, b in zip(params[e], net.parameters(), strict=True):
                np.testing.assert_array_equal(a, b.numpy())
        p = net(torch.from_numpy(x)).softmax(-1).numpy()
        g = p.argmax(1)
        rows.append(
            {
                "epoch": e,
                "states": len(x),
                "lift_mass": float(p[:, ::3].sum(1).mean()),
                "greedy_lift": float((g % 3 == 0).mean()),
                **{f"action_{j}": int((g == j).sum()) for j in range(A)},
            }
        )
    return rows


def run(root, forks, source, actors, snapshots, out, verify=False, deep=False):
    torch.set_num_threads(1)
    study = load(root / "configs/imagination.json")
    if study["model"]["horizon"] != 4:
        raise ValueError("Expected four model decisions")
    origin, _, _, params = inputs(source, actors)
    rows = verify_forks(root, forks, actors or source, source / "screen.csv")
    with np.load(forks / "engine.npz", allow_pickle=False) as z:
        x, r = z["states"], z["rewards"]
    lev = [int(row["difficulty"]) for row in rows[::A]]
    tail, win = [
        np.array([float(row[k]) for row in rows]).reshape(-1, A)
        for k in ("tail_return", "win")
    ]
    ids = np.array([int(row["engine_seed"]) for row in rows[::A]])
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
    paths = {e: evidence(snapshots, e, out, verify) for e in EPOCHS}
    for prev, e in [(7, 8)]:
        old = modules(paths[prev], prev)[3]
        ref = modules(paths[e], e)[2]
        for a, b in zip(old.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    pool = pooled_buffer(snapshots, out, verify, params)
    raw = out / "directions.npz"
    stored = {}
    if verify:
        with np.load(raw, allow_pickle=False) as z:
            stored = dict(z)
    summary = []
    for e, path in paths.items():
        print("Probe", e, flush=True)
        if not verify or deep:
            calc = tensors(path, e, x, lev, r, tail, win, study)
            if verify:
                for key, v in calc.items():
                    np.testing.assert_allclose(
                        stored[f"{e}.{key}"], v, rtol=2e-5, atol=2e-6
                    )
            else:
                stored.update({f"{e}.{k}": v for k, v in calc.items()})
        t = {k.split(".", 1)[1]: v for k, v in stored.items() if k.startswith(f"{e}.")}
        np.testing.assert_array_equal(t["full"], tail)
        np.testing.assert_array_equal(t["win"], win)
        np.testing.assert_array_equal(t["real_reward1"], r[:, 0].reshape(-1, A))
        if any(y.shape != tail.shape or not np.isfinite(y).all() for y in t.values()):
            raise ValueError("Malformed nine-way figures")
        for k in ("p", "after"):
            np.testing.assert_allclose(t[k].sum(1), 1)
        metrics = derive(t)
        for metric, values in metrics.items():
            avg, lo, hi = interval(values, ids)
            summary.append(
                {
                    "epoch": e,
                    "metric": metric,
                    "states": len(values),
                    "clusters": len(set(ids)),
                    "mean": avg,
                    "low": lo,
                    "high": hi,
                }
            )
        for name, estimate in (
            ("exact4", exact_gradient(t["p"], t["direct4"] + t["boot4"])),
            ("st4", t["st4"]),
        ):
            actual = exact_gradient(t["p"], tail)
            valid = (
                np.linalg.norm(estimate, axis=1) * np.linalg.norm(actual, axis=1)
            ) > 1e-12
            if valid.any():
                values = metrics[name + "_real_cos"][valid]
                avg, lo, hi = interval(values, ids[valid])
                summary.append(
                    {
                        "epoch": e,
                        "metric": name + "_real_cos_defined",
                        "states": len(values),
                        "clusters": len(set(ids[valid])),
                        "mean": avg,
                        "low": lo,
                        "high": hi,
                    }
                )
    if not verify:
        save_arrays(raw, stored)
        write(out / "directions.csv", summary)
        write(out / "buffer.csv", pool)
    from scripts.analyze import read

    for name, records in [("directions.csv", summary), ("buffer.csv", pool)]:
        csv = read(out / name)
        for a, b in zip(csv, records, strict=True):
            if a.keys() != b.keys():
                raise ValueError("Different columns")
            for key, v in b.items():
                if isinstance(v, float):
                    np.testing.assert_allclose(float(a[key]), v, rtol=1e-6, atol=2e-7)
                elif str(v) != a[key]:
                    raise ValueError("Different metrics")
    contract = {
        "epochs": list(EPOCHS),
        "per_state_draws": DRAWS,
        "screen": origin,
        "engine_sha256": sha256(forks / "engine.npz"),
        "prefixes_sha256": sha256(forks / "prefixes.csv"),
        "study": study,
        "sha256": {
            f.name: sha256(f)
            for f in [
                *paths.values(),
                raw,
                out / "buffer-008.npz",
                out / "directions.csv",
                out / "buffer.csv",
            ]
        },
    }
    manifest = out / "probe.json"
    if not verify:
        save_once(manifest, contract)
    if load(manifest) != contract:
        raise ValueError("Mismatched direction study inputs")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--forks", type=Path, default=Path("runs/world-forks"))
    cli.add_argument("--source", type=Path, default=Path("results/efficiency"))
    cli.add_argument("--actors", type=Path)
    cli.add_argument(
        "--snapshots", type=Path, default=Path("runs/world-replay/world-37/snapshots")
    )
    cli.add_argument("--out", type=Path, default=Path("runs/world-directions"))
    cli.add_argument("--verify", action="store_true")
    cli.add_argument(
        "--deep",
        action="store_true",
        help="Recompute all gradients and neural predictions",
    )
    a = cli.parse_args()
    run(a.root, a.forks, a.source, a.actors, a.snapshots, a.out, a.verify, a.deep)

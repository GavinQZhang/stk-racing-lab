"""Post hoc follow-through of the four-decision probe, conditional on one actor.

The unit is a matched context with nine branches. Branches are not independent
races. Pointwise percentile intervals resample engine identities, retaining all
prefixes, levels and actions together. The model breaks ties by lowest action
index as in scripts.branches. For the retrospective measured maximum we average
over every exact tie without using later outcomes to break it. All gains favor
the selected action when positive, so rank uses reference minus selected rank.
"""

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from scripts import branches
from scripts.analyze import read
from scripts.freeze import sha256
from scripts.sprint_eval import load
from src.race import race_seed

KEYS = ("difficulty", "seed", "engine_seed", "prefix", "greedy")
METRICS = ("return_4", "tail_return", "win", "rank")
PAIRS = (
    ("model", "uniform"),
    ("measured_top", "uniform"),
    ("fixed5", "uniform"),
    ("actor", "uniform"),
    ("model", "fixed5"),
    ("model", "actor"),
)


def forecasts(root, rows):
    """Repeat the original prediction batch before any decimal rounding."""
    source = root / "results/branches"
    spec = load(source / "selection.json")
    if sha256(source / "dynamics.npz") != spec["dynamics_sha256"]:
        raise ValueError("Changed dynamics weights")
    inputs = read(source / "prefixes.csv")
    published = read(source / "forecasts.csv")
    for r, p, f in zip(rows, inputs, published, strict=True):
        if r["digest"] != p["digest"] or any(
            int(r[k]) != int(p[k]) or int(p[k]) != int(f[k]) for k in (*KEYS, "action")
        ):
            raise ValueError("Intervention order or starting context changed")
    with np.load(source / "engine.npz", allow_pickle=False) as data:
        initial, rewards = data["states"][:, 0], data["rewards"]
    model = branches.load_model(source / "dynamics.npz", spec["actor"])
    _, predicted = branches.predict(
        model,
        initial,
        [int(r["action"]) for r in rows],
        [int(r["difficulty"]) for r in rows],
        4,
    )
    discounts = load(root / "configs/imagination.json")["gamma"] ** np.arange(4)
    target = np.cumsum(rewards * discounts, axis=1)[:, -1]
    scores = np.cumsum(predicted * discounts, axis=1)[:, -1]
    if not np.array_equal(target, [float(r["return_4"]) for r in rows]):
        raise ValueError("Four-decision rewards differ from the original probe")
    for key, values in (("engine_4", target), ("model_4", scores)):
        if [round(float(v), 7) for v in values] != [float(r[key]) for r in published]:
            raise ValueError(f"Changed short-horizon scores for {key}")
    return scores.reshape(-1, 9)


def rates(engines, behind, reversal, finishes):
    """Report overall frequencies and nested counts with explicit denominators."""
    identities, ix = np.unique(engines, return_inverse=True)
    n = len(identities)
    draws = np.random.default_rng(3112).integers(n, size=(10000, n))
    finish = {k: finishes == k for k in ("lift_only", "cruise_only", "both", "neither")}
    for group, include, outcomes in (
        (
            "all",
            np.ones(len(ix), bool),
            {"behind": behind, "reversal": reversal, **finish},
        ),
        ("behind", behind, {"reversal": reversal, **finish}),
        ("reversal", reversal, finish),
    ):
        eligible = np.bincount(ix[include], minlength=n)
        support = np.count_nonzero(eligible)
        denominator = int(eligible.sum())
        sizes = eligible[draws].sum(axis=1)
        valid = sizes > 0
        for event, indicator in outcomes.items():
            counts = np.bincount(ix[include & indicator], minlength=n)
            count = int(counts.sum())
            low = high = ""
            if support >= 2:
                boot = counts[draws].sum(axis=1)[valid] / sizes[valid]
                low, high = np.quantile(boot, [0.025, 0.975]).round(7)
            yield {
                "group": group,
                "event": event,
                "contexts": len(ix),
                "denominator": denominator,
                "count": count,
                "rate": round(count / denominator, 7) if denominator else "",
                "engines": n,
                "eligible_engines": support,
                "valid_draws": int(valid.sum()),
                "low_95": low,
                "high_95": high,
            }


def gains(engines, scores, mask):
    for a, b in PAIRS:
        for j, metric in enumerate(METRICS):
            av, bv = scores[a][mask, j], scores[b][mask, j]
            delta = bv - av if metric == "rank" else av - bv
            point, lo, hi = branches.interval(delta, engines)
            yield {
                "method": a,
                "reference": b,
                "metric": metric,
                "contexts": len(av),
                "engines": len(np.unique(engines)),
                "mean": round(float(av.mean()), 7),
                "reference_mean": round(float(bv.mean()), 7),
                "gain": point,
                "low_95": lo,
                "high_95": hi,
            }


def tables(rows, predicted):
    """Compute all outcomes from the same complete, ordered nine-action grid."""
    n = len(rows) // 9
    if (
        not n
        or len(rows) != 9 * n
        or predicted.shape != (n, 9)
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("Expected nine finite forecasts per context")
    ids = [{k: int(r[k]) for k in KEYS} for r in rows[::9]]
    for i, r in enumerate(rows):
        if int(r["action"]) != i % 9 or any(int(r[k]) != ids[i // 9][k] for k in KEYS):
            raise ValueError("Mismatched action or context")
    engines, levels, actor = (
        np.array([b[k] for b in ids]) for k in ("engine_seed", "difficulty", "greedy")
    )
    contexts = {(b["difficulty"], b["engine_seed"], b["prefix"]) for b in ids}
    seeds, prefixes = ({b[k] for b in ids} for k in ("seed", "prefix"))
    if (
        len(contexts) != n
        or n != 2 * len(seeds) * len(prefixes)
        or any(b["engine_seed"] != race_seed(b["seed"]) for b in ids)
        or set(levels) != {1, 2}
        or not ((0 <= actor) & (actor < 9)).all()
    ):
        raise ValueError("Expected a complete grid of actor, engine, level and prefix")
    outcomes = np.array([[float(r[k]) for k in METRICS] for r in rows]).reshape(
        n, 9, -1
    )
    short, _, win, rank = outcomes.transpose(2, 0, 1)
    if (
        not np.isfinite(outcomes).all()
        or not np.isin(rank, [1, 2, 3, 4]).all()
        or not np.array_equal(win, rank == 1)
    ):
        raise ValueError("Invalid race outcome")
    best = short == short.max(1, keepdims=True)
    model = predicted.argmax(1)
    rounded = np.array([[round(float(v), 7) for v in row] for row in predicted]).argmax(
        1
    )
    scores = {
        "model": outcomes[np.arange(n), model],
        "actor": outcomes[np.arange(n), actor],
        "fixed5": outcomes[:, 5],
        "uniform": outcomes.mean(1),
        "measured_top": (outcomes * best[:, :, None]).sum(1)
        / best.sum(1, keepdims=True),
    }
    # Compare lift with cruise on the same center offset. Use strict thresholds.
    progress = np.array(
        [[float(r[k]) for k in ("metres_4", "metres_10")] for r in rows]
    ).reshape(n, 9, 2)
    if not np.isfinite(progress).all():
        raise ValueError("Nonfinite track progress")
    gap4, gap10 = (progress[:, 3] - progress[:, 4]).T
    difference = short[:, 3] - short[:, 4]
    behind = (difference < -1e-6) & (gap4 < -0.5)
    reversal = behind & (gap10 > 0.5)
    finishes = np.array(["neither", "lift_only", "cruise_only", "both"])[
        (win[:, 3] + 2 * win[:, 4]).astype(int)
    ]
    context_rows = [
        {
            **ids[i],
            "model": int(model[i]),
            "rounded_model": int(rounded[i]),
            "model_top_count": int((predicted[i] == predicted[i, model[i]]).sum()),
            "measured_top": " ".join(map(str, np.flatnonzero(best[i]))),
            "measured_top_count": int(best[i].sum()),
            "lift_minus_cruise_return_4": difference[i],
            "gap_4_m": gap4[i],
            "gap_10_m": gap10[i],
            "behind": int(behind[i]),
            "reversal": int(reversal[i]),
            "finish": finishes[i],
        }
        for i in range(n)
    ]
    result = {"contexts": context_rows, "reversal": [], "gains": []}
    for level in ("pooled", 1, 2):
        mask = np.ones(n, bool) if level == "pooled" else levels == level
        for row in rates(engines[mask], behind[mask], reversal[mask], finishes[mask]):
            result["reversal"].append({"difficulty": level, **row})
        for row in gains(engines[mask], scores, mask):
            result["gains"].append({"difficulty": level, **row})
    return result


def check_controls(root, rows):
    """Reproduce the published aggregate from the original 1.2 s experiment."""
    src = root / "results/branches"
    prior = {
        r["metric"]: r
        for file in ("summary.csv", "comparators.csv")
        for r in read(src / file)
        if int(r["step"]) == 4
    }
    for r in rows:
        if (r["difficulty"], r["method"], r["metric"]) != (
            "pooled",
            "model",
            "return_4",
        ):
            continue
        name = r["reference"] if r["reference"] != "uniform" else "random"
        original = prior["advantage_" + name]
        if r["contexts"] != int(original["states"]) or [
            r[k] for k in ("gain", "low_95", "high_95")
        ] != [float(original[k]) for k in ("estimate", "low", "high")]:
            raise ValueError(f"Changed short-horizon comparison against {name}")


def report(root, out, *, verify_only=False):
    from scripts import held_finish

    rows = held_finish.verify(root, out)
    result = tables(rows, forecasts(root, rows))
    check_controls(root, result["gains"])
    for name, records in result.items():
        path = out / f"{name}.csv"
        buf = StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        content = buf.getvalue().encode()
        if verify_only:
            if path.read_bytes() != content:
                raise ValueError(f"Stale held-action summary {path.name}")
        else:
            path.write_bytes(content)
    return result


def verify(root, out):
    return report(root, out, verify_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.out or args.root / (
        "results/held-finish" if args.verify else "runs/held-finish"
    )
    stats = report(args.root, folder, verify_only=args.verify)
    changes = sum(r["model"] != r["rounded_model"] for r in stats["contexts"])
    print("Post hoc matched contexts. Model picks changed by CSV rounding:", changes)
    for entry in stats["reversal"]:
        if entry["event"] == "reversal" and entry["group"] == "all":
            print(entry)

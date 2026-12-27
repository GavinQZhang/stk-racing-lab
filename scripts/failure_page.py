"""Build a static paired-race explainer from the archived diagnostic runs."""

import argparse
import json
import math
from pathlib import Path

from scripts.analyze import read
from scripts.world_failure import EPOCHS, inputs
from src.race import race_seed


def key(r):
    return int(r["difficulty"]), int(r["seed"])


def ordered(keys, group):
    by_key = {key(r): r for r in group}
    if len(by_key) != len(group) or set(by_key) != set(keys):
        raise ValueError("Each scenario must appear once per group")
    values = []
    for k in keys:
        r = by_key[k]
        if race_seed(k[1]) != int(r["engine_seed"]):
            raise ValueError("Wrong engine seed")
        t = float(r["finish_s"]) if r["finish_s"] else None
        rank = int(r["rank"]) if t is not None else 5
        if int(r["win"]) != (rank == 1) or (t is not None) != (int(r["finished"]) == 1):
            raise ValueError("Invalid result")
        values.append([rank, t, int(r["passes"])])
    return values


def data(root):
    studies = root / "results"
    source = studies / "diagnostic-source"
    if not source.exists():
        source = studies / "efficiency"
    failure = studies / "world-failure"
    _, keys, screen, _ = inputs(source, None)
    swaps = {
        f"{e}{e}": ordered(keys, [screen[e, d, s] for d, s in keys]) for e in (2, 8)
    }
    hybrid = read(studies / "pace-swap/hybrids.csv")
    for name in ("28", "82"):
        m = f"line{name[0]}-pace{name[1]}"
        swaps[name] = ordered(keys, [r for r in hybrid if r["method"] == m])
    phys = read(studies / "pace-factors/races.csv")
    masks = [ordered(keys, [r for r in phys if int(r["mask"]) == i]) for i in range(8)]
    if masks[0] != swaps["88"]:
        raise ValueError("Intervention control changed")
    logs = {
        int(r["epoch"]): r
        for r in read(source / "updates.csv")
        if r["run"] == "world-37"
    }
    stats = {
        (r["mode"], int(r["epoch"])): r
        for r in read(failure / "summary.csv")
        if r["difficulty"] == "both"
    }
    fixed = [
        r
        for r in read(studies / "fixed-errors/errors.csv")
        if (r["mode"], r["panel_epoch"], r["step"], r["metric"])
        == ("greedy", "2", "3", "local46")
    ]
    trend = []
    for e in EPOCHS:
        row = stats["greedy", e]
        if int(row["wins"]) != sum(int(screen[e, d, s]["win"]) for d, s in keys):
            raise ValueError("Greedy trace does not match screen")
        (matched,) = [float(r["mae"]) for r in fixed if int(r["model_epoch"]) == e]
        trend.append(
            [
                e,
                int(row["wins"]),
                float(row["finish_s"]),
                float(logs[e + 1]["state_mae_3"]),
                float(row["lift"]),
                float(row["gas"]),
                matched,
            ]
        )
    sampled = []
    for e in (2, 8):
        row = stats["sampled", e]
        sampled.append([e, int(row["wins"]), float(row["finish_s"])])
    cases = {
        int(r["epoch"]): r
        for r in read(failure / "counterfactual.csv")
        if r["segment"] == "all"
    }
    c, d = cases[2], cases[8]
    assert int(c["decisions"]) == int(d["decisions"])
    return {
        "episodes": [[level, s, race_seed(s)] for level, s in keys],
        "swaps": swaps,
        "masks": masks,
        "trend": trend,
        "sampled": sampled,
        "common": {
            "n": int(c["decisions"]),
            "gasRemoved": int(d["gas_removed"]),
            "gasAdded": int(d["gas_added"]),
            "pLift2": float(c["p_lift"]),
            "pLift8": float(d["p_lift"]),
            "greedyLift2": float(c["lift"]),
            "greedyLift8": float(d["lift"]),
        },
    }


def gap_data(path):
    """Only fixed-action point estimates and their paired uncertainty are embedded."""
    rows = {str(epoch): {} for epoch in (2, 4, 7, 8, 16, 32)}
    terms = {
        "tree",
        "fixed_predicted",
        "fixed_observed",
        "complete",
        "continuation_and_entropy",
        "reward_correction",
        "state_correction",
        "tail_correction",
        "state_road",
    }
    for row in read(path):
        if row["target"] != "middle_lift_minus_cruise":
            continue
        name, term = row["epoch"], row["term"]
        if (
            name not in rows
            or term in rows[name]
            or (int(row["states"]), int(row["clusters"])) != (192, 12)
        ):
            raise ValueError("Unexpected matched-action panel")
        values = [float(row[k]) for k in ("mean", "low", "high")]
        if not all(map(math.isfinite, values)) or values[1] > values[2]:
            raise ValueError("Invalid matched-action estimate")
        rows[name][term] = values
    for panel in rows.values():
        if not terms.issubset(panel):
            raise ValueError("Incomplete matched-action panel")
        x = {k: v[0] for k, v in panel.items()}
        if (
            max(
                abs(x["tree"] + x["continuation_and_entropy"] - x["fixed_predicted"]),
                abs(
                    x["fixed_predicted"]
                    + x["reward_correction"]
                    + x["state_correction"]
                    - x["fixed_observed"]
                ),
                abs(x["fixed_observed"] + x["tail_correction"] - x["complete"]),
            )
            > 3e-7
        ):
            raise ValueError("Return corrections do not add up")
    return rows


def build(root, dest):
    payload = data(root)
    page = (root / "docs/failure.template.html").read_text()
    if not (root / "results/branches/summary.csv").is_file():
        page = page.replace(
            'href="lab.html" data-t="世界模型实验|Model lab"',
            'href="compare.html" data-t="比赛数据|Race data"',
        )
    if not (root / "results/challenge/plans.csv").is_file():
        page = page.replace(
            '<a data-local href="challenge.html" data-t="赛道挑战|Race challenge"></a>',
            "",
        )
    fragment = ""
    path = root / "results/return-gap/returns.csv"
    if path.is_file():
        fragment = (root / "docs/gap.template.html").read_text()
        assert fragment.count("__GAP_DATA__") == 1
        fragment = fragment.replace(
            "__GAP_DATA__",
            json.dumps(gap_data(path), allow_nan=False, separators=(",", ":")),
        )
    assert page.count("__GAP_PANEL__") == 1
    page = page.replace("__GAP_PANEL__", fragment)
    assert page.count("__FAILURE_DATA__") == 1
    dest.write_text(
        page.replace(
            "__FAILURE_DATA__",
            json.dumps(payload, allow_nan=False, separators=(",", ":")),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--dest", type=Path, default=Path("failure.html"))
    a = p.parse_args()
    build(a.root, a.dest)

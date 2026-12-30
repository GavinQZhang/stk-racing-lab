"""Build the offline sector replay from a reserved recording and frozen test tables."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from scripts.replay import challenge_ready
from src.race import race_seed
from src.sectors import GATE_NAMES, N_OPTIONS, OPTION_NAMES, STAGES

GATES_ZH = (
    "首组道具箱",
    "氮气弯",
    "左弯弯心",
    "回头弯",
    "双氮气瓶",
    "出弯加速",
    "连续弯",
    "末段发卡弯",
)
OPTIONS_ZH = (
    ("贴弯心", "收紧入弯", "外线入弯"),
    ("沿原弧线", "取内侧氮气瓶", "走外线"),
    ("沿原弧线", "取左侧氮气瓶", "外线出弯"),
    ("沿原弧线", "延迟漂移", "推迟转向"),
    ("依道具调整", "坚持右线", "穿过中间"),
    ("提前进攻", "延迟漂移", "保留氮气"),
    ("沿原弧线", "提早左转", "保持右侧"),
    ("切入内线", "取消漂移", "推迟切弯"),
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, strict=True))


def decisions(meta):
    """Only show the last committed distribution, never a new score between gates."""
    if len(meta["decisions"]) != len(STAGES):
        raise ValueError("Expected one decision at each gate")
    gates = []
    for i, d in enumerate(meta["decisions"]):
        p = d["p"]
        if not (
            len(p) == N_OPTIONS
            and all(0 <= v <= 1 for v in p)
            and math.isclose(sum(p), 1, abs_tol=1e-6)
            and p.index(max(p)) == d["option"]
        ):
            raise ValueError(f"Invalid greedy decision at gate {i + 1}")
        gates.append(
            {
                "metres": STAGES[i],
                "name": (GATES_ZH[i], GATE_NAMES[i]),
                "labels": list(zip(OPTIONS_ZH[i], OPTION_NAMES[i], strict=True)),
                "option": d["option"],
                "p": p,
            }
        )
    if meta["options"] != "".join(str(g["option"]) for g in gates):
        raise ValueError("Decision sequence differs from recording metadata")
    return gates


def recording(rows, meta):
    """The MP4 includes the grid countdown. Use frame indices to seek, never race time."""
    if not (
        meta["steps"] == len(rows)
        and rows
        and meta["fps"] == 30
        and meta["start"] == 4
        and meta["difficulty"] == 2
        and meta["finished"]
        and 0 < meta["finish_s"] < math.inf
        and meta["rank"] == int(rows[-1]["rank"])
        and meta["action_scores"] == "probabilities"
        and race_seed(meta["seed"]) == meta["engine_seed"]
    ):
        raise ValueError("Expected a complete level 2 sector recording")

    gates = decisions(meta)
    frames = []
    previous = 0
    for i, row in enumerate(rows):
        gate = int(row["gate"])
        t = float(row["t"])
        rank = int(row["rank"])
        count = int(row["passes"])
        if not (
            int(row["frame"]) == i
            and row["mode"] == meta["mode"]
            and rank in range(1, 5)
            and gate in (previous, previous + 1)
            and gate <= len(gates)
            and (not i or t >= frames[-1][0])
        ):
            raise ValueError(f"Unexpected telemetry at frame {i}")
        if gate != previous:
            # The actor reads the preceding observation and then steps the engine.
            if not i or float(rows[i - 1]["distance_down_track"]) < STAGES[previous]:
                raise ValueError(f"Decision before gate {gate}")
            gates[previous]["frame"] = i
            previous = gate
        option = gates[gate - 1]["option"] if gate else -1
        p = gates[gate - 1]["p"] if gate else [0.0] * N_OPTIONS
        if int(row["option"]) != option or any(
            not math.isclose(float(row[f"p{k}"]), v, abs_tol=1e-7)
            for k, v in enumerate(p)
        ):
            raise ValueError(f"Policy telemetry mismatch at frame {i}")

        # Kart 3 starts in P4. X and Z are for display only, after control.
        positions = [[float(row[f"x{k}"]), float(row[f"z{k}"])] for k in range(4)]
        frames.append([t, rank, count, float(row["v"]), gate, positions])

    if previous != len(gates) or meta["passes"] != len(meta["events"]):
        raise ValueError("Incomplete gate or pass trace")
    events = []
    for event in meta["events"]:
        points = []
        for field in ("ahead_s", "confirmed_s"):
            sec = event[field]
            index = min(range(len(frames)), key=lambda i: abs(frames[i][0] - sec))
            if abs(frames[index][0] - sec) > 0.0006:
                raise ValueError("Pass time is missing from the recording")
            points.append(index)
        if (
            event["rival"] not in range(3)
            or event["confirmed_s"] - event["ahead_s"] < 0.999
        ):
            raise ValueError("Invalid pass event")
        events.append(
            {"rival": event["rival"], "ahead": points[0], "confirmed": points[1]}
        )
    if len({e["rival"] for e in events}) != len(events) or any(
        frame[2] != sum(e["confirmed"] <= i for e in events)
        for i, frame in enumerate(frames)
    ):
        raise ValueError("Pass confirmations disagree with the HUD")

    fields = ("seed", "engine_seed", "method", "fps", "rank", "finish_s")
    return dict(
        **{k: meta[k] for k in fields}, gates=gates, events=events, frames=frames
    )


def evidence(frozen, meta, summary, paired):
    """Display qualification selections even when another policy wins more test races."""
    first = frozen["winners"]["context"]
    second = frozen["winners"]["static"]
    split = frozen["split"]
    n = len(split["test"])
    seeds = split["test"] + split["camera"]
    if (
        meta["method"] != first
        or meta["mode"] != "context"
        or meta["seed"] not in split["camera"]
        or not n
        or len(set(map(race_seed, seeds))) != len(seeds)
    ):
        raise ValueError("Expected the context qualifier on a separate camera seed")

    methods = (first, "safe", second, "ai")
    scores = {}
    for name in methods:
        (score,) = (s for s in summary if s["method"] == name)
        wins = int(score["wins"])
        if not (
            int(score["difficulty"]) == 2
            and int(score["n"]) == int(score["paired_seeds"]) == n
            and 0 <= wins <= n
            and math.isclose(wins / n, float(score["win"]), abs_tol=1e-6)
        ):
            raise ValueError(f"Inconsistent test summary for {name}")
        scores[name] = {"method": name, "wins": wins}

    for name, role in zip(
        methods[1:], ("primary", "secondary", "exploratory"), strict=True
    ):
        (pair,) = (
            p
            for p in paired
            if p["a"] == first and p["b"] == name and p["metric"] == "win"
        )
        difference = float(pair["difference"])
        delta = (scores[first]["wins"] - scores[name]["wins"]) / n
        low, high = float(pair["low_95"]), float(pair["high_95"])
        if not (
            pair["role"] == role
            and int(pair["seed_pairs"]) == n
            and math.isclose(delta, difference, abs_tol=1e-6)
            and -1 <= low <= high <= 1
        ):
            raise ValueError(f"Inconsistent paired comparison with {name}")
        scores[name].update(difference=difference, low=low, high=high)
    return {"seeds": n, "camera": len(split["camera"]), "scores": list(scores.values())}


def render(root: Path, dest: Path, data):
    template = (root / "docs/sectors.template.html").read_text(encoding="utf-8")
    challenge = ""
    if challenge_ready(root):
        challenge = (
            '<a data-local href="__BASE__challenge.html" data-t="自己选路线|Play"></a>'
        )
    template = template.replace("__CHALLENGE_LINK__", challenge)
    if template.count("__DATA__") != 1:
        raise ValueError("Expected one sector replay payload")
    prefix = os.path.relpath(root, dest.parent)
    prefix = "" if prefix == "." else html.escape(quote(Path(prefix).as_posix())) + "/"
    packed = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    page = template.replace("__BASE__", prefix).replace(
        "__DATA__", packed.replace("<", "\\u003c")
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf-8")


def build(root: Path, dest: Path):
    folder = root / "results/sectors"
    frozen = json.loads((folder / "frozen.json").read_text())
    meta = json.loads((root / "media/sectors.json").read_text())
    data = recording(read_csv(root / "media/sectors.csv"), meta)
    data["test"] = evidence(
        frozen, meta, read_csv(folder / "summary.csv"), read_csv(folder / "paired.csv")
    )
    render(root, dest, data)
    print("Sector replay", meta["method"], "seed", meta["seed"], dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("sectors.html"))
    args = parser.parse_args()
    build(args.root, args.dest)

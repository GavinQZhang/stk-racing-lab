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

from scripts.freeze import sha256
from scripts.replay import challenge_ready, load, ready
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


def turn_pair(control, intervention, pair):
    """Reconcile both sides of a recorded difference, including its sign."""
    wins = sum(r[1] == 1 for r in intervention)
    gained = lost = 0
    for before, after in zip(control, intervention, strict=True):
        gained += int(before[1] != 1 and after[1] == 1)
        lost += int(before[1] == 1 and after[1] != 1)
    low, high = float(pair["low_95"]), float(pair["high_95"])
    if not (
        len(control) == int(pair["seed_pairs"]) > 0
        and gained == int(pair["a_only"])
        and lost == int(pair["b_only"])
        and math.isclose(
            (gained - lost) / len(control), float(pair["difference"]), abs_tol=1e-6
        )
        and -1 <= low <= high <= 1
    ):
        raise ValueError("Turn pair disagrees with race outcomes")
    return {"wins": wins, "gained": gained, "lost": lost, "low": low, "high": high}


def turn_decision(original, other, method):
    """The two arms share an approach and a policy. Later gates may diverge."""
    prefix = ("prefix_sha", "gate_tick", "greedy4", "p_sha", "x_sha", "p0", "p1", "p2")
    p = [float(original[f"p{k}"]) for k in range(3)]
    greedy = p.index(max(p))
    option = 2 if method == "force-option2" else p[:2].index(max(p[:2]))
    changed = greedy != option
    if not (
        original["prefix_sha"]
        and all(original[key] == other[key] for key in prefix)
        and all(0 <= value <= 1 for value in p)
        and math.isclose(sum(p), 1, abs_tol=1e-6)
        and greedy
        == int(original["greedy4"])
        == int(original["option4"])
        == int(original["options"][3])
        and option == int(other["option4"]) == int(other["options"][3])
        and original["options"][:3] == other["options"][:3]
        and int(other["changed"]) == int(changed)
        and (changed or other == dict(original, method=method))
    ):
        raise ValueError(f"Unmatched turn decision on seed {original['seed']}")
    return changed


def turn_evidence(root, frozen):
    """Build the optional turn study from the same frozen sector test starts."""
    results = root / "results"
    turn, bend, sectors = (results / name for name in ("turn", "bend", "sectors"))
    if not (
        ready(turn, "manifest.json", "races.csv", "summary.csv", "paired.csv")
        and ready(bend, "manifest.json", "races.csv", "tested.json", "paired.csv")
        and ready(results, "sector-dev.csv")
    ):
        return None
    source = load(turn / "manifest.json")
    manual = load(bend / "manifest.json")
    tested = load(bend / "tested.json")
    selected = frozen["winners"]["context"]
    if not (
        source["sources"]["context"] == selected
        and source["sources"]["sectors_frozen_sha256"]
        == manual["sectors_sha256"]
        == sha256(sectors / "frozen.json")
        and source["sources"]["test_sha256"] == sha256(sectors / "test.csv")
        and all(
            source["sha256"][name] == sha256(turn / name)
            for name in ("races.csv", "summary.csv", "paired.csv")
        )
        and tested["manifest_sha256"] == sha256(bend / "manifest.json")
        and tested["races_sha256"] == sha256(bend / "races.csv")
        and manual["development_sha256"] == sha256(results / "sector-dev.csv")
        and manual["change"] == "00020000"
        and manual["baseline"] == "00000000"
    ):
        raise ValueError(
            "Turn studies must use the frozen sector test and development sweep"
        )

    seeds = frozen["split"]["test"]
    engines = {s: race_seed(s) for s in seeds}
    if not seeds or len(set(engines.values())) != len(seeds):
        raise ValueError("Repeated turn test starts")
    files = read_csv(sectors / "test.csv")
    rows = read_csv(turn / "races.csv")
    effects = read_csv(turn / "paired.csv")
    totals = {
        r["method"]: r
        for r in read_csv(turn / "summary.csv")
        if (r["from_m"], r["to_m"]) == ("300", "377")
    }
    legacy = {}
    for name in ("ddqn", "sprint-ppo"):
        row = totals[name]
        count = int(row["races_two_right"])
        if not (
            0 <= count <= int(row["races_two_decisions"]) <= len(seeds)
            and int(row["races"]) == len(seeds)
        ):
            raise ValueError(f"Inconsistent rightward requests for {name}")
        legacy[name] = count

    def ordered(table, method):
        matches = [r for r in table if r["method"] == method]
        by_seed = {int(r["seed"]): r for r in matches}
        if len(matches) != len(seeds) or by_seed.keys() != engines.keys():
            raise ValueError(f"Missing or duplicate turn seeds for {method}")
        return [by_seed[s] for s in seeds]

    def outcomes(table):
        compact = []
        for seed, r in zip(seeds, table, strict=True):
            rank = int(r["rank"])
            if not (
                int(r["engine_seed"]) == engines[seed]
                and r["difficulty"] == "2"
                and r["start"] == "4"
                and r["finished"] == "1"
                and rank in range(1, 5)
                and int(r["win"]) == int(rank == 1)
                and len(r["options"]) == 8
                and set(r["options"]) <= set("012")
                and 0 < float(r["finish_s"]) < math.inf
            ):
                raise ValueError(f"Invalid turn race on seed {seed}")
            compact.append([r["options"], rank, float(r["finish_s"])])
        return compact

    original = ordered(rows, "context")
    for r, ref in zip(original, ordered(files, selected), strict=True):
        if any(r[k] != ref[k] for k in ref if k != "method"):
            raise ValueError("Turn reference differs from the frozen sector test")
    control = outcomes(original)
    wins = sum(r[1] == 1 for r in control)
    late = sum(r[0][3] == "2" for r in control)
    if wins != int(totals["context"]["wins"]) or late != int(
        totals["context"]["option2"]
    ):
        raise ValueError("Turn policy summary mismatch")
    arms = {}
    for method in ("no-option2", "force-option2"):
        chosen = ordered(rows, method)
        scores = outcomes(chosen)
        changed = sum(
            turn_decision(r, v, method) for r, v in zip(original, chosen, strict=True)
        )
        (pair,) = [
            r
            for r in effects
            if (r["a"], r["b"], r["subset"], r["metric"])
            == (method, "context", "all", "win")
        ]
        stats = turn_pair(control, scores, pair)
        if changed != int(totals[method]["changed"]) or stats["wins"] != int(
            totals[method]["wins"]
        ):
            raise ValueError("Turn intervention summary mismatch")
        arms[method] = dict(**stats, changed=changed, outcomes=scores)

    safe = outcomes(ordered(files, "safe"))
    alternative = outcomes(ordered(read_csv(bend / "races.csv"), "manual"))
    if any(r[0] != "00000000" for r in safe) or any(
        r[0] != "00020000" for r in alternative
    ):
        raise ValueError("Fixed bend comparison changed another gate")
    (pair,) = [
        r
        for r in read_csv(bend / "paired.csv")
        if (r["a"], r["b"], r["metric"]) == ("manual", "safe", "win")
    ]
    fixed = turn_pair(safe, alternative, pair)
    fixed["safe"] = sum(r[1] == 1 for r in safe)
    sweep = read_csv(results / "sector-dev.csv")
    plans = {r["options"] for r in sweep}
    dev = {}
    for plan in ("00000000", "00020000"):
        attempts = [r for r in sweep if r["options"] == plan]
        dev[plan] = {int(r["engine_seed"]): int(r["win"]) for r in attempts}
        if len(dev[plan]) != len(attempts):
            raise ValueError("Repeated development seeds")
    baseline, change = dev.values()
    if (
        not baseline
        or baseline.keys() != change.keys()
        or not baseline.keys().isdisjoint(engines.values())
    ):
        raise ValueError("Inconsistent development and test seed split")
    fixed.update(
        plans=len(plans),
        n=len(baseline),
        initial=sum(baseline.values()),
        selected=sum(change.values()),
    )
    return {
        "seeds": seeds,
        "control": control,
        "wins": wins,
        "late": late,
        "arms": arms,
        "fixed": fixed,
        "legacy": legacy,
    }


def render(root: Path, dest: Path, data):
    template = (root / "docs/sectors.template.html").read_text(encoding="utf-8")
    challenge = ""
    if challenge_ready(root):
        challenge = (
            '<a data-local href="__BASE__challenge.html" data-t="自己选路线|Play"></a>'
        )
    template = template.replace("__CHALLENGE_LINK__", challenge)
    before, content = template.split("__TURN_START__")
    panel, after = content.split("__TURN_END__")
    link = play = ""
    if data.get("turn"):
        link = '<a class="turn-link" href="#turn" data-t="300 米弯道实验 ↓|The 300 m turn ↓"></a>'
        if challenge:
            play = '<a data-local href="__BASE__challenge.html?plan=02020020" data-t="在另一个种子上试路线 ↗|Try a plan on another seed ↗"></a>'
    else:
        panel = ""
    template = (
        (before + panel + after)
        .replace("__TURN_LINK__", link)
        .replace("__TURN_PLAY__", play)
    )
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
    study = turn_evidence(root, frozen)
    if study:
        scores = data["test"]["scores"]
        if (
            study["wins"] != scores[0]["wins"]
            or study["fixed"]["safe"] != scores[1]["wins"]
        ):
            raise ValueError("Turn panel disagrees with sector benchmark")
        data["turn"] = study
    render(root, dest, data)
    print("Sector replay", meta["method"], "seed", meta["seed"], dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("sectors.html"))
    args = parser.parse_args()
    build(args.root, args.dest)

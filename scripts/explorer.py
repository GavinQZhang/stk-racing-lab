"""Compile paired race outcomes and confirmed events for offline exploration."""

import argparse
import json
import os
from pathlib import Path

from scripts.analyze import read
from scripts.freeze import sha256
from scripts.replay import film_ready, ready, sector_ready
from src.race import race_seed

CUP_DRIVERS = {
    "stk-racing-lab.zip": ["原版 DDQN", "Original DDQN"],
    "lighthouse.zip": ["走线优化 DDQN", "Racing line DDQN"],
    "sprint.zip": ["Sprint 通用", "Sprint overall"],
    "level-1.zip": ["Sprint 中等组", "Sprint level 1"],
    "level-2.zip": ["Sprint 困难组", "Sprint level 2"],
    "ppo-short.zip": ["短预算 PPO", "Short PPO"],
    "world.zip": ["世界模型", "World model"],
    "warm.zip": ["模型 → PPO", "Model → PPO"],
    "clone.zip": ["模仿 → PPO", "BC → PPO"],
    "adapt.zip": ["难度迁移", "Adaptation"],
    "sectors.zip": ["情境 PPO", "Context PPO"],
    "sectors-static.zip": ["静态 PPO", "Static PPO"],
}
CUP_CONTROLS = ["safe", "sprint-rule", "ai"]


def panel(rows, expected, defaults, file, heading, hint):
    levels = {}
    for difficulty in sorted({int(r["difficulty"]) for r in rows}):
        block = [r for r in rows if int(r["difficulty"]) == difficulty]
        seeds = sorted({int(r["seed"]) for r in block})
        if len(seeds) != expected:
            raise ValueError(f"Expected {expected} matched seeds in {file}")
        models = list(dict.fromkeys([*defaults, *[r["method"] for r in block]]))
        inner = [race_seed(s) for s in seeds]
        data = {}
        for model in models:
            subset = sorted(
                (r for r in block if r["method"] == model), key=lambda r: int(r["seed"])
            )
            if [int(r["seed"]) for r in subset] != seeds:
                raise ValueError(f"Unmatched seeds for {model} in {file}")
            data[model] = []
            for engine, r in zip(inner, subset, strict=True):
                if int(r["engine_seed"]) != engine or int(r["start"]) != 4:
                    raise ValueError(f"Unmatched start for {model} in {file}")
                events = [
                    [int(e["rival"]), float(e["confirmed_s"])]
                    for e in json.loads(r["events"])
                ]
                if len(events) != int(r["passes"]):
                    raise ValueError(f"Pass count mismatch for {model} in {file}")
                data[model].append(
                    [
                        int(r["rank"]),
                        float(r["finish_s"]) if r["finish_s"] else None,
                        round(float(r["offroad"]) * 100, 4),
                        events,
                    ]
                )
        levels[str(difficulty)] = {
            "seeds": seeds,
            "inner": inner,
            "data": data,
        }
    return {
        "levels": levels,
        "file": file,
        "name": heading,
        "hint": hint,
        "pair": defaults,
    }


def cup_panel(root):
    """Only expose completed, locked Cup results. File names are also CLI arguments."""
    folder = root / "results/cup"
    if not ready(
        folder,
        "manifest.json",
        "frozen.json",
        "tested.json",
        "qualify.csv",
        "test.csv",
        "summary.csv",
        "paired.csv",
    ):
        return None
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["smoke"]:
        return None
    cfg = json.loads((root / "configs/cup.json").read_text())
    frozen = json.loads((folder / "frozen.json").read_text())
    tested = json.loads((folder / "tested.json").read_text())
    if (
        frozen["manifest_sha256"] != sha256(folder / "manifest.json")
        or frozen["qualify_sha256"] != sha256(folder / "qualify.csv")
        or tested["frozen_sha256"] != sha256(folder / "frozen.json")
        or tested["test_sha256"] != sha256(folder / "test.csv")
    ):
        raise ValueError("Cup qualification or test tables changed after freezing")
    order = meta["order"]
    winner = frozen["winner"]
    qualifying, test = (meta["split"][k] for k in ("qualify", "test"))
    q, n = len(qualifying), len(test)
    if (
        meta["level"] != 2
        or order != cfg["entrants"]
        or set(order) != set(CUP_DRIVERS)
        or len(order) != len(CUP_DRIVERS)
        or meta["controls"] != CUP_CONTROLS
        or set(meta["drivers"]) != set(order)
        or winner != max(order, key=frozen["scores"].__getitem__)
        or (q, n) != (cfg["qualify"], cfg["test"])
        or len(set(map(race_seed, [*qualifying, *test]))) != q + n
    ):
        raise ValueError("Unexpected Cup roster, qualification pick or seed split")
    names = [*order, *CUP_CONTROLS]
    rows = read(folder / "test.csv")
    if (
        len(rows) != n * len(names)
        or {r["method"] for r in rows} != set(names)
        or any(r["difficulty"] != "2" for r in rows)
    ):
        raise ValueError("Incomplete level-2 Cup test panel")
    by_digest = {}
    for name in order:
        by_digest.setdefault(meta["drivers"][name]["zip_sha256"], []).append(name)
    aliases = [v for v in by_digest.values() if len(v) > 1]
    same = " · ".join(" = ".join(v) for v in aliases)
    hint = [
        f"根据 {q} 场资格赛选定车手。{len(order)} 个 ZIP 和三组对照都从第四位出发，在难度 2 下各跑 {n:,} 个新种子。超时按第 5 名、150 秒计。",
        f"Qualification on {q} seeds locked the pick. All {len(order)} ZIPs and three controls then raced on {n:,} fresh seeds from fourth at level 2. Timeouts count as fifth and 150 s.",
    ]
    if same:
        hint[0] += f"{same}，文件完全相同，共用一套策略。"
        hint[1] += f" Identical archives share one policy ({same})."
    result = panel(
        rows,
        n,
        [winner, "safe"],
        "results/cup/test.csv",
        [f"灯塔杯 · {n:,} 场", f"Lighthouse Cup · {n:,}"],
        hint,
    )
    level = result["levels"]["2"]
    if level["seeds"] != sorted(test):
        raise ValueError("Cup seeds differ from the locked split")
    scores = level["data"]
    for group in aliases:
        if any(scores[name] != scores[group[0]] for name in group[1:]):
            raise ValueError("Identical Cup ZIPs produced different outcomes")
    totals = {x["method"]: x for x in read(folder / "summary.csv")}
    for name in names:
        if int(totals[name]["n"]) != n or int(totals[name]["wins"]) != sum(
            outcome[0] == 1 for outcome in scores[name]
        ):
            raise ValueError(f"Cup win counts disagree for {name}")
    (primary,) = [
        row for row in read(folder / "paired.csv") if row["role"] == "primary"
    ]
    if (
        (primary["winner"], primary["reference"], primary["metric"])
        != (winner, "safe", "win")
        or int(primary["seed_pairs"]) != n
        or not -1 <= float(primary["low_95"]) <= float(primary["high_95"]) <= 1
        or abs(
            float(primary["difference"])
            - (int(totals[winner]["wins"]) - int(totals["safe"]["wins"])) / n
        )
        > 1e-6
    ):
        raise ValueError("Unexpected primary Cup comparison")
    result["labels"] = CUP_DRIVERS
    result["aliases"] = aliases
    result["actors"] = {name: meta["drivers"][name]["method"] for name in order}
    result["interval"] = [float(primary[k]) for k in ("low_95", "high_95")]
    return result


def build(root, dest):
    selected = json.loads((root / "checkpoints/manifest.json").read_text())["deployed"]
    basefile = "results/races.csv"
    main = read(root / basefile)
    docs = {}
    cup = cup_panel(root)
    if cup:
        docs["cup"] = cup
    docs["primary"] = panel(
        [r for r in main if r["split"] == "test"],
        30,
        [selected, "ai"],
        basefile,
        ["主测试 · 30 场", "Primary · 30 seeds"],
        [
            "同一组 30 个种子，三个难度分开计分。",
            "The same 30 seeds, scored separately at each level.",
        ],
    )
    docs["pooled"] = panel(
        [
            r
            for r in main
            if r["split"] in ("test", "extra")
            and r["difficulty"] == "1"
            and r["method"] not in ("ai", "pursuit", "random")
        ],
        150,
        [selected, "rule"],
        basefile,
        ["扩展测试 · 150 场", "Extended · 150 seeds"],
        [
            "主测试 30 场加上额外 120 场，仅难度 1。",
            "30 primary plus 120 extra races, level 1 only.",
        ],
    )
    linefile = "results/line/test.csv"
    docs["line"] = panel(
        read(root / linefile),
        100,
        ["line-ddqn", "deployed"],
        linefile,
        ["走线实验 · 100 场", "Racing line · 100 seeds"],
        [
            "新种子，冻结同一网络，对比走线调整前后。",
            "Fresh seeds and a frozen network, before and after tuning the racing line.",
        ],
    )
    sprint = root / "results/sprint"
    if ready(sprint, "frozen.json", "test.csv", "summary.csv"):
        meta = json.loads((sprint / "frozen.json").read_text())
        top = meta["winners"]["overall"]
        file = "results/sprint/test.csv"
        docs["sprint"] = panel(
            read(root / file),
            150,
            [top, "sprint-rule"],
            file,
            ["难度训练 · 150 场", "Two levels · 150 seeds"],
            [
                "全新场景。默认比较预先选定的通用策略与共享控制器的固定规则。",
                "Fresh seeds. The default pair compares the qualified overall actor with its fixed control.",
            ],
        )
        docs["sprint"]["winners"] = meta["winners"]
        if film_ready(root, "hard"):
            docs["sprint"]["film"] = "hard.html"
    timed = root / "results/efficiency"
    if ready(timed, "frozen.json", "test.csv", "summary.csv"):
        meta = json.loads((timed / "frozen.json").read_text())
        file = "results/efficiency/test.csv"
        docs["efficiency"] = panel(
            read(root / file),
            len(meta["split"]["test"]),
            [meta["winners"]["warm"], meta["winners"]["ppo"]],
            file,
            ["计时实验 · 100 场", "Training time · 100 seeds"],
            [
                "单个车手的独立复测。数字依次为训练种子和批次。四组整体表现见训练计时页。",
                "Independent tests of individual actors. Numbers indicate training seed and batch. Compare the four groups in the timing study.",
            ],
        )
        docs["efficiency"]["winners"] = meta["winners"]
        if film_ready(root, "world"):
            docs["efficiency"]["film"] = "world.html"
        docs["efficiency"]["confirmed"] = [
            name for run, name in meta["stop"].items() if meta["confirmed"][run]
        ]
    adapted = root / "results/transfer"
    if ready(adapted, "frozen.json", "test.csv"):
        meta = json.loads((adapted / "frozen.json").read_text())
        file = "results/transfer/test.csv"
        top = meta["winners"]["2"]
        prior = "source-" + top.split("-")[1] + "-000"
        docs["transfer"] = panel(
            read(root / file),
            100,
            [top, prior],
            file,
            ["难度迁移 · 100 场", "Adaptation · 100 seeds"],
            [
                "第一档预训练后，比较继续练习、换难度和从头训练。数字为训练种子与新增批次。",
                "Continue at level 1, switch levels or train from scratch. Each label lists training seed and additional batches.",
            ],
        )
        docs["transfer"]["winners"] = meta["winners"]
    sectors = root / "results/sectors"
    if ready(sectors, "frozen.json", "test.csv", "summary.csv"):
        meta = json.loads((sectors / "frozen.json").read_text())
        file = "results/sectors/test.csv"
        n = len(meta["split"]["test"])
        docs["sectors"] = panel(
            read(root / file),
            n,
            [meta["winners"]["context"], "safe"],
            file,
            [f"分段 PPO · {n} 场", f"Sector PPO · {n} seeds"],
            [
                "难度 2，比较入选的情境 PPO 和始终选选项 0 的固定策略。两者共用底层控制器。",
                "Level 2. The qualified Context PPO and the fixed Safe policy share a controller. Safe always picks option 0.",
            ],
        )
        docs["sectors"]["winners"] = meta["winners"]
        if sector_ready(root):
            docs["sectors"]["film"] = "sectors.html"
    template = (root / "docs/compare.template.html").read_text()
    timed_link = ""
    if (root / "results/branches/summary.csv").is_file():
        timed_link = '<a id="time" href="__BASE__lab.html?view=time" data-t="训练计时|Timing">训练计时</a>'
    template = template.replace("__TIMED__", timed_link)
    base = os.path.relpath(root, dest.parent)
    payload = json.dumps(
        docs, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    html = template.replace("__BASE__", "" if base == "." else base + "/").replace(
        "__DATA__", payload
    )
    assert "__DATA__" not in html and "__BASE__" not in html
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html)
    print("Wrote", dest, len(html.encode()), "bytes", list(docs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--dest", type=Path, default=Path("compare.html"))
    args = p.parse_args()
    build(args.root, args.dest)

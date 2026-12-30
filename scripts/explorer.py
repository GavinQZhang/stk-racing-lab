"""Compile paired race outcomes and confirmed events for offline exploration."""

import argparse
import json
import os
from pathlib import Path

from scripts.analyze import read
from scripts.replay import film_ready, ready, sector_ready
from src.race import race_seed


def panel(rows, expected, defaults, file, heading, hint):
    levels = {}
    for difficulty in sorted({int(r["difficulty"]) for r in rows}):
        block = [r for r in rows if int(r["difficulty"]) == difficulty]
        seeds = sorted({int(r["seed"]) for r in block})
        assert len(seeds) == expected
        models = list(dict.fromkeys([*defaults, *[r["method"] for r in block]]))
        inner = [race_seed(s) for s in seeds]
        data = {}
        for model in models:
            subset = sorted(
                (r for r in block if r["method"] == model), key=lambda r: int(r["seed"])
            )
            assert [int(r["seed"]) for r in subset] == seeds
            data[model] = []
            for engine, r in zip(inner, subset, strict=True):
                assert int(r["engine_seed"]) == engine and int(r["start"]) == 4
                events = [
                    [int(e["rival"]), float(e["confirmed_s"])]
                    for e in json.loads(r["events"])
                ]
                assert len(events) == int(r["passes"])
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


def build(root, dest):
    selected = json.loads((root / "checkpoints/manifest.json").read_text())["deployed"]
    basefile = "results/races.csv"
    main = read(root / basefile)
    docs = {}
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

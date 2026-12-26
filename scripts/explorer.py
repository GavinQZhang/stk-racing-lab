"""Compile paired race outcomes and confirmed events for offline exploration."""

import argparse
import json
import os
from pathlib import Path

from scripts.analyze import read
from src.race import race_seed


def panel(rows, expected, defaults, file, heading, hint):
    levels = {}
    for difficulty in sorted({int(r["difficulty"]) for r in rows}):
        block = [r for r in rows if int(r["difficulty"]) == difficulty]
        seeds = sorted({int(r["seed"]) for r in block})
        assert len(seeds) == expected
        models = list(dict.fromkeys([*defaults, *[r["method"] for r in block]]))
        data = {}
        for model in models:
            subset = sorted(
                (r for r in block if r["method"] == model), key=lambda r: int(r["seed"])
            )
            assert [int(r["seed"]) for r in subset] == seeds
            data[model] = []
            for s, r in zip(seeds, subset, strict=True):
                assert int(r["engine_seed"]) == race_seed(s) and int(r["start"]) == 4
                events = [
                    [int(e["rival"]), float(e["confirmed_s"])]
                    for e in json.loads(r["events"])
                ]
                assert len(events) == int(r["passes"])
                data[model].append(
                    [
                        int(r["rank"]),
                        float(r["finish_s"]) if r["finish_s"] else None,
                        round(float(r["offroad"]) * 100, 2),
                        events,
                    ]
                )
        levels[str(difficulty)] = {
            "seeds": seeds,
            "inner": [race_seed(s) for s in seeds],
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
    if (sprint / "frozen.json").exists():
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
    template = (root / "docs/compare.template.html").read_text()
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

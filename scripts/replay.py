"""Compile frame-aligned race telemetry into a self-contained offline HTML player."""

import argparse
import json
import os
from pathlib import Path

from scripts.analyze import read


def outcomes(root, src):
    rows = read(root / "results/summary.csv")
    log = read(root / "results/decisions.csv")
    name = json.loads((root / "checkpoints/manifest.json").read_text())["deployed"]
    table = []
    for key, zh, en in (
        (name, "Double DQN", "Double DQN"),
        ("rule", "固定规则", "Fixed rule"),
        ("ai", "内置 AI", "Native AI"),
        ("random", "随机战术", "Random"),
        ("pursuit", "中心线追踪", "Pursuit"),
    ):
        r = next(
            x
            for x in rows
            if x["method"] == key and x["split"] == "test" and x["difficulty"] == "1"
        )
        css = ' class="active"' if key == name else ""
        table.append(
            f'<tr{css}><td data-zh="{zh}" data-en="{en}">{zh}</td>'
            f"<td>{r['finishes']}/{r['n']}</td><td>{r['wins']}/{r['n']}</td>"
            f"<td>{float(r['rank']):.2f}</td><td>{float(r['any_pass']):.1%}</td></tr>"
        )
    count = sum(int(x["changed"]) for x in log)
    frac = count / len(log)
    zh = f"固定权重和车辆状态，仅遮掉 12 维对手输入。在 {len(log):,} 次决策中，{count:,} 次（{frac:.1%}）改变了动作。下图检验重新训练时的胜率和名次差异。"
    en = f"Zeroing 12 rival features changed {count:,} of {len(log):,} actions ({frac:.1%}) at fixed states and weights. The chart compares separately trained variants."
    return (
        src.replace("__TABLE__", "".join(table))
        .replace("__SHADOWZH__", zh)
        .replace("__SHADOWEN__", en)
    )


def build(video, poster, dest, root=Path(".")):
    trace = video.with_suffix(".csv")
    meta = json.loads(video.with_suffix(".json").read_text())
    raw = read(trace)
    rows = []
    for i, r in enumerate(raw):
        assert int(r["frame"]) == i
        gaps = [round(float(r["s3"]) - float(r[f"s{k}"]), 3) for k in range(3)]
        rows.append(
            [
                float(r["t"]),
                int(r["rank"]),
                int(r["passes"]),
                float(r["v"]),
                r["line"],
                r["pace"],
                int(any(float(r[f"q{j}"]) for j in range(9))),
                *gaps,
            ]
        )
    assert len(rows) == meta["steps"] and video.is_file() and poster.is_file()
    src = outcomes(root, Path("docs/replay.template.html").read_text())
    base = os.path.relpath(root, dest.parent)
    src = src.replace("__BASE__", "" if base == "." else base + "/")
    web = video.parent / "stream.mp4"
    for token, file in (
        ("__STREAM__", web if web.exists() else video),
        ("__MP4__", video),
        ("__TRACE__", trace),
        ("__POSTER__", poster),
    ):
        src = src.replace(token, os.path.relpath(file, dest.parent))
    compact = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    dest.write_text(
        src.replace("__META__", json.dumps(meta)).replace("__ROWS__", compact)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=Path("media/full-race.mp4"))
    p.add_argument("--poster", type=Path, default=Path("media/cover.jpg"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--dest", type=Path, default=Path("index.html"))
    a = p.parse_args()
    build(a.video, a.poster, a.dest, a.root)

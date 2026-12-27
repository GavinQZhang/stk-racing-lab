"""Compile frame-aligned race data into bilingual, offline HTML players."""

from __future__ import annotations

import argparse
import json
import os
import re
from html import escape
from pathlib import Path

from scripts.analyze import read
from src.driver import LINES, PACES

FILMS = {
    "primary": (
        "index.html",
        "full-race",
        "cover",
        "DDQN · 末段反超",
        "DDQN · Late pass",
    ),
    "hard": ("hard.html", "hard", "hard-cover", "困难组 · 挑战赛", "Hard · Challenge"),
    "world": (
        "world.html",
        "world",
        "world-cover",
        "世界模型 · 实跑",
        "World model · Race",
    ),
}


def load(path):
    return json.loads(path.read_text())


def standings(rows, keys, winner):
    by_name = {x["method"]: x for x in rows}
    table = []
    for key, zh, en in keys:
        r = by_name[key]
        css = ' class="active"' if key == winner else ""
        table.append(
            f'<tr{css}><td data-zh="{escape(zh)}" data-en="{escape(en)}">{escape(zh)}</td>'
            f"<td>{r['finishes']}/{r['n']}</td><td>{r['wins']}/{r['n']}</td>"
            f"<td>{float(r['rank']):.2f}</td><td>{float(r['any_pass']):.1%}</td></tr>"
        )
    return "".join(table)


def primary(root):
    rows = [
        x
        for x in read(root / "results/summary.csv")
        if x["split"] == "test" and x["difficulty"] == "1"
    ]
    name = load(root / "checkpoints/manifest.json")["deployed"]
    log = read(root / "results/decisions.csv")
    count = sum(int(x["changed"]) for x in log)
    frac = count / len(log)
    return {
        "HEADING": "DOUBLE DQN",
        "TITLEZH": "末位发车，冲线前夺回第一",
        "TITLEEN": "From fourth to a late pass for the win",
        "N": 30,
        "D": 1,
        "AGENT": "stk-racing-lab",
        "TEST": "results/races.csv",
        "SCORES": "results/summary.csv",
        "TABLE": standings(
            rows,
            [
                (name, "Double DQN", "Double DQN"),
                ("rule", "调优规则", "Tuned rule"),
                ("ai", "内置 AI", "Native AI"),
                ("random", "随机战术", "Random"),
                ("pursuit", "中心线追踪", "Pursuit"),
            ],
            name,
        ),
        "QUESTIONZH": "对手信息会改变决策吗？",
        "QUESTIONEN": "Do opponents change the decision?",
        "SHADOWZH": f"固定权重和车辆状态，仅遮掉 12 维对手输入。在 {len(log):,} 次决策中，{count:,} 次（{frac:.1%}）改变了动作。下图检验重新训练时的胜率和名次差异。",
        "SHADOWEN": f"Zeroing 12 rival features changed {count:,} of {len(log):,} actions ({frac:.1%}) at fixed states and weights. The chart compares separately trained variants.",
        "PLOT": "ablation",
        "ALT": "Opponent feature and return horizon ablations over 150 matched races",
        "MORE": '<a href="__BASE__media/learning.png" data-zh="训练曲线 ↗" data-en="Learning curves ↗">训练曲线 ↗</a><a href="__BASE__results/decisions.csv" download data-zh="逐次决策 ↓" data-en="Decisions ↓">逐次决策 ↓</a><a href="__BASE__results/probe_summary.csv" download data-zh="跨赛道评测 ↓" data-en="Other tracks ↓">跨赛道评测 ↓</a>',
        "QUERY": "?p=primary&d=1",
    }


def advanced(root, kind, meta):
    d = str(meta["difficulty"])
    folder = "sprint" if kind == "hard" else "efficiency"
    where = root / "results" / folder
    winner = meta["method"]
    frozen = load(where / "frozen.json")
    data = [x for x in read(where / "summary.csv") if x["difficulty"] == d]
    drivers = frozen["winners"]
    panel = f"?p={folder}&d={d}&a={winner}&b=sprint-rule"
    out = {
        "D": d,
        "TEST": f"results/{folder}/test.csv",
        "SCORES": f"results/{folder}/summary.csv",
        "QUERY": panel,
    }
    if kind == "hard":
        assert winner == drivers[d] and d == "2"
        algo = {"ppo": "PPO", "sac": "SAC", "all": "PPO + SAC"}[winner.split("-")[0]]
        if winner.endswith("vote"):
            algo += " VOTE"
        keys = [(winner, algo, algo)]
        if winner != drivers["overall"]:
            keys.append((drivers["overall"], "通用车手", "Overall"))
        keys.extend(
            [
                ("sprint-rule", "同控制器规则", "Sprint rule"),
                ("deployed", "Double DQN", "Double DQN"),
                ("ai", "内置 AI", "Native AI"),
            ]
        )
        out.update(
            HEADING=algo,
            TITLEZH="从第四位挑战困难组",
            TITLEEN="A hard race from the back of the grid",
            N=len(frozen["split"]["test"]),
            AGENT="level-2",
            TABLE=standings(data, keys, winner),
            QUESTIONZH="逐步提高难度有用吗？",
            QUESTIONEN="Does ramping up difficulty help?",
            SHADOWZH="每个训练种子都用相同的 4,608 场比赛。分别用 PPO 和离散 SAC 训练，比较两档难度混排和逐步升档。下图按三次训练的测试结果汇总。",
            SHADOWEN="Each training seed sees the same 4,608 races. PPO and discrete SAC each train on both mixed and progressively harder schedules. The chart summarizes the three runs per setting.",
            PLOT="sprint",
            ALT="Matched training curricula across both difficulties",
            MORE='<a href="__BASE__results/sprint/paired.csv" download data-zh="配对差值 ↓" data-en="Paired differences ↓">配对差值 ↓</a><a href="https://github.com/GavinQZhang/stk-racing-lab/blob/main/docs/sprint-protocol.md" data-zh="训练方案 ↗" data-en="Study design ↗">训练方案 ↗</a>',
        )
    else:
        assert winner == drivers["world"]
        data = [dict(x, method=x["actor"]) for x in data if x["stage"] == "final"]
        keys = [
            (drivers[k], zh, en)
            for k, zh, en in (
                ("world", "世界模型", "World model"),
                ("warm", "模型 + PPO", "Model + PPO"),
                ("clone", "模仿 + PPO", "BC + PPO"),
                ("ppo", "PPO", "PPO"),
            )
        ]
        out["QUERY"] = f"?p=efficiency&d={d}&a={winner}&b={drivers['ppo']}"
        out.update(
            HEADING="WORLD MODEL",
            TITLEZH="在模型中学战术，上赛道验效果",
            TITLEEN="Learn in a model, race in the game",
            N=len(frozen["split"]["test"]),
            AGENT="world",
            TABLE=standings(data, keys, winner),
            QUESTIONZH="世界模型能节省训练时间吗？",
            QUESTIONEN="Can a world model save training time?",
            SHADOWZH="每组各训练三次，各用 1,536 场比赛。左表展示训练结束时由筛选集选出的单个车手。下图按相同预算对比各组，并把收集示范、拟合模型的时间计入训练。",
            SHADOWEN="Each arm trains three times on 1,536 races per run. The table shows one screen-selected final actor per arm. The chart includes demonstration collection and model fitting in the training budget.",
            PLOT="efficiency",
            ALT="Training time and outcomes from four matched racing methods",
            MORE='<a href="__BASE__results/efficiency/curves.csv" download data-zh="计时记录 ↓" data-en="Training times ↓">计时记录 ↓</a><a href="https://github.com/GavinQZhang/stk-racing-lab/blob/main/docs/imagination.md" data-zh="实验方案 ↗" data-en="Study design ↗">实验方案 ↗</a>',
        )
    return out


def take_note(root, kind, meta):
    """Keep single-take telemetry distinct from the headless selection table."""
    if kind == "primary":
        return ""
    study = "sprint" if kind == "hard" else "efficiency"
    path = f"results/{study}/takes.json"
    if not (root / path).is_file():
        return ""  # Local preview before packaging the official take.
    data = load(root / path)
    selected = data["selected"]
    assert data["kind"] == kind and data["method"] == meta["method"]
    assert all(
        selected[k] == meta[k]
        for k in ("seed", "steps", "rank", "passes", "finish_s")
    )
    total = len(data["attempts"])
    take = selected["attempt"]
    count = data["scout"]["count"]
    zh = (
        f"从 {count} 个录像专用种子中预选，实际录制 {total} 场，"
        f"这里播放第 {take} 场。画面、名次与计时来自同一次录制。"
    )
    en = (
        f"Take {take} of {total}, selected from a pool of {count} camera seeds. "
        "The video, positions and clock all come from this take."
    )
    lead = selected["last_lead"]
    if lead and lead["retake"] and selected["rank"] == 1:
        t, gap = lead["race_s"], lead["to_finish_s"]
        zh += f"在 {t:.2f} 秒夺回第一，距自己冲线还剩 {gap:.2f} 秒。"
        en += f" The driver retook first at {t:.2f} s, {gap:.2f} s before finishing."
    zh += "名次取自引擎，画面内的名次动画可能稍晚更新。"
    en += " Positions come from the engine. The rank animation in the video may lag."
    links = (
        f'<a href="__BASE__{path}" download data-zh="录像来源 ↓" '
        'data-en="Take log ↓">录像来源 ↓</a>'
    )
    if kind == "world" and (root / "media/finish.mp4").is_file():
        links += (
            '<a href="__BASE__media/finish.mp4" data-zh="20 秒冲刺短片 ↗" '
            'data-en="20 s finish ↗">20 秒冲刺短片 ↗</a>'
        )
    return (
        '<div class="row info">'
        f'<span data-zh="{escape(zh)}" data-en="{escape(en)}">{escape(zh)}</span>'
        f"{links}</div>"
    )


def frames(raw, meta):
    rows = []
    prefix = "p" if meta.get("action_scores") == "probabilities" else "q"
    for i, r in enumerate(raw):
        assert int(r["frame"]) == i
        gaps = [round(float(r["s3"]) - float(r[f"s{k}"]), 3) for k in range(3)]
        vals = [float(r[f"{prefix}{j}"]) for j in range(9)]
        active = int(any(vals))
        chosen = 3 * LINES.index(r["line"]) + PACES.index(r["pace"])
        if active:
            assert max(vals) - vals[chosen] <= 1e-5
            if prefix == "p":
                assert abs(sum(vals) - 1) < 0.0001
        inputs = [
            int(float(r[k]))
            for k in ("gas", "brake", "drift", "nitro", "fire", "rescue")
        ]
        rows.append(
            [
                float(r["t"]),
                int(r["rank"]),
                int(r["passes"]),
                float(r["v"]),
                r["line"],
                r["pace"],
                active,
                *gaps,
                [
                    vals,
                    chosen,
                    inputs,
                    float(r["steer"]),
                    float(r["metres"]),
                    int(r["road"]),
                ],
            ]
        )
    assert len(rows) == meta["steps"]
    return rows


def build(
    video, poster, dest, root=Path("."), kind="primary", available=None, lab=None
):
    trace = video.with_suffix(".csv")
    meta = load(video.with_suffix(".json"))
    rows = frames(read(trace), meta)
    assert video.is_file() and poster.is_file()
    src = (root / "docs/replay.template.html").read_text()
    tokens = primary(root) if kind == "primary" else advanced(root, kind, meta)
    tokens["TAKE_NOTE"] = take_note(root, kind, meta)
    if available is None:
        available = [
            k
            for k, (_, stem, *_) in FILMS.items()
            if (root / f"media/{stem}.mp4").exists()
        ]
    if lab is None:
        lab = (root / "results/branches/summary.csv").is_file()
    nav = []
    for name in available:
        page, _, _, zh, en = FILMS[name]
        attr = ' aria-current="page"' if name == kind else ""
        nav.append(
            f'<a href="__BASE__{page}"{attr} data-i18n data-zh="{zh}" data-en="{en}">{zh}</a>'
        )
    for ready, name, zh, en in (
        ("media/sectors.mp4", "sectors", "分段 PPO", "Sector PPO"),
        ("results/challenge/plans.csv", "challenge", "自己跑一圈 ↗", "Plan a lap ↗"),
        ("results/choices/scenes.json", "choices", "你来选战术 ↗", "Pick a tactic ↗"),
        ("results/pace-factors/manifest.json", "failure", "退化复盘", "Why it slowed"),
        (None, "lab", "九战术实验", "Tactic lab"),
    ):
        if (root / ready).is_file() if ready else lab:
            attr = ' class="featured"' if name == "challenge" else ""
            nav.append(
                f'<a href="__BASE__{name}.html"{attr} data-i18n data-zh="{zh}" data-en="{en}">{zh}</a>'
            )
    if (root / "media/story.mp4").is_file():
        src = src.replace("__BASE__media/showcase.mp4", "__BASE__media/story.mp4")
    tokens["NAV"] = (
        '<div class="race-nav">' + "".join(nav) + "</div>" if len(nav) > 1 else ""
    )
    tokens["ROWS"] = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    tokens["META"] = json.dumps(meta)
    base = os.path.relpath(root, dest.parent)
    web = video.parent / ("stream.mp4" if kind == "primary" else kind + "-stream.mp4")
    for key, file in [
        ("STREAM", web if web.exists() else video),
        ("MP4", video),
        ("TRACE", trace),
        ("POSTER", poster),
    ]:
        tokens[key] = os.path.relpath(file, dest.parent)
    for key, value in tokens.items():
        src = src.replace("__" + key + "__", str(value))
    src = src.replace("__BASE__", "" if base == "." else base + "/")
    assert not re.findall(r"__[A-Z0-9]+__", src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src)
    print("Replay", kind, len(rows), "frames", dest)


def release(root, dest):
    for kind, (filename, stem, poster, *_) in FILMS.items():
        video = root / "media" / (stem + ".mp4")
        if video.exists():
            build(
                video, root / "media" / (poster + ".jpg"), dest / filename, root, kind
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=Path("media/full-race.mp4"))
    p.add_argument("--poster", type=Path, default=Path("media/cover.jpg"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--dest", type=Path, default=Path("index.html"))
    p.add_argument(
        "--all",
        action="store_true",
        help="Build all released films in the destination's directory",
    )
    a = p.parse_args()
    if a.all:
        release(a.root, a.dest.parent)
    else:
        build(a.video, a.poster, a.dest, a.root)

"""Compile frame-aligned race data into bilingual, offline HTML players."""

from __future__ import annotations

import argparse
import json
import os
import re
from html import escape
from pathlib import Path

from scripts.analyze import read
from scripts.freeze import sha256
from src.driver import LINES, PACES

FILMS = {
    "primary": (
        "index.html",
        "full-race",
        "cover",
        "DDQN · 末段反超",
        "DDQN · Late pass",
    ),
    "world": (
        "world.html",
        "world",
        "world-cover",
        "世界模型 · 冲刺",
        "World model · Finish",
    ),
    "hard": ("hard.html", "hard", "hard-cover", "困难组 · 挑战赛", "Hard · Challenge"),
}


def load(path):
    return json.loads(path.read_text())


def ready(root, *files):
    """Check inputs rather than generated HTML, which may be stale or not built yet."""
    return all((root / f).is_file() and (root / f).stat().st_size for f in files)


def film_ready(root, kind):
    _, stem, cover, *_ = FILMS[kind]
    if not ready(
        root / "media", f"{stem}.mp4", f"{stem}.csv", f"{stem}.json", f"{cover}.jpg"
    ):
        return False
    if kind == "primary":
        return True
    study = "sprint" if kind == "hard" else "efficiency"
    return ready(
        root / "results" / study, "frozen.json", "summary.csv", "test.csv"
    ) and ready(root / "media", f"{study}.png")


def sector_ready(root):
    return ready(
        root / "media",
        "sectors.mp4",
        "sectors-stream.mp4",
        "sectors.csv",
        "sectors.json",
        "sectors-cover.jpg",
    ) and ready(
        root / "results/sectors",
        "frozen.json",
        "summary.csv",
        "paired.csv",
        "test.csv",
        "takes.json",
    )


def challenge_ready(root):
    # The cached tree is playable without a rendered sector movie, but the
    # comparison with the qualified PPO driver needs its exact frozen policy.
    return ready(
        root / "results",
        "challenge/plans.csv",
        "challenge/tree.npz",
        "solo.npz",
        "sectors/frozen.json",
        "sectors/actors.npz",
    )


def film_label(root, kind):
    if kind == "hard" and ready(root, "media/hard.json"):
        name = load(root / "media/hard.json")["method"].split("-")[0]
        if name in {"ppo", "sac"}:
            return f"困难组 · {name.upper()}", f"Hard · {name.upper()}"
    return FILMS[kind][-2:]


def reel(root):
    if ready(root / "media", "story.mp4", "story.json"):
        meta = load(root / "media/story.json")
        if meta.get("output_sha256") == sha256(root / "media/story.mp4"):
            seconds = meta["frames"] / meta["fps"]
            return "story", f"{seconds:g} 秒项目短片 ↗", f"{seconds:g} s reel ↗"
    return "showcase", "看精华短片 ↗", "Watch the reel ↗"


def captions(root, stem):
    """Embed the generated WebVTT cues so file:// viewers need no network fetch."""
    folder = root / "media"
    if not ready(folder, f"{stem}.zh-CN.vtt", f"{stem}.en.vtt"):
        return {}

    def seconds(value):
        hours, minutes, secs = value.split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(secs)

    tracks = {}
    for lang in ("zh-CN", "en"):
        source = (folder / f"{stem}.{lang}.vtt").read_text(encoding="utf-8-sig")
        header, *blocks = source.strip().split("\n\n")
        if header != "WEBVTT" or not blocks:
            raise ValueError("Missing WebVTT captions")
        cues = []
        for block in blocks:
            clock, text = block.split("\n", 1)
            start, end = map(seconds, clock.split(" --> "))
            if not (0 <= start < end and text.strip()):
                raise ValueError("Invalid subtitle cue")
            cues.append([start, end, text])
        tracks[lang] = cues
    return tracks


def cup_recording(root, name, method):
    """Match a filmed policy exactly. The film is separate from the cup tests."""
    options = {
        "sectors.zip": ("sectors", sector_ready),
        "level-2.zip": ("hard", lambda folder: film_ready(folder, "hard")),
        "world.zip": ("world", lambda folder: film_ready(folder, "world")),
    }
    if name not in options:
        return ""
    stem, available = options[name]
    if not available(root):
        return ""
    take = load(root / "media" / f"{stem}.json")
    if take.get("method") != method or take.get("difficulty") != 2:
        return ""
    if stem == "sectors" and ready(root / "media", "podium.json", "podium.mp4"):
        clip = load(root / "media/podium.json")
        source = clip["cuts"][0]
        if (
            source["method"] != method
            or source["seed"] != take["seed"]
            or clip["frames"] != 42 * clip["fps"]
            or clip["output_sha256"] != sha256(root / "media/podium.mp4")
        ):
            raise ValueError("Cup highlight does not match its recorded policy")
        return (
            '<a class="pick-take" id="podium" href="__BASE__media/podium.mp4" '
            'data-zh="▶ 42 秒 · 一圈，两次逆袭" data-en="▶ 42 s · Last to first, twice">'
            '▶ 42 秒 · 一圈，两次逆袭</a>'
            '<a class="pick-take" data-i18n href="__BASE__sectors.html" '
            'data-zh="分段 PPO 完整回放 ↗" data-en="Full PPO lap ↗">分段 PPO 完整回放 ↗</a>'
        )
    return (
        f'<a class="pick-take" data-i18n href="__BASE__{stem}.html" '
        'data-zh="▶ 推荐车手实录" data-en="▶ Watch this driver">▶ 推荐车手实录</a>'
    )


def cup_panel(root):
    """Promote the frozen pick only after both panels and their audit files exist."""
    folder = root / "results/cup"
    if not ready(
        folder,
        "manifest.json",
        "qualify.csv",
        "frozen.json",
        "test.csv",
        "tested.json",
        "summary.csv",
        "paired.csv",
    ):
        return ""
    meta = load(folder / "manifest.json")
    if meta["smoke"]:
        return ""
    frozen = load(folder / "frozen.json")
    winner = frozen["winner"]
    if (
        meta["level"] != 2
        or not re.fullmatch(r"[a-zA-Z0-9_-]+\.zip", winner)
        or max(meta["order"], key=frozen["scores"].__getitem__) != winner
    ):
        raise ValueError("Unexpected cup selection")
    q, n = (len(meta["split"][k]) for k in ("qualify", "test"))
    q_wins = int(frozen["scores"][winner][1])
    table = {x["method"]: x for x in read(folder / "summary.csv")}
    (primary,) = [x for x in read(folder / "paired.csv") if x["role"] == "primary"]
    wins = int(table[winner]["wins"])
    safe = int(table["safe"]["wins"])
    delta, lo, hi = (float(primary[k]) for k in ("difference", "low_95", "high_95"))
    if (
        (primary["winner"], primary["reference"], primary["metric"])
        != (winner, "safe", "win")
        or not (0 <= q_wins <= q and 0 <= wins <= n and 0 <= safe <= n)
        or not (
            int(table[winner]["n"])
            == int(table["safe"]["n"])
            == int(primary["seed_pairs"])
            == n
        )
        or abs((wins - safe) / n - delta) > 1e-6
        or not -1 <= lo <= hi <= 1
    ):
        raise ValueError("Cup comparison differs from held-out results")
    links = '<a data-i18n href="__BASE__compare.html?p=cup&amp;d=2" data-zh="逐场对比 ↗" data-en="Races ↗">逐场对比 ↗</a>'
    if ready(root, "media/cup.png"):
        links += '<a href="__BASE__media/cup.png" data-zh="对战图 ↗" data-en="Results ↗">对战图 ↗</a>'
    if ready(root, "docs/cup.md"):
        links += '<a href="https://github.com/GavinQZhang/stk-racing-lab/blob/main/docs/cup.md" data-zh="实验说明 ↗" data-en="Study ↗">实验说明 ↗</a>'
    method_id = meta["drivers"][winner]["method"]
    recording = cup_recording(root, winner, method_id)
    method = escape(method_id)
    gap = f"{delta * 100:+.1f} [{lo * 100:.1f}, {hi * 100:.1f}]"
    zh = f"资格赛 {q_wins}/{q} 胜后锁定车手。困难组独立测试 {wins}/{n:,} 胜，固定规则 Safe 为 {safe}/{n:,} 胜。胜率差 {gap} 个百分点，括号内为配对 95% 区间。"
    en = f"Locked after {q_wins}/{q} qualifying wins. Held-out level 2 wins {wins}/{n:,} vs Safe {safe}/{n:,}. Gap {gap} percentage points, paired 95% CI."
    return f"""
<section class="cup" aria-label="Lighthouse Cup">
<div><span class="tag">LIGHTHOUSE CUP　/　L2</span>
<div><strong>{wins / n:.1%}</strong> <span data-zh="测试胜率" data-en="test wins">测试胜率</span></div></div>
<div><b><span data-zh="资格赛推荐车手" data-en="Qualified pick">资格赛推荐车手</span> · {method}</b>
<div data-zh="{zh}" data-en="{en}">{zh}</div>{recording}</div>
<div class="cup-links"><a class="download" download href="__BASE__agents/{winner}">{winner} ↓</a>
<div class="row">{links}<a href="__BASE__results/cup/summary.csv" download>CSV ↓</a></div></div>
</section>"""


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
        "TITLEZH": "初版 DDQN，冲线前夺回第一",
        "TITLEEN": "The first DDQN driver wins with a late pass",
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
        if ready(where, "paired.csv"):
            (pair,) = [
                r
                for r in read(where / "paired.csv")
                if (r["difficulty"], r["a"], r["b"], r["metric"])
                == (d, winner, "sprint-rule", "win")
            ]
            gap, lo, hi = (
                100 * float(pair[k]) for k in ("difference", "low_95", "high_95")
            )
            out["SHADOWZH"] += (
                f"资格赛选定的车手相对固定规则，测试胜率差为 {gap:+.1f} 个百分点，配对 95% 区间 [{lo:.1f}, {hi:.1f}]。"
            )
            out["SHADOWEN"] += (
                f" The qualified driver’s test win rate differed from the fixed rule by {gap:+.1f} percentage points, paired 95% CI [{lo:.1f}, {hi:.1f}]."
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
        if ready(where, "paired.csv"):
            effects = {
                r["metric"]: r
                for r in read(where / "paired.csv")
                if (r["stage"], r["difficulty"], r["a"], r["b"])
                == ("final", d, "clone", "ppo")
            }
            gap, lo, hi = (
                100 * float(effects["win"][k])
                for k in ("difference", "low_95", "high_95")
            )
            off = 100 * float(effects["offroad"]["difference"])
            times = {}
            for arm in ("ppo", "clone", "world"):
                sample = [
                    float(x["total_s"]) for x in data if x["run"].startswith(arm + "-")
                ]
                times[arm] = round(sum(sample) / len(sample))
            out["SHADOWZH"] = (
                "表中各组展示按筛选成绩选出的单个车手。每组训练三次，每次 1,536 场，计入示范采集和模型拟合。"
                f"平均耗时为纯世界模型 {times['world']} 秒、PPO {times['ppo']} 秒、模仿加 PPO {times['clone']} 秒。"
                f"难度 {d} 下，模仿加 PPO 相比直接 PPO 平均胜率差为 {gap:+.1f} 个百分点，配对 95% 区间 [{lo:.1f}, {hi:.1f}]，离道占比差为 {off:+.2f} 个百分点。"
            )
            out["SHADOWEN"] = (
                "The table shows one screen-selected actor per arm. Across three runs of 1,536 races each, "
                f"training averaged {times['world']} s for the world model, {times['ppo']} s for PPO and {times['clone']} s for BC + PPO, including demonstrations and model fitting. "
                f"At level {d}, BC + PPO versus PPO changed win rate by {gap:+.1f} percentage points, paired 95% CI [{lo:.1f}, {hi:.1f}], and off-road time by {off:+.2f} points."
            )
        if ready(root, "results/branches/summary.csv"):
            out["MORE"] += (
                '<a data-i18n href="__BASE__lab.html?view=time" data-zh="交互式计时对照 ↗" data-en="Compare training budgets ↗">交互式计时对照 ↗</a>'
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
        selected[k] == meta[k] for k in ("seed", "steps", "rank", "passes", "finish_s")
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
    tokens["CUP"] = cup_panel(root) if kind == "primary" else ""
    if available is None:
        available = [k for k in FILMS if film_ready(root, k)]
    if lab is None:
        lab = (root / "results/branches/summary.csv").is_file()
    nav = []
    for name in available:
        page = FILMS[name][0]
        zh, en = film_label(root, name)
        attr = ' aria-current="page"' if name == kind else ""
        nav.append(
            f'<a href="__BASE__{page}"{attr} data-i18n data-zh="{zh}" data-en="{en}">{zh}</a>'
        )
    for visible, name, zh, en in (
        (sector_ready(root), "sectors", "分段 PPO", "Sector PPO"),
        (challenge_ready(root), "challenge", "自己跑一圈 ↗", "Plan a lap ↗"),
        (
            ready(root, "results/choices/scenes.json"),
            "choices",
            "你来选战术 ↗",
            "Pick a tactic ↗",
        ),
        (
            ready(root, "results/pace-factors/manifest.json"),
            "failure",
            "退化复盘",
            "Why it slowed",
        ),
        (lab, "lab", "九战术实验", "Tactic lab"),
    ):
        if visible:
            nav.append(
                f'<a href="__BASE__{name}.html" data-i18n data-zh="{zh}" data-en="{en}">{zh}</a>'
            )
    tokens["REEL"], tokens["REELZH"], tokens["REELEN"] = reel(root)
    tokens["CAPTIONS"] = json.dumps(
        captions(root, tokens["REEL"]), separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    tokens["NAV"] = (
        '<div class="race-nav">' + "".join(nav) + "</div>" if len(nav) > 1 else ""
    )
    tokens["ROWS"] = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    tokens["META"] = json.dumps(meta)
    base = os.path.relpath(root, dest.parent)
    web = video.parent / ("stream.mp4" if kind == "primary" else kind + "-stream.mp4")
    for key, file in [
        ("STREAM", web if web.is_file() and web.stat().st_size else video),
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
        if film_ready(root, kind):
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

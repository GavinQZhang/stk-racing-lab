"""Edit the silent 82 s STK film from recorded races and intervention cameras.

From the repository root, with FFmpeg, ffprobe, Lato and Noto Sans CJK installed:
    python -m scripts.story --dest runs/story.mp4 --edl runs/story.json
    python -m scripts.story --shot finish --start 82 --dest runs/pass.png

All positions are zero-based frames. The race timer excludes the starting grid.
Short tests can use --shot and --frames. A separate --choices-root is only
accepted for watermarked development previews of the two intervention shots.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageDraw, ImageFont

from src.driver import LINES, PACES
from src.hud import font

W, H, FPS = 1600, 900, 30
INK, NIGHT, TINT = "#07121C", "#102535", "#203B4A"
WHITE, FAINT, MINT, GOLD = "#F6FAFC", "#BAD1DF", "#53FBD0", "#FFCA63"
LINE = ("左偏", "基准", "右偏")
PACE = ("收油", "巡航", "进攻")
HOME = "gavinqzhang.github.io/stk-racing-lab/"
CAMERAS = {
    "launch": "full-race",
    "pass": "full-race",
    "charge": "full-race",
    "finish": "full-race",
    "policy": "full-race",
    "setback": "benchmark",
    "test1": "benchmark",
    "duel": "hard",
    "test2": "hard",
    "world": "world",
    "fork": "choices",
    "pair": "choices",
    "flag": "world",
    "links": "world",
}
FFMPEG = [
    "ffmpeg",
    "-nostdin",
    "-v",
    "error",
    "-xerror",
    "-filter_threads",
    "2",
    "-filter_complex_threads",
    "2",
    "-threads",
    "2",
]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect_video(path, size, frames, fps):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-threads",
        "2",
        "-show_streams",
        "-of",
        "json",
        path,
    ]
    streams = json.loads(subprocess.check_output(cmd))["streams"]
    check(len(streams) == 1, f"Expected one silent video track in {path}")
    v = streams[0]
    check(
        v["codec_name"] == "h264"
        and v["pix_fmt"] == "yuv420p"
        and v["r_frame_rate"] == v["avg_frame_rate"] == f"{fps}/1"
        and int(v["nb_frames"]) == frames
        and float(v["start_time"]) == 0
        and (v["width"], v["height"]) == size,
        f"Unexpected video geometry, frame count or timing in {path}",
    )


def tactic(row):
    return 3 * LINES.index(row["line"]) + PACES.index(row["pace"])


def positions(rows):
    return [
        i
        for i in range(1, len(rows))
        if int(rows[i]["rank"]) < int(rows[i - 1]["rank"])
    ]


@dataclass
class Camera:
    path: Path
    meta: dict
    rows: list
    first: int = 0
    dev: bool = False

    @property
    def fps(self):
        return self.meta["fps"]

    def clock(self, index):
        row = self.rows[index]
        return float(row["t"] if isinstance(row, dict) else row[0])


def race(root, key, probe=True):
    path = root / "media" / f"{key}.mp4"
    m, rows = load(path.with_suffix(".json")), table(path.with_suffix(".csv"))
    n = len(rows)
    level = 1 if key in ("full-race", "benchmark") else 2
    fps = 10 if key == "benchmark" else FPS
    check(m["difficulty"] == level and m["fps"] == fps and m["steps"] == n, path)
    if probe:
        inspect_video(path, (W, H), n, fps)
    check(m["finished"] and m["start"] == int(rows[0]["rank"]) == 4, path)
    check(
        m["rank"] == int(rows[-1]["rank"])
        and abs(float(rows[-1]["t"]) - m["finish_s"]) < 0.2,
        path,
    )
    check(m["passes"] == len(m["events"]) == int(rows[-1]["passes"]), path)
    for k, e in enumerate(m["events"], 1):
        r = next(r for r in rows if int(r["passes"]) >= k)
        check(
            abs(float(r["t"]) - e["confirmed_s"]) <= 0.0006
            and int(r["rank"]) == e["rank"],
            path,
        )
    check(all(int(r["frame"]) == i for i, r in enumerate(rows)), path)
    if level == 1:
        manifest = load(root / "checkpoints/manifest.json")
        check(m["method"] == manifest["deployed"], path)
        check((key == "benchmark") == (m["seed"] in manifest["test"]), path)
        field = "q"
    else:
        study, tag = ("sprint", "2") if key == "hard" else ("efficiency", "world")
        frozen = load(root / "results" / study / "frozen.json")
        check(
            m["method"] == frozen["winners"][tag]
            and m["seed"] in frozen["split"]["camera"],
            path,
        )
        check(m.get("action_scores") == "probabilities", path)
        field = "p"
    first = next(
        i for i, r in enumerate(rows) if any(float(r[f"{field}{k}"]) for k in range(9))
    )
    for i in range(first, n, 3 * fps // 10):
        tick = rows[i]
        scores = [float(tick[f"{field}{k}"]) for k in range(9)]
        check(
            max(scores) - scores[tactic(tick)] < 0.00002,
            f"Unmatched action at {path}:{i}",
        )
        if field == "p":
            check(min(scores) >= 0 and abs(sum(scores) - 1) < 0.0001, path)
        for row in rows[i : i + 3 * fps // 10]:
            check(tactic(row) == tactic(tick), path)
            check(
                all(row[f"{field}{k}"] == tick[f"{field}{k}"] for k in range(9)), path
            )
    return Camera(path, m, rows, first)


def choices(root, scene_id=None, dev=False, probe=True):
    folder = root / "results/choices"
    data = load(folder / "scenes.json")
    scene = next(
        (s for s in data["scenes"] if not scene_id or s["id"] == scene_id), None
    )
    check(scene is not None, f"Missing branch scene {scene_id}")
    path = root / scene["video"]
    check(
        (data["fps"], data["frames"], data["split"], data["end"]) == (30, 144, 53, 89),
        path,
    )
    check(
        scene["difficulty"] == 2 and path == root / "media" / (scene["id"] + ".mp4"),
        path,
    )
    check(digest(path) == scene["video_sha256"], path)
    check(digest(folder / (scene["id"] + ".npz")) == scene["trace_sha256"], path)
    if probe:
        inspect_video(path, (1920, 1080), data["frames"], data["fps"])
    if not dev:
        frozen = load(root / "results/efficiency/frozen.json")
        check(
            scene["seed"] in frozen["split"]["camera"]
            and data["actor"] == frozen["winners"]["world"],
            path,
        )
        check(
            "dynamics_sha256" in data and "actor_sha256" in data, "Development manifest"
        )
    split, end = data["split"], data["end"]
    actions = scene["actions"]
    check([a["action"] for a in actions] == list(range(9)), path)
    check(max(scene["probs"]) - scene["probs"][scene["greedy"]] < 1e-6, path)
    for a in actions:
        rows = a["trace"]
        check(
            len(rows) == data["frames"]
            and rows[: split + 1] == actions[0]["trace"][: split + 1],
            path,
        )
        check(all(r[11] == a["action"] for r in rows[split + 1 : end + 1]), path)
        check(all(math.isfinite(a[k]) for k in ("predicted", "actual")), path)
    # Show a deliberately contrasting example, not an estimate of a typical gap.
    g = scene["greedy"]
    other = max(
        (k for k in range(9) if k != g),
        key=lambda k: abs(actions[k]["actual"] - actions[g]["actual"]),
    )
    meta = dict(scene, method=data["actor"], fps=FPS, split=split, end=end, other=other)
    return Camera(path, meta, actions[g]["trace"], dev=dev)


def results(root, camera):
    level = camera.meta["difficulty"]
    folder = root / "results"
    if level == 1:
        summary = [
            r
            for r in table(folder / "summary.csv")
            if r["split"] == "test" and r["karts"] == "4"
        ]
        names = [
            (camera.meta["method"], "Double DQN"),
            ("rule", "固定规则"),
            ("ai", "原生 AI"),
            ("random", "随机战术"),
        ]
        total = 30
        raw = [
            r
            for r in table(folder / "races.csv")
            if r["split"] == "test" and r["karts"] == "4"
        ]
        seeds = load(root / "checkpoints/manifest.json")["test"]
    else:
        summary = table(folder / "sprint/summary.csv")
        names = [
            (camera.meta["method"], "难度 2 专项车手"),
            ("sprint-rule", "Sprint 固定规则"),
            ("ai", "原生 AI"),
        ]
        total = 150
        raw = table(folder / "sprint/test.csv")
        seeds = load(folder / "sprint/frozen.json")["split"]["test"]
    check(len(set(seeds)) == len(seeds) == total, "Unexpected test panel")
    bars = []
    for method, title in names:
        (row,) = [
            r
            for r in summary
            if int(r["difficulty"]) == level and r["method"] == method
        ]
        check(
            int(row["n"]) == total
            and 0 <= int(row["wins"]) <= int(row["finishes"]) <= total,
            method,
        )
        runs = [
            r for r in raw if int(r["difficulty"]) == level and r["method"] == method
        ]
        check(
            len(runs) == total and {int(r["seed"]) for r in runs} == set(seeds), method
        )
        check(all(int(r["start"]) == 4 for r in runs), method)
        check(sum(int(r["win"]) for r in runs) == int(row["wins"]), method)
        check(sum(int(r["finished"]) for r in runs) == int(row["finishes"]), method)
        bars.append((title, int(row["wins"]), total))
    return bars


def battle(cam, length, tail):
    """Find close racing before the separate finish shot. Never assume a win."""
    rows = cam.rows
    last = len(rows) - tail - length
    lower = cam.first + 60
    check(lower <= last, cam.path)
    gains = set(positions(rows))
    scores = []
    for i, r in enumerate(rows):
        gap = min(abs(float(r["s3"]) - float(r[f"s{k}"])) for k in range(3))
        scores.append(max(0, 8 - gap) + (80 if i in gains else 0))
    return max(
        range(lower, last + 1), key=lambda i: sum(scores[i + 15 : i + length - 15])
    )


@dataclass
class Cut:
    name: str
    cam: Camera
    start: int
    steps: int
    repeat: int = 1
    still: int = 0
    bars: list | None = None
    overlay: Callable | None = None
    views: tuple[int, int] | None = None

    @property
    def length(self):
        return self.steps * self.repeat + self.still

    def source(self, at):
        check(0 <= at < self.length, f"Frame {at} beyond {self.name}")
        return self.start + min(self.steps - 1, at // self.repeat)


def edit(root, shot=None, choices_root=None, scene_id=None, *, probe=True):
    """Plan shots from telemetry. Offline audits may defer probing to --decode."""
    check(
        choices_root is None or shot in ("fork", "pair"),
        "Use --choices-root only for an intervention preview",
    )
    sources = {}
    cuts = []
    for key, file in CAMERAS.items():
        if shot and key != shot:
            continue
        if file not in sources:
            if file == "choices":
                sources[file] = choices(
                    choices_root or root, scene_id, choices_root is not None, probe
                )
            else:
                sources[file] = race(root, file, probe)
        cam = sources[file]
        m, rows = cam.meta, cam.rows
        n = len(rows)
        if file == "full-race":
            gains = positions(rows)
            leads = [i for i in gains if rows[i]["rank"] == "1"]
            check(m["rank"] == 1 and m["passes"] == 3 and len(leads) > 1, cam.path)
            check(rows[gains[0]]["rank"] == "3" and n - 93 < leads[-1], cam.path)
        if key == "launch":
            c = Cut(key, cam, cam.first + 12, 102)
        elif key == "pass":
            c = Cut(key, cam, gains[0] - 44, 87)
        elif key == "charge":
            c = Cut(key, cam, leads[0] - 82, 138)
        elif key == "finish":
            c = Cut(key, cam, n - 93, 93, 2)
        elif key == "policy":
            c = Cut(key, cam, cam.first + 29 * 9, 225)
        elif key == "setback":
            check(m["rank"] == 4 and len(m["events"]) == 1, cam.path)
            c = Cut(key, cam, positions(rows)[0] - 18, 45, 3)
        elif key == "test1":
            c = Cut(key, cam, n - 75, 75, 3, bars=results(root, cam))
        elif key == "duel":
            c = Cut(key, cam, battle(cam, 192, 192), 192)
        elif key == "test2":
            c = Cut(key, cam, n - 192, 192, bars=results(root, cam))
        elif key == "world":
            c = Cut(key, cam, battle(cam, 210, 102), 210)
        elif key == "fork":
            c = Cut(key, cam, 0, n, 2)
        elif key == "pair":
            c = Cut(key, cam, m["end"] - 71, 72, 2, 144)
        elif key == "flag":
            c = Cut(key, cam, n - 102, 102)
        elif key == "links":
            c = Cut(key, cam, n - 1, 1, 1, 89)
        check(0 <= c.start and c.start + c.steps <= n, key)
        cuts.append(c)
    check(cuts and (shot or sum(c.length for c in cuts) == 82 * FPS), "Invalid edit")
    return cuts


# Graphics are drawn at output resolution. The track, cars and effects are
# always crops of the actual camera. None of the traces synthesize motion.
@lru_cache(None)
def face(size, style):
    if style in ("cn", "light"):
        weight = "Bold" if style == "cn" else "Regular"
        path = Path("/usr/share/fonts/opentype/noto") / f"NotoSansCJK-{weight}.ttc"
        if not path.is_file():
            raise FileNotFoundError(
                f"Install fonts-noto-cjk for Chinese captions ({path})"
            )
        return ImageFont.truetype(str(path), size, index=2)
    return font(size, style)


def label(d, x, y, s, px, color=WHITE, style="cn", anchor="lm"):
    d.text(
        (round(x), round(y)), str(s), fill=color, font=face(px, style), anchor=anchor
    )


def bar(d, x, y, width, color, height=4):
    if width >= 1:
        d.rectangle((x, y, x + int(width) - 1, y + height - 1), color)


def accent(d, x, y, tag, color=MINT):
    for i in range(3):
        u = x + 11 * i
        d.polygon(
            [(u, y + 10), (u + 6, y + 10), (u + 13, y - 10), (u + 7, y - 10)],
            fill=color,
        )
    label(d, x + 50, y, tag, 22, color, "mono")


def ease(t):
    return 1 - (1 - min(1, max(t, 0))) ** 3


def shade(frame, stops, axis="y"):
    # One cached 8-bit mask per layout, no per-pixel Python loop per frame.
    frame.paste(INK, (0, 0, *frame.size), mask=gradient(*frame.size, stops, axis))


@lru_cache(10)
def gradient(width, height, stops, axis):
    n = height if axis == "y" else width
    levels = []
    for (a, lo), (b, hi) in pairwise(stops):
        levels.extend(round(lo + (hi - lo) * (i - a) / (b - a)) for i in range(a, b))
    check(len(levels) == n, "Gradient must span the image")
    return Image.frombytes(
        "L", (1, n) if axis == "y" else (n, 1), bytes(levels)
    ).resize((width, height), Image.Resampling.NEAREST)


DUSK = ((0, 239), (128, 90), (212, 0), (490, 0), (605, 126), (695, 220), (900, 250))


@lru_cache(1)
def corners():
    edge = gradient(
        W, H, ((0, 253), (182, 234), (418, 0), (1260, 0), (1435, 211), (1600, 252)), "x"
    )
    low = gradient(W, H, ((0, 0), (442, 0), (593, 240), (900, 255)), "y")
    return ImageChops.multiply(edge, low)


def horizon(frame):
    shade(frame, DUSK)
    frame.paste(INK, (0, 0, W, H), mask=corners())


def header(d, cut, at):
    if cut.name in ("policy", "test1", "test2", "world"):
        d.rectangle((0, 0, W, 106), INK)

    m = cut.cam.meta
    level = m["difficulty"]
    color = MINT if level == 1 else GOLD
    label(d, 55, 53, "STK RACING LAB", 30, WHITE, "italic")
    d.polygon(((317, 33), (384, 33), (374, 73), (307, 73)), color)
    label(d, 345, 52, f"L{level}", 26, INK, "italic", "mm")
    label(d, 406, 54, "SUPERTUXKART   /   LIGHTHOUSE", 19, FAINT, "mono")
    if cut.cam.dev:
        tag = "开发试录"
    elif cut.cam.path.stem == "benchmark":
        tag = "DDQN 测试种子复跑"
    elif cut.name in ("world", "flag"):
        tag = "世界模型车手 · 筛选示例"
    else:
        tag = "筛选示例"
    rate = FPS / (cut.cam.fps * cut.repeat)
    mark = "定格" if at >= cut.steps * cut.repeat else f"{rate:g}×"
    label(d, 1225, 53, tag, 23, color, "cn", "rm")
    label(d, 1256, 54, f"SEED {m['seed']}", 21, WHITE, "mono")
    d.line((1446, 41, 1446, 66), FAINT, 2)
    label(d, 1543, 52, mark, 23, WHITE, "cn", "rm")


def lower(d, at, tag, title, sub, color=MINT):
    x = 54 + round(16 * (1 - ease(at / 13)))
    accent(d, x + 2, 660, tag, color)
    label(d, x - 2, 731, title, 60)
    label(d, x + 1, 818, sub, 33, WHITE, "light")


def hud(d, r, cut, x=1542):
    rk = int(r["rank"])
    label(d, x - 186, 742, f"P{rk}", 102, MINT if rk == 1 else WHITE, "italic", "rm")
    d.line((x - 145, 699, x - 145, 790), TINT, 3)
    label(d, x, 724, f"{float(r['v']):.0f}", 58, WHITE, "italic", "rm")
    label(d, x, 778, "km/h", 23, FAINT, "mono", "rm")
    clock = f"RACE TIME   {float(r['t']):05.2f} s"
    if int(r["frame"]) == len(cut.cam.rows) - 1:
        clock = f"FINISH   {cut.cam.meta['finish_s']:.2f} s"
    label(d, x, 826, clock, 21, FAINT, "mono", "rm")


def history(d, cut, r):
    """Show only elapsed race history. Game HUD rank transitions may lag the engine."""
    x, y, width = 1199, 126, 335
    label(d, x - 16, y, "P1", 17, FAINT, "mono", "rm")
    label(d, x - 16, y + 51, "P4", 17, FAINT, "mono", "rm")
    for j in range(4):
        bar(d, x, y + 17 * j, width, "#425566", 1)
    prev = 4
    path = [(x, y + 51)]
    finish = cut.cam.meta["finish_s"]
    for row in cut.cam.rows[: int(r["frame"]) + 1]:
        pos = int(row["rank"])
        if prev != pos or row is r:
            u = x + round(width * min(1, float(row["t"]) / finish))
            path += [(u, y + 17 * (prev - 1)), (u, y + 17 * (pos - 1))]
            prev = pos
    d.line(path, MINT, 3)
    u, v = path[-1]
    d.ellipse((u - 5, v - 5, u + 5, v + 5), WHITE)


def hero(frame, cut, at):
    horizon(frame)
    d = ImageDraw.Draw(frame)
    m = cut.cam.meta
    r = cut.cam.rows[cut.source(at)]
    header(d, cut, at)
    hud(d, r, cut)
    history(d, cut, r)
    if cut.name == "launch":
        lower(
            d,
            at,
            "LAST ON THE GRID   /   DOUBLE DQN",
            "红车从末位发车",
            "一圈赛程，强化学习车手挑战三辆原生 AI。",
        )
    elif cut.name == "pass":
        lower(
            d,
            at,
            "FIRST MOVE",
            "争夺第三位",
            "领先超过 0.5 米并保持 1 秒，才计入超车。",
        )
    elif cut.name == "charge":
        second, lead = [
            cut.cam.rows[j]
            for j in positions(cut.cam.rows)
            if cut.start <= j < cut.start + cut.steps
        ]
        lower(
            d,
            at,
            "SIDE BY SIDE",
            "连续超越两辆车",
            f"{float(second['t']):.2f} 秒升到第二，{float(lead['t']):.2f} 秒第一次领跑。",
        )
    elif cut.name == "finish":
        last = next(r for r in reversed(cut.cam.rows) if r["rank"] != "1")
        lead = cut.cam.rows[int(last["frame"]) + 1]
        if int(r["frame"]) < int(lead["frame"]):
            lower(
                d,
                at,
                "FINAL STRAIGHT",
                "最后的直道，又落后了",
                "蓝车在前，红车还有一次机会。",
                GOLD,
            )
        else:
            gap = m["finish_s"] - float(lead["t"])
            lower(
                d,
                at,
                "PHOTO FINISH",
                f"冲线前 {gap:.2f} 秒，夺回第一",
                f"第四位起跑，最终以 {m['finish_s']:.2f} 秒赢下这一圈。",
            )
    elif cut.name == "setback":
        lower(
            d,
            at,
            "SAME POLICY",
            "换一场，结局就变了",
            "同一个车手也完成了超车，这一圈却只拿到第四。",
            GOLD,
        )
    elif cut.name == "duel":
        algo = {"ppo": "PPO", "sac": "离散 SAC", "all": "PPO 与离散 SAC"}[
            m["method"].split("-")[0]
        ]
        if at < 96:
            lower(
                d,
                at,
                "LEVEL 2   /   SPRINT",
                "对手升到难度 2",
                "红车再次从末位出发，挑战三辆更强的原生 AI。",
                GOLD,
            )
        else:
            lower(
                d,
                at - 96,
                "LEVEL 2   /   SPRINT",
                "让 PPO 和离散 SAC 参赛",
                f"画面中的 {algo} 车手由资格赛选出。",
                GOLD,
            )
    elif cut.name == "flag":
        lower(
            d,
            at,
            "BACK ON TRACK",
            f"本场红车最终第{'一二三四'[m['rank'] - 1]}名",
            f"世界模型辅助训练的车手    /    完赛用时 {m['finish_s']:.2f} 秒",
            GOLD,
        )
    return frame


def policy(camera, cut, at):
    """Live action matrix and actuator readout, synchronized to the visible kart."""
    frame = Image.new("RGB", (W, H), INK)
    frame.paste(camera)
    horizon(frame)
    d = ImageDraw.Draw(frame)
    world = cut.name == "world"
    i = cut.source(at)
    r = cut.cam.rows[i]
    sel = tactic(r)
    d.polygon([(1078, 107), (1600, 107), (1600, 900), (985, 900)], NIGHT)
    d.line((1078, 107, 985, 900), MINT, 5)
    header(d, cut, at)
    if world:
        tag, title, hint = (
            (
                "MODEL-BASED TRAINING",
                "让模型先想四步",
                "训练时，世界模型预测接下来 1.2 秒的状态和回报。",
            )
            if at < 108
            else (
                "POLICY ONLY",
                "上场时，只带策略网络",
                "它每 0.3 秒选一次战术，控制器负责执行。",
            )
        )
    else:
        tag, title, hint = (
            (
                "DOUBLE DQN",
                "每 0.3 秒，九选一",
                "网络根据赛道、车辆和对手的状态，选择走线和速度档。",
            )
            if at < 113
            else (
                "FEEDBACK CONTROL",
                "每 0.1 秒，修正操作",
                "控制器调整转向、漂移和氮气。镜头只供回放。",
            )
        )
    lower(d, at, tag, title, hint)
    # Two displays of the same 3 x 3 action order, with distinct units.
    label(d, 1115, 169, "战术概率" if world else "动作价值", 36)
    label(d, 1542, 173, "POLICY" if world else "Q VALUE", 19, FAINT, "mono", "rm")
    for k, name in enumerate(PACE):
        label(d, 1221 + 128 * k, 248, name, 23, FAINT, "cn", "mm")
    for j, name in enumerate(LINE):
        label(d, 1114, 313 + 78 * j, name, 23, FAINT, "cn", "mm")
    for k in range(9):
        j, col = divmod(k, 3)
        x, y = 1160 + 128 * col, 279 + 78 * j
        active = k == sel
        d.rectangle((x, y, x + 121, y + 68), MINT if active else TINT)
        value = f"{float(r[f'p{k}']):.1%}" if world else f"{float(r[f'q{k}']):.2f}"
        label(d, x + 60, y + 34, value, 25, INK if active else WHITE, "mono", "mm")
    phase = (i - cut.cam.first) % 9
    for j in range(3):
        bar(d, 1095 + j * 151, 544, 144, MINT if j <= phase // 3 else TINT, 6)
    label(d, 1095, 605, f"{LINE[sel // 3]}   /   {PACE[sel % 3]}", 36, MINT)
    label(
        d,
        1540,
        607,
        f"P{r['rank']}   {float(r['v']):.0f} km/h",
        21,
        WHITE,
        "mono",
        "rm",
    )
    label(d, 1095, 686, "转向", 24, FAINT)
    label(d, 1540, 686, f"{float(r['steer']):+.2f}", 23, WHITE, "mono", "rm")
    bar(d, 1095, 725, 444, TINT, 8)
    target = round(1317 + 220 * float(r["steer"]))
    d.line((1317, 729, target, 729), MINT, 8)
    d.line((1317, 715, 1317, 744), WHITE, 2)
    d.ellipse((target - 7, 722, target + 7, 736), WHITE)
    for j, (field, tag) in enumerate(
        zip(("gas", "drift", "nitro", "brake"), ("油门", "漂移", "氮气", "制动"))
    ):
        x = 1095 + 114 * j
        active = float(r[field]) > 0
        d.rectangle((x, 783, x + 101, 837), GOLD if active else TINT)
        label(d, x + 50, 810, tag, 23, INK if active else FAINT, "cn", "mm")
    return frame


def chart(camera, cut, at):
    frame = Image.new("RGB", (W, H), INK)
    frame.paste(camera, (650, 0))
    horizon(frame)
    d = ImageDraw.Draw(frame)
    d.polygon([(0, 107), (759, 107), (659, 900), (0, 900)], NIGHT)
    d.line((759, 107, 659, 900), MINT, 5)
    header(d, cut, at)
    n = cut.bars[0][2]
    accent(d, 55, 174, f"L{cut.cam.meta['difficulty']}   /   PAIRED TEST")
    label(d, 52, 255, f"{n} 场配对测试", 56)
    label(d, 55, 332, "相同发车位、相同种子，比较夺冠场数", 26, FAINT, "light")
    for j, (title, wins, _) in enumerate(cut.bars):
        y = 420 + j * (100 if n == 30 else 133)
        color = [MINT, GOLD, WHITE, FAINT][j]
        label(d, 56, y, title, 30)
        label(d, 600, y - 2, f"{wins} / {n}", 33, color, "italic", "rm")
        bar(d, 56, y + 36, 544, TINT, 13)
        bar(d, 56, y + 36, 544 * wins / n * ease((at - j * 6) / 24), color, 13)
    label(d, 56, 829, "数据来自无渲染测试，右侧为单场录像。", 23, FAINT, "light")
    r = cut.cam.rows[cut.source(at)]
    label(
        d,
        1537,
        146,
        f"P{r['rank']}    /    {float(r['t']):05.2f} s",
        24,
        WHITE,
        "mono",
        "rm",
    )
    if n == 30:
        check(
            cut.bars[0][1] == cut.bars[1][1],
            "Revise the tie caption for a changed panel",
        )
        if at < 105:
            title = f"原生 AI 赢了 {cut.bars[2][1]} 场"
            text = f"同一发车位改用随机战术，只赢了 {cut.bars[3][1]} 场。"
        else:
            title = f"各赢 {cut.bars[0][1]} 场"
            text = "Double DQN 和固定规则打成平手。"
    else:
        title = f"专项车手赢了 {cut.bars[0][1]} 场"
        text = "难度 2 使用独立的测试种子。"
    label(d, 790, 719, title, 54)
    label(d, 792, 811, text, 32, WHITE, "light")
    return frame


def tile(image, k, size):
    # The source is a 3 x 3 video of 640 x 360 engine captures in action order.
    row, col = divmod(k, 3)
    x, y = 640 * col + 144, 360 * row + 74
    return image.resize(size, Image.Resampling.BICUBIC, (x, y, x + 352, y + 198))


def fork(camera, cut, at):
    frame = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(frame)
    m = cut.cam.meta
    i, g = cut.source(at), m["greedy"]
    header(d, cut, at)
    for k, name in enumerate(PACE):
        label(d, 260 + k * 337, 149, name, 26, WHITE, "cn", "mm")
    for k, name in enumerate(LINE):
        label(d, 53, 278 + k * 193, name, 24, WHITE, "cn", "mm")
    for k in range(9):
        row, col = divmod(k, 3)
        x, y = 96 + col * 337, 186 + row * 193
        frame.paste(tile(camera, k, (328, 184)), (x, y))
        if k == g:
            d.rectangle((x - 3, y - 3, x + 330, y + 186), outline=MINT, width=5)
            d.rectangle((x, y, x + 56, y + 32), fill=MINT)
            label(d, x + 28, y + 15, "首选", 18, INK, "cn", "mm")
    d.line((1129, 138, 1129, 765), TINT, 2)
    accent(d, 1171, 165, "NINE RUNS")
    label(d, 1168, 238, "同一决策点", 43)
    label(d, 1168, 305, "九种战术", 50, MINT)
    phase = int(i > m["split"]) + int(i > m["end"])
    spans = (0, m["split"] + 1, m["end"] + 1, len(cut.cam.rows))
    for j, title in enumerate(("匹配前序状态", "锁定各自动作", "交回策略网络")):
        y = 439 + 106 * j
        color = MINT if phase == j else FAINT
        label(d, 1171, y, title, 28, color)
        duration = spans[j + 1] - spans[j]
        label(d, 1540, y, f"{duration / FPS:.1f} s", 25, color, "mono", "rm")
        fraction = min(1, max(0, (i + 1 - spans[j]) / duration))
        bar(d, 1171, y + 39, 371, TINT, 7)
        bar(d, 1171, y + 39, 371 * fraction, color, 7)
    text = [
        "九次游戏实跑，先核对相同的观测和决策历史。",
        "每辆红车固定一种战术，连续执行四次。",
        "1.2 秒后恢复自主驾驶。绿框标出策略最初的首选。",
    ][phase]
    label(d, W // 2, 823, text, 36, WHITE, "cn", "mm")
    return frame


def pair(camera, cut, at):
    frame = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(frame)
    header(d, cut, at)
    m = cut.cam.meta
    i = cut.source(at)
    frozen = i == m["end"]
    for j, k in enumerate((m["greedy"], m["other"])):
        a = m["actions"][k]
        r = a["trace"][i]
        x = 54 + 758 * j
        color = MINT if not j else GOLD
        accent(d, x, 137, "POLICY PICK" if not j else "ALTERNATIVE", color)
        title = ("首选" if not j else "对照") + f"    {LINE[k // 3]} / {PACE[k % 3]}"
        label(d, x + 731, 136, title, 29, color, "cn", "rm")
        frame.paste(tile(camera, k, (736, 414)), (x, 179))
        bar(d, x, 175, 736, color, 5)
        bar(d, x, 592, 736, TINT, 5)
        bar(
            d,
            x,
            592,
            736 * max(0, (i - m["split"]) / (m["end"] - m["split"])),
            color,
            5,
        )
        label(d, x, 628, f"P{r[2]}    /    {r[3]:.1f} km/h", 21, FAINT, "mono")
        label(d, x + 731, 628, f"RACE TIME   {r[0]:.2f} s", 21, FAINT, "mono", "rm")
        for side, (name, field) in enumerate(
            (("模型预测", "predicted"), ("游戏实测", "actual"))
        ):
            value = f"{a[field]:+.3f}" if not side or frozen else "..."
            left = x + 377 * side
            label(d, left, 706, name, 26, WHITE)
            label(
                d, left + 349, 704, value, 45, color if side else WHITE, "italic", "rm"
            )
    if not frozen:
        msg = "两段画面都来自游戏。世界模型预测 1.2 秒的折扣回报。"
    elif at < 216:
        a, b = (m["actions"][k] for k in (m["greedy"], m["other"]))
        prediction, actual = (a[k] - b[k] for k in ("predicted", "actual"))
        if min(abs(prediction), abs(actual)) < 0.001:
            msg = "两项预测或实测回报很接近，难以区分。"
        elif prediction * actual > 0:
            msg = "这一次，模型排在前面的动作，实测回报也更高。"
        else:
            msg = "这一次，模型对两项动作的排序与实测相反。"
    else:
        msg = "短期回报只衡量这 1.2 秒，无法决定整圈胜负。"
    label(d, 800, 788, msg, 33, WHITE, "cn", "mm")
    label(
        d,
        800,
        850,
        "对照取实测回报与首选差距最大的动作。分支片段不计入胜场。",
        23,
        FAINT,
        "light",
        "mm",
    )
    return frame


def links(frame, cut, at):
    shade(frame, ((0, 245), (440, 149), (900, 249)))
    shade(frame, ((0, 177), (800, 86), (1600, 35)), "x")
    d = ImageDraw.Draw(frame)
    accent(d, 88, 187, "SUPERTUXKART    /    LIGHTHOUSE")
    label(d, 79, 311, "STK RACING LAB", 105, WHITE, "italic")
    label(d, 88, 443, "回放每次超车，亲手选一次战术。", 49)
    bar(d, 90, 550, 121, MINT, 7)
    label(d, 87, 632, HOME, 47, MINT, "mono")
    label(d, 90, 741, "交互回放    /    逐场数据    /    训练代码", 29, WHITE, "light")
    label(
        d,
        90,
        832,
        "SuperTuxKart 1.5    /    游戏与美术署名见项目 docs/credits.md",
        21,
        FAINT,
        "light",
    )
    return frame


def compose(image, cut, at):
    if cut.overlay:
        return cut.overlay(image.copy(), cut, at)
    painter = {
        "policy": policy,
        "world": policy,
        "test1": chart,
        "test2": chart,
        "fork": fork,
        "pair": pair,
        "links": links,
    }.get(cut.name, hero)
    return painter(image.copy() if painter in (hero, links) else image, cut, at)


def source_view(cut):
    """Discard the outer instrumentation of the 1600 x 900 HUD, retaining gameplay."""
    if cut.name in ("fork", "pair") or cut.views:
        return (1920, 1080), "null"
    if cut.name in ("policy", "world"):
        return (1100, 900), "crop=880:720:200:78,scale=1100:900:flags=bicubic"
    if cut.name in ("test1", "test2"):
        return (950, 900), "crop=760:720:260:78,scale=950:900:flags=bicubic"
    return (W, H), "crop=1032:580:124:132,scale=1600:900:flags=bicubic"


def frames(cut, start, count):
    first = cut.source(start)
    last = cut.source(start + count - 1)
    fps = cut.cam.fps
    second, skip = divmod(first, fps)
    size, view = source_view(cut)
    length = 3 * size[0] * size[1]
    cmd = [
        *FFMPEG,
        "-ss",
        str(second),
        "-i",
        cut.cam.path,
        "-vf",
        f"trim=start_frame={skip}:end_frame={skip + last - first + 1},{view}",
        "-threads",
        "2",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader:
        current = -1
        try:
            for at in range(start, start + count):
                if cut.source(at) != current:
                    current = cut.source(at)
                    raw = reader.stdout.read(length)
                    check(
                        len(raw) == length, f"Short frame {current} in {cut.cam.path}"
                    )
                    image = Image.frombytes("RGB", size, raw)
                yield compose(image, cut, at)
            check(not reader.stdout.read(1) and reader.wait() == 0, "Decode failed")
        finally:
            reader.stdout.close()
            if reader.poll() is None:
                reader.terminate()


def source_hashes(cuts):
    """Read each distinct source recording once, even for repeated shots."""
    return {path: digest(path) for path in dict.fromkeys(c.cam.path for c in cuts)}


def edit_list(cuts, hashes, *, start=0, count=None):
    """Return a JSON-native edit plan from the cuts and supplied source digests."""
    check(cuts, "Expected at least one shot")
    check(
        len(cuts) == 1 or (start == 0 and count is None),
        "Select --shot for partial exports",
    )
    spans = []
    total = 0
    for c in cuts:
        n = (c.length - start) if count is None else count
        check(n > 0, "Expected at least one frame")
        src, end = c.source(start), c.source(start + n - 1)
        check(0 <= src <= end < len(c.cam.rows), f"Source range for {c.name}")
        m = c.cam.meta
        record = {
            "shot": c.name,
            "file": c.cam.path.name,
            "seed": m["seed"],
            "level": m["difficulty"],
            "method": m["method"],
            "output_first": total,
            "output_frames": n,
            "source_first": src,
            "source_last": end,
            "fps": c.cam.fps,
            "frames_per_sample": c.repeat,
            "still_frames": max(0, start + n - max(start, c.steps * c.repeat)),
        }
        if hashes is not None:
            record["video_sha256"] = hashes[c.cam.path]
            record["development"] = c.cam.dev
            record["output_sample_phase"] = start % c.repeat
            record["race_time_s"] = [c.cam.clock(src), c.cam.clock(end)]
        if c.bars:
            record["test_wins"] = [list(bar) for bar in c.bars]
        if c.name == "pair":
            record["actions"] = [m["greedy"], m["other"]]
        if c.views:
            record["actions"] = list(c.views)
            record["trace_sha256"] = m["trace_sha256"]
        spans.append(record)
        total += n
    plan = {"fps": FPS, "frames": total, "cuts": spans}
    for c in cuts:
        if c.name in ("fork", "pair") or c.views:
            plan["scene_id"] = c.cam.path.stem
            break
    return plan


def render(cuts, dest, start=0, count=None, edl=None):
    check(dest.suffix in (".mp4", ".png", ".jpg"), "Use MP4, PNG or JPG")
    check(
        all(dest.resolve() != c.cam.path.resolve() for c in cuts),
        "Refusing to overwrite a source recording",
    )
    if dest.suffix != ".mp4":
        check(len(cuts) == 1 and count in (1, None), "Specify one --shot for a still")
        count = 1
    if edl:
        check(edl.suffix == ".json", "Use a JSON edit list")
        check(
            all(
                edl.resolve() != c.cam.path.with_suffix(".json").resolve() for c in cuts
            ),
            "Refusing to overwrite metadata",
        )
    plan = edit_list(
        cuts, source_hashes(cuts) if edl else None, start=start, count=count
    )
    spans, total = plan["cuts"], plan["frames"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as directory:
        temp = Path(directory) / dest.name
        if dest.suffix != ".mp4":
            (image,) = frames(cuts[0], start, 1)
            image.save(temp, quality=96)
        else:
            args = [
                *FFMPEG,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-framerate",
                str(FPS),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-level:v",
                "4.0",
                "-threads",
                "2",
                "-preset",
                "medium",
                "-crf",
                "17",
                "-maxrate",
                "2220k",
                "-bufsize",
                "3500k",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "60",
                "-movflags",
                "+faststart",
                temp,
            ]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
                for cut, record in zip(cuts, spans):
                    print(
                        cut.name,
                        "source",
                        record["source_first"],
                        "to",
                        record["source_last"],
                        flush=True,
                    )
                    for frame in frames(cut, start, record["output_frames"]):
                        writer.stdin.write(frame.tobytes())
                writer.stdin.close()
                check(writer.wait() == 0, "Video encoding failed")
            inspect_video(temp, (W, H), total, FPS)
            check(temp.stat().st_size < 24_000_000, "Video exceeds 24 MB")
            with temp.open("rb") as f:
                check(b"moov" in f.read(256), "Missing fast-start movie atom")
        if edl:
            plan["output_sha256"] = digest(temp)
        temp.replace(dest)
    if edl:
        edl.parent.mkdir(parents=True, exist_ok=True)
        edl.write_text(
            json.dumps(
                plan,
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(dest, total, "frames,", dest.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--dest", type=Path, default=Path("runs/story.mp4"))
    p.add_argument("--edl", type=Path, help="Optional JSON edit list")
    p.add_argument("--shot", choices=CAMERAS)
    p.add_argument(
        "--start",
        type=int,
        default=0,
        help="First output frame within the selected shot",
    )
    p.add_argument("--frames", type=int, help="Number of 30 fps output frames")
    p.add_argument(
        "--scene-id",
        help="Use one named scene, defaulting to the first in the manifest",
    )
    p.add_argument(
        "--choices-root",
        type=Path,
        help="Development preview only, for --shot fork or pair",
    )
    args = p.parse_args()
    timeline = edit(args.root, args.shot, args.choices_root, args.scene_id)
    render(timeline, args.dest, args.start, args.frames, args.edl)

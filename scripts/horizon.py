"""Show two held pace choices and the next 1.8 seconds under the same actor.

This selected example compares the same baseline line with two pace commands.
Short-window reward and later track progress are deliberately labeled separately.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from scripts import story
from scripts.story import (
    FAINT,
    FPS,
    GOLD,
    INK,
    MINT,
    NIGHT,
    TINT,
    WHITE,
    Cut,
    H,
    W,
    accent,
    bar,
    check,
    label,
)

SCENE = "fork-drift"
VIEWS = (3, 4)
SPLIT, END, LAST = 53, 89, 143


def gap(cam, i):
    a, b = (cam.meta["actions"][k]["trace"][i] for k in VIEWS)
    return a[1] - b[1]


def cuts_for(cam):
    m = cam.meta
    a, b = (m["actions"][k] for k in VIEWS)
    check(
        m["id"] == SCENE
        and m["seed"] == 41181
        and m["prefix"] == 14
        and m["method"] == "world-37-064"
        and m["difficulty"] == 2
        and m["greedy"] == 4
        and (m["split"], m["end"]) == (SPLIT, END)
        and len(cam.rows) == LAST + 1
        and cam.fps == FPS,
        "Expected the selected 41181 split",
    )
    for i, race_clock in [(SPLIT, 4.2083), (END, 5.4083), (LAST, 7.2083)]:
        check(cam.clock(i) == race_clock, "The illustrated clocks have changed")
    check(
        a["trace"][: SPLIT + 1] == b["trace"][: SPLIT + 1]
        and all(
            t[11] == k
            for k, option in zip(VIEWS, (a, b), strict=True)
            for t in option["trace"][SPLIT + 1 : END + 1]
        )
        and [r["trace"][END][2] for r in (a, b)] == [4, 4]
        and [r["trace"][LAST][2] for r in (a, b)] == [2, 4]
        and round(gap(cam, END), 2) == -3.72
        and round(gap(cam, LAST), 2) == 40.41
        and [round(r["actual"], 3) for r in (a, b)] == [0.532, 0.973]
        and b["trace"][98][3] == 0,
        "The selected pair no longer supports these captions",
    )
    check(
        all(gap(cam, j) > 0 and a["trace"][j][2] == 2 for j in range(112, LAST + 1)),
        "Expected A to hold second place in the closing shot",
    )
    cuts = [
        Cut("lead-in", cam, 0, 54, 1, 51, overlay=paint, views=VIEWS),
        Cut("fixed-pace", cam, 54, 36, 2, 48, overlay=paint, views=VIEWS),
        Cut("feedback", cam, 90, 54, 3, 63, overlay=paint, views=VIEWS),
    ]
    check(sum(c.length for c in cuts) == FPS * 15, "Expected a 15-second edit")
    return cuts


def view(frame, k):
    row, col = divmod(k, 3)
    x, y = col * 640, row * 360
    return frame.resize(
        (736, 414), Image.Resampling.BICUBIC, (x + 72, y + 38, x + 568, y + 317)
    )


def caption(i):
    if i <= SPLIT:
        return (
            "同一条基准线，提前抬油还是继续巡航？",
            "ONE LINE, TWO PACES    /    LIFT OR CRUISE?",
        )
    if i < END:
        return "固定两种速度指令，持续 1.2 秒", "HOLD EACH PACE COMMAND FOR 1.2 SECONDS"
    if i == END:
        return "短期得分，巡航更高", "CRUISE EARNS MORE REWARD OVER 1.2 SECONDS"
    if i < 98:
        return (
            "两车交回同一策略，继续观察",
            "THE SAME POLICY RESUMES CONTROL IN EACH BRANCH",
        )
    if i < 112:
        return "巡航组的速度一度降至零", "THE CRUISE BRANCH BRIEFLY STOPS"
    if i < LAST:
        return "抬油组已升至第二", "THE LIFT BRANCH MOVES INTO SECOND"
    return (
        "到第 3 秒，抬油组已升至第二",
        "AFTER 3 SECONDS, THE LIFT BRANCH IS IN SECOND",
    )


def paint(image, cut, at):
    i = cut.source(at)
    cam = cut.cam
    now = (i - SPLIT) / FPS
    frozen = at >= cut.steps * cut.repeat
    frame = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(frame)
    accent(d, 52, 44, "STK RACING LAB")
    label(
        d,
        345,
        44,
        "LIGHTHOUSE    /    LEVEL 2    /    SELECTED SPLIT   41181",
        20,
        FAINT,
        "mono",
    )
    mode = (
        "FREEZE FRAME"
        if frozen
        else {1: "1× SPEED", 2: "1/2 SPEED", 3: "1/3 SPEED"}[cut.repeat]
    )
    label(d, 1548, 44, mode, 21, FAINT, "mono", "rm")
    cn, en = caption(i)
    label(d, 50, 108, cn, 48)
    label(d, 53, 157, en, 21, FAINT, "mono")
    label(d, 1548, 118, f"{now:+.2f} s", 60, WHITE, "italic", "rm")
    for side, (k, color, zh, en) in enumerate(
        [(3, MINT, "抬油", "A   /   LIFT"), (4, GOLD, "巡航", "B   /   CRUISE")]
    ):
        x = 52 + side * 760
        act = cam.meta["actions"][k]
        r = act["trace"][i]
        frame.paste(view(image, k), (x, 196))
        bar(d, x, 192, 736, color, 5)
        d.rectangle((x, 197, x + 255, 250), fill=INK)
        label(d, x + 15, 222, zh, 25, color)
        label(d, x + 85, 222, en, 18, color, "mono")
        d.rectangle((x, 610, x + 735, 685), fill=NIGHT)
        label(d, x + 17, 647, f"P{r[2]}", 41, color, "italic")
        label(d, x + 106, 648, f"{r[3]:.1f} km/h", 26, WHITE, "mono")
        label(d, x + 720, 648, f"{r[1]:.2f} m", 26, WHITE, "mono", "rm")
    a, b = (cam.meta["actions"][k] for k in VIEWS)
    label(d, 53, 734, "1.2 秒实测回报", 26)
    label(d, 53, 777, "REWARD", 19, FAINT, "mono")
    for option, x, key, color in [(a, 312, "A", MINT), (b, 542, "B", GOLD)]:
        label(d, x, 758, key, 25, color, "mono")
        label(
            d,
            x + 36,
            756,
            f"{option['actual']:.3f}" if i >= END else "—",
            43,
            color,
            "italic",
        )
    d.line((791, 709, 791, 803), fill=TINT, width=2)
    label(d, 832, 734, "赛道进度差", 26)
    label(d, 832, 777, "A − B    /    PROGRESS", 19, FAINT, "mono")
    delta = gap(cam, i)
    color = MINT if delta > 0 else GOLD if delta < 0 else WHITE
    label(d, 1548, 750, f"{delta:+.2f} m", 58, color, "italic", "rm")
    start, stop = 52, 1548
    bar(d, start, 818, stop - start, TINT, 4)
    anchor = start + int((stop - start) * SPLIT / LAST)
    limit = start + int((stop - start) * END / LAST)
    head = start + int((stop - start) * i / LAST)
    bar(d, start, 818, min(head, anchor) - start, FAINT)
    bar(d, anchor, 818, min(head, limit) - anchor, GOLD)
    bar(d, limit, 818, head - limit, MINT)
    for x in (anchor, limit):
        d.line((x, 810, x, 828), fill=FAINT, width=2)
    d.ellipse((head - 7, 813, head + 7, 827), fill=WHITE)
    label(d, 52, 857, "同一起点   /   MATCHED START", 21, FAINT)
    label(d, 800, 857, "固定指令   /   0 – 1.2 s", 21, GOLD, "cn", "mm")
    label(
        d,
        1548,
        857,
        "恢复策略   /   1.2 – 3.0 s    ·    片段名次  /  MID-RACE",
        21,
        MINT,
        "cn",
        "rm",
    )
    return frame


def verify(root):
    cuts = cuts_for(story.choices(root, SCENE, probe=False))
    info = story.edit_list(cuts, story.source_hashes(cuts))
    info["output_sha256"] = story.digest(root / "media/horizon.mp4")
    check(
        info == story.load(root / "media/horizon.json"), "Rebuild the split-screen edit"
    )
    return {"fps": FPS, "steps": info["frames"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("media/horizon.mp4"))
    parser.add_argument("--frame", type=int, help="Inspect a zero-based output frame")
    a = parser.parse_args()
    cuts = cuts_for(story.choices(a.root, SCENE))
    if a.frame is None:
        story.render(cuts, a.dest, edl=a.dest.with_suffix(".json"))
        return
    offset = a.frame
    for c in cuts:
        if 0 <= offset < c.length:
            story.render([c], a.dest, start=offset, count=1)
            return
        offset -= c.length
    parser.error("Frame outside the 15-second edit")


if __name__ == "__main__":
    main()

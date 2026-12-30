"""Build and verify the twenty-second level-2 comeback from one camera take.

Every game frame from race time 22.375 s to the line appears in source order.
Only the final 42 samples play at one third speed, followed by a labeled hold.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageStat

from scripts import story
from scripts.story import (
    FAINT,
    FPS,
    GOLD,
    INK,
    MINT,
    WHITE,
    Cut,
    accent,
    bar,
    check,
    label,
    shade,
)

FIRST, SLOW, LAST, HOLD = 730, 1145, 1186, 59
# Zero-based frames of the recorded rank changes. A single-frame switch is
# visible on the position trace but does not get a separate caption.
CHANGES = {776: 3, 922: 2, 1033: 1, 1104: 2, 1108: 1, 1109: 2, 1176: 1}
TAKE_BACK = max(CHANGES)
CAPTIONS = (
    (FIRST, "末位追击", "FROM FOURTH PLACE"),
    (776, "升至第三", "UP TO THIRD"),
    (922, "追至第二", "INTO SECOND"),
    (1033, "首次领跑", "INTO THE LEAD"),
    (1104, "领先易手", "THE LEAD CHANGES HANDS"),
    (SLOW, "并排冲刺", "SIDE BY SIDE"),
)


def cuts_for(cam):
    meta = cam.meta
    rows = cam.rows
    check(
        meta["seed"] == 41181
        and meta["method"] == "world-37-064"
        and meta["difficulty"] == 2
        and meta["fps"] == FPS
        and meta["rank"] == 1
        and meta["passes"] == 3
        and meta["finished"] == 1
        and meta["start"] == 4
        and len(rows) == meta["steps"] == LAST + 1,
        "Expected the released world-37 take",
    )
    rank = [int(r["rank"]) for r in rows]
    changes = {i: rank[i] for i in range(1, len(rank)) if rank[i - 1] != rank[i]}
    check(
        changes == CHANGES
        and rank[FIRST] == 4
        and cam.clock(TAKE_BACK) == 37.2417
        and meta["finish_s"] == 37.5469
        and abs(float(rows[FIRST]["metres"]) - 478.109) < 0.01,
        "Rank changes, progress or clock differ from the footage",
    )
    clips = [
        Cut("chase", cam, FIRST, SLOW - FIRST, overlay=paint),
        Cut("sprint", cam, SLOW, LAST - SLOW + 1, 3, HOLD, overlay=paint),
    ]
    check(sum(c.length for c in clips) == FPS * 20, "Unexpected edit duration")
    return clips


def paint(image, cut, at):
    """Overlay only observed ranks, passes and the clock of this exact frame."""
    i = cut.source(at)
    cam = cut.cam
    r = cam.rows[i]
    rank = int(r["rank"])
    frozen = at >= cut.steps * cut.repeat
    shade(image, ((0, 235), (95, 131), (245, 0), (535, 0), (715, 171), (900, 248)))
    image.paste(INK, (0, 0, *image.size), mask=story.corners())
    if i == LAST:
        # Keep the cropped edge of the native results list out of the title.
        shade(image, ((0, 255), (113, 252), (310, 0), (1600, 0)), axis="x")
    d = ImageDraw.Draw(image)
    accent(d, 54, 54, "STK RACING LAB")
    label(d, 348, 54, "WORLD MODEL   /   LIGHTHOUSE   /   LEVEL 2", 21, WHITE, "mono")
    label(d, 1544, 54, "SELECTED RACE   •   41181", 21, FAINT, "mono", "rm")
    if frozen:
        mode = "FINISH   /   FREEZE FRAME"
    else:
        mode = "1/3 SPEED" if i >= SLOW else "1× SPEED"
    # The last sampled tick falls just after crossing, use the actual finish
    # timestamp at the line, and the engine sampling times on all earlier frames.
    clock = cam.meta["finish_s"] if i == LAST else cam.clock(i)
    label(d, 1544, 121, f"{clock:.4f} s", 46, WHITE, "bold", "rm")
    label(d, 1544, 174, mode, 21, GOLD if i >= SLOW else FAINT, "mono", "rm")

    color = MINT if rank == 1 else WHITE
    label(d, 54, 709, f"P{rank}", 113, color, "italic")
    d.line((257, 664, 257, 772), fill=FAINT, width=2)
    if i >= TAKE_BACK:
        delta = cam.meta["finish_s"] - cam.clock(TAKE_BACK)
        title = f"冲线前 {delta:.2f} 秒夺回第一"
        caption = f"BACK IN FRONT   /   {delta:.2f} S BEFORE THE FINISH"
    else:
        _, title, caption = next(k for k in reversed(CAPTIONS) if i >= k[0])
    label(d, 296, 687, title, 52, color)
    label(d, 299, 751, caption, 25, FAINT, "mono")
    label(d, 1544, 692, f"{int(r['passes'])} / 3", 48, GOLD, "italic", "rm")
    label(d, 1544, 752, "CONFIRMED PASSES", 20, FAINT, "mono", "rm")

    # The position history only reveals the prefix reached on screen.
    def pos(j):
        return (
            round(57 + (j - FIRST) * 1486 / (LAST - FIRST)),
            804 + 14 * (int(cam.rows[j]["rank"]) - 1),
        )

    for k in range(4):
        bar(d, 56, 804 + 14 * k, 1488, "#304450", 1)
    if i > FIRST:
        d.line([pos(j) for j in range(FIRST, i + 1)], fill=MINT, width=4)
    x, y = pos(i)
    d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=MINT, outline=INK, width=2)
    return image


def verify(root):
    clips = cuts_for(story.race(root, "world", probe=False))
    info = story.edit_list(clips, story.source_hashes(clips))
    info["output_sha256"] = story.digest(root / "media/finish.mp4")
    check(info == story.load(root / "media/finish.json"), "Rebuild the finish edit")
    return {"steps": info["frames"], "fps": info["fps"]}


def preview(root, dest):
    """Sample the closing slow-motion segment of the verified film at 10 Hz."""
    verify(root)
    # Source 1145 occurs at edit frame 415. Sampling from 414 with the fps
    # filter picks the midpoint of each triple, beginning with frame 415.
    graph = (
        "[0:v]trim=start_frame=414:end_frame=558,setpts=PTS-STARTPTS,"
        "fps=10,scale=640:-2:flags=lanczos,split[p][v];"
        "[p]palettegen=stats_mode=diff[pal];"
        "[v][pal]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            *story.FFMPEG,
            "-y",
            "-i",
            root / "media/finish.mp4",
            "-filter_complex",
            graph,
            "-loop",
            "0",
            dest,
        ],
        check=True,
    )
    verify_preview(dest)


def verify_preview(path):
    """Check the actual README asset, including its timing and last hold."""
    with Image.open(path) as gif:
        check(
            gif.format == "GIF" and gif.size == (640, 360) and gif.n_frames == 48,
            "Expected a 640 × 360, 48-frame GIF",
        )
        check(gif.info.get("loop") == 0, "Preview must loop")
        held = None
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()
            check(gif.info.get("duration") == 100, "Expected a 10 Hz preview")
            # Frames 43–47 map to edited frames 544–556, all in the hold.
            if i >= 43:
                rgb = gif.convert("RGB")
                if held is None:
                    held = rgb
                # The H.264 source is lossy, even during the freeze frame.
                delta = ImageStat.Stat(ImageChops.difference(held, rgb))
                check(max(delta.mean) < 1, "End of preview should hold the result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("media/finish.mp4"))
    parser.add_argument(
        "--frame", type=int, help="Export one zero-based output frame to PNG/JPG"
    )
    args = parser.parse_args()
    if args.dest.suffix == ".gif" and args.frame is None:
        preview(args.root, args.dest)
        return
    clips = cuts_for(story.race(args.root, "world"))
    if args.frame is None:
        check(args.dest.suffix == ".mp4", "Please specify an MP4 destination")
        story.render(clips, args.dest, edl=args.dest.with_suffix(".json"))
    else:
        check(
            args.dest.suffix in (".jpg", ".png"),
            "Please specify a JPG or PNG destination",
        )
        n = args.frame
        check(0 <= n < FPS * 20, "Expected frame 0 through 599")
        for clip in clips:
            if n < clip.length:
                story.render([clip], args.dest, start=n, count=1)
                break
            n -= clip.length


if __name__ == "__main__":
    main()

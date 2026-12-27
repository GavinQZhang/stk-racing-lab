"""Produce a silent reel and two uncut clips from the user's STK recordings.

Input is 1600 x 900 HUD video produced by scripts.play, with CSV and JSON sidecars.
The two split-screen windows are synchronized by frame number. No telemetry is
rendered over a different race.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from scripts.analyze import read
from src.hud import BG, GOLD, LINE, MINT, MUTED, PANEL, WHITE, draw_text


def ffmpeg(*args):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-filter_complex_threads",
            "2",
            "-filter_threads",
            "2",
            "-y",
            *map(str, args),
        ],
        check=True,
    )


def card(folder, tag, note):
    im = Image.new("RGB", (1600, 900), BG)
    d = ImageDraw.Draw(im)
    for i, c in enumerate((MINT, MINT, WHITE)):
        x = 50 + i * 15
        d.polygon([(x, 75), (x + 10, 75), (x + 23, 40), (x + 13, 40)], fill=c)
    draw_text(d, 122, 56, "STK RACING LAB", 34, WHITE, "italic")
    draw_text(d, 1548, 56, tag, 21, MUTED, "mono", "rm")
    d.line((52, 108, 1548, 108), LINE, 2)
    d.line((52, 806, 1548, 806), LINE, 2)
    draw_text(d, 52, 852, note, 22, MUTED, "reg")
    draw_text(d, 1548, 852, "GavinQZhang  /  stk-racing-lab", 20, MINT, "mono", "rm")
    return im, d


def zh(d, x, y, text, size=32, color=MUTED):
    face = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if face.exists():
        d.text(
            (x, y),
            text,
            font=ImageFont.truetype(str(face), size, index=2),
            fill=color,
            anchor="lm",
        )


def write_cards(folder, before, after, summary):
    model = after["method"]
    seed = after["seed"]
    assert before["seed"] == seed and before["fps"] == after["fps"] == 30
    assert after["win"] and after["passes"] == 3 and before["finished"]
    im, d = card(
        folder,
        "01    /    SUPERTUXKART    +    DOUBLE DQN",
        "LIGHTHOUSE     /     1 LAP     /     3 NATIVE OPPONENTS",
    )
    # Race-line graphic built from three intersecting strokes.
    for k, color in enumerate((LINE, GOLD, MINT)):
        pts = [
            (960, 690 - 92 * k),
            (1070, 690 - 92 * k),
            (1270, 350 + 130 * k),
            (1548, 350 + 130 * k),
        ]
        d.line(pts, color, 10, joint="curve")
        d.ellipse((1534, 336 + 130 * k, 1562, 364 + 130 * k), color)
    draw_text(d, 52, 214, "LAST ON THE GRID", 30, MINT, "mono")
    draw_text(d, 48, 355, "From fourth", 115, WHITE, "italic")
    draw_text(d, 48, 489, "to first.", 127, MINT, "italic")
    zh(d, 57, 620, "末位发车，挑战三辆内置 AI 赛车", 42, WHITE)
    draw_text(
        d,
        57,
        725,
        f"SELECTED RUN    /    SEED {seed}    /    LEVEL 1    /    {model.upper()}",
        26,
        MUTED,
        "mono",
    )
    im.save(folder / "title.png")

    im, d = card(
        folder,
        "02    /    SAME GRID    +    SAME RACE SEED",
        f"SEED {seed}    /    START P4    /    LEVEL 1    /    30 FPS",
    )
    labels = (("INITIAL NETWORK", before, GOLD), ("TRAINED NETWORK", after, MINT))
    for i, (title, r, color) in enumerate(labels):
        x = 52 + 764 * i
        draw_text(d, x, 163, title, 34, color, "italic")
        d.rectangle((x, 209, x + 731, 620), PANEL)
        draw_text(d, x, 681, "FINAL  /", 20, MUTED, "mono")
        draw_text(
            d,
            x + 126,
            678,
            f"P{r['rank']}     {r['finish_s']:.2f} s",
            40,
            WHITE,
            "italic",
        )
    zh(
        d,
        52,
        751,
        "相同的底层控制器与初始车位。左侧为训练前的随机权重，右侧为验证集选出的模型。",
        28,
    )
    im.save(folder / "compare.png")

    im, d = card(
        folder,
        "03    /    ONBOARD DECISIONS",
        "LOCAL SIMULATOR STATE     /     CAMERA FOR REPLAY ONLY",
    )
    draw_text(d, 50, 207, "What does the policy control?", 66, WHITE, "italic")
    for i, (n, t, hint) in enumerate(
        [
            ("40", "INPUTS", "Road, kart and rivals"),
            ("9", "Q VALUES", "3 line offsets × 3 paces"),
            ("10 Hz", "CONTROL", "Steering, drift and boost"),
        ]
    ):
        x = 52 + i * 506
        d.rectangle((x, 300, x + 481, 622), PANEL)
        d.rectangle((x, 300, x + 481, 305), MINT if i == 1 else LINE)
        draw_text(d, x + 26, 394, n, 87, MINT if i == 1 else WHITE, "italic")
        draw_text(d, x + 29, 496, t, 23, MUTED, "mono")
        draw_text(d, x + 29, 559, hint, 28, WHITE)
    zh(
        d,
        53,
        704,
        "每 0.3 秒选择一次路线与速度档。接下来是完整一圈，仪表显示每个动作的估值。",
        30,
        WHITE,
    )
    draw_text(
        d,
        53,
        762,
        "NEXT   /   ONE CONTINUOUS LAP   /   REAL-TIME PLAYBACK",
        21,
        GOLD,
        "mono",
    )
    im.save(folder / "method.png")

    test = next(
        r
        for r in summary
        if r["method"] == model and r["difficulty"] == "1" and r["split"] == "test"
    )
    n = int(test["n"])
    wins = int(test["wins"])
    rule = next(
        r
        for r in summary
        if r["method"] == "rule" and r["difficulty"] == "1" and r["split"] == "test"
    )
    im, d = card(
        folder,
        "04    /    HELD-OUT EVALUATION",
        "RACE LOGS   +   PRETRAINED WEIGHTS   +   REPLAY   +   SOURCE",
    )
    draw_text(d, 51, 199, "Beyond the highlight", 76, WHITE, "italic")
    draw_text(
        d,
        53,
        288,
        f"LIGHTHOUSE    /    {n} PAIRED SEEDS    /    LEVEL 1    /    START P4    /    10 HZ",
        25,
        MUTED,
        "mono",
    )
    for i, (number, label) in enumerate(
        [
            (f"{test['finishes']}/{n}", "FINISHED"),
            (f"{wins}/{n}", "WINS"),
            (f"{float(test['rank']):.2f}", "MEAN RANK"),
            (f"{float(test['any_pass']):.1%}", "RACES WITH A PASS"),
        ]
    ):
        x = 53 + 379 * i
        draw_text(d, x, 440, number, 82, MINT if i == 1 else WHITE, "italic")
        draw_text(d, x + 4, 536, label, 23, MUTED, "mono")
    d.line((54, 604, 1548, 604), LINE, 2)
    draw_text(
        d,
        54,
        670,
        f"Fixed rule on the same seeds     /     {rule['wins']} wins     /     mean rank {float(rule['rank']):.2f}",
        31,
        GOLD,
    )
    zh(
        d,
        53,
        747,
        "单场录像单独挑选。上方统计来自独立测试集，每位对手只计一次持续领先满一秒的超车。",
        27,
    )
    im.save(folder / "results.png")


def encode(kbps):
    return [
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-b:v",
        f"{kbps}k",
        "-maxrate",
        f"{int(kbps * 1.28)}k",
        "-bufsize",
        f"{int(kbps * 2.0)}k",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]


def load(path):
    return json.loads(path.with_suffix(".json").read_text())


def web_copy(source, dest, prefix=""):
    """Short GOPs keep seeking responsive without changing frame times."""
    ffmpeg(
        "-i",
        source,
        "-vf",
        "crop=1280:720:0:78",
        "-g",
        30,
        "-keyint_min",
        15,
        *encode(2140),
        dest / (prefix + "stream.mp4"),
    )
    ffmpeg(
        "-i",
        source,
        "-vf",
        "crop=1280:720:0:78",
        "-frames:v",
        1,
        "-q:v",
        2,
        dest / (prefix + "cover.jpg"),
    )


def render(root, before, after, anchor, dest, moment):
    dest.mkdir(exist_ok=True, parents=True)
    b, a, c = map(load, (before, after, anchor))
    assert c["fps"] == 10 and c["method"] == a["method"]
    assert (
        b["method"] == "initial"
        and a["difficulty"] == b["difficulty"] == c["difficulty"] == 1
    )
    summary = read(root / "results/summary.csv")
    for src, name in [(before, "initial"), (after, "full-race"), (anchor, "benchmark")]:
        for ext in [".json", ".csv"]:
            shutil.copyfile(src.with_suffix(ext), dest / (name + ext))
    for src, filename in [(after, "full-race.mp4"), (anchor, "benchmark.mp4")]:
        ffmpeg("-i", src, *encode(3700 if src == after else 2300), dest / filename)
    web_copy(after, dest)
    start = max(0.0, min(moment - 2.85, a["steps"] / 30 - 5.8))
    ffmpeg(
        "-ss",
        start,
        "-i",
        after,
        "-t",
        5.8,
        "-filter_complex",
        "[0:v]fps=9,scale=640:360:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
        "-loop",
        0,
        dest / "pass.gif",
    )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_cards(folder, b, a, summary)
        inputs = ["-i", after, "-i", before]
        for card_name, duration in [
            ("title", 3.25),
            ("compare", 11),
            ("method", 5),
            ("results", 7),
        ]:
            inputs.extend(
                [
                    "-loop",
                    1,
                    "-framerate",
                    30,
                    "-t",
                    duration,
                    "-i",
                    folder / (card_name + ".png"),
                ]
            )
        # Keep an unbroken original-speed lap between the method and results cards.
        flow = (
            "[0:v]split=3[hot][fast][full];"
            f"[hot]trim=start={start:.4f}:duration=4.6,setpts=PTS-STARTPTS[cold];"
            "[1:v]trim=start=21:duration=11,setpts=PTS-STARTPTS,crop=1280:720:0:78,scale=732:412,setsar=1[left];"
            "[fast]trim=start=21:duration=11,setpts=PTS-STARTPTS,crop=1280:720:0:78,scale=732:412,setsar=1[right];"
            "[3:v]setsar=1[bg];[bg][left]overlay=52:210:shortest=1[pair];"
            "[pair][right]overlay=816:210:shortest=1[both];"
            "[2:v]setsar=1[one];[4:v]setsar=1[three];[5:v]setsar=1[four];"
            "[cold][one][both][three][full][four]concat=n=6:v=1:a=0,format=yuv420p[v]"
        )
        ffmpeg(
            *inputs,
            "-filter_complex",
            flow,
            "-map",
            "[v]",
            "-r",
            30,
            *encode(2440),
            dest / "showcase.mp4",
        )
    for v in ("full-race.mp4", "benchmark.mp4", "showcase.mp4"):
        print(v, round((dest / v).stat().st_size / 1e6, 2), "MB", flush=True)
        if (dest / v).stat().st_size > 24_990_000:
            raise RuntimeError("Lower the bit rate for browser uploads")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--anchor", type=Path, required=True)
    p.add_argument("--dest", type=Path, default=Path("runs/showcase"))
    p.add_argument(
        "--moment",
        type=float,
        help="Highlight time in the recorded video, including the grid",
    )
    opts = p.parse_args()
    if opts.moment is None:
        m = load(opts.after)
        t = m["events"][-1]["ahead_s"]
        opts.moment = (
            next(
                int(r["frame"])
                for r in read(opts.after.with_suffix(".csv"))
                if float(r["t"]) >= t
            )
            / m["fps"]
        )
    render(opts.root, opts.before, opts.after, opts.anchor, opts.dest, opts.moment)

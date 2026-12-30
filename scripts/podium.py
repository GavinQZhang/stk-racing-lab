"""Two comebacks in one lap. Build the 42 s silent Sector PPO highlight.

python -m scripts.podium --dest runs/podium.mp4
python -m scripts.podium --frame 1000 --dest runs/retake.jpg
python -m scripts.podium --verify --dest runs/podium.mp4

Source indices are zero-based. Footage and performance estimates come from
separate panels. The edit retains every change of rank, pass and decision.
The overlay clock is the engine clock, including an interpolated finish.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageDraw

from scripts import sector_page, story, takes
from scripts.story import (
    FAINT,
    FPS,
    GOLD,
    INK,
    MINT,
    TINT,
    WHITE,
    Camera,
    Cut,
    H,
    W,
    bar,
    check,
    digest,
    label,
    load,
    table,
)
from src.sectors import STAGES

TOTAL = FPS * 42
LAST = 1134
LEAD = 1101
CHANGES = {
    303: 3,
    352: 2,
    433: 1,
    477: 2,
    575: 3,
    662: 4,
    752: 3,
    757: 2,
    LEAD: 1,
}
GATES = (192, 264, 348, 426, 747, 792, 939, 1008)
# Frames omitted at the two marked cuts. No rank or gate changes occur there.
SKIPS = {185: 68, 912: 86}
CUES = (
    (18, "一圈，两次逆袭", "FROM LAST TO FIRST. TWICE."),
    (185, "八个决策点，每次三选一", "EIGHT GATES. THREE CHOICES EACH."),
    (303, "升到第三", "UP TO THIRD"),
    (352, "追至第二", "INTO SECOND"),
    (433, "首次领跑", "FIRST LEAD"),
    (477, "冲出赛道，丢掉第一", "OFF TRACK. LEAD LOST."),
    (565, "车速一度归零", "BROUGHT TO A STOP"),
    (662, "又回到末位", "BACK TO FOURTH"),
    (752, "连续超车", "OVERTAKING AGAIN"),
    (912, "追赶领跑者", "CHASING THE LEADER"),
    (939, "连续弯，保持右侧", "CHICANE  /  HOLD RIGHT"),
    (1008, "发卡弯，切入内线", "HAIRPIN  /  CUT INSIDE"),
    (1074, "最后的直道", "THE FINAL STRAIGHT"),
    (LEAD, "夺回第一后 1.09 秒冲线", "1.09 s FROM RETAKE TO FINISH"),
)


def panel(root, meta):
    """Verify the qualifier, the reference and their paired 1,000-grid result."""
    folder = root / "results/sectors"
    frozen = load(folder / "frozen.json")
    check(
        load(folder / "tested.json")
        == {
            "frozen_sha256": digest(folder / "frozen.json"),
            "test_sha256": digest(folder / "test.csv"),
        },
        "Sector test table is not the frozen study",
    )
    report = sector_page.evidence(
        frozen, meta, table(folder / "summary.csv"), table(folder / "paired.csv")
    )
    first, fixed = report["scores"][:2]
    check(
        report["seeds"] == 1000
        and first == {"method": "context-vote", "wins": 796}
        and fixed
        == {
            "method": "safe",
            "wins": 743,
            "difference": 0.053,
            "low": 0.031,
            "high": 0.076,
        },
        "Unexpected sector test result",
    )
    trials = table(folder / "test.csv")
    for arm in (first, fixed):
        rows = [s for s in trials if s["method"] == arm["method"]]
        check(
            [int(s["seed"]) for s in rows] == frozen["split"]["test"]
            and all((s["start"], s["difficulty"]) == ("4", "2") for s in rows)
            and sum(int(s["win"]) for s in rows) == arm["wins"],
            "Expected the same level-2 starts in the sector study",
        )
    return {
        "study": "sectors",
        "paired_seeds": report["seeds"],
        "driver": first,
        "reference": fixed,
    }


def recording(root):
    take = takes.verify(root, "sectors")["selected"]
    path = root / "media/sectors.mp4"
    meta, rows = load(path.with_suffix(".json")), table(path.with_suffix(".csv"))
    lap = sector_page.recording(rows, meta)
    check(
        lap["seed"] == 62505
        and meta["options"] == "00000020"
        and [g["frame"] for g in lap["gates"]] == list(GATES)
        and [e["confirmed"] for e in lap["events"]] == [333, 386, 466]
        and take["last_lead"]
        == {
            "frame": LEAD,
            "race_s": 34.7417,
            "to_finish_s": 1.0869,
            "retake": True,
        },
        "Unexpected decision, overtake or camera take",
    )
    return Camera(path, meta, rows)


def cuts_for(cam):
    rows = cam.rows
    changes = {
        i: int(r["rank"])
        for i, r in enumerate(rows)
        if i and r["rank"] != rows[i - 1]["rank"]
    }
    check(
        len(rows) == LAST + 1
        and changes == CHANGES
        and int(rows[18]["rank"]) == 4
        and int(rows[477]["road"]) == 0
        and all(float(r["v"]) == 0 for r in rows[565:610])
        and cam.clock(LEAD) == 34.7417
        and cam.clock(LAST - 1) < cam.meta["finish_s"] == 35.8286 <= cam.clock(LAST),
        "Race, rank changes or finish differs from the selected take",
    )
    cuts = [
        Cut("grid", cam, 18, 99, overlay=paint),
        Cut("pack", cam, 185, 641, overlay=paint),
        Cut("chicane", cam, 912, 162, overlay=paint),
        Cut("straight", cam, 1074, 61, repeat=3, still=25, overlay=paint),
        # Replace the held finish frame with a five-second results graphic.
        Cut("study", cam, LAST, 1, still=149, overlay=study_card),
    ]
    check(sum(c.length for c in cuts) == TOTAL, "Unexpected edit duration")
    return cuts


def brand(d):
    for j in range(3):
        x = 52 + 13 * j
        d.polygon(
            [(x, 61), (x + 10, 35), (x + 19, 35), (x + 9, 61)], MINT if j < 2 else WHITE
        )
    label(d, 112, 48, "STK RACING LAB", 31, WHITE, "italic")
    label(d, 408, 48, "SECTOR PPO", 23, MINT, "mono")
    label(d, 604, 48, "LIGHTHOUSE   /   L2", 21, FAINT, "mono")


def history(d, cam, i):
    """Step plot of observed rank through the current frame, including cuts."""
    left, right, y, dy = 101, 1511, 805, 15
    label(d, 53, y, "P1", 17, FAINT, "mono")
    label(d, 53, y + 3 * dy, "P4", 17, FAINT, "mono")
    for k in range(4):
        bar(d, left, y + dy * k, right - left, "#31495A", 1)
    rank, x = 4, left
    for j in [j for j in CHANGES if j < i] + [i]:
        t = min(1.0, cam.clock(j) / cam.meta["finish_s"])
        end = left + round(t * (right - left))
        next_rank = int(cam.rows[j]["rank"])
        a, b = y + dy * (rank - 1), y + dy * (next_rank - 1)
        d.line([(x, a), (end, a)], fill=MINT, width=4)
        if rank != next_rank:
            d.line(
                [(end, a), (end, b)], fill=GOLD if next_rank > rank else MINT, width=4
            )
        rank, x = next_rank, end
    d.ellipse((x - 7, b - 7, x + 7, b + 7), fill=WHITE, outline=INK, width=2)
    for j in range(6):
        for k in range(3):
            if (j + k) % 2 == 0:
                bar(d, 1526 + k * 7, y + 1 + j * 8, 7, FAINT, 8)


def policy(d, row):
    """Reveal the three logged option probabilities only after a gate decision."""
    gate = int(row["gate"])
    labels = sector_page.OPTIONS_ZH[gate - 1]
    d.rounded_rectangle((52, 108, 438, 327), radius=10, fill=INK)
    label(d, 76, 141, f"GATE {gate:02d}    {STAGES[gate - 1]:.0f} m", 22, MINT, "mono")
    label(d, 412, 141, "策略概率", 21, FAINT, "light", "rm")
    for j, name in enumerate(labels):
        prob = float(row["p" + str(j)])
        y = 196 + 47 * j
        chosen = j == int(row["option"])
        color = MINT if chosen else FAINT
        label(d, 76, y, name, 23, color, "cn" if chosen else "light")
        bar(d, 205, y - 5, 101, TINT, 10)
        bar(d, 205, y - 5, round(101 * prob), color, 10)
        label(d, 412, y, f"{prob:.1%}", 23, color, "mono", "rm")


def paint(frame, cut, at):
    i = cut.source(at)
    row = cut.cam.rows[i]
    rank, n = int(row["rank"]), int(row["passes"])
    story.shade(
        frame, ((0, 247), (85, 155), (235, 0), (553, 0), (724, 224), (900, 254))
    )
    frame.paste(INK, (0, 0, W, H), mask=story.corners())
    if i == LAST:
        story.shade(frame, ((0, 255), (126, 255), (360, 0), (W, 0)), axis="x")
    d = ImageDraw.Draw(frame)
    brand(d)
    if at >= cut.steps * cut.repeat:
        rate = "定格  HOLD"
    elif cut.repeat == 3:
        rate = "慢放  1/3×"
    else:
        rate = "1×"
    label(d, 1338, 48, "精选实录   /   SEED 62505", 21, FAINT, "cn", "rm")
    label(d, 1544, 48, rate, 24, GOLD, "cn", "rm")
    t = cut.cam.meta["finish_s"] if i == LAST else cut.cam.clock(i)
    label(d, 1544, 124, f"{t:.4f} s", 43, WHITE, "bold", "rm")
    if cut.start in SKIPS and at < 44:
        label(
            d,
            1544,
            177,
            f"跳剪   CUT +{SKIPS[cut.start] / FPS:.2f} s",
            22,
            GOLD,
            "cn",
            "rm",
        )
    elif i >= LEAD:
        label(
            d, 1544, 177, "FINISH" if i == LAST else "RACE TIME", 20, MINT, "mono", "rm"
        )
    if 426 <= i < 514 or 939 <= i < 1008:
        policy(d, row)
    title, english = next((cn, en) for j, cn, en in reversed(CUES) if i >= j)
    if cut.name == "grid":
        label(d, 49, 153, title, 68, WHITE)
        label(d, 54, 228, english, 25, MINT, "mono")
        title, english = "红车末位发车", "RED KART   /   3 AI RIVALS"
    color = MINT if rank == 1 else WHITE
    label(d, 47, 705, f"P{rank}", 117, color, "italic")
    d.line((234, 662, 234, 757), TINT, 3)
    label(d, 268, 684, title, 54 if i < 185 else 47, color)
    label(d, 270, 744, english, 22, FAINT, "mono")
    label(d, 1300, 689, f"{n} / 3", 53, MINT if n == 3 else WHITE, "italic", "rm")
    label(d, 1300, 743, "确认超车   PASSES", 20, FAINT, "cn", "rm")
    label(d, 1544, 689, f"{float(row['v']):.0f}", 58, WHITE, "italic", "rm")
    label(d, 1544, 743, "km/h", 23, FAINT, "mono", "rm")
    history(d, cut.cam, i)
    return frame


def study_card(frame, cut, at):
    """The bars start at zero and show final counts from the first frame."""
    frame.paste(INK, (0, 0, W, H))
    d = ImageDraw.Draw(frame)
    brand(d)
    for j in range(3):
        x = 1090 + j * 175
        d.polygon(
            [(x - 142, 715), (x + 78, 339), (x + 222, 339), (x + 2, 715)], "#0A1B28"
        )
    label(d, 1544, 48, "分段实验    /    SECTOR STUDY", 22, FAINT, "cn", "rm")
    bar(d, 54, 99, 1492, TINT, 2)
    label(d, 51, 204, "相同起点，分段策略多赢 53 场", 60)
    label(
        d,
        55,
        282,
        "53 MORE WINS   /   1,000 PAIRED TEST GRIDS   /   SAME CONTROLLER",
        24,
        MINT,
        "mono",
    )
    for j, (name, wins) in enumerate((("分段 PPO", 796), ("固定规则 Safe", 743))):
        y = 404 + j * 173
        col = MINT if j == 0 else FAINT
        label(d, 55, y, name, 36, col)
        label(d, 961, y, f"{wins} / 1,000", 43, col, "bold", "rm")
        bar(d, 55, y + 55, 906, TINT, 30)
        bar(d, 55, y + 55, round(906 * wins / 1000), col, 30)
    d.line((1047, 365, 1047, 664), TINT, 3)
    label(d, 1117, 399, "胜率差    WIN RATE GAP", 26, WHITE)
    label(d, 1108, 493, "+5.3", 114, MINT, "italic")
    label(d, 1544, 520, "个百分点", 30, MINT, "cn", "rm")
    label(d, 1117, 603, "配对 95% 区间   /   CI", 27, FAINT)
    label(d, 1117, 650, "[+3.1, +7.6] pp", 32, WHITE, "mono")
    bar(d, 54, 753, 1492, TINT, 2)
    label(d, 55, 813, "实录另选，不计入测试", 29, WHITE)
    label(
        d, 1544, 813, "github.com/GavinQZhang/stk-racing-lab", 25, FAINT, "mono", "rm"
    )
    return frame


def manifest(root, cuts, results, movie):
    plan = story.edit_list(cuts, story.source_hashes(cuts))
    study = root / "results/sectors"
    first_output = {}
    for shot, cut in zip(plan["cuts"], cuts, strict=True):
        for i in range(cut.length):
            first_output.setdefault(cut.source(i), shot["output_first"] + i)
    plan.update(
        output_sha256=digest(movie),
        source_sha256={
            str(path.relative_to(root)): digest(path)
            for path in (
                root / "media/sectors.json",
                root / "media/sectors.csv",
                study / "takes.json",
                study / "tested.json",
                study / "summary.csv",
                study / "paired.csv",
            )
        },
        skipped_source_frames={str(key): value for key, value in SKIPS.items()},
        timing_note=(
            "Zero-based frames. The final 150 frames replace a held image with "
            "the sector study results. The timer uses the interpolated finish on "
            "the final sample. All other clocks are logged game times."
        ),
        pass_confirmations=[
            {"source_frame": n, "output_frame": first_output[n]}
            for n in (333, 386, 466)
        ],
        retake={
            "frame": LEAD,
            "output_frame": first_output[LEAD],
            "finish_output_frame": first_output[LAST],
            "race_s": 34.7417,
            "finish_s": 35.8286,
            "to_finish_s": 1.0869,
        },
        result_card=results,
        cues=[{"source_frame": i, "zh": zh, "en": en} for i, zh, en in CUES],
    )
    return plan


def verify(root, movie=None):
    """Rebuild the edit list and audit the output offline, without FFmpeg."""
    movie = movie or root / "media/podium.mp4"
    cam = recording(root)
    info = manifest(root, cuts_for(cam), panel(root, cam.meta), movie)
    check(info == load(movie.with_suffix(".json")), "Rebuild the Sector PPO highlight")
    check(100_000 < movie.stat().st_size < 24_900_000, "Unexpected highlight size")
    with movie.open("rb") as f:
        check(b"moov" in f.read(256), "Missing fast-start movie atom")
    return {"steps": info["frames"], "fps": info["fps"]}


def encode(cuts, dest):
    """Stream frames to H.264. Allow a higher bit rate than the 82 s film."""
    cmd = [
        *story.FFMPEG,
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
        "16",
        "-maxrate",
        "4100k",
        "-bufsize",
        "5000k",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "60",
        "-movflags",
        "+faststart",
        dest,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for cut in cuts:
            print(cut.name, cut.length, "frames", flush=True)
            for image in story.frames(cut, 0, cut.length):
                writer.stdin.write(image.tobytes())
        writer.stdin.close()
        check(writer.wait() == 0, "H.264 encoding failed")
    story.inspect_video(dest, (W, H), TOTAL, FPS)


def render(root, dest, frame=None):
    cam = recording(root)
    cuts = cuts_for(cam)
    results = panel(root, cam.meta)
    if frame is not None:
        check(0 <= frame < TOTAL, "Expected one zero-based output frame")
        check(dest.suffix in (".jpg", ".png"), "Use JPG or PNG for a still")
        for cut in cuts:
            if frame < cut.length:
                story.render([cut], dest, start=frame, count=1)
                return
            frame -= cut.length
    check(dest.suffix == ".mp4", "Use an MP4 destination")
    if dest.parent.resolve() == (root / "media").resolve():
        check(dest.name == "podium.mp4", "Keep other published films intact")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "podium.mp4"
        encode(cuts, tmp)
        record = tmp.with_suffix(".json")
        record.write_text(
            json.dumps(manifest(root, cuts, results, tmp), ensure_ascii=False, indent=2)
            + "\n"
        )
        verify(root, tmp)
        tmp.replace(dest)
        record.replace(dest.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--frame", type=int)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.root, args.dest))
    else:
        render(args.root, args.dest or args.root / "runs/podium.mp4", args.frame)

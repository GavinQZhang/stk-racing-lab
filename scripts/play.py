"""Run the frozen agent in the engine or stream a silent HD clip to FFmpeg."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from scripts.evaluate import policy
from src.hud import Panel, rgb, row_data
from src.race import make_race
from src.rollout import evaluate


def initial_policy(root):
    """Rebuild the deployed training run's initialization before any gradient update."""
    import torch

    from src.policy import Actor
    from src.qnet import model

    name = json.loads((root / "checkpoints/manifest.json").read_text())["deployed"]
    seed = json.loads((root / "results/training" / name / "config.json").read_text())[
        "seed"
    ]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    return Actor(tuple(p.detach().numpy() for p in model().parameters()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--method", default="deployed")
    p.add_argument("--seed", type=int, default=12041)
    p.add_argument("--difficulty", type=int, choices=(0, 1, 2), default=1)
    p.add_argument("--fps", type=int, choices=(10, 20, 30), default=10)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--window", action="store_true")
    modes.add_argument("--record", type=Path)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--trace", type=Path)
    p.add_argument(
        "--profile", type=Path, help="Optional Lighthouse line-study profile"
    )
    args = p.parse_args()
    actor = (
        initial_policy(args.root)
        if args.method == "initial"
        else policy(args.root, args.method)(args.seed)
    )
    if actor is None and (args.record or args.live or args.trace):
        p.error("Use --window or the headless benchmark for the native AI reference")
    if args.profile:
        if args.method not in ("deployed", "rule"):
            p.error("Use --profile with deployed or rule")
        from src.line import attach

        attach(actor, args.profile)
    panel = Panel(
        ("DDQN  /  LINE" if args.method == "deployed" else "RULE  /  LINE")
        if args.profile
        else {
            "rule": "RULE  /  APEX",
            "pursuit": "PURE PURSUIT",
            "random": "RANDOM",
            "initial": "UNTRAINED  /  DDQN",
        }.get(args.method, "DOUBLE DQN"),
        args.difficulty,
        args.seed,
    )
    if args.live:
        import tkinter as tk

        from PIL import ImageTk

        win = tk.Tk()
        win.title("STK Racing Lab  |  Lighthouse")
        area = tk.Label(win, borderwidth=0)
        area.pack()
    proc = None
    out = args.record
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise FileExistsError(out)
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1280x720" if args.raw else "1600x900",
                "-framerate",
                str(args.fps),
                "-i",
                "pipe:0",
                "-an",
                "-vcodec",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "4",
                "-movflags",
                "+faststart",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )
    trace = []
    start = None

    def capture(base, obs, action, actor, audit, step):
        nonlocal start
        if actor is not None:
            row = row_data(base, obs, action, actor, audit, step - 1)
            trace.append(row)
        if args.live or out:
            frame = rgb(base)
            if args.raw:
                from PIL import Image

                image = Image.fromarray(frame)
            else:
                image = panel.render(frame, obs, actor, audit, row)
            if proc:
                proc.stdin.write(image.tobytes())
            if args.live:
                picture = ImageTk.PhotoImage(image)
                area.configure(image=picture)
                area.image = picture
                win.update()
        if args.live or args.window:
            if start is None:
                start = time.monotonic()
            time.sleep(max(0.0, start + step / args.fps - time.monotonic()))

    render = "window" if args.window else ("offscreen" if args.live or out else "none")
    subs = args.fps // 10
    env = make_race(args.difficulty, render=render, substeps=subs)
    try:
        metrics, events = evaluate(env, args.seed, actor, capture, subs)
    finally:
        env.close()
        if proc:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Video encoding failed")
    if subs != 1:
        # These sums are defined per benchmark tick, not per rendered substep.
        metrics.pop("reward")
        metrics.pop("env_return")
    name = args.method
    if name == "deployed":
        name = json.loads((args.root / "checkpoints/manifest.json").read_text())[
            "deployed"
        ]
    result = dict(
        method=name,
        difficulty=args.difficulty,
        fps=args.fps,
        **metrics,
        events=events,
    )
    if args.profile:
        result["line_profile"] = json.loads(args.profile.read_text())["chosen"]
    print(json.dumps(result, indent=2))
    target = args.trace or (out.with_suffix(".csv") if out else None)
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=trace[0], lineterminator="\n")
            w.writeheader()
            w.writerows(trace)
        target.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

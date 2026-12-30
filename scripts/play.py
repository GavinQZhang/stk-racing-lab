"""Run the frozen agent in the engine or stream a silent HD clip to FFmpeg."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from scripts.evaluate import policy
from src import hud
from src.race import make_race
from src.rollout import evaluate


def cup_choice(root):
    """Resolve the qualification winner without consulting any test outcomes."""
    import sys
    from contextlib import redirect_stdout
    from tempfile import TemporaryDirectory

    from scripts import check_agents, cup
    from scripts.freeze import sha256

    folder = root / "results/cup"
    manifest = folder / "manifest.json"
    qualified = folder / "qualify.csv"
    meta = json.loads(manifest.read_text())
    frozen = json.loads((folder / "frozen.json").read_text())
    names = cup.entrants(root)
    if (
        meta["smoke"]
        or meta["level"] != 2
        or meta["order"] != names
        or frozen["manifest_sha256"] != sha256(manifest)
        or frozen["qualify_sha256"] != sha256(qualified)
    ):
        raise ValueError("Invalid cup qualification lock")
    draws = meta["split"]["qualify"]
    if len(draws) != 256:
        raise ValueError("Missing cup qualification draws")
    rows = cup.collect(root, qualified, names, draws, workers=0)
    if cup.score(rows, names) != {k: frozen[k] for k in ("scores", "winner")}:
        raise ValueError("Cup winner does not follow the selection rule")
    name = frozen["winner"]
    with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        case = check_agents.prepare(root, Path(tmp) / name)
    info = meta["drivers"][name]
    if info["method"] != case.method or info["zip_sha256"] != sha256(
        root / "agents" / name
    ):
        raise ValueError("Cup driver differs from the registered archive")
    # The two editions of the staged PPO vote use the same frozen actor.
    if case.study == "line":
        return "deployed", root / "results/line/profile.json"
    if case.study == "main":
        return "deployed", None
    if case.study == "sprint":
        return case.method, None
    return name.removesuffix(".zip"), None


def probe_line(root, source=None):
    """Load the unscreened final batch for the single-seed whole-line probe."""
    from scripts.freeze import sha256
    from src.free_line import apply, load_members
    from src.sectors import load_profiles

    folder = source or root / "results/line-probe"
    meta = json.loads((folder / "frozen.json").read_text())
    line, solo = folder / "lines.npz", root / "results/solo.npz"
    if (
        meta["policy"] != "race-17-128"
        or meta["training"]["lines.npz"] != sha256(line)
        or meta["solo_sha256"] != sha256(solo)
    ):
        raise ValueError("Whole-line probe differs from frozen inputs")
    (residual,) = load_members(line, [meta["policy"]])
    return meta["policy"], residual, apply(load_profiles(solo), residual)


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
    p.add_argument(
        "--method",
        default="deployed",
        help="cup, deployed, initial, ai, rule, random, pursuit, sprint, specialist, sprint-rule, ppo-short, clone, world, warm, adapt, sectors, sectors-static, sector-rule, arc, line-probe, free-line or a frozen model name",
    )
    p.add_argument(
        "--sprint-root",
        type=Path,
        help="Folder with a qualified actor bundle and frozen.json",
    )
    p.add_argument("--seed", type=int, default=12041)
    p.add_argument(
        "--difficulty",
        type=int,
        choices=(0, 1, 2),
        help="Default 2 for cup and line-probe, 1 otherwise",
    )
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
    if args.difficulty is None:
        args.difficulty = 2 if args.method in ("cup", "line-probe") else 1
    if args.method == "cup":
        if args.profile or args.sprint_root or args.difficulty != 2:
            p.error("The cup uses level 2 and the published steering and policy files")
        args.method, args.profile = cup_choice(args.root)
    categorical = False
    name = args.method
    display = hud
    sector_aliases = {
        "sectors": "context",
        "sectors-static": "static",
        "sector-rule": "safe",
        "arc": "arc",
    }
    if name in ("free-line", "line-probe"):
        from scripts.free_agent import LineDisplay, selected
        from src.sectors import SectorActor

        if name == "line-probe":
            name, residual, profiles = probe_line(args.root, args.sprint_root)
        else:
            name, _, residual, profiles = selected(args.root, source=args.sprint_root)
        title = "PGPE / FREE LINE"
        actor = SectorActor(profiles, mode="safe")
        display = LineDisplay(residual)
    elif name in sector_aliases or name.startswith("sectors/"):
        from scripts.sector_agent import policy as sector_policy
        from src import sector_hud

        category = sector_aliases.get(name, name.removeprefix("sectors/"))
        name, title, actor = sector_policy(args.root, category, source=args.sprint_root)
        categorical = True
        display = sector_hud
    elif name == "sprint-rule":
        from src.sprint import SprintActor

        actor = SprintActor()
        title = "RULE  /  SPRINT"
    elif name == "adapt" or name.startswith("transfer/"):
        from scripts.sprint_agent import policy as sprint_policy

        category = "2" if name == "adapt" else name.removeprefix("transfer/")
        folder = args.sprint_root or args.root / "results/transfer"
        if not (folder / "frozen.json").is_file():
            p.error(f"Transfer actor bundle not found at {folder}")
        name, title, actor = sprint_policy(folder, category)
        categorical = True
    elif name in ("world", "clone", "warm", "ppo-short") or name.startswith(
        ("world-", "warm-", "clone-", "timed/")
    ):
        from scripts.sprint_agent import policy as sprint_policy

        category = "ppo" if name == "ppo-short" else name.removeprefix("timed/")
        folder = args.sprint_root or args.root / "results/efficiency"
        if not (folder / "frozen.json").is_file():
            p.error(
                f"No timed actor bundle at {folder}. Use --sprint-root for a different run."
            )
        name, title, actor = sprint_policy(folder, category)
        categorical = True
    elif name in ("sprint", "specialist", "all-vote") or name.startswith(
        ("ppo-", "sac-")
    ):
        from scripts.sprint_agent import policy as sprint_policy

        category = {"sprint": "overall", "specialist": str(args.difficulty)}.get(
            name, name
        )
        if name == "specialist" and args.difficulty == 0:
            p.error("A specialist is available only for levels 1 and 2")
        folder = args.sprint_root or args.root / "results/sprint"
        if not (folder / "frozen.json").is_file():
            p.error(
                f"No qualified Sprint release found at {folder}. Pass --sprint-root to select a different run."
            )
        name, title, actor = sprint_policy(folder, category)
        categorical = True
    else:
        title = {
            "rule": "RULE  /  APEX",
            "pursuit": "PURE PURSUIT",
            "random": "RANDOM",
            "initial": "UNTRAINED  /  DDQN",
        }.get(args.method, "DOUBLE DQN")
        actor = (
            initial_policy(args.root)
            if name == "initial"
            else policy(args.root, name)(args.seed)
        )
    if actor is None and (args.record or args.live or args.trace):
        p.error("Use --window or the headless benchmark for the native AI reference")
    if args.profile:
        if args.method not in ("deployed", "rule"):
            p.error("Use --profile with deployed or rule")
        from src.line import attach

        attach(actor, args.profile)
        title = "DDQN  /  LINE" if args.method == "deployed" else "RULE  /  LINE"
    panel = None
    if (args.live or args.record) and not args.raw:
        panel = display.Panel(
            title, args.difficulty, args.seed, categorical=categorical
        )
    if args.live:
        import tkinter as tk

        from PIL import ImageTk

        win = tk.Tk()
        win.title("STK Racing Lab  |  Lighthouse")
        area = tk.Label(win, borderwidth=0)
        area.pack()
        width, height = (1280, 720) if args.raw else (1600, 900)
        scale = min(
            1.0,
            0.94 * win.winfo_screenwidth() / width,
            0.87 * win.winfo_screenheight() / height,
        )
        live_size = (round(scale * width), round(scale * height))

        def stop(*_):
            win.destroy()
            raise SystemExit(0)

        win.protocol("WM_DELETE_WINDOW", stop)
        win.bind("<Escape>", stop)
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
        if actor is not None and (args.trace or args.record or args.live):
            row = display.row_data(
                base, obs, action, actor, audit, step - 1, categorical=categorical
            )
            if display is not hud:
                # Logging follows control. World coordinates never enter the policy.
                for kart in base.world.karts:
                    row[f"x{kart.id}"] = round(float(kart.location[0]), 4)
                    row[f"z{kart.id}"] = round(float(kart.location[2]), 4)
                row["distance_down_track"] = float(obs["distance_down_track"][0])
            trace.append(row)
        if args.live or out:
            frame = hud.rgb(base)
            if args.raw:
                from PIL import Image

                image = Image.fromarray(frame)
            else:
                image = panel.render(frame, obs, actor, audit, row)
            if proc:
                proc.stdin.write(image.tobytes())
            if args.live:
                if image.size != live_size:
                    image = image.resize(live_size)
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
    env = make_race(args.difficulty, ai=actor is None, render=render, substeps=subs)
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
    if categorical:
        result["action_scores"] = "probabilities"
    if args.method in ("free-line", "line-probe"):
        result["mode"] = args.method
    elif display is not hud:
        result["mode"] = actor.mode
        result["options"] = "".join(str(a) for _, a, _ in actor.decisions)
        result["decisions"] = [
            {"state": x.tolist(), "option": a, "p": p.tolist()}
            for x, a, p in actor.decisions
        ]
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

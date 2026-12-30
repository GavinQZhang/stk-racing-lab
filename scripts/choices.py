"""Rebuild the nine synchronized camera views and the frozen decision player."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.branches import load_model, predict
from scripts.freeze import sha256
from scripts.intervene import (
    COLUMNS,
    END,
    FPS,
    FRAMES,
    HEIGHT,
    HELD,
    HOLD,
    N_ACTIONS,
    PAST,
    SPLIT,
    SUB,
    WIDTH,
    arrays,
    identity,
    render,
    settings,
    target,
)
from scripts.replay import challenge_ready, film_ready, ready
from scripts.sprint_eval import load
from src.sprint import DIM, probabilities


def mosaic(cache, path, poster):
    """Tile nine real cameras in row-major action order into one seekable stream."""
    cameras = [
        np.load(cache / f"{i}.npy", allow_pickle=False, mmap_mode="r")
        for i in range(N_ACTIONS)
    ]
    for cam in cameras:
        assert cam.dtype == np.uint8 and cam.shape == (FRAMES, HEIGHT, WIDTH, 3)
    args = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{3 * WIDTH}x{3 * HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "medium",
        "-crf",
        "22",
        "-maxrate",
        "11M",
        "-bufsize",
        "14M",
        "-g",
        "27",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        path,
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for frame in range(FRAMES):
            grid = np.vstack(
                [
                    np.hstack([cam[frame] for cam in cameras[i : i + 3]])
                    for i in (0, 3, 6)
                ]
            )
            proc.stdin.write(grid.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("Could not encode the nine views")
    Image.fromarray(cameras[4][SPLIT]).save(poster, quality=94)
    assert 100000 < path.stat().st_size < 24500000


def merge(folder, config, dest):
    """Drop the pixel caches and retain all raw observations used in scoring."""
    values, states, digests = [], [], []
    for i in range(N_ACTIONS):
        with np.load(folder / f"{i}.npz", allow_pickle=False) as part:
            assert part["action"].item() == i
            assert part["pixels"].item() == sha256(folder / f"{i}.npy")
            assert json.loads(part["config"].item()) == config
            values.append(part["trace"])
            states.append(part["states"])
            digests.append(part["digest"].item())
    assert len(set(digests)) == 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        config=json.dumps(config),
        columns=np.asarray(COLUMNS),
        trace=np.stack(values),
        states=np.stack(states),
        digests=digests,
        attempts=json.dumps(load(folder / "attempts.json")),
    )


def inspect(config, data):
    """Assert pre-branch identity, forced inputs, duration and controller frequency."""
    assert json.loads(data["config"].item()) == config
    assert list(data["columns"]) == list(COLUMNS)
    assert data["digests"].shape == (N_ACTIONS,) and len(set(data["digests"])) == 1
    x, t = data["states"], data["trace"]
    assert x.shape == (N_ACTIONS, HELD + 1, DIM)
    assert t.shape == (N_ACTIONS, FRAMES, len(COLUMNS))
    assert np.isfinite(t).all() and np.isfinite(x).all()
    assert (t[:, :PAST] == t[0, :PAST]).all() and (x[:, 0] == x[0, 0]).all()
    histories = json.loads(data["attempts"].item())
    context = identity(str(data["digests"][0]), x[0, 0], t[0, :PAST])
    assert target(histories) == context
    assert all(
        1 <= len(r) <= 8 and r[-1] == context and context not in r[:-1]
        for r in histories
    )
    assert np.isin(t[:, :, 2], [1, 2, 3, 4]).all()
    assert np.isin(t[:, :, [4, 6, 7, 8, 9, 10]], [0, 1]).all()
    assert np.isin(t[:, :, 11], np.arange(N_ACTIONS)).all()
    assert np.abs(t[:, :, 5]).max() <= 1
    assert (np.diff(t[:, :, 12], axis=1) >= 0).all()
    np.testing.assert_allclose(np.diff(t[:, :, 0], axis=1), 1 / FPS, atol=2e-5)
    assert abs(float(t[0, SPLIT, 0]) - config["prefix"] * 0.3) < 0.12
    for i in range(N_ACTIONS):
        assert (t[i, PAST : END + 1, 11] == i).all()
        assert (x[i, 1:, 18:20] == [i // 3 - 1, i % 3 - 1]).all()
    controls = t[:, :, 5:11].reshape(N_ACTIONS, -1, SUB, 6)
    assert (controls == controls[:, :, :1]).all()
    grouped = t[:, :, 11].reshape(N_ACTIONS, -1, HOLD * SUB)
    assert (grouped == grouped[:, :, :1]).all()
    return x, t


def observed(trace):
    """Sum Sprint tick rewards, sampling the 30 Hz physics every 100 ms."""
    ticks = trace[:, SPLIT : END + 1 : SUB]
    progress = np.clip(np.diff(ticks[:, :, 1], axis=1), -4, 4)
    rank_gain = -np.diff(ticks[:, :, 2], axis=1)
    penalties = 0.10 * (1 - ticks[:, 1:, 4]) + 2 * np.diff(ticks[:, :, 12], axis=1)
    reward = 0.12 * (progress - 2.45) + 0.25 * rank_gain - penalties
    return reward.reshape(len(trace), HELD, HOLD).sum(2)


def scene(spec, config, params, model, gamma, location, media):
    key = spec["id"]
    bundle = location / f"{key}.npz"
    video = media / (key + ".mp4")
    poster = media / (key + ".jpg")
    with np.load(bundle, allow_pickle=False) as data:
        x, t = inspect(config, data)
        signature = str(data["digests"][0])
        attempts = json.loads(data["attempts"].item())
    _, rewards = predict(
        model, x[:, 0], np.arange(9), np.full(9, config["difficulty"]), HELD
    )
    discount = gamma ** np.arange(HELD)
    forecast = rewards @ discount
    actual = observed(t) @ discount
    p = probabilities(x[0, 0], params)
    # Compare raw floating point traces first. Round only the embedded readouts.
    trace = t[:, :, :12].round(4)
    actions = []
    for i in range(N_ACTIONS):
        rows = []
        for row in trace[i].tolist():
            for k in (2, 4, 6, 7, 8, 9, 10, 11):
                row[k] = int(row[k])
            rows.append(row)
        actions.append(
            {
                "action": i,
                "predicted": round(float(forecast[i]), 6),
                "actual": round(float(actual[i]), 6),
                "trace": rows,
            }
        )
    return {
        **spec,
        "difficulty": config["difficulty"],
        "engine_seed": config["engine_seed"],
        "digest": signature,
        "attempts": list(map(len, attempts)),
        "trace_sha256": sha256(bundle),
        "video": "media/" + video.name,
        "poster": "media/" + poster.name,
        "video_sha256": sha256(video),
        "poster_sha256": sha256(poster),
        "greedy": int(p.argmax()),
        "probs": p.astype(float).round(7).tolist(),
        "actions": actions,
    }


def check_failed_match(record):
    """Validate the stopped retry sequence using only pre-intervention identities."""
    attempts = record["attempts"]
    failed = record["failed_action"]
    assert 0 <= failed < N_ACTIONS
    assert all(
        1 <= len(row) <= 8 and all(re.fullmatch("[0-9a-f]{64}", key) for key in row)
        for row in attempts
    )
    common = target(attempts)
    assert record["target"] == common
    for row in attempts[:failed]:
        assert row[-1] == common and common not in row[:-1]
    assert len(attempts[failed]) == 8 and common not in attempts[failed]
    assert all(len(row) == 1 for row in attempts[failed + 1 :])


def verify_exclusions(root, folder):
    actor, digest, _ = arrays(root, None)
    seeds = load(root / "results/efficiency/frozen.json")["split"]["camera"]
    selected = {(s["seed"], s["prefix"]) for s in load(root / "configs/choices.json")}
    excluded = load(folder / "excluded.json")
    assert excluded
    for record in excluded:
        cfg = record["config"]
        key = cfg["seed"], cfg["prefix"]
        assert key[0] in seeds and key not in selected
        assert settings(actor, digest, *key) == cfg
        check_failed_match(record)
        selected.add(key)


def manifest(root, folder, media):
    specs = load(root / "configs/choices.json")
    actor, digest, params = arrays(root, None)
    frozen = load(root / "results/efficiency/frozen.json")
    study = load(root / "configs/imagination.json")
    dyn = root / "results/branches/dynamics.npz"
    selection = load(root / "results/branches/selection.json")
    assert sha256(dyn) == selection["dynamics_sha256"] and selection["actor"] == actor
    model = load_model(dyn, actor)
    assert 1 <= len(specs) <= 3 and len({s["id"] for s in specs}) == len(specs)
    scenes = []
    for spec in specs:
        assert re.fullmatch(r"[a-z][a-z0-9-]+", spec["id"])
        assert spec["seed"] in frozen["split"]["camera"]
        cfg = settings(actor, digest, spec["seed"], spec["prefix"])
        scenes.append(scene(spec, cfg, params, model, study["gamma"], folder, media))
    return {
        "fps": FPS,
        "split": SPLIT,
        "end": END,
        "frames": FRAMES,
        "actor": actor,
        "actor_sha256": digest,
        "dynamics_sha256": sha256(dyn),
        "scenes": scenes,
    }


def build(root, data, dest):
    template = (root / "docs/choices.template.html").read_text()
    challenge = ""
    if challenge_ready(root):
        challenge = '<a data-local href="__BASE__challenge.html" data-t="自己跑一圈|Plan a lap"></a>'
    template = template.replace("__CHALLENGE_LINK__", challenge)
    world = ""
    if film_ready(root, "world"):
        world = (
            '<a data-local href="__BASE__world.html" data-t="模型车手|World race"></a>'
        )
    template = template.replace("__WORLD_LINK__", world)
    horizon = ""
    if ready(root, "media/horizon.mp4", "media/horizon.json"):
        horizon = '<a href="__BASE__media/horizon.mp4" data-t="15 秒双画面对照 ↗|15 s split-screen film ↗"></a>'
    template = template.replace("__HORIZON_LINK__", horizon)
    assert template.count("__DATA__") == 1
    prefix = os.path.relpath(root, dest.parent)
    prefix = "" if prefix == "." else html.escape(prefix, quote=True) + "/"
    packed = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    result = template.replace("__BASE__", prefix).replace(
        "__DATA__", packed.replace("<", "\\u003c")
    )
    assert "__BASE__" not in result
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(result)
    print("Choices", len(data["scenes"]), "scenes", dest)


def record(a):
    actor, digest, _ = arrays(a.root, None)
    output = a.record / "results/choices"
    media = a.record / "media"
    seeds = load(a.root / "results/efficiency/frozen.json")["split"]["camera"]
    for s in load(a.root / "configs/choices.json"):
        key = s["id"]
        assert re.fullmatch(r"[a-z][a-z0-9-]+", key) and s["seed"] in seeds
        folder = a.cache / key
        render(a.root, folder, s["seed"], s["prefix"])
        cfg = settings(actor, digest, s["seed"], s["prefix"])
        merge(folder, cfg, output / (key + ".npz"))
        mosaic(folder, media / (key + ".mp4"), media / (key + ".jpg"))
    data = manifest(a.root, output, media)
    (output / "scenes.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print("Validated camera exports in", a.record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument(
        "--record", type=Path, help="Re-render the selected scenes under a new root"
    )
    p.add_argument("--cache", type=Path, default=Path("runs/interventions"))
    p.add_argument("--dest", type=Path, default=Path("choices.html"))
    args = p.parse_args()
    if args.record:
        record(args)
    else:
        data = manifest(args.root, args.root / "results/choices", args.root / "media")
        assert data == load(args.root / "results/choices/scenes.json")
        build(args.root, data, args.dest)

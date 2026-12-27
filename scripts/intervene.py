"""Capture one forced action in a real race, with a matched prefix for all nine.

The grid is encoded offline. No game process, model inference or synthetic
animation is needed when a viewer tries a different tactic in the browser.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.freeze import sha256
from scripts.sprint_agent import selected
from scripts.sprint_eval import load
from src.driver import HOLD, N_ACTIONS
from src.hud import rgb
from src.metrics import Audit
from src.race import command, make_race, race_seed, reset
from src.sprint import SprintActor, features, load_actor

FPS = 30
SUB = FPS // 10
HELD = 4
PAST = 6 * HOLD * SUB
FUTURE = 6 * HOLD * SUB
SPLIT = PAST - 1  # Last common frame, zero-based.
END = SPLIT + HELD * HOLD * SUB
FRAMES = END + 1 + FUTURE
WIDTH, HEIGHT = 640, 360
COLUMNS = (
    "time",
    "distance",
    "rank",
    "kmh",
    "road",
    "steer",
    "drift",
    "nitro",
    "fire",
    "gas",
    "brake",
    "tactic",
    "rescues",
    "gap0",
    "gap1",
    "gap2",
)


def arrays(root, weights):
    if weights is not None:
        return "development", sha256(weights), load_actor(weights)
    folder = root / "results/efficiency"
    name, labels, models = selected(folder, "world")
    assert labels == [name]
    return name, load(folder / "epoch-hashes.json")[name], models[0]


def settings(name, digest, seed, prefix):
    if prefix < 6:
        raise ValueError("Choose a decision with six prior actions")
    return {
        "actor": name,
        "sha256": digest,
        "seed": seed,
        "engine_seed": race_seed(seed),
        "difficulty": 2,
        "prefix": prefix,
        "fps": FPS,
        "split": SPLIT,
        "end": END,
        "frames": FRAMES,
    }


def telemetry(base, audit, actor, cmd):
    kart = base.world.karts[base.kart_ix]
    return (
        base.world.time,
        audit.prev_dist,
        kart.position,
        kart.speed * 3.6,
        int(kart.is_on_road),
        float(cmd["steer"][0]),
        cmd["drift"],
        cmd["nitro"],
        cmd["fire"],
        cmd["acceleration"][0],
        cmd["brake"],
        actor.choice,
        audit.rescues,
        *(audit.s[base.kart_ix] - audit.s[j] for j in range(3)),
    )


def drive(env, config, params, action, images):
    """One unmodified prefix, four repeated tactics, six autonomous choices."""
    obs = reset(env, config["seed"])
    base = env.unwrapped
    audit = Audit(base)
    assert audit.start == 4 and base.config.difficulty == 2 and not base.agent.use_ai
    actor = SprintActor(params)
    prefix = config["prefix"]
    digest = hashlib.sha256()
    counter = -1
    start = prefix - PAST // (HOLD * SUB)
    rows, states = [], []
    for _ in range(1500):
        if actor.left == 0 and obs["phase"] >= 2:
            counter += 1
            x = features(obs, actor.prev, actor.choice, actor.driver)
            if counter <= prefix:
                digest.update(x.tobytes())
            if prefix <= counter <= prefix + HELD:
                states.append(x)
            if prefix <= counter < prefix + HELD:
                # This is the only intervention. Preserve the previous observation,
                # held-action clock and all feedback-controller state as usual.
                actor.choice = action
                actor.prev, actor.left = obs, HOLD
        cmd = actor.act(obs) if obs["phase"] >= 2 else command(gas=0)
        if counter < prefix:
            digest.update(bytes([actor.choice]))
        for _ in range(SUB):
            obs, reward, term, trunc, info = env.step(cmd)
            audit.step(base, info, reward, cmd["rescue"])
            if term or trunc:
                raise ValueError("This scene crosses the end of the race")
            if counter >= start:
                image = Image.fromarray(rgb(base)).resize(
                    (WIDTH, HEIGHT), Image.Resampling.LANCZOS
                )
                images[len(rows)] = np.asarray(image)
                rows.append(telemetry(base, audit, actor, cmd))
                if len(rows) == FRAMES:
                    assert len(states) == HELD + 1
                    return np.asarray(rows), np.stack(states), digest.hexdigest()
    raise RuntimeError("Failed to reach the intervention")


def record(a):
    name, digest, params = arrays(a.root, a.weights)
    config = settings(name, digest, a.seed, a.prefix)
    dest = a.out
    dest.mkdir(parents=True, exist_ok=True)
    tag = str(a.action)
    images = dest / (tag + ".npy")
    stats = dest / (tag + ".npz")
    if stats.exists() and images.exists():
        with np.load(stats, allow_pickle=False) as f:
            if (
                json.loads(f["config"].item()) != config
                or f["action"].item() != a.action
            ):
                raise ValueError("Different recording conditions in existing directory")
            if f["pixels"].item() != sha256(images):
                raise ValueError("Partial frame cache")
        return
    tmp = dest / (tag + ".partial.npy")
    movie = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.uint8, shape=(FRAMES, HEIGHT, WIDTH, 3)
    )
    env = make_race(2, render="offscreen", substeps=SUB)
    try:
        rows, states, signature = drive(env, config, params, a.action, movie)
    finally:
        env.close()
    movie.flush()
    del movie
    tmp.replace(images)
    cache = stats.with_suffix(".tmp")
    with cache.open("wb") as f:
        np.savez(
            f,
            config=json.dumps(config),
            digest=signature,
            action=a.action,
            trace=rows,
            states=states,
            pixels=sha256(images),
        )
    cache.replace(stats)
    print(
        a.seed,
        a.prefix,
        a.action,
        signature[:16],
        "common time / distance / rank / speed",
        rows[SPLIT, :4].round(3).tolist(),
        flush=True,
    )


def identity(digest, features_at_split, pre):
    """Identify a rendered context without inspecting outcomes or image effects."""
    key = hashlib.sha256(digest.encode())
    key.update(features_at_split.tobytes())
    key.update(pre.tobytes())
    return key.hexdigest()


def target(histories):
    # Select on the first capture of each action. Break ties by action order.
    assert len(histories) == N_ACTIONS and all(histories)
    return Counter(row[0] for row in histories).most_common(1)[0][0]


def render(root, folder, seed, prefix, weights=None):
    """Match the modal prefix. Keep all rejected attempts and never score them."""

    def run(act):
        file = folder / f"{act}.npz"
        if not file.exists():
            args = [
                sys.executable,
                "-m",
                "scripts.intervene",
                "--out",
                str(folder),
                "--root",
                str(root),
                "--seed",
                str(seed),
                "--prefix",
                str(prefix),
                "--action",
                str(act),
            ]
            if weights:
                args.extend(["--weights", str(weights)])
            subprocess.run(args, check=True)
        return file

    name, digest, _ = arrays(root, weights)
    expected = settings(name, digest, seed, prefix)

    def read_key(file, act):
        with np.load(file, allow_pickle=False) as f:
            if json.loads(f["config"].item()) != expected or f["action"].item() != act:
                raise ValueError(f"Inconsistent capture at {file}")
            return identity(f["digest"].item(), f["states"][0], f["trace"][:PAST])

    histories = []
    for i in range(N_ACTIONS):
        rejects = sorted((folder / "rejected").glob(f"{i}-*.npz"))
        histories.append([read_key(f, i) for f in [*rejects, run(i)]])
    common = target(histories)
    for i, attempts in enumerate(histories):
        while attempts[-1] != common:
            if len(attempts) >= 8:
                raise RuntimeError(
                    "Could not recreate the modal prefix in eight captures"
                )
            # Preserve unmatched clips locally. Only their prefix IDs are released.
            place = folder / "rejected" / f"{i}-{len(attempts)}"
            place.parent.mkdir(exist_ok=True)
            for ext in (".npy", ".npz"):
                src = folder / f"{i}{ext}"
                dst = place.with_suffix(ext)
                if dst.exists():
                    raise FileExistsError(dst)
                src.rename(dst)
            print(
                "Reshoot",
                i,
                "prefix",
                attempts[-1][:12],
                "did not match",
                common[:12],
                flush=True,
            )
            attempts.append(read_key(run(i), i))
    log = folder / "attempts.json"
    log.write_text(json.dumps(histories, indent=2) + "\n")
    print("Matched", common, "after", sum(map(len, histories)), "captures", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--prefix", type=int, required=True)
    p.add_argument("--action", type=int, choices=range(9))
    p.add_argument("--weights", type=Path, help="Development capture only")
    a = p.parse_args()
    if a.action is not None:
        record(a)
    else:
        render(a.root, a.out, a.seed, a.prefix, a.weights)

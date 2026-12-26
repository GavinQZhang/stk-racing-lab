"""Build a NumPy-only competition ZIP from validation-selected actors."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from scripts.freeze import sha256
from src.sprint import SprintActor, load_members


def selected(where, kind="overall"):
    meta = json.loads((where / "frozen.json").read_text())
    name = meta["winners"].get(kind, kind)
    if name not in meta["members"]:
        raise ValueError(f"Unknown actor {name}")
    src = where / "actors.npz"
    if sha256(src) != meta["actors_sha256"]:
        raise ValueError("Actor bundle differs from the frozen manifest")
    labels = meta["members"][name]
    return name, labels, load_members(src, labels)


def policy(where, kind):
    name, _, members = selected(where, kind)
    title = {
        "ppo": "PPO",
        "sac": "SAC",
        "all": "PPO + SAC",
        "world": "WORLD MODEL",
        "warm": "MODEL + PPO",
        "clone": "BC + PPO",
    }[name.split("-")[0]]
    if len(members) > 1:
        title += "  /  VOTE"
    return name, title, SprintActor.team(members)


def package(where, kind, dest):
    name, labels, actors = selected(where, kind)
    dest.parent.mkdir(exist_ok=True, parents=True)
    buf = io.BytesIO()
    np.savez(
        buf,
        **{
            f"{label}.{i}": p
            for label, model in zip(labels, actors, strict=True)
            for i, p in enumerate(model)
        },
    )
    payload = {
        p.name: p.read_bytes()
        for p in map(
            Path, ("src/__init__.py", "src/sprint.py", "src/driver.py", "src/race.py")
        )
    }
    payload["pystk_actor.py"] = Path("agents/pystk_actor_sprint.py").read_bytes()
    payload["members.json"] = (json.dumps(labels) + "\n").encode()
    payload["policy.npz"] = buf.getvalue()
    with ZipFile(dest, "w") as z:
        for key, data in payload.items():
            z.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED)
    with ZipFile(dest) as z:
        assert z.testzip() is None
    print(dest, name, len(labels), "members", sha256(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("results/sprint"))
    p.add_argument("--dest", type=Path, default=Path("agents"))
    p.add_argument(
        "--timed", action="store_true", help="Package the four timed runs instead"
    )
    a = p.parse_args()
    if a.timed:
        where = (
            a.source
            if a.source != Path("results/sprint")
            else Path("results/efficiency")
        )
        for arm in ("ppo", "world", "warm", "clone"):
            package(
                where, arm, a.dest / ((arm if arm != "ppo" else "ppo-short") + ".zip")
            )
        raise SystemExit(0)
    for tag, identifier in [("sprint", "overall"), ("level-1", "1"), ("level-2", "2")]:
        package(a.source, identifier, a.dest / (tag + ".zip"))

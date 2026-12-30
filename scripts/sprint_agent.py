"""Build a NumPy-only competition ZIP from validation-selected actors."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from scripts.freeze import sha256
from src.sprint import SprintActor, load_members

CODE = Path(__file__).resolve().parents[1]

PACKAGES = {
    "sprint": [("sprint", "overall"), ("level-1", "1"), ("level-2", "2")],
    "efficiency": [
        ("ppo-short", "ppo"),
        ("world", "world"),
        ("warm", "warm"),
        ("clone", "clone"),
    ],
    "transfer": [("adapt", "2")],
}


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
        "source": "PPO / L1",
        "fresh": "PPO / L2",
        "stay": "PPO / L1+",
        "tune": "PPO / ADAPT",
        "assist": "MODEL CV / PPO",
        "soft": "ADAPT / SAC",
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
        filename: (CODE / "src" / filename).read_bytes()
        for filename in ("__init__.py", "sprint.py", "driver.py", "race.py")
    }
    payload["pystk_actor.py"] = (CODE / "agents/pystk_actor_sprint.py").read_bytes()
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
    p.add_argument("--source", type=Path)
    p.add_argument("--dest", type=Path, default=Path("agents"))
    family = p.add_mutually_exclusive_group()
    family.add_argument(
        "--timed", action="store_true", help="Package the four timed runs"
    )
    family.add_argument(
        "--transfer", action="store_true", help="Package the adaptation winner"
    )
    a = p.parse_args()
    folder = "efficiency" if a.timed else "transfer" if a.transfer else "sprint"
    for tag, identifier in PACKAGES[folder]:
        package(
            a.source or Path("results") / folder, identifier, a.dest / (tag + ".zip")
        )

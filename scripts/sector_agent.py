"""Build portable sector agents from the frozen qualification winners."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from scripts.freeze import sha256
from src.sectors import SectorActor, load_members, load_profiles

CODE = Path(__file__).resolve().parents[1]
PACKAGES = (("sectors", "context"), ("sectors-static", "static"))


def _selection(root, kind, source):
    folder = source if source is not None else root / "results/sectors"
    solo = root / "results/solo.npz"
    lock = folder / "frozen.json"
    baseline = kind in ("arc", "safe")
    # The two fixed controllers can also run before PPO qualification.
    if not baseline or lock.exists():
        meta = json.loads(lock.read_text())
        if sha256(solo) != meta["profiles_sha256"]:
            raise ValueError("Solo profiles differ from the frozen manifest")
    profiles = load_profiles(solo)
    if baseline:
        return kind, kind, [], (), profiles

    name = meta["winners"].get(kind, kind)
    mode = name.partition("-")[0]
    if name not in meta["members"] or mode not in ("context", "static"):
        raise ValueError(f"Unknown sector actor {name}")
    labels = meta["members"][name]
    if (
        (kind in ("context", "static") and mode != kind)
        or not isinstance(labels, list)
        or not labels
        or any(
            not isinstance(label, str) or not label.startswith(mode + "-")
            for label in labels
        )
        or len(set(labels)) != len(labels)
    ):
        raise ValueError(f"Invalid frozen sector members for {name}")
    actors = folder / "actors.npz"
    if sha256(actors) != meta["actors_sha256"]:
        raise ValueError("Actor bundle differs from the frozen manifest")
    return name, mode, labels, load_members(actors, labels), profiles


def selected(root, kind="context", *, source=None):
    """Resolve a winner alias or a qualified run name without reading test results."""
    name, mode, _, members, profiles = _selection(root, kind, source)
    return name, mode, members, profiles


def policy(root, kind="context", *, source=None):
    name, mode, members, profiles = selected(root, kind, source=source)
    title = mode.upper() if not members else f"PPO / {mode.upper()}"
    if len(members) > 1:
        title += " VOTE"
    return name, title, SectorActor(profiles, members, mode=mode)


def package(root, kind, dest, *, source=None):
    name, mode, labels, members, profiles = _selection(root, kind, source)
    weights = {
        f"{label}.{i}": param
        for label, model in zip(labels, members, strict=True)
        for i, param in enumerate(model)
    }
    info = {"name": name, "mode": mode, "labels": labels}
    write_archive(dest, info, profiles, weights)


def write_archive(dest, info, profiles, weights, *, player_name=None):
    """Share the NumPy-only runner with policies baked into the two profiles."""
    buf = io.BytesIO()
    np.savez(buf, profiles=profiles, **weights)
    payload = {
        filename: (CODE / "src" / filename).read_bytes()
        for filename in ("__init__.py", "sectors.py", "driver.py", "race.py")
    }
    entry = (CODE / "agents/pystk_actor_sectors.py").read_bytes()
    if player_name:
        entry = entry.replace(b"STK Racing Lab - Sectors", player_name.encode())
    payload["pystk_actor.py"] = entry
    payload["members.json"] = (json.dumps(info) + "\n").encode()
    payload["policy.npz"] = buf.getvalue()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(dest, "w") as archive:
        for key, data in payload.items():
            archive.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED)
    with ZipFile(dest) as archive:
        assert archive.testzip() is None
    print(dest, info["name"], len(info["labels"]), "members", sha256(dest))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source", type=Path, help="Override results/sectors")
    parser.add_argument("--dest", type=Path, help="Override the agents directory")
    args = parser.parse_args(argv)
    dest = args.dest or args.root / "agents"
    for tag, kind in PACKAGES:
        package(args.root, kind, dest / f"{tag}.zip", source=args.source)


if __name__ == "__main__":
    main()

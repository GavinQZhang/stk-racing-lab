"""Create a deterministic standard pystk_actor zip with a NumPy-only policy."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.freeze import sha256

CODE = Path(__file__).resolve().parents[1]


def package(path, weights, profile=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(path, "w") as archive:
        sources = {
            filename: CODE / "src" / filename
            for filename in (
                "__init__.py",
                "driver.py",
                "policy.py",
                "race.py",
            )
        }
        # Preserve the published member order for byte-identical rebuilds.
        sources = {"pystk_actor.py": CODE / "agents/pystk_actor.py", **sources}
        if profile is not None:
            sources["pystk_actor.py"] = CODE / "agents/pystk_actor_line.py"
            sources["line.py"] = CODE / "src/line.py"
            sources["profile.json"] = profile
        for name, source in {**sources, "policy.npz": weights}.items():
            archive.writestr(
                ZipInfo(name), source.read_bytes(), compress_type=ZIP_DEFLATED
            )
    with ZipFile(path) as archive:
        assert archive.testzip() is None
    print("Agent", path, sha256(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--profile", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    root = args.root / "checkpoints"
    m = json.loads((root / "manifest.json").read_text())
    weight = root / (m["deployed"] + ".npz")
    assert sha256(weight) == m["models"][m["deployed"]]["sha256"]
    if args.profile:
        profile = json.loads(args.profile.read_text())
        if profile["base"] != m["deployed"] or profile["sha256"] != sha256(weight):
            raise ValueError("The profile was fitted for a different network")
    name = "lighthouse.zip" if args.profile else "stk-racing-lab.zip"
    package(args.out or Path("agents") / name, weight, args.profile)

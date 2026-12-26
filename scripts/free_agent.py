"""Build a portable PGPE racing line from the frozen qualification winner."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.freeze import sha256
from scripts.sector_agent import write_archive
from src import hud
from src.free_line import apply, load_members
from src.sectors import load_profiles


def selected(root, *, source=None):
    """Return the winner, labels, mean correction in metres and corrected profiles."""
    folder = source if source is not None else root / "results/free"
    frozen = json.loads((folder / "frozen.json").read_text())
    name = frozen["winners"]["overall"]
    labels = frozen["members"].get(name)
    arm, _, run = name.partition("-")
    if (
        arm not in ("race", "win")
        or not isinstance(labels, list)
        or not labels
        or not all(isinstance(label, str) for label in labels)
    ):
        raise ValueError(f"Invalid frozen free-line winner {name}")
    runs = [label.rpartition("-")[0] for label in labels]
    if (
        len(set(runs)) != len(runs)
        or any(not key.startswith(arm + "-") for key in runs)
        or (run != "mean" and runs != [name])
    ):
        raise ValueError(f"Invalid frozen free-line members for {name}")

    solo = root / "results/solo.npz"
    lines = folder / "lines.npz"
    if sha256(solo) != frozen["profiles_sha256"]:
        raise ValueError("Solo profiles differ from the frozen manifest")
    if sha256(lines) != frozen["lines_sha256"]:
        raise ValueError("Line bundle differs from the frozen manifest")
    residual = np.mean(load_members(lines, labels), axis=0)
    profiles = apply(load_profiles(solo), residual)
    return name, labels, residual, profiles


def build(root, out, *, source=None):
    """Only the corrected profiles are needed at inference time."""
    name, labels, _, profiles = selected(root, source=source)
    info = {"name": name, "mode": "safe", "labels": labels}
    write_archive(out, info, profiles, {}, player_name="STK Racing Lab - Free Line")


class LineDisplay:
    """Show the requested correction at the displayed distance, before guards."""

    def __init__(self, residual):
        self.residual = residual

    def row_data(self, base, obs, a, actor, audit, frame, *, categorical=False):
        phase = float(obs["distance_down_track"][0]) / 20
        k, frac = divmod(phase, 1)
        line = self.residual
        i = int(k) % len(line)
        correction = (1 - frac) * line[i] + frac * line[(i + 1) % len(line)]
        return dict(
            **hud.telemetry(base, a, actor, audit, frame),
            **hud.kart_distances(base, audit),
            residual_m=float(correction),
            center_m=float(obs["center_path_distance"][0]),
            energy=float(obs["energy"][0]),
        )

    class Panel(hud.Panel):
        def _draw_policy_labels(self, d):
            for y, label in (
                (343, "REQUESTED SHIFT VS SAFE"),
                (450, "DRIVER OFFSET"),
                (542, "DISTANCE FROM CENTRE"),
            ):
                hud.draw_text(d, 1308, y, label, 15, hud.MUTED, "mono")

        def _draw_policy(self, d, obs, actor, row):
            for y, key, color in (
                (383, "residual_m", hud.MINT),
                (490, "offset", hud.WHITE),
                (582, "center_m", hud.WHITE),
            ):
                hud.draw_text(d, 1308, y, f"{row[key]:+.2f} m", 34, color, "mono")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source", type=Path, help="Override results/free")
    parser.add_argument("--dest", type=Path, help="Override the agents directory")
    args = parser.parse_args(argv)
    dest = args.dest or args.root / "agents"
    build(args.root, dest / "free-line.zip", source=args.source)


if __name__ == "__main__":
    main()

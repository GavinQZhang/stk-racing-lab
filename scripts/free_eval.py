"""Screen, qualify and test learned whole-track residuals on disjoint panels."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import free_rollout, sector_eval, sector_rollout
from scripts.sector_eval import lock
from src.free_line import ablate, load_members
from src.race import race_seed

PANELS = ("screen", "qualify", "test")
BASELINES = ("safe", "context", "static", "ai", "specialist")


def split_ids(root, cfg):
    """Reserve fresh 16-bit engine identities, including across the new panels."""
    used = sector_eval.used_seeds(root)
    prior = json.loads((root / "configs/sectors.json").read_text())
    for panel in sector_eval.split_ids(root, prior).values():
        used.update(map(race_seed, panel))

    def fresh():
        for seed in range(cfg["seed_start"], 65536):
            engine = race_seed(seed)
            if engine not in used:
                used.add(engine)
                yield seed
        raise ValueError("Insufficient unused free-line seeds")

    stream = fresh()
    return {panel: [next(stream) for _ in range(cfg[panel])] for panel in PANELS}


def residuals(archive, groups):
    """Average actual target offsets in metres after smoothing and clipping."""
    return {
        name: np.mean(load_members(archive, labels), axis=0)
        for name, labels in groups.items()
    }


def sample(job):
    profiles, mode, params, seed, _ = job
    if mode == "safe" and isinstance(params, np.ndarray):
        return free_rollout.sample((profiles, params, seed)), ()
    return sector_rollout.sample(job)


def inputs(root, out):
    from scripts import sector_agent, sprint_agent
    from scripts.freeze import sha256

    results = root / "results"
    sprint = results / "sprint"
    specialist, labels, team = sprint_agent.selected(sprint, "2")
    sectors = {k: sector_agent.selected(root, k) for k in ("context", "static")}
    baselines = {
        "safe": ("safe", ()),
        **{k: (mode, actors) for k, (_, mode, actors, _) in sectors.items()},
        "ai": ("ai", ()),
        "specialist": ("specialist", team),
    }
    sources = {
        "lines_sha256": sha256(out / "lines.npz"),
        "profiles_sha256": sha256(results / "solo.npz"),
        "training_sha256": {
            name: sha256(out / name)
            for name in ("train.csv", "updates.csv", "means.npz")
        },
        "sector_winners": {k: v[0] for k, v in sectors.items()},
        "specialist": {"name": specialist, "members": labels},
        "baseline_sha256": {
            f"{study}/{name}": sha256(results / study / name)
            for study in ("sectors", "sprint")
            for name in ("actors.npz", "frozen.json")
        },
    }
    return sources, sectors["context"][3], baselines


def evaluate(root, out, cfg, stage, workers):
    """Replay earlier stages before launching any new races."""
    from scripts import train_free
    from scripts.freeze import sha256

    screened = out / "screened.json"
    frozen = out / "frozen.json"
    tested = out / "tested.json"
    if not frozen.exists() and ((out / "test.csv").exists() or tested.exists()):
        raise ValueError("Test results without frozen qualification")
    if not screened.exists() and (frozen.exists() or (out / "qualify.csv").exists()):
        raise ValueError("Qualification without frozen checkpoints")
    train_free.verify(root, out, cfg)
    ids = split_ids(root, cfg)
    sources, profiles, baselines = inputs(root, out)
    initial = (
        stage in ("all", "screen")
        and not screened.exists()
        and not (out / "screen.csv").exists()
    )
    lock(out / "split.json", ids, initial)
    lock(out / "eval-inputs.json", dict(config=cfg, **sources), initial)

    def panel(name, entries, record):
        active = stage in ("all", name)
        return sector_eval.collect(
            out / f"{name}.csv",
            entries,
            ids[name],
            profiles,
            workers if active and not record.exists() else 0,
            runner=sample,
        )

    def lineup(groups):
        return {
            name: ("safe", line) for name, line in residuals(archive, groups).items()
        }

    archive = out / "lines.npz"
    runs = sector_eval.candidates(dict(cfg, modes=cfg["arms"]))
    singles = {name: [name] for names in runs.values() for name in names}
    entries = lineup(singles)
    score = sector_eval.scores(entries, panel("screen", entries, screened))
    chosen = {run: max(names, key=score.get) for run, names in runs.items()}
    choice = {
        "chosen": chosen,
        "score": score,
        "screen_sha256": sha256(out / "screen.csv"),
    }
    lock(screened, choice, stage in ("all", "screen"))
    if stage == "screen":
        return choice

    groups = {run: [name] for run, name in chosen.items()}
    for arm in cfg["arms"]:
        groups[f"{arm}-mean"] = [chosen[f"{arm}-{s}"] for s in cfg["seeds"]]
    entries = lineup(groups)
    score = sector_eval.scores(entries, panel("qualify", entries, frozen))
    ranked = {
        arm: {k: v for k, v in score.items() if k.startswith(arm + "-")}
        for arm in cfg["arms"]
    }
    ranked["overall"] = score
    winners = {k: max(group, key=group.get) for k, group in ranked.items()}
    decision = {
        "split": ids,
        **sources,
        "members": groups,
        "scores": ranked,
        "winners": winners,
        "inputs_sha256": {
            name: sha256(out / name)
            for name in (
                "split.json",
                "eval-inputs.json",
                "screened.json",
                "qualify.csv",
            )
        },
    }
    lock(frozen, decision, stage in ("all", "qualify"))
    if stage in ("all", "qualify"):
        print("Frozen by qualification", winners, flush=True)
    if stage != "qualify":
        entries.update(baselines)
        entries["ablated"] = ("safe", ablate(entries[winners["overall"]][1]))
        panel("test", entries, tested)
        lock(
            tested,
            {"frozen_sha256": sha256(frozen), "test_sha256": sha256(out / "test.csv")},
            stage in ("all", "test"),
        )
    return decision


def verify(root, out, cfg):
    """Validate training, logged races and both selections without simulation."""
    return evaluate(root, out, cfg, "verify", 0)


def run(args):
    if args.workers < 1:
        raise ValueError("Use at least one worker")
    cfg = json.loads((args.root / "configs/free_line.json").read_text())
    return evaluate(args.root, args.out, cfg, args.stage, args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("runs/free-eval"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=(*PANELS, "all"), default="all")
    run(parser.parse_args())

"""Vary the imagined return's final value coefficient after a shared prefix."""

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import tempfile
from pathlib import Path

import numpy as np

from scripts.analyze import read, write
from scripts.efficiency import AUX, Trial, build
from scripts.freeze import sha256
from scripts.sprint_eval import load
from scripts.train_sprint import schedule
from src.race import race_seed
from src.sprint import load_actor, load_members


class TailTrial(Trial):
    @staticmethod
    def phase(arm, epoch, cfg):
        return "world"

    @staticmethod
    def factory(arm, seed, cfg, base, epoch):
        return build("world", seed, dict(cfg, model=cfg["model"].copy()), base, epoch)

    def run(self, epoch, deck, pool, slot):
        tail = self.cfg["tail"]
        if epoch > tail["switch_after"]:
            self.learner.cfg["tail_weight"] = float(tail["variants"][self.arm])
        super().run(epoch, deck, pool, slot)


def settings(root, smoke=False):
    cfg = load(root / "configs/imagination.json")
    base = load(root / "configs/sprint.json")
    tail = load(root / "configs/tail.json")
    cfg["tail"] = {k: tail[k] for k in ("variants", "switch_after", "checkpoints")}
    if (
        any(base[k] != cfg[k] for k in ("gamma", "races_per_epoch", "seeds"))
        or "tail_weight" in cfg["model"]
        or cfg["model"]["horizon"] != 4
        or tail["variants"] != {"full": 1, "quarter": 0.25, "zero": 0}
        or tail["checkpoints"] != [4, 5, 6, 7, 8, 16]
        or tail["switch_after"] != 4
        or cfg["epochs"] != 64
    ):
        raise ValueError("Expected the original four-step training protocol")
    if smoke:
        cfg.update(seeds=[37], races_per_epoch=4)
        cfg["model"].update(model_updates=4, actor_updates=3)
        cfg["tail"].update(switch_after=1, checkpoints=[1, 2, 3])
    # A local epoch-one snapshot allows an early resume. Only export study epochs.
    cfg["checkpoints"] = sorted({1, *cfg["tail"]["checkpoints"]})
    return cfg, base


def train(args):
    import torch

    torch.set_num_threads(1)
    cfg, base = settings(args.root, args.smoke)
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        for i, seed in enumerate(cfg["seeds"]):
            decks = schedule(base, seed, "mixed")
            trials = []
            for arm in cfg["tail"]["variants"]:
                folder = args.out / f"{arm}-{seed}"
                if (
                    args.resume
                    and folder.exists()
                    and not (folder / "settings.json").is_file()
                ):
                    raise ValueError(f"Missing trial settings in {folder}")
                trials.append(TailTrial(arm, seed, cfg, base, args))
            # Trial.run uses cfg["epochs"] for the original learning rate schedule.
            for e in range(cfg["checkpoints"][-1]):
                k = (e + i) % len(trials)
                for slot, trial in enumerate(trials[k:] + trials[:k]):
                    if trial.epoch <= e:
                        trial.run(e + 1, decks[e][: cfg["races_per_epoch"]], pool, slot)


def names(cfg):
    return {f"{a}-{s}": (a, s) for s in cfg["seeds"] for a in cfg["tail"]["variants"]}


def metadata(cfg, base, arm, seed, workers, initial, hashes):
    return {
        "arm": arm,
        "seed": seed,
        "workers": workers,
        "switch_after": cfg["tail"]["switch_after"],
        "tail_weight": cfg["tail"]["variants"][arm],
        "progress_epochs": cfg["epochs"],
        "config_sha256": hashlib.sha256(
            json.dumps([cfg, base], sort_keys=True).encode()
        ).hexdigest(),
        "initial_sha256": initial,
        "epoch_sha256": hashes,
    }


def export(root, folder, out, *, smoke=False, source=None):
    cfg, base = settings(root, smoke)
    data, stats, actors, setup = [], [], {}, {}
    for run, (arm, seed) in names(cfg).items():
        path = folder / run
        spec = load(path / "settings.json")
        if (spec["arm"], spec["seed"], spec["config"], spec["base"]) != (
            arm,
            seed,
            cfg,
            base,
        ):
            raise ValueError(f"Changed training config for {run}")
        for file, rows in [("train.csv", data), ("updates.csv", stats)]:
            rows.extend(dict(run=run, **row) for row in read(path / file))
        hashes = {}
        for ep in cfg["tail"]["checkpoints"]:
            actor = path / f"epoch-{ep:03d}.npz"
            hashes[str(ep)] = sha256(actor)
            for j, p in enumerate(load_actor(actor)):
                actors[f"{run}-{ep:03d}.{j}"] = p
        setup[run] = metadata(
            cfg,
            base,
            arm,
            seed,
            spec["workers"],
            sha256(path / "epoch-000.npz"),
            hashes,
        )
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as stage:
        tmp = Path(stage)
        write(tmp / "train.csv", data)
        write(tmp / "updates.csv", stats)
        (tmp / "setup.json").write_text(json.dumps(setup, indent=2) + "\n")
        np.savez(tmp / "actors.npz", **actors)
        count = verify(root, tmp, smoke=smoke, source=source)
        for file in tmp.iterdir():
            target = out / file.name
            if target.exists() and sha256(file) != sha256(target):
                raise ValueError(f"Refusing to replace {target}")
        for file in tmp.iterdir():
            if not (out / file.name).exists():
                file.replace(out / file.name)
    return count


def actor_hashes(path, labels, *, exact=False):
    if exact:
        with np.load(path, allow_pickle=False) as z:
            keys = {f"{label}.{i}" for label in labels for i in range(6)}
            if len(z.files) != len(keys) or set(z.files) != keys:
                raise ValueError("Unexpected actor archive")
    result = {}
    for label, params in zip(labels, load_members(path, labels), strict=True):
        buf = io.BytesIO()
        np.savez(buf, *params)
        result[label] = hashlib.sha256(buf.getvalue()).hexdigest()
    return result


def reference(root, cfg, source):
    """Read the original world runs from the public bundle or local checkpoints."""
    seeds = cfg["seeds"]
    epochs = set(load(root / "configs/imagination.json")["checkpoints"]) & set(
        cfg["tail"]["checkpoints"]
    )
    if source is None:
        old = root / "results/efficiency"
        info = load(old / "setup.json")
        train, updates = read(old / "train.csv"), read(old / "updates.csv")
        labels = [f"world-{s}-{ep:03d}" for s in seeds for ep in epochs]
        hashes = actor_hashes(old / "actors.npz", labels)
    result = {}
    for seed in seeds:
        run = f"world-{seed}"
        if source is None:
            result[seed] = (
                [r for r in train if r["run"] == run],
                [u for u in updates if u["run"] == run],
                info[run]["initial_sha256"],
                {str(ep): hashes[f"{run}-{ep:03d}"] for ep in epochs},
            )
        else:
            path = source / run
            result[seed] = (
                read(path / "train.csv"),
                read(path / "updates.csv"),
                sha256(path / "epoch-000.npz"),
                {str(ep): sha256(path / f"epoch-{ep:03d}.npz") for ep in epochs},
            )
    return result


def check_prefix(run, arm, cfg, rows, updates, spec, ref):
    old_rows, old_updates, initial, hashes = ref
    switch = cfg["tail"]["switch_after"]
    n = cfg["tail"]["checkpoints"][-1] if arm == "full" else switch
    # Collection and both fits precede the first modified policy update.
    stop = min(len(rows), (n + 1) * cfg["races_per_epoch"])
    if rows[:stop] != [dict(r, run=run) for r in old_rows[:stop]]:
        raise ValueError(f"Original training race mismatch in {run}")
    if spec["initial_sha256"] != initial or any(
        spec["epoch_sha256"][e] != h for e, h in hashes.items() if int(e) <= n
    ):
        raise ValueError(f"Original actor mismatch in {run}")
    ignored = {"run", "slot", "collect_s", "optimize_s", "total_s"}
    for ep, u in enumerate(updates[: n + 1], 1):
        if ep > n:
            ignored.update(("policy_loss", "entropy"))
        if len(old_updates) < ep or (
            {k: v for k, v in u.items() if k not in ignored}
            != {k: v for k, v in old_updates[ep - 1].items() if k not in ignored}
        ):
            raise ValueError(f"Original update mismatch in {run} epoch {ep}")


def check_counts(cfg, deck, offset, rows, updates):
    k, n = cfg["races_per_epoch"], cfg["tail"]["checkpoints"][-1]
    if len(rows) != k * n or len(updates) != n:
        raise ValueError("Incomplete trial logs")
    seconds = steps = decisions = 0
    for ep, u in enumerate(updates, 1):
        races = rows[(ep - 1) * k : ep * k]
        for r, (level, seed) in zip(races, deck[ep - 1][:k], strict=True):
            if (
                (int(r["epoch"]), int(r["difficulty"]), int(r["seed"]))
                != (ep, level, seed)
                or int(r["engine_seed"]) != race_seed(seed)
                or int(r["start"]) != 4
                or not 0 < int(r["decisions"]) <= int(r["steps"])
                or not np.isfinite(float(r["training_return"]))
                or int(r["win"]) != int(int(r["finished"]) and int(r["rank"]) == 1)
            ):
                raise ValueError("Invalid training race")
            steps += int(r["steps"])
            decisions += int(r["decisions"])
        collect, fit, elapsed = (
            float(u[f]) for f in ("collect_s", "optimize_s", "total_s")
        )
        seconds += collect + fit
        expected = (
            ep,
            ep * k,
            steps,
            decisions,
            (offset - ep + 1) % len(cfg["tail"]["variants"]),
            ep * cfg["model"]["actor_updates"],
        )
        if (
            tuple(
                int(u[f])
                for f in ("epoch", "races", "steps", "decisions", "slot", "updates")
            )
            != expected
            or not np.isfinite([collect, fit, elapsed]).all()
            or min(collect, fit) <= 0
            or abs(elapsed - seconds) > 1e-5
            or u["phase"] != "world"
            or u["bc_accuracy"] != ""
            or not 0 <= float(u["entropy"]) <= np.log(9) + 1e-5
            or not all(
                np.isfinite(float(u[f]))
                for f in ("policy_loss", "value_loss", *AUX[:-1])
            )
        ):
            raise ValueError("Invalid trial counters or diagnostics")


def verify(root, out, *, smoke=False, source=None):
    cfg, base = settings(root, smoke)
    specs = names(cfg)
    setup = load(out / "setup.json")
    data, stats = read(out / "train.csv"), read(out / "updates.csv")
    if (
        set(specs) != set(setup)
        or len({x["workers"] for x in setup.values()}) != 1
        or any(x["workers"] < 1 for x in setup.values())
        or any(r["run"] not in specs for r in data + stats)
    ):
        raise ValueError("Incomplete or mixed training runs")
    checkpoints = cfg["tail"]["checkpoints"]
    labels = [f"{run}-{ep:03d}" for run in specs for ep in checkpoints]
    hashes = actor_hashes(out / "actors.npz", labels, exact=True)
    refs = {} if smoke else reference(root, cfg, source)
    for i, seed in enumerate(cfg["seeds"]):
        deck = schedule(base, seed, "mixed")
        if smoke:
            full = f"full-{seed}"
            refs[seed] = (
                [r for r in data if r["run"] == full],
                [u for u in stats if u["run"] == full],
                setup[full]["initial_sha256"],
                setup[full]["epoch_sha256"],
            )
        for j, arm in enumerate(cfg["tail"]["variants"]):
            run = f"{arm}-{seed}"
            spec = setup[run]
            epochs = {str(ep): hashes[f"{run}-{ep:03d}"] for ep in checkpoints}
            if spec != metadata(
                cfg, base, arm, seed, spec["workers"], spec["initial_sha256"], epochs
            ):
                raise ValueError(f"Training metadata or checkpoint mismatch in {run}")
            rows = [r for r in data if r["run"] == run]
            updates = [u for u in stats if u["run"] == run]
            check_counts(cfg, deck, j - i, rows, updates)
            check_prefix(run, arm, cfg, rows, updates, spec, refs[seed])
        split = cfg["tail"]["switch_after"] + 1
        if len(
            {hashes[f"{a}-{seed}-{split:03d}"] for a in cfg["tail"]["variants"]}
        ) != len(cfg["tail"]["variants"]):
            raise ValueError("Experimental actors did not diverge")
    return len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("runs/tail"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--source", type=Path, help="Local original efficiency runs for comparison"
    )
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--verify", type=Path)
    stage.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.verify:
        print(
            "Verified training starts",
            verify(args.root, args.verify, source=args.source),
        )
    elif args.export:
        print(
            "Exported training starts",
            export(args.root, args.out, args.export, source=args.source),
        )
    else:
        if args.smoke:
            args.out = args.out.with_name(args.out.name + "-smoke")
        train(args)
        if args.smoke:
            print(
                "Verified smoke starts",
                export(args.root, args.out, args.out / "export", smoke=True),
            )


if __name__ == "__main__":
    main()

# Reproduce a race or rebuild the studies

Run commands from the repository root. Use a new path under `runs/` for each trial to keep the published results intact. The simulator and data files are installed separately.

## 1 · Environment

The reference platform is Linux x86-64 with CPython 3.11, Gymnasium 1.2.0, pystk2-gymnasium 0.10.1 and PySuperTuxKart2 0.7.4. The reported networks used the CPU build of PyTorch 2.7.1. Download [SuperTuxKart 1.5](https://supertuxkart.net/Download) and unpack the game data. Use the directory containing `data/` as the root. The Python binding runs its own simulator. Do not put game-bundled shared libraries on the system library path.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r configs/linux-cpu.lock
export SUPERTUXKART_DATADIR=/path/to/SuperTuxKart-1.5-linux-x86_64
test -f "$SUPERTUXKART_DATADIR/data/supertuxkart.1.5"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.smoke
```

A CPython 3.11 Conda environment works too. Install only `requirements-play.txt` to run the released policies, or `requirements.txt` for less tightly pinned development dependencies. The binary wheels need the ordinary system runtime libraries for STK. No display is required for headless simulation. The first call can take longer while Numba compiles coordinate transforms.

## 2 · Rebuild the evidence before retraining

```bash
python -m pytest -q
python -m scripts.verify --decode
python -m scripts.play --method deployed --seed 9000 --trace runs/first.csv
python -m scripts.play --method rule --seed 9000
python -m scripts.play --method ai --seed 9000
python -m scripts.play --method initial --seed 9000
```

The verifier reads the released raw results and checks selection, weight hashes, split assignments, paired tables, standard agent ZIPs and event timestamps. With `--decode`, FFmpeg and FFprobe also decode the MP4 files and inspect frame counts. The audit does not rerun thousands of races. It should be run without `python -O`.

The first headless primary test race uses engine seed 16076 and ends in fourth at 42.7480 s with one confirmed pass on the reference machine. The rendered retry finishes at 42.8047 s. Compare [the benchmark table](../results/races.csv) with [its rendered retry](../media/benchmark.json). Different timing, graphics and simulator builds can change the exact trajectory.

### Standard agent launcher

```bash
mkdir -p runs
pystk2 race agents/stk-racing-lab.zip --num-karts 4 --track lighthouse --laps 1 \
  --hide --max-paths 12 --max-steps 1500 --output runs/standard.json
python -m scripts.package_agent --out runs/rebuilt.zip
python -m scripts.package_agent --profile results/line/profile.json --out runs/line.zip
```

The ZIP contains a `pystk_actor.py` entry point, inference code and arrays. The external launcher chooses its own grid and seed. Its result is an interface check. For a matched fourth-place start use `scripts.play` or the benchmark harness.

## 3 · Double DQN

A small run checks replay and target updates. Each full study trains 12 runs, combining two observation variants, one- and five-decision returns and three initialization seeds. The shell launcher uses six processes at a time.

```bash
python -m scripts.train --seed 13 --decisions 4200 --out runs/smoke
bash scripts/train_all.sh runs/study
python -m scripts.freeze --root runs/study --dest runs/frozen
python -m scripts.evaluate --root runs/frozen --out runs/frozen/results/races.csv --workers 4
python -m scripts.analyze --root runs/frozen --input runs/frozen/results/races.csv --dest runs/frozen/results
python -m scripts.probe --root runs/frozen --out runs/frozen/results --workers 4
python -m scripts.initials --root runs/frozen --out runs/frozen/results --workers 4
python -m scripts.plots --root runs/frozen --dest runs/figures
```

To test the **released** models directly, use `python -m scripts.evaluate --out runs/recheck.csv --workers 4`. A partial benchmark can be used as a prefix with `--continue-from runs/partial.csv` and a separate new destination. The runner checks identities, repeats up to two overlapping rows and rejects any mismatch. The original protocol is in [protocol.md](protocol.md).

## 4 · Frozen-network line search

```bash
python -m scripts.fit_line --out runs/refit --workers 4
python -m scripts.line_study --source runs/refit --out runs/refit-eval --workers 4
python -m scripts.play --difficulty 2 --profile runs/refit-eval/profile.json --seed 9000
```

This fits a Lighthouse-specific correction to the [published model](../checkpoints/manifest.json). For newly trained weights supply the same `--root runs/frozen` to all three commands. Search scores use repeated resets for speed. Selection and tests run in fresh processes. See [line-study.md](line-study.md).

## 5 · Mixed and staged difficulty

```bash
python -m scripts.train_sprint --smoke --seeds 17 --orders mixed --workers 2 --out runs/sprint-smoke
python -m scripts.train_sprint --workers 6 --out runs/sprint
python -m scripts.sprint_eval --source runs/sprint --out runs/sprint-eval --stage screen
python -m scripts.sprint_eval --out runs/sprint-eval --stage qualify
python -m scripts.sprint_eval --out runs/sprint-eval --stage test
```

The complete experiment runs 55,296 training races before screening. For one run use `--algorithms ppo --orders staged --seeds 17` on the training command. A full qualification requires all twelve runs. With a partially trained set, `--stage screen --partial` evaluates only the available checkpoints. The normal screening command finishes the table and verifies the training schedule. The training program writes a local optimizer snapshot every eight batches. Explicitly adding `--resume` to the same training invocation resumes the last saved batch and rewrites only the unsaved log tail. These local snapshots are excluded from the repository. See [sprint-protocol.md](sprint-protocol.md).

## 6 · Render a film

For live graphics use a desktop with OpenGL and Tk. Recording uses the engine's offscreen renderer and FFmpeg with H.264 support. The overlays use Lato, DejaVu Sans Mono and Noto Sans CJK. Use `--window` to see the engine window or `--live` for the telemetry panel. The following commands use the released Double DQN weights.

```bash
python -m scripts.scout --out runs/camera.csv
python -m scripts.play --fps 30 --seed 12041 --method initial --record runs/initial.mp4
python -m scripts.play --fps 30 --seed 12041 --record runs/final.mp4
python -m scripts.play --fps 10 --seed 9000 --record runs/benchmark.mp4
python -m scripts.showcase --before runs/initial.mp4 --after runs/final.mp4 \
  --anchor runs/benchmark.mp4 --moment 36.15 --dest runs/films
python -m scripts.plots --dest runs/plots --trace media/full-race.csv
python -m scripts.replay --dest runs/replay.html
```

The actor chooses at 0.3 s intervals in both modes. The showcase uses three smaller integration steps for each 10 Hz steering command. The race clock starts after the grid countdown. Video time therefore differs from engine time. The player aligns telemetry by video frame and labels events with the race clock. The before/after panel compares the same seed and common video timeline. Both versions won that seed. Use the paired initialization study for the aggregate effect.

## 7 · What to inspect on a mismatch

- **Environment.** Check the game data root, version pins, kart class, number of path segments and `step_size`. Use a new process. Verify with `python -m scripts.smoke`.
- **Selection.** Compare deployment panel scores, seed maps and the SHA-256 values in the manifests. Re-training can choose different weights. Keep separate output roots for regenerated and released results.
- **Timing.** Re-run `python -m scripts.repeatability --out runs/reset.csv` to compare repeated resets with process isolation. The study makes no cross-platform bitwise determinism guarantee.
- **Media.** Use the [interactive replay](https://gavinqzhang.github.io/stk-racing-lab/?lang=en) without any game install. Its offline copy requires the relative `media/` files. All released footage is silent. [Credits](credits.md)

## 8 · Time the model-based and PPO runs

Use one worker pool for every arm. The first command trains in a separate directory with reduced batches and updates. The full comparison uses two simulation workers and one Torch thread on CPU. A machine under other load can have different wall times even when its weights agree.

```bash
python -m scripts.efficiency --workers 2 --smoke --out runs/efficiency-smoke
python -m scripts.efficiency --workers 2 --out runs/efficiency
python -m scripts.time_eval --workers 4 --out runs/efficiency-eval
python -m scripts.sprint_agent --timed --source runs/efficiency-eval --dest runs/agents
python -m scripts.play --method world --sprint-root runs/efficiency-eval --difficulty 2 --seed 9000
```

The [timing protocol](imagination.md) specifies each budget, what is counted, the gate, the repeat requirement and the independent test. The full run uses 18,432 training races across four arms. To resume your own saved run, add `--resume` to its training command with the same settings. Timing excludes interrupted batches that have to be discarded and recomputed. The evaluator accepts `--stage screen --partial` while training and `--stage screen` to freeze all selections. The separate `--stage test` verifies them before collecting the independent panel.

The timed methods are `ppo-short`, `clone`, `world` and `warm`. A particular tested actor is addressable as `--method timed/ppo-17-064` using its exact identifier from `frozen.json`. The same `--sprint-root` option can point at the larger Sprint study for `--method sprint`, `--method specialist`, or a named PPO or SAC finalist. For that study use the following commands after evaluation.

```bash
python -m scripts.sprint_analysis --out runs/sprint-eval --dest runs/sprint-eval
python -m scripts.sprint_agent --source runs/sprint-eval --dest runs/agents
python -m scripts.play --method specialist --difficulty 2 --sprint-root runs/sprint-eval --seed 9000
```

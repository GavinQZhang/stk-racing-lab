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

The verifier reads the released logs and checks model selection, weight hashes, engine-seed assignments, paired tables, all standard agent ZIPs and overtake timing against frame telemetry. It rebuilds each static page and reevaluates the world model on the archived branch states. The smaller `--base-only` option focuses on Double DQN and the original line experiment. With `--decode`, FFmpeg and FFprobe also decode the MP4 files and inspect frame counts. The audit does not rerun thousands of races. It should be run without `python -O`.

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

The complete experiment runs 55,296 training races. Screening can begin as soon as the first checkpoints are ready. For one run use `--algorithms ppo --orders staged --seeds 17` on the training command. A full qualification requires all twelve runs. With a partially trained set, `--stage screen --partial` evaluates only the available checkpoints. The normal screening command finishes the table and verifies the training schedule. The training program writes a local optimizer snapshot every eight batches. Keep the optimizer snapshots and both logs for a restart. A published NPZ contains only inference weights. Explicitly adding `--resume` to the same training invocation resumes the last saved batch and rewrites only the unsaved log tail. These local snapshots are excluded from the repository. See [sprint-protocol.md](sprint-protocol.md).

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
python -m scripts.known_actions --source runs/efficiency --out runs/efficiency-eval
python -m scripts.known_actions --verify --out runs/efficiency-eval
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

## 9 · Recreate the nine-way model probe

Use the winning world-only policy from the timed study. The full run reads the actor bundle and local final model snapshots, then recreates each intervention from a fresh last-place start. The smaller analysis command reads the exported NumPy dynamics and measured trajectories.

```bash
python -m scripts.branches --source runs/efficiency --bundle runs/efficiency-eval --out runs/branches
python -m scripts.branches --out runs/branches --analyze runs/branch-check
```

Each group has the same starting state and action prefix. Only full, boundary-free sets of nine are used. See the [intervention design](branches.md) for the return, error and uncertainty definitions.

## 10 · Browse offline and record new actors

Run `python -m scripts.preview` and open [the local player](http://127.0.0.1:8139/). This Python standard-library server binds to loopback and supports single byte ranges, so jumping to a late pass works before the entire MP4 is buffered. It serves the static players and their published assets. Stop it with Ctrl+C. You can also open `index.html` directly.

The HD film includes the instrument panel. The compact web stream retains all frames of the 1,280 × 720 viewport and the page shows the recorded controls alongside it. The 30 fps replay has nine video frames per tactical decision. Use the step buttons to inspect decisions and try the [late pass](https://gavinqzhang.github.io/stk-racing-lab/?t=35.44) with a race-clock timestamp. A seed alone is insufficient to re-create a rendered trajectory on different hardware.

```bash
python -m scripts.film --kind hard --dest runs/hard-camera
python -m scripts.film --kind world --dest runs/world-camera
python -m scripts.replay --all
python -m scripts.explorer
python -m scripts.lab
python -m scripts.choices
```

Scouting is separate from model selection. The hard film uses the preselected level-2 specialist. The world film uses the final world-only actor selected on the timed study's screening set. The scout ranks reserved recording seeds by wins, sustained passes, no rescues, later overtakes and close racing in a 30 Hz headless simulation. Re-render candidates with `scripts.play --fps 30 --difficulty 2 --method specialist` or `--method world`, specifying `--seed` and `--record`. Supply the resulting MP4 to the corresponding `scripts.film` command with `--recording` to create the HD and web versions and copy the matching sidecars. The rendered metrics come from the actual capture.

## 11 · Switch difficulty after learning a medium policy

The [transfer study](transfer.md) starts from the first saved PPO actor of each staged run. Train using those individual files under `runs/sprint`, or use the identically hashed tensors in the published Sprint bundle. The transfer experiment needs its source weights before it can start.

```bash
python -m scripts.train_transfer --smoke --source results/sprint --workers 1 --out runs/transfer-smoke
python -m scripts.train_transfer --source results/sprint --workers 6 --out runs/transfer
python -m scripts.transfer_eval --source runs/transfer --out runs/transfer-eval --workers 6
python -m scripts.sprint_agent --transfer --source runs/transfer-eval --dest runs/agents
python -m scripts.play --method adapt --sprint-root runs/transfer-eval --difficulty 2 --seed 9000
```

The five arms each train three times for 768 extra races. `--method transfer/tune-17-008` selects the eighth batch of level-2 PPO adaptation. The source actor is `transfer/source-17-000`. Use `scripts.explorer` to rebuild the static paired-race browser after installing the study outputs under `results/`.

For a transfer run started from your own fresh Sprint weights, pass the same path to both the trainer and the evaluator. A published source checkpoint and a new local run may differ.

```bash
python -m scripts.train_transfer --source runs/sprint --workers 6 --out runs/my-transfer
python -m scripts.transfer_eval --sprint runs/sprint --source runs/my-transfer --out runs/my-transfer-eval --workers 6
python -m scripts.transfer_eval --sprint runs/sprint --stage report --out runs/my-transfer-eval --dest runs/my-transfer-check
```

## 12 · Rebuild graphs, interventions and web pages

The following commands use the published tables and weights. Choose a separate directory for regenerated plots. Rebuilding the HTML from released media needs no display. The last recording command does require working OpenGL, the game files and FFmpeg.

```bash
python -m scripts.study_plots --root . --dest runs/figures
python -m scripts.transfer_plot --root . --dest runs/figures
python -m scripts.replay --all
python -m scripts.lab
python -m scripts.explorer
python -m scripts.choices
python -m scripts.choices --record runs/rendered-choices --cache runs/frame-cache
```

See [the recording protocol](choices.md) for matching conditions. The raw frame cache uses about 100 MB per attempt. The public site includes encoded video, numeric arrays and the identifiers of rejected prefixes. A graphics run can yield a different context or fail to match all nine attempts on a new system.

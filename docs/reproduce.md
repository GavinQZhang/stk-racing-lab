# Replay a race and verify the results

Run commands from the repository root. Use a new path under `runs/` for each trial to keep the published results intact. The simulator and data files are installed separately.

**Quick start.** Open `index.html` for the recorded lap, `compare.html` for paired races or `failure.html` for the [world-37 investigation](directions.md). Keep the adjacent files and directories together. You can view these pages without Python, game data or a network connection.

**Stop after section 2** to verify the release and drive one race. Sections 3–13 cover optional training, analysis and media production. Re-running the training protocols can require tens of thousands of starts. The [82-second film](../media/story.mp4) has [Chinese and English captions](recordings.md#captions).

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
python -m scripts.verify --release --decode
python -m scripts.rematch
python -m scripts.rematch --study efficiency
python -m scripts.check_agents
python -m scripts.play --method specialist --difficulty 2 --seed 31067
python -m scripts.play --method deployed --seed 9000 --trace runs/first.csv
python -m scripts.play --method rule --seed 9000
python -m scripts.play --method ai --seed 9000
python -m scripts.play --method initial --seed 9000
```

Use the pinned environment above, run Python without `-O` so assertions are active, and install FFmpeg and FFprobe for video checks. The verifier uses archived evidence offline. The separate `rematch` command starts two new headless races and compares them with the saved Double DQN and rule results.

| Verification command | Scope |
| --- | --- |
| `python -m scripts.verify --release --decode` | Recommended. Recompute all included studies, verify the selections, rebuild the competition packages and pages and decode every published film. Reports which studies are included. |
| `python -m scripts.verify --decode` | Core audit of Double DQN, the line search, world-37 diagnostics and four timed methods. |
| `python -m scripts.verify --base-only --decode` | Limit the audit to Double DQN, line search and the original players and video. |
| `python -m scripts.verify --complete --decode` | Extended research suite. Requires six whole-line runs and the full guarded-gradient panel. These two extended experiments are outside this release. |
| `python -m scripts.verify --replay-training` | Optional replay of Sector PPO optimization. Requires the sector training records and a compatible PyTorch CPU environment. Incompatible with `--base-only`. |

The timing comparison uses [frozen actor weights](../results/efficiency/frozen.json). The first command below runs the full-budget world-only driver at level 2. The second command compares the four downloadable policies with the fixed control on the first independent test seed.

```bash
python -m scripts.play --method world --difficulty 2 --seed 41053
python -m scripts.rematch --study efficiency --difficulty 2 --method world clone ppo warm sprint-rule
```

For the [world-37 diagnosis](directions.md), the default audit rechecks the stored gradient summaries. To also regenerate the model paths and sampled gradients from the reconstructed networks, run the following extra check.

```bash
python -m scripts.world_directions --verify --deep --source results/diagnostic-source \
  --forks results/world-forks --out results/world-directions
```

The first headless primary test race uses engine seed 16076 and ends in fourth at 42.7480 s with one confirmed pass on the reference machine. The rendered retry finishes at 42.8047 s. Compare [the benchmark table](../results/races.csv) with [its rendered retry](../media/benchmark.json). Different timing, graphics and simulator builds can change the exact trajectory.

### Standard agent launcher

Use `python -m scripts.check_agents` to check the competition ZIPs in the **same** conditions as their evaluation. This command rebuilds every recognized package before loading it and rejects byte mismatches. In fresh engine processes the official loader supplies the actions from each ZIP. The corresponding source policy must agree on every control tick. Each race must also match its first held-out row, including ordered pass events. The first two packages use level 1 for Double DQN and level 2 for its line variant.

```bash
mkdir -p runs
pystk2 race agents/stk-racing-lab.zip --num-karts 4 --track lighthouse --laps 1 \
  --hide --max-paths 12 --max-steps 1500 --error-handling raise --output runs/standard.json
pystk2 race agents/lighthouse.zip --num-karts 4 --track lighthouse --laps 1 \
  --hide --max-paths 12 --max-steps 1500 --error-handling raise --output runs/standard-line.json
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

## 5 · Browse offline and render a film

Run `python -m scripts.preview` and open [the local player](http://127.0.0.1:8139/). This Python standard-library server binds to loopback and supports single byte ranges, so jumping to a late pass works before the entire MP4 is buffered. It serves the static players and their published assets. Stop it with Ctrl+C. You can also open `index.html` directly.

The HD film includes the instrument panel. The compact web stream retains all frames of the 1,280 × 720 viewport and the page shows the recorded controls alongside it. The 30 fps replay has nine video frames per tactical decision. Use the step buttons to inspect decisions and try the [late pass](https://gavinqzhang.github.io/stk-racing-lab/?t=35.44) with a race-clock timestamp. A seed alone is insufficient to re-create a rendered trajectory on different hardware.

For live graphics use a desktop with OpenGL and Tk. Recording uses the engine's offscreen renderer and FFmpeg with H.264 support. The overlays use Lato, DejaVu Sans Mono and Noto Sans CJK. Use `--window` to see the engine window or `--live` for the telemetry panel. The following commands use the released Double DQN weights.

```bash
python -m scripts.scout --out runs/camera.csv
python -m scripts.play --fps 30 --seed 12041 --method initial --record runs/initial.mp4
python -m scripts.play --fps 30 --seed 12041 --record runs/final.mp4
python -m scripts.play --fps 10 --seed 9000 --record runs/benchmark.mp4
```

The [original cut](../scripts/showcase.py) assumes a completed initial lap and a trained win with three confirmed passes. Check your sidecar JSONs before using it. If a capture differs, keep its raw telemetry and video together as a separate result. Omitting `--moment` uses the last pass in the new take.

```bash
python -m scripts.showcase --before runs/initial.mp4 --after runs/final.mp4 \
  --anchor runs/benchmark.mp4 --dest runs/films
python -m scripts.plots --dest runs/plots-new --trace runs/films/full-race.csv
```

To reproduce the published chart and player without recording anything new, use the archived footage with its original event sequence. The replay title refers to the specific late comeback in that recording.

```bash
python -m scripts.plots --dest runs/plots --trace media/full-race.csv
python -m scripts.replay --video media/full-race.mp4 --poster media/cover.jpg --dest runs/replay.html
```

The actor chooses at 0.3 s intervals in both modes. The showcase uses three smaller integration steps for each 10 Hz steering command. The race clock starts after the grid countdown. Video time therefore differs from engine time. The player aligns telemetry by video frame and labels events with the race clock. The before/after panel compares the same seed and common video timeline. Both versions won that seed. Use the paired initialization study for the aggregate effect.

## 6 · What to inspect on a mismatch

- **Environment.** Check the game data root, version pins, kart class, number of path segments and `step_size`. Use a new process. Verify with `python -m scripts.smoke`.
- **Selection.** Compare deployment panel scores, seed maps and the SHA-256 values in the manifests. Re-training can choose different weights. Keep separate output roots for regenerated and released results.
- **Timing.** Re-run `python -m scripts.repeatability --out runs/reset.csv` to compare repeated resets with process isolation. The study makes no cross-platform bitwise determinism guarantee.
- **Media.** Use the [interactive replay](https://gavinqzhang.github.io/stk-racing-lab/?lang=en) without any game install. Its offline copy requires the relative `media/` files. All released footage is silent. [Credits](credits.md)

## 7 · Mixed and staged difficulty

The [Sprint results](sprint-protocol.md) are included. These commands train new actors. The initial smoke run uses a reduced configuration and cannot supply the benchmark weights.

```bash
python -m scripts.train_sprint --smoke --seeds 17 --orders mixed --workers 2 --out runs/sprint-smoke
python -m scripts.train_sprint --workers 6 --out runs/sprint
python -m scripts.sprint_eval --source runs/sprint --out runs/sprint-eval --stage screen
python -m scripts.sprint_eval --out runs/sprint-eval --stage qualify
python -m scripts.sprint_eval --out runs/sprint-eval --stage test
```

The complete experiment runs 55,296 training races. Screening can begin as soon as the first checkpoints are ready. For one run use `--algorithms ppo --orders staged --seeds 17` on the training command. A full qualification requires all twelve runs. With a partially trained set, `--stage screen --partial` evaluates only the available checkpoints. The normal screening command finishes the table and verifies the training schedule. The training program writes a local optimizer snapshot every eight batches. Keep the optimizer snapshots and both logs for a restart. A published NPZ contains only inference weights. Explicitly adding `--resume` to the same training invocation resumes the last saved batch and rewrites only the unsaved log tail. These local snapshots are excluded from the repository. See [sprint-protocol.md](sprint-protocol.md).

After all Sprint evaluations, package and try the qualified drivers. The `--sprint-root` path selects your own evaluation directory. Choose `--method sprint`, `--method specialist` or a named finalist.

```bash
python -m scripts.sprint_analysis --out runs/sprint-eval --dest runs/sprint-eval
python -m scripts.sprint_agent --source runs/sprint-eval --dest runs/agents
python -m scripts.play --method specialist --difficulty 2 --sprint-root runs/sprint-eval --seed 9000
```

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

The timed methods are `ppo-short`, `clone`, `world` and `warm`. A particular tested actor is addressable as `--method timed/ppo-17-064` using its exact identifier from `frozen.json`.

## 9 · Recreate the nine-way model probe

Complete the timing experiment in section 8 first. Use its screen-selected world-only policy. This four-decision probe differs from the [one-decision forks](directions.md) included in the release. The full run reads the actor bundle and local final model snapshots, then recreates each intervention from a fresh last-place start. The smaller analysis command reads the exported NumPy dynamics and measured trajectories.

```bash
python -m scripts.branches --source runs/efficiency --bundle runs/efficiency-eval --out runs/branches
python -m scripts.branches --bundle runs/efficiency-eval --out runs/branches --analyze runs/branch-check
```

Each group has the same starting state and action prefix. Only full, boundary-free sets of nine are used. See the [intervention design](branches.md) for the return, error and uncertainty definitions.

## 10 · Record new actors

The scouting commands read the validated policies under `results/sprint/`, `results/efficiency/` and `results/sectors/`. To try a fresh training run, prepare a separate build directory with the equivalent evaluation folders under `results/` and pass it with `--root`. Keep optimizer snapshots private.

```bash
python -m scripts.film --kind hard --dest runs/hard-camera
python -m scripts.film --kind world --dest runs/world-camera
python -m scripts.film --kind sectors --dest runs/sectors-camera
```

Scouting is separate from model selection. The hard film uses the preselected level-2 specialist. The world film uses the final world-only actor selected on the timed study's screening set. The sector film uses the context-aware PPO driver. The scout ranks reserved recording seeds by wins, sustained passes, no rescues, later overtakes and close racing in a 30 Hz headless simulation. Re-render candidates with `scripts.play --fps 30 --difficulty 2 --method specialist`, `--method world` or `--method sectors`, specifying `--seed` and `--record`. For a custom model also pass the matching evaluation directory as `--sprint-root`. Supply the resulting MP4 to the corresponding `scripts.film` command with `--recording` to create the HD and web versions and copy the matching sidecars. Follow the [take ledger instructions](recordings.md) to keep all attempts in order and separate from scouting.

## 11 · Switch difficulty after learning a medium policy

The [transfer study](transfer.md) starts from the first saved PPO actor of each staged run. Complete the Sprint training in section 7 first. Pass the same source path to both the trainer and the evaluator to ensure the source actors agree.

```bash
python -m scripts.train_transfer --smoke --source runs/sprint --workers 1 --out runs/transfer-smoke
python -m scripts.train_transfer --source runs/sprint --workers 6 --out runs/transfer
python -m scripts.transfer_eval --sprint runs/sprint --source runs/transfer --out runs/transfer-eval --workers 6
python -m scripts.sprint_agent --transfer --source runs/transfer-eval --dest runs/agents
python -m scripts.play --method adapt --sprint-root runs/transfer-eval --difficulty 2 --seed 9000
```

The five arms each train three times for 768 extra races. `--method transfer/tune-17-008` selects the eighth batch of level-2 PPO adaptation. The source actor is `transfer/source-17-000`. Use `scripts.explorer` to rebuild the static paired-race browser after installing the study outputs under `results/`.

To recheck the derived tables after evaluation, use the same source directory.

```bash
python -m scripts.transfer_eval --sprint runs/sprint --stage report --out runs/transfer-eval --dest runs/transfer-check
```

## 12 · Rebuild the figures and interactive pages

Offline verification rebuilds the selected pages in a temporary directory and compares the bytes with the originals. You can also rebuild the figures into a new folder. These commands read the tables stored in the checkout.

```bash
python -m scripts.study_plots --root . --dest runs/figures
python -m scripts.transfer_plot --root . --dest runs/figures
python -m scripts.sector_plot --dest runs/figures
python -m scripts.mechanism_plot --dest runs/figures
python -m scripts.held_plot --dest runs/figures/horizon.png
```

The HTML files link to nearby files using relative paths. In a **separate, disposable copy** of the complete project, rebuild the nine pages in place with the shipped tables, clips and templates. The archive itself can be extracted twice. No optimizer files or new recordings are needed.

```bash
python -m scripts.replay --all
python -m scripts.explorer
python -m scripts.lab
python -m scripts.choices
python -m scripts.sector_page
python -m scripts.challenge
python -m scripts.failure_page
python -m scripts.preview
```

To reconstruct the longer edit from the original HD films and comparison grid, run the following command. It uses the frame IDs and event times in the public release. See the [recording ledger](recordings.md) for the two shorter edits and the preview loop.

```bash
python -m scripts.story --dest runs/film/story.mp4 --edl runs/film/story.json --scene-id fork-traffic
```

### Collect new split screens

This separate experiment needs OpenGL, FFmpeg and the [scene list](../configs/choices.json). Each entry specifies a unique ID, bilingual titles, a reserved camera seed and a starting decision. Use a separate destination.

```bash
python -m scripts.choices --record runs/rendered-choices --cache runs/frame-cache
```

Allow roughly 100 MB of cache per attempt. A new graphics run can change the trajectory or fail to match all nine takes. Retain the failed attempts when evaluating how often alignment succeeds. The [recording protocol](choices.md) documents the 22 recorded prefixes from an excluded fourth scene in the original campaign. The command above rebuilds the three included scenes. It cannot reconstruct the historical rejection log. Keep those new runs separate from the archived `excluded.json`, take hashes, edit lists and captions.

## 13 · Follow a research question

The additional research protocols in this section use the same engine and steering controls. New runs require extra simulator starts. Output paths for independent runs are under `runs/`.

| Question | Procedure |
| --- | --- |
| Which actual controls differ and do early leads survive? | [Matched continuations](horizon.md) use the published `world-37-064` and check the exact saved state and reward histories. |
| Does changing the value term alter the next policy? | [Tail experiment](tail.md) uses the original training prefixes. |
| Can real rewards correct a model update? | The [paired update comparison](guarded.md) is a protocol for a separate training run. |
| Does traffic context matter at a corner? | [Sector PPO](sectors.md) and the [6,561 possible plans](challenge.md) share the same steering profiles. |
| Can the driver find the line on its own? | The [single-run probe](line-probe.md) and larger [six-run protocol](free-line.md) separate whole-lap optimization from choosing among hand-designed options. |
| Which download should race on hard? | The [common 1,000-seed panel](cup.md) uses twelve registered packages. |

To package new drivers after their respective evaluations, keep the qualified tables and all weights together.

```bash
python -m scripts.sector_agent --source runs/sectors-eval --dest runs/agents
python -m scripts.free_agent --source runs/free-eval --dest runs/agents
```

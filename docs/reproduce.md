# Replay a race and verify the results

For the **recommended level 2 driver**, use `python -m scripts.play --method cup --seed 70310` after setup. The [Lighthouse Cup](cup.md) selects one of twelve downloadable ZIPs on 256 qualification draws. The separate 1,000-draw test compares all entrants and three controls. The recommendation stays fixed even if another entry scores higher on that test.

| Goal | Start here |
| --- | --- |
| Watch without installing anything | Open [the 42-second feature](../media/podium.mp4), [the 82-second project film](../media/story.mp4) or `index.html` from an extracted checkout. Keep `media/` alongside the pages. The feature has bilingual text on screen. [Switchable captions](recordings.md#captions) accompany the longer film. |
| Inspect a result | Open `compare.html` to compare entrants on identical draws. Open `challenge.html` to [choose eight tactics](challenge.md) on one recorded draw. |
| Run the selected driver | [Set up Python](#setup), then [drive one race](#drive-one-race). |
| Audit the release without starting the simulator | Use [the archive checks](#archive-checks). |
| Run the downloaded ZIP through the engine | Use [the Cup rematch](#engine-checks). |
| Repeat a study | See [training and fresh evaluations](#training-and-fresh-evaluations) and [media production](#media-production). |

## Setup

Use a full checkout or extract the source archive. Run Bash commands from its root. A single competition ZIP contains the actor and weights for the standard launcher. The Cup commands also read `results/cup/`, the registered packages and their source data.

The reference environment is Linux x86-64 with CPython 3.11 and CPU PyTorch 2.7.1. The [lock file](../configs/linux-cpu.lock) pins the engine, Gymnasium wrapper, numerical stack, tests and plotting dependencies. Use Python with assertions enabled throughout.

### Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r configs/linux-cpu.lock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
```

For inference alone, `python -m pip install -r requirements-play.txt` is a smaller alternative to installing the lock file. Use the pinned environment for tests, optimizer replay, the untrained Double DQN initialization and model training. Install `ffmpeg` and `ffprobe` for video checks. Rendering has [additional requirements](#media-production).

### Game data for new races

Download and unpack [SuperTuxKart 1.5](https://supertuxkart.net/Download). Set the path below to the directory **containing** `data/`. The Python binding supplies its own engine. Leave the desktop game's bundled libraries off the system library path.

```bash
export SUPERTUXKART_DATADIR="${SUPERTUXKART_DATADIR:-$PWD/../SuperTuxKart-1.5-linux-x86_64}"
test -f "$SUPERTUXKART_DATADIR/data/supertuxkart.1.5"
python -m scripts.smoke
```

The smoke test checks the four-kart grid, action space and steering response. Headless races need no display. The first run may compile coordinate transforms. In a new shell, reactivate the environment and repeat the exports.

## Drive one race

```bash
python -m scripts.play --method cup --seed 70310
```

This runs the source policy from fourth place against three native drivers on Lighthouse. The [launcher](../scripts/play.py) checks the qualification scores, file hashes and registered ZIP before choosing the policy. `cup` enforces level 2. The result reports the resolved actor name, start, finish, rank and confirmed passes. A wrapper seed selects a 16-bit engine identity. Difficulty affects both the opposition and kart physics.

For the same starting draw, save the driver's controls or compare against Safe, the fixed Sprint tactic and native AI. Safe shares the sector driver's underlying steering profiles. The Sprint rule shares the Sprint controller.

```bash
python -m scripts.play --method cup --seed 70310 --trace runs/cup.csv
python -m scripts.play --method sector-rule --difficulty 2 --seed 70310
python -m scripts.play --method sprint-rule --difficulty 2 --seed 70310
python -m scripts.play --method ai --difficulty 2 --seed 70310
```

The [Sprint specialist](sprint-protocol.md) in `hard.html` and the [world-model driver](imagination.md) in `world.html` came from separate studies. Use `--method specialist --difficulty 2` and `--method world --difficulty 2` to run them. Except for `cup` and `line-probe`, `scripts.play` defaults to level 1.

## Archive checks

From an unmodified checkout of the Cup release, `sha256sum --quiet -c SHA256SUMS` checks every shipped file except the checksum list itself. Do this before regenerating any files. It catches missing study directories as well as individual byte changes. The checks below independently reconstruct the reported results.

These commands use the published files without starting races. Choose one command. The first checks the published studies and footage. The second runs that same audit and also replays Sector PPO updates from the recorded transitions.

```bash
python -m scripts.verify --release --decode
python -m scripts.verify --release --decode --replay-training
```

| Scope or option | What it verifies |
| --- | --- |
| `--base-only` | Double DQN selection, initialization and ablation tables, line search, the two original agent archives, core pages and recordings. |
| No scope flag | Adds the bundled timing study, intervention branches, held-action continuations, world-37 diagnostics and related media. |
| `--release` | Also requires Sprint, tail, the hard race and the project film. Checks the published extensions, page and ZIP inventories, actor selections, table rebuilds, seed separation and recording ledgers. |
| `--decode` | Decodes every selected MP4 with FFmpeg and checks stream metadata and frame counts. Omit it to skip decoding. |
| `--replay-training` | Replays **only Sector PPO** optimization from logged transitions and checks the checkpoint bytes. Requires a compatible CPU and PyTorch stack. Incompatible with `--base-only`. |

Check the verifier's printed study list as well as its final status. It [discovers extensions](../scripts/audit_release.py) from the checkout. The Cup edition includes `transfer`, `sectors`, `challenge`, `turn`, `bend`, `line-probe` and `cup`. A pass on an earlier subset covers only the listed studies. The separate `--complete` scope requires the unshipped [six-run whole-line experiment](free-line.md) and [guarded update comparison](guarded.md). Use `--release` for Cup evidence. Those two larger designs remain protocols.

To isolate a particular check, run any of the following. Gradient reconstruction is an extra calculation beyond the default audit of the stored summaries.

```bash
python -m scripts.cup --verify
python -m scripts.turn_probe --out results/turn --verify
python -m scripts.line_probe --verify
python -m scripts.challenge --verify results/challenge
python -m scripts.train_tail --verify results/tail
python -m scripts.tail_analysis --out results/tail --verify
python -m scripts.world_directions --verify --deep --source results/diagnostic-source \
  --forks results/world-forks --out results/world-directions
```

## Engine checks

These commands require the game data. The test suite includes simulator tests. The [Cup rematch](../scripts/cup_rematch.py) first checks the stored draw and qualification records. It then races the **actual recommended ZIP** and Safe in fresh processes, comparing their results with the test rows. The default is the first Cup test draw.

```bash
python -m scripts.cup_rematch --seed 70310
python -m scripts.check_agents
python -m pytest -q
```

`scripts.check_agents` rebuilds every registered ZIP present in `agents/` and rejects a byte mismatch before loading it. It checks each ZIP's commands against the source driver on every control tick, then compares the complete race with the first held-out row of that driver's own study. Expect 12 packages in the Cup edition, representing 11 distinct policies because the two staged PPO downloads are identical. Its `--complete` option also requires the separate whole-line ZIP.

To repeat selected source-policy comparisons, use the first test seed of each study.

```bash
python -m scripts.rematch
python -m scripts.rematch --study sprint --difficulty 2 --method 2 sprint-rule
python -m scripts.rematch --study efficiency --difficulty 2 --method world clone ppo warm sprint-rule
python -m scripts.rematch --study transfer --difficulty 2
python -m scripts.rematch --study sectors --method context static safe
python -m scripts.challenge --rematch results/challenge
```

To identify and run the recommended download with the standalone Gymnasium launcher, use the filename in `results/cup/frozen.json`. This checks the standard `pystk_actor.py` interface. The standalone launcher controls the grid and seed, so use `cup_rematch` for the matched test.

```bash
driver=$(python -c 'import json; print(json.load(open("results/cup/frozen.json"))["winner"])')
printf 'Cup download: agents/%s\n' "$driver"
pystk2 race "agents/$driver" --num-karts 4 --track lighthouse --laps 1 \
  --hide --max-paths 12 --max-steps 1500 --error-handling raise --output runs/standard.json
```

### Investigating a difference

- Compare the wrapper seed, engine seed, difficulty and starting position. Check the [race setup](../src/race.py) for the fixed grid, 12 path segments and 0.1 s control interval.
- Start each comparison in a fresh process. `python -m scripts.repeatability --out runs/reset.csv` illustrates why repeated resets can differ.
- Compare headless results with headless rows. The first Double DQN test draw, wrapper seed 9000, finished fourth at 42.7480 s in [the table](../results/races.csv) and at 42.8047 s in [the rendered retry](../media/benchmark.json). Graphics, integration steps and simulator builds can change the outcome.
- Keep a changed training run or capture in its own folder. A new checkpoint, selection or trajectory needs its own results and timestamps.

## Training and fresh evaluations

Everything below is optional for running the published actors. Use a new destination under `runs/` for each attempt. Keep source checkpoints, evaluation tables and exported ZIPs separate from the release. A weights-only NPZ is sufficient for inference. Resuming a trainer requires its own local progress files.

| Study | Inputs for a fresh run |
| --- | --- |
| [Double DQN](protocol.md) and [line search](line-study.md) | The line search can use the published Double DQN or a newly frozen one. |
| [Sprint](sprint-protocol.md) and [transfer](transfer.md) | Transfer can start directly from the three released staged PPO checkpoints. |
| [Timed comparison](imagination.md) and [tail experiment](tail.md) | The final-model branch run needs local training snapshots. Tail can check its shared prefix against the released timed records. |
| [Sector PPO](sectors.md), [turn diagnostic](../scripts/turn_probe.py) and [challenge](challenge.md) | Start with the released steering profiles. The turn diagnostic additionally uses the frozen Double DQN, Sprint and sector studies. |
| [Whole-line probe](line-probe.md) | One registered objective, initialization 17 and final batch 128. No dependence on a completed six-run search. |
| [Cup](cup.md) | All registered ZIPs, weights and study records in the checkout. No local optimizer state. |

### Double DQN and line search

The small smoke run is independent of the full study. The full launcher trains 12 models in groups of six, varying rival observations, return horizon and initialization. Freeze the deployment choice before evaluation.

```bash
python -m scripts.train --seed 13 --decisions 4200 --out runs/ddqn-smoke
bash scripts/train_all.sh runs/study
python -m scripts.freeze --root runs/study --dest runs/frozen
python -m scripts.evaluate --root runs/frozen --out runs/frozen/results/races.csv --workers 4
python -m scripts.analyze --root runs/frozen --input runs/frozen/results/races.csv --dest runs/frozen/results
python -m scripts.probe --root runs/frozen --out runs/frozen/results --workers 4
python -m scripts.initials --root runs/frozen --out runs/frozen/results --workers 4
python -m scripts.package_agent --root runs/frozen --out runs/agents/stk-racing-lab.zip
```

To race the released Double DQN panel directly, run `python -m scripts.evaluate --out runs/recheck.csv --workers 4`. For the line search below, the default is the [published model](../checkpoints/manifest.json). To use the new one, add `--root runs/frozen` to all four commands.

```bash
python -m scripts.fit_line --out runs/refit --workers 4
python -m scripts.line_study --source runs/refit --out runs/refit-eval --workers 4
python -m scripts.play --difficulty 2 --profile runs/refit-eval/profile.json --seed 9000
python -m scripts.package_agent --profile runs/refit-eval/profile.json --out runs/agents/lighthouse.zip
```

### Sprint

The full experiment uses 55,296 training starts. The smoke run has a reduced schedule. Screening, qualification and testing all use separate draws. The final analysis reconstructs the choices before computing scores.

```bash
python -m scripts.train_sprint --smoke --seeds 17 --orders mixed --workers 2 --out runs/sprint-smoke
python -m scripts.train_sprint --workers 6 --out runs/sprint
python -m scripts.sprint_eval --source runs/sprint --out runs/sprint-eval --stage screen
python -m scripts.sprint_eval --out runs/sprint-eval --stage qualify
python -m scripts.sprint_eval --out runs/sprint-eval --stage test
python -m scripts.sprint_analysis --out runs/sprint-eval --dest runs/sprint-eval
python -m scripts.sprint_agent --source runs/sprint-eval --dest runs/agents
python -m scripts.play --method specialist --difficulty 2 --sprint-root runs/sprint-eval --seed 31067
```

To inspect a single training run, add `--algorithms ppo --orders staged --seeds 17` and choose a different output directory. Qualification requires all twelve full runs. The trainer saves local optimizer state every eight batches. `--resume` on the original training command recovers the last saved batch and rewrites the unsaved log tail.

### Transfer from level 1 to level 2

Use the released [Sprint actors](../results/sprint/actors.npz). Each staged PPO source has seen 768 level 1 races at batch 32. Five arms each receive 768 additional starts per initialization. Keep the same Sprint input for training and evaluation. To use your own Sprint runs, replace `results/sprint` below with `runs/sprint` throughout.

```bash
python -m scripts.train_transfer --smoke --source results/sprint --workers 1 --out runs/transfer-smoke
python -m scripts.train_transfer --source results/sprint --workers 6 --out runs/transfer
python -m scripts.transfer_eval --sprint results/sprint --source runs/transfer --out runs/transfer-eval --workers 6
python -m scripts.transfer_eval --sprint results/sprint --stage report --out runs/transfer-eval --dest runs/transfer-check
python -m scripts.sprint_agent --transfer --source runs/transfer-eval --dest runs/agents
python -m scripts.play --method adapt --sprint-root runs/transfer-eval --difficulty 2 --seed 55039
```

### Timed runs and the world-model diagnosis

Use a common pool of two simulation workers and one Torch thread for the four timed arms. The full training comparison has 18,432 starts. The training timer includes collection, optimization and the cloning arm's demonstrations. It excludes earlier training of the Double DQN teacher. System load and CPU differences affect wall times. [The timing protocol](imagination.md) gives the exact accounting, threshold and repeated-check rule.

```bash
python -m scripts.efficiency --workers 2 --smoke --out runs/efficiency-smoke
python -m scripts.efficiency --workers 2 --out runs/efficiency
python -m scripts.time_eval --source runs/efficiency --workers 4 --out runs/efficiency-eval
python -m scripts.known_actions --source runs/efficiency --out runs/efficiency-eval
python -m scripts.known_actions --verify --out runs/efficiency-eval
python -m scripts.sprint_agent --timed --source runs/efficiency-eval --dest runs/agents
python -m scripts.play --method world --sprint-root runs/efficiency-eval --difficulty 2 --seed 41053
```

To recompute [the nine-action forecasts](branches.md) from archived weights and measured branches, use the first command alone. For fresh interventions, the second command needs the local timed trainer snapshots and selected bundle above.

```bash
python -m scripts.branches --out results/branches --analyze runs/branch-check
python -m scripts.branches --source runs/efficiency --bundle runs/efficiency-eval --out runs/branches
```

Three related studies use different evidence. The [world-37 investigation](directions.md) examines a selected regression, including single-decision interventions. The [continuation study](horizon.md) tracks what happens after holding an action for four decisions. The [tail experiment](tail.md#verify-or-rerun) changes one training coefficient and tests the prespecified batch-8 contrast on new draws. Each page includes its own commands.

### Sector PPO and the fourth gate

The steering profiles in `results/solo.npz` and the exploratory gate sweep predate PPO training. The first two commands inspect those inputs. Add `--replay runs/sector-dev.csv` to the sweep to rerun all 544 exploratory starts. Keep the released Sprint bundle available for the sector comparison.

```bash
python -m scripts.solo_test results/solo.npz
python -m scripts.sector_sweep
python -m scripts.train_sectors --smoke --workers 2
python -m scripts.train_sectors --workers 6
python -m scripts.train_sectors --export runs/sectors-eval
python -m scripts.train_sectors --verify runs/sectors-eval
python -m scripts.sector_eval --out runs/sectors-eval --workers 6
python -m scripts.sector_analysis --out runs/sectors-eval
python -m scripts.sector_agent --source runs/sectors-eval --dest runs/agents
```

The [turn diagnostic](../scripts/turn_probe.py) below reads **published** weights and reuses the sector test panel. It compares Double DQN, a Sprint PPO entry and the context policy with two interventions that suppress or force the late-turn option at 300 m. This tests changing an available choice. The separate [single-run line probe](line-probe.md) searches for corrections around the whole lap and compares its final profile to Safe and to a local reset.

```bash
python -m scripts.turn_probe --out runs/turn --workers 6
python -m scripts.turn_probe --out runs/turn --verify
python -m scripts.line_probe --train --source runs/line-probe --out runs/line-probe-eval --workers 6
python -m scripts.line_probe --out runs/line-probe-eval --workers 6
python -m scripts.line_probe --out runs/line-probe-eval --verify
python -m scripts.play --method line-probe --sprint-root runs/line-probe-eval --seed 63217
```

To isolate the [manual late turn](free-line.md), compare `00020000` against Safe's `00000000` with all seven other gates fixed. Both use the same 1,000 sector test draws, so this provides no independent panel. The first command checks `results/bend/`. The second reruns the manual plan in `runs/bend/` against the saved Safe rows.

```bash
python -m scripts.bend --verify
python -m scripts.bend --workers 3
```

For a new [challenge tree](challenge.md), the collector races all 6,561 fixed plans from one starting draw. The verifier checks the shared prefixes and reconstructed histories. The rematch runs the selected sector policy on that draw.

```bash
python -m scripts.challenge --collect runs/challenge-eval --cache runs/plan-races --workers 6
python -m scripts.challenge --verify runs/challenge-eval
python -m scripts.challenge --rematch runs/challenge-eval
```

### Cup qualification and testing

Run these commands on the released package set. The small smoke panel exercises the interfaces on familiar seeds and contributes no Cup scores. The full run uses 3,072 qualification starts and 15,000 tests. The collector accepts a complete, ordered prefix when continuing a run.

```bash
python -m scripts.cup --smoke --out runs/cup-smoke --workers 2
python -m scripts.cup --smoke --out runs/cup-smoke --verify
python -m scripts.cup --out runs/cup --stage qualify --workers 6
python -m scripts.cup --out runs/cup --workers 6
python -m scripts.cup --out runs/cup --verify
python -m scripts.cup_rematch --out runs/cup --seed 70310
```

New ZIPs exported under `runs/agents/` stay separate. To register a different study set, use a separate checkout with matching packages, source weights and study tables. Never combine a retrained driver with the archived qualification lock.

## Media production

### View or rebuild the site

Open the extracted HTML files directly or run `python -m scripts.preview` and visit [the local player](http://127.0.0.1:8139/). The server binds to loopback, supports seeking and serves only the published pages and asset types. Stop it with Ctrl+C.

The release verifier regenerates pages in temporary storage and compares their bytes to the checkout. For manual editing, run these commands in a **separate copy**. They replace the generated HTML files there. The pages use the nearby `results/`, `media/` and `agents/` folders. Build `sectors.html` only when the sector film and its sidecars are present.

```bash
python -m scripts.replay --all
python -m scripts.explorer
python -m scripts.lab
python -m scripts.choices
python -m scripts.sector_page
python -m scripts.challenge
python -m scripts.failure_page
```

`scripts.explorer` builds `compare.html` from the saved test tables. `scripts.challenge` builds `challenge.html` from the archived tree and the qualified context actor. Neither command launches a race.

### Figures and edited films

Rebuild figures into a fresh directory from the published data. The regression-only flag keeps the world-37 plot independent of the unpublished guarded panel.

```bash
python -m scripts.plots --dest runs/figures --trace media/full-race.csv
python -m scripts.study_plots --dest runs/figures
python -m scripts.transfer_plot --dest runs/figures
python -m scripts.sector_plot --dest runs/figures
python -m scripts.line_probe_plot --dest runs/figures
python -m scripts.cup_plot --dest runs/figures
python -m scripts.mechanism_plot --regression-only --dest runs/figures
python -m scripts.held_plot --dest runs/figures/horizon.png
```

The 42-second feature uses the shipped HD sector race. The 82-second edit uses the earlier HD races and the comparison grid. Install FFmpeg with H.264 support, FFprobe, Lato, DejaVu Sans Mono and Noto Sans CJK. These commands create separate outputs. The caption builder reads the published edit lists. [Recording notes](recordings.md) cover the short films, shot boundaries and take selection. [Credits](credits.md) list artwork and software sources.

```bash
python -m scripts.podium --verify
python -m scripts.podium --dest runs/film/podium.mp4
python -m scripts.podium --frame 983 --dest runs/film/podium.jpg
python -m scripts.podium --verify --dest runs/film/podium.mp4
python -m scripts.story --dest runs/film/story.mp4 --edl runs/film/story.json --scene-id fork-traffic
python -m scripts.captions --dest runs/captions
```

### New recordings

The renderer needs OpenGL. `--window` shows the game window and `--live` uses Tk for the instrument panel. A 30 fps recording uses three simulator steps per 10 Hz steering command. Engine time begins after the grid countdown. Use the matched CSV and JSON produced with each MP4 for rank changes and interpolated finish times.

```bash
python -m scripts.play --method cup --seed 70310 --fps 30 --record runs/film/cup.mp4
python -m scripts.film --kind hard --dest runs/hard-camera
python -m scripts.film --kind world --dest runs/world-camera
python -m scripts.film --kind sectors --dest runs/sectors-camera
```

The first command records a new run on a test seed. The other commands scout separate reserved camera pools. To record a scout candidate, use `scripts.play` with `--fps 30 --difficulty 2`, the chosen `--seed` and `--record` path, and `--method specialist`, `--method world` or `--method sectors`. Repeat its `scripts.film` command with `--recording` pointing at the new MP4. Preserve every attempt's three files. A scout, a rendered preview and a recorded take can differ even with identical seeds.

For the original Double DQN comparison, collect the three clips before editing. The editor expects a completed initial lap and a trained win with three confirmed passes. Check the new sidecars before applying the edit.

```bash
python -m scripts.play --fps 30 --seed 12041 --method initial --record runs/initial.mp4
python -m scripts.play --fps 30 --seed 12041 --record runs/final.mp4
python -m scripts.play --fps 10 --seed 9000 --record runs/benchmark.mp4
python -m scripts.showcase --before runs/initial.mp4 --after runs/final.mp4 \
  --anchor runs/benchmark.mp4 --dest runs/films
```

To record the three published [split-screen scenarios](choices.md), use `python -m scripts.choices --record runs/rendered-choices --cache runs/frame-cache`. Allow roughly 100 MB of cache per attempt. Prefix alignment can fail. Keep fresh attempts separate from the historical exclusion log and captions.

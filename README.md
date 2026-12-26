# STK Racing Lab

[**Watch the interactive race**](https://gavinqzhang.github.io/stk-racing-lab/?lang=en) · [Compare paired races](https://gavinqzhang.github.io/stk-racing-lab/compare.html?lang=en) · [70-second film](https://gavinqzhang.github.io/stk-racing-lab/media/showcase.mp4) · [中文介绍](README.zh-CN.md) · [Reproduction guide](docs/reproduce.md)

**Fourth on the grid. Three native AI rivals. One lap of Lighthouse.** A learned driver picks a line and pace every 0.3 seconds. A geometric controller handles steering, drift and nitro. The policy runs on structured observations from SuperTuxKart 1.5. The chase camera is for the audience.

[![Tux retakes the lead with 1.66 seconds to go. Click to open the synchronized replay.](media/pass.gif)](https://gavinqzhang.github.io/stk-racing-lab/?lang=en)

> At 35.44 seconds, the driver retakes first with 1.66 seconds left. The replay lets you jump to each pass, inspect the nine action values and scrub through the gap to each opponent. This race was selected for its close finish from a separate [48-seed camera pool](results/camera.csv).

[Full lap](https://gavinqzhang.github.io/stk-racing-lab/media/full-race.mp4) · [A fourth-place finish](https://gavinqzhang.github.io/stk-racing-lab/media/benchmark.mp4) · [Frame data](media/full-race.csv) · [Download the Double DQN agent](https://gavinqzhang.github.io/stk-racing-lab/agents/stk-racing-lab.zip)

## Does learning help?

The frozen Double DQN finished **30/30** level-1 races, passed at least one rival in **30/30** and won **18/30**. When the engine controlled the fourth kart it won **6/30**. A tuned rule on the same steering controller also won 18. The strongest comparison is the one that keeps the steering code fixed.

| Fourth kart, same 30 seeds | Wins | Mean rank ↓ | Passes per lap ↑ | Time ↓ |
| --- | ---: | ---: | ---: | ---: |
| **Double DQN** | **18** | **1.80** | **2.67** | **39.75 s** |
| Tuned rule | 18 | 1.83 | 2.50 | 39.92 s |
| Native AI | 6 | 2.43 | 1.97 | 41.86 s |
| Uniform random tactics | 2 | 2.73 | 1.83 | 42.16 s |
| Centerline pursuit | 0 | 3.60 | 1.03 | 45.71 s |

The [race auditor](src/metrics.py) requires a reversal from behind to more than 0.5 m ahead, a better rank and at least one second of sustained advantage. It counts each rival once and excludes rescue jumps. Items and rival mistakes can contribute. A confirmed pass does not guarantee a position at the finish.

![Wins and mean rank on the primary level-1 panel](media/race-results.png)

### Three tests of the claim

1. **Training versus initialization.** The untrained network also won the filmed seed. Across 150 paired races for each of three one-step networks, mean win rate grew from 16.0% to 54.2%. The gain was 38.2 percentage points, with a 95% paired bootstrap interval of +33.3 to +43.3. [Initialization data](results/initial_summary.csv) · [Paired estimates](results/initial_paired.csv)
2. **Learning versus good rules.** On those 150 seeds the selected network won 87 races versus 95 for the tuned rule. The win-rate difference was −5.3 points [−14.7, +4.0]. There is no clear win-rate advantage over the rule. [Raw races](results/races.csv) · [Paired estimates](results/paired.csv)
3. **Seeing the rivals.** Masking 12 rival features changed 2,262 of 3,984 decisions at matched states. Re-training without those inputs did not produce a clear disadvantage. Extending the full-observation return from one to five decisions reduced mean win rate by 11.3 points. [Decisions](results/decisions.csv) · [Ablations](media/ablation.png)

All intervals resample **race seeds**, conditional on the trained models. The three training seeds give limited evidence about optimizer variability. Every formal race starts in a new process after a [reset audit](results/repeatability.csv) found differences within one process.

## Going beyond the first track and difficulty

- **Transfer.** The unchanged general model finished all 60 exploratory laps on Hacienda and Snow Peak, winning 18/30 and 17/30. The tuned rule won 22 and 25. [Per-track results](results/probe_summary.csv)
- **Racing line.** A cross-entropy search tuned 37 control parameters while freezing the network. On a fresh level-1 panel it won 65/100 versus 54/100 for the original driver. The same line with a fixed tactic also won 65/100. At level 2 the learned driver went from 25 to 36 wins. [Design](docs/line-study.md) · [800 races](results/line/test.csv) · [Specialist ZIP](https://gavinqzhang.github.io/stk-racing-lab/agents/lighthouse.zip)
- **Harder opponents.** The first Double DQN trained only at level 1 and won 7/30 at level 2. A [second study](docs/sprint-protocol.md) trains PPO and discrete SAC on equal sets of races, comparing shuffled difficulty with a progressive schedule. [Training code](scripts/train_sprint.py) · [Selection code](scripts/sprint_eval.py)

## Run one race

Use Linux x86-64, Python 3.11 and the [SuperTuxKart 1.5 data bundle](https://supertuxkart.net/Download). Set the data root to the directory **containing** `data/supertuxkart.1.5`. A sibling directory named `SuperTuxKart-1.5-linux-x86_64` is discovered automatically. No PyTorch install is needed for the released NumPy driver.

```bash
git clone https://github.com/GavinQZhang/stk-racing-lab.git
cd stk-racing-lab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-play.txt
export SUPERTUXKART_DATADIR=/path/to/SuperTuxKart-1.5-linux-x86_64
python -m scripts.smoke
python -m scripts.play --seed 9000 --trace runs/race.csv
```

For the live telemetry view, use a graphical session with Tk and OpenGL. To watch offline, open `index.html` with the adjacent `media/` directory intact.

```bash
python -m scripts.play --live --fps 30 --seed 12041
python -m scripts.play --difficulty 2 --profile results/line/profile.json --seed 9000
```

## Inspect the experiment

| Question | Where to look |
| --- | --- |
| What does the policy see and control? | [Features and pure pursuit](src/driver.py) · [Inference](src/policy.py) · [Reward](src/metrics.py) |
| How are the updates computed? | [Replay and Double DQN](src/qnet.py) · [PPO and discrete SAC](src/actor_critic.py) |
| How were the 12 original runs selected? | [Protocol](docs/protocol.md) · [Training logs](results/training) · [Frozen manifest](checkpoints/manifest.json) |
| Can I reproduce the plots and videos? | [Commands](docs/reproduce.md) · [Training curves](media/learning.png) · [Telemetry](media/telemetry.png) |
| How do I check the release? | [Integrity checks](scripts/verify.py) · [Tests](tests) · [Engine, art and research credits](docs/credits.md) |

The primary benchmark runs at 10 Hz. The showcase uses three 1/30-second simulator steps per control tick. Rendering and integration can change the trajectory. The [first benchmark seed](media/benchmark.json) finished fourth in both modes, with a 0.057 s difference on the 10 Hz rendered retry. Only headless trials enter the benchmark.

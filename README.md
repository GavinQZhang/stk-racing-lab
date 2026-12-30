# STK Racing Lab

[**Watch the 42-second comeback**](https://gavinqzhang.github.io/stk-racing-lab/media/podium.mp4) · [Explore the race](https://gavinqzhang.github.io/stk-racing-lab/sectors.html?lang=en) · [Plan a lap](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?lang=en) · [Compare 1,000 starts](https://gavinqzhang.github.io/stk-racing-lab/compare.html?p=cup&d=2&lang=en) · [中文介绍](README.zh-CN.md) · [Reproduce](docs/reproduce.md)

**Fourth on the grid. Three native AI rivals. One lap of Lighthouse.** The [recommended driver](https://gavinqzhang.github.io/stk-racing-lab/agents/sectors.zip) won **801 of 1,000** new level-2 races in SuperTuxKart 1.5. It finished 1,000 times and held a confirmed pass on all three rivals in 813 races. A PPO ensemble reads vehicle state, traffic and items at eight points per lap. A geometric controller steers at 10 Hz. The camera is for the audience.

[![The red kart retakes first with 1.09 seconds left. Play the 42-second feature.](media/podium.jpg)](https://gavinqzhang.github.io/stk-racing-lab/media/podium.mp4)

**From fourth to first, back to fourth, then first again.** The red kart retakes the lead at 34.7417 s and finishes at 35.8286 s. The film uses the first of 40 ranked camera seeds. Its closing card reports the earlier [sector study](docs/sectors.md). The Cup below used a fresh panel. [See the eight decisions](https://gavinqzhang.github.io/stk-racing-lab/sectors.html?lang=en) · [Recording log](docs/recordings.md) · [82-second project film](https://gavinqzhang.github.io/stk-racing-lab/media/story.mp4)

## The Lighthouse Cup

We ran [12 downloadable packages](agents) on 256 qualifying draws each. Two packages are identical. We locked [sectors.zip](agents/sectors.zip) after **199/256** qualifying wins, before opening the 1,000-draw test. On those new draws, Safe used the same steering and item logic with default choices. It won **748** races. Native AI starting fourth won **260**. Only PPO won on 95 starts and only Safe won on 42. The paired win-rate difference was **+5.3 percentage points** (95% interval +3.0 to +7.6). This interval covers variation across starts on this track for these trained drivers.

[![Qualification, all test drivers and the paired comparison with Safe](media/cup.png)](https://gavinqzhang.github.io/stk-racing-lab/compare.html?p=cup&d=2&lang=en)

The earlier sector test returned 796 wins versus 743 for Safe. Both panels gave a 53-win gap. They share **zero** engine identities and use the same frozen drivers. This repeats the test on fresh starts without repeating training.

[Protocol and limits](docs/cup.md) · [All 15,000 test starts](results/cup/test.csv) · [Run a race](#run-one-race) · [Replay a change at 300 m](https://gavinqzhang.github.io/stk-racing-lab/sectors.html?lang=en#turn)

## Three results you can check

- **Can a learned policy beat the same controller with fixed tactics?** The [mixed SAC ensemble](agents/level-2.zip) qualified for level 2 and won **100/150** new races. The fixed rule won 69 and native AI won 37. Both SAC and the rule won 54 draws, only SAC won 46 and only the rule won 15. The paired gain was +20.7 percentage points (95% CI +11.3 to +30.7). [Selection and all entrants](docs/sprint-protocol.md)
- **Does imitation save PPO training?** With a trained teacher available, all three students confirmed the screening target after 48 training races. At the full 1,536-race budget they won **61.7%** on hard versus 49.7% for PPO from scratch. Costs include the teacher, screening and more time off the road. [Timing study](docs/imagination.md)
- **Why can a more accurate model produce a slower driver?** In one regression the model overvalued the state reached after lifting. Removing the terminal value from the training objective changed batch-eight wins from 189/576 to 283/576 on fresh draws. One initialization accounted for 88 of the 94 extra wins. [Intervention](docs/tail.md) · [Explore the failure](https://gavinqzhang.github.io/stk-racing-lab/failure.html?lang=en)

## Change one corner

Open [Plan a lap](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?lang=en) and click **PPO auto**. The driver goes from fourth to first in 35.1396 s. Return to gate 4, pick the third line and give PPO control again. It changes gate 7 too and [finishes in 33.1809 s](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=02020020&lang=en). Holding the remaining four decisions fixed yields [33.4030 s](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=02020000&lang=en).

All [6,561 plans](docs/challenge.md) were run in the game engine on the same starting grid. The browser replays measured positions on an illustrated map. The [sector PPO film](https://gavinqzhang.github.io/stk-racing-lab/sectors.html?lang=en) shows a separate recorded lap with action probabilities at all eight gates.

**Why didn't PPO always take the later line?** One of 16 hand-designed changes improved a 32-grid development score from 21 to 28 wins. Holding the other seven choices at their defaults on 1,000 test grids gave 743 wins without that change and 725 with it. Context PPO used the line on 80 grids and won 796 races in total. Disabling the option yielded 795 wins. Forcing it yielded 768. [Matched interventions and limitations](docs/free-line.md)

**Can a lap reward teach this line without a preset?** A parameter search adjusted 44 lateral targets on an existing steering controller. Over 314–338 m the trained line requested 2.26 m to the left on average. The manual option requests 1.65 m to the right. On 512 matched grids the learned line won 373 races and the unchanged controller won 370. Resetting just the four local corrections yielded 395 wins. Those corrections hurt this particular training run. [Target profile](media/line-probe.png) · [Experiment and paired intervals](docs/line-probe.md)

## One decision, nine branches

**What could a 1.2-second score miss?** In a [15-second split-screen film](media/horizon.mp4), both karts aim for the same line. The kart using the lift preset trails by 3.72 m after 1.2 seconds. Once the same policy takes over, the gap reverses. At 3 seconds it is 40.41 m farther along the track. This mid-race example was selected for the reversal. [The two presets](docs/horizon.md) change throttle, braking, drift and nitro controls together.

How often does this happen? On a separate panel of 192 points, lift fell behind at 118 and moved ahead by 3 seconds at nine of them. Both branches won at seven of those nine points and both lost at two. [See all 1,728 finishes](docs/horizon.md) · [View the chart](media/horizon.png)

Try the [300 m turn](https://gavinqzhang.github.io/stk-racing-lab/choices.html?lang=en&scene=fork-bend). Pick a line and pace before revealing the actor's choice. Each of the nine videos comes from the engine, with matching observations and action history before the split. The learned model predicts each tactic's return. [Matching and selection](docs/choices.md)

## What did the original Double DQN learn?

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

### The original Double DQN pass

> At 35.44 seconds, the driver retakes first with 1.66 seconds left. The replay lets you jump to each pass, inspect the nine action values and scrub through the gap to each opponent. This race was selected for its close finish from a separate [48-seed camera pool](results/camera.csv).

[Full lap](https://gavinqzhang.github.io/stk-racing-lab/media/full-race.mp4) · [A fourth-place finish](https://gavinqzhang.github.io/stk-racing-lab/media/benchmark.mp4) · [Frame data](media/full-race.csv) · [Download the Double DQN agent](https://gavinqzhang.github.io/stk-racing-lab/agents/stk-racing-lab.zip) · [Replay GIF](media/pass.gif)

## Can imitation or a world model save training time?

Each method gets the same steering layer and three runs of 1,536 races. The screen requires two successive checkpoints to meet the finish and win targets. A separate test pairs 100 fresh starting draws at each difficulty.

| Training | Races to confirm the target in each run | Final level-2 wins across runs | Single screen-selected driver |
| --- | --- | --- | --- |
| PPO | 768, 1,152, 1,536 | 149 / 300 | [60 / 100](agents/ppo-short.zip) |
| Behavior cloning then PPO | 48, 48, 48 | **185 / 300** | [59 / 100](agents/clone.zip) |
| Differentiable world model | 48, 48, missed | 134 / 300 | [59 / 100](agents/world.zip) |
| World model then PPO | 48, 48, 1,536 | 137 / 300 | [50 / 100](agents/warm.zip) |

With a trained Double DQN teacher, cloning reached the screen target most consistently. Two early students still met the thresholds on the independent test. After the full budget, the mean gain over PPO was 12.0 percentage points, with a paired 95% interval of +3.7 to +20.3 points across race seeds. The off-road share rose from about 3.1% to 4.9%. The last column reports individual models chosen before testing. Three runs give limited evidence about retraining variance.

The first 48 races include 24 demonstrations. Their 19–21 seconds of active training exclude prior teacher development and 192 screening races. Both early successes in the hybrid arm occurred before PPO took over. [Timing study](docs/imagination.md) · [Individual results](results/efficiency/summary.csv) · [Paired intervals](results/efficiency/paired.csv)

## Better predictions, slower driving

[![Fourth to first on hard. The lead changes hands with 0.31 seconds left.](media/finish.gif)](https://gavinqzhang.github.io/stk-racing-lab/world.html?lang=en)

**Back in first with 0.305 seconds to go.** The world-model driver retakes the lead at 37.2417 s and finishes at 37.5469 s. The interval measures time to its own finish. This is take five of five, selected after a 36-seed camera scout. The loop runs at one-third speed. [Recording and frame log](docs/recordings.md)

[20-second finish](media/finish.mp4) · [Synchronized replay](https://gavinqzhang.github.io/stk-racing-lab/world.html?lang=en) · [Hard SAC race](https://gavinqzhang.github.io/stk-racing-lab/hard.html?lang=en) · [Choose a tactic](https://gavinqzhang.github.io/stk-racing-lab/choices.html?lang=en) · [Training times](https://gavinqzhang.github.io/stk-racing-lab/lab.html?lang=en&view=time)

[Read the investigation](docs/directions.md) · [Interactive file](failure.html) · [中文复盘](docs/regression.zh-CN.md)

A separate driver, world-37, learned through four imagined decisions at a time. **Wins fell from 57/96 to 5/96** on the same screening races, then recovered to 57. On 11,628 fixed windows, mean state error 0.9 seconds ahead fell by 11.9%. Why did the kart slow down by 3.07 seconds?

1. **Swap decisions.** Keep the later line policy and restore the early pace policy. Wins recover to 62. The reverse swap wins six.
2. **Separate the controls.** Across 768 engine runs, allowing new drifts on low-pace requests alone recovers 41 wins. Changing only the throttle and brake thresholds gives 12.
3. **Test the score.** Force each of nine actions at 192 matched starts. At batch 8, the model favored lift over cruise on the center line by +0.102. With the same recorded commands and critic, replacing four-step predictions with engine measurements shifted the difference to −0.084. For a single intervention followed by the early driver to the finish, the interval spans zero.

![The training dip, matched actor swaps and three controller interventions](media/regression.png)

This selected regression is a retrospective study of one training initialization. Keeping the four-step horizon and removing the terminal value from batch five gave a paired gain of 16.3 percentage points at batch eight (95% CI +11.3 to +21.4). [Intervention and limitations](docs/tail.md) Open `failure.html` in the extracted release to explore every result at both difficulty levels, switch individual control rules and compare the model and engine scores at six checkpoints.

## Going beyond the first track and difficulty

- **Transfer.** The unchanged general model finished all 60 exploratory laps on Hacienda and Snow Peak, winning 18/30 and 17/30. The tuned rule won 22 and 25. [Per-track results](results/probe_summary.csv)
- **Racing line.** A cross-entropy search tuned 37 control parameters while freezing the network. On a fresh level-1 panel it won 65/100 versus 54/100 for the original driver. The same line with a fixed tactic also won 65/100. At level 2 the learned driver went from 25 to 36 wins. [Design](docs/line-study.md) · [800 races](results/line/test.csv) · [Specialist ZIP](https://gavinqzhang.github.io/stk-racing-lab/agents/lighthouse.zip)
- **Higher difficulty.** The first Double DQN trained only at level 1 and won 7/30 at level 2. Difficulty changes the opponent behavior and kart physics together. A [second study](docs/sprint-protocol.md) trains PPO and discrete SAC on equal sets of races, comparing shuffled difficulty with a progressive schedule. [Training code](scripts/train_sprint.py) · [Selection code](scripts/sprint_eval.py)

**Should a trained driver move up a level?** Three level-1 PPO drivers averaged 37.7% wins at level 2. Another 768 races at level 2 raised that to 47.0%. Continuing at level 1 for the same budget yielded 40.3% at level 2. The estimate for switching difficulty was +6.7 percentage points (paired 95% interval −1.0 to +14.3), so the advantage remains uncertain. [Five training arms](docs/transfer.md) · [Retention and differences](media/transfer.png) · [Qualified PPO download](agents/adapt.zip)

## Run one race

Use Linux x86-64, Python 3.11 and the [SuperTuxKart 1.5 data bundle](https://supertuxkart.net/Download). Set the data root to the directory **containing** `data/supertuxkart.1.5`. A sibling directory named `SuperTuxKart-1.5-linux-x86_64` is discovered automatically. No PyTorch install is needed for the released NumPy driver.

```bash
git clone https://github.com/GavinQZhang/stk-racing-lab.git
cd stk-racing-lab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-play.txt
export SUPERTUXKART_DATADIR="${SUPERTUXKART_DATADIR:-$PWD/../SuperTuxKart-1.5-linux-x86_64}"
python -m scripts.smoke
python -m scripts.play --method cup --seed 70310 --trace runs/race.csv
python -m scripts.cup_rematch --seed 70310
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
| How do I check the release? | [Integrity checks](scripts/verify.py) · [Replay ZIPs from fourth](scripts/check_agents.py) · [Tests](tests) · [Credits](docs/credits.md) |

The primary benchmark runs at 10 Hz. The showcase uses three 1/30-second simulator steps per control tick. Rendering and integration can change the trajectory. The [first benchmark seed](media/benchmark.json) finished fourth in both modes, with a 0.057 s difference on the 10 Hz rendered retry. Only headless trials enter the benchmark.

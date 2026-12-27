# Can short imagined rollouts save PPO training time?

**Two of three world-model runs reached the target after 48 training races. The third never confirmed it in 1,536 races.** At the full budget, handing off from the model to PPO saved no training time on average. With a previously trained teacher available, behavior cloning followed by PPO reached the same target after 48 races in all three runs. It also won the most hard races at the full budget. These results cover one lap of Lighthouse, starting fourth against three engine drivers.

[Training and evaluation commands](reproduce.md) · [Screen results](../results/efficiency/curves.csv) · [Independent races](../results/efficiency/test.csv) · [Nine-action probe](branches.md)

## How early could training stop?

Each saved checkpoint faced 48 medium and 48 hard races. It needed at least 95% finishes, 50% wins overall and 40% wins on hard. We charged training through the **second consecutive saved checkpoint** to pass all three thresholds. Each cell reports training races and active seconds at confirmation. The earliest possible confirmation was batch 2.

| Method | Initialization 17 | Initialization 37 | Initialization 73 |
| --- | ---: | ---: | ---: |
| PPO from scratch | 768 / 310.1 s | 1,152 / 468.1 s | 1,536 / 645.4 s |
| Clone → PPO | 48 / 19.1 s | 48 / 19.5 s | 48 / 20.8 s |
| World model | 48 / 20.9 s | 48 / 21.1 s | Unreached after 1,536 / 698.9 s |
| World model → PPO | 48 / 21.3 s | 48 / 21.1 s | 1,536 / 649.8 s |

Each clone used 24 demonstration races and 24 PPO races by confirmation. **The timer excludes the earlier cost of training the DDQN teacher.** Both early confirmations in the last row came **before any PPO update**. Those runs matched the world-only method through batch 8. Their early results provide no additional independent evidence for the handoff.

## Did the early policies hold up?

We froze the [checkpoint choices](../results/efficiency/frozen.json) before testing on 100 new engine seeds at each difficulty. “Stop” uses the confirming checkpoint, with the last checkpoint as a fallback for the one unconfirmed run. “Final” always uses batch 64. All 4,400 test races finished, counting 21 distinct checkpoint labels plus the fixed control, each evaluated at both levels. Identical checkpoint labels across stages reuse the same races.

| Method | Stop wins, medium | Stop wins, hard | Final wins, medium | Final wins, hard | Mean full training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO from scratch | 64.3% | 46.7% | 68.7% | 49.7% | 632.0 s |
| Clone → PPO | 55.0% | 51.0% | 68.3% | **61.7%** | 626.7 s |
| World model | 59.3% | 45.0% | 51.3% | 44.7% | 682.5 s |
| World model → PPO | 68.7% | 48.0% | 68.7% | 45.7% | 637.8 s |
| Fixed Sprint control | 65% | 48% | 65% | 48% | — |

Each learned entry averages three initializations on the same 100 races. The fixed control holds the center offset and attack pace on the same steering layer. It already clears the numerical thresholds on this test panel. Crossing them measures readiness under a modest target.

- **At confirmation**, the three clones won 46, 48 and 59 hard races. The first clone won only 52 medium races, for 98/200 overall. Compared with PPO, the mean win difference was +4.3 percentage points on hard with a paired 95% interval of [−3.7, +12.3] and −9.3 points on medium [−17.3, −1.3]. The clones spent 10.6% of ticks off road on hard versus 3.6% for PPO.
- **At equal budget**, the clones won 62, 64 and 59 hard races, totaling 185/300 against PPO's 149/300. The difference was +12.0 points [+3.7, +20.3] over PPO and +13.7 [+3.7, +23.3] over the fixed control. The clones finished 0.59 s faster on average than PPO on hard, with an off-road share of 4.9% versus 3.1%.
- **Cost of imagination.** At 64 batches, world-only training spent 606.8 s on collection and 75.6 s on optimization on average. PPO spent 607.7 s and 24.2 s. The world-model handoff replaced 192 PPO races with 192 model-training races, leaving collection time almost unchanged. Its final hard win difference from PPO was −4.0 points [−11.3, +3.0].

The [paired intervals](../results/efficiency/paired.csv) use 10,000 bootstrap resamples of the 100 race seeds after averaging initializations within each seed. They describe variation across races for these trained models. Three initializations give limited information about variation across training runs. See the [individual scores and timings](../results/efficiency/summary.csv) and [method averages](../results/efficiency/arms.csv).

## What the experiment changes

[SuperMimic](https://arxiv.org/abs/2610.28480) and the [authors' project discussion](https://bairblog.github.io/2026/12/14/supermimic/) motivated a racing experiment. The idea here is **online alternation between environment interaction, learning a differentiable simulator and optimizing actions through that simulator**. The original task involves continuous humanoid control and reference motions. This implementation has a different task, state, action distribution, model and estimator. It uses no motion dataset and makes no claim to reproduce the original speedup.

## Four arms

All four use the [Sprint](sprint-protocol.md) actor, steering layer, simulator, rewards and a 64-batch budget. Each batch contains 12 medium and 12 hard races. Difficulty affects both rivals and kart physics. For each initialization seed (17, 37 and 73), all four receive the same first 1,536 race assignments from the mixed schedule. Two shared CPU workers run jobs of four races each. Arm order rotates after every batch. Each arm occupies each time slot equally often over training.

| Name | First stage | Remaining budget |
| --- | --- | --- |
| `ppo` | PPO from random weights | PPO |
| `clone` | 24 teacher races and 14 cross-entropy passes over their decisions | PPO from batch 2 |
| `world` | Fit dynamics, value and actor using fresh races | Repeat the model-based update |
| `warm` | Eight model-based batches (192 races) | Transfer actor and value weights to PPO with new optimizers for 56 batches |

The cloning arm queries the frozen [DDQN](protocol.md) tactic head `full-73` on the Sprint steering layer. Its budget includes collecting all demonstrations and fitting the student. Neither model-based arm uses demonstrations or DDQN parameters. The two model-based prefixes ran on separate timers. Their [training rows](../results/efficiency/train.csv) and [actor hashes](../results/efficiency/epoch-hashes.json) matched through batch 8. The first batch of races also matched PPO.

## Model and gradients

- One action lasts up to 0.3 seconds. A residual MLP reads the same 92 numbers as the actor, a one-hot tactic and the race difficulty. The model has access to difficulty only during training. The actor and value network do not receive it. The model predicts changes to local features, progress relative to a constant-velocity approximation, and reward relative to a progress term. Two previous-action channels and a periodic track basis are updated analytically.
- Fit three successive transitions autoregressively from up to 18,000 recent four-step windows. Exclude windows containing a race boundary. Terminal bonuses, timeouts and the final stretch still train the value network through GAE on full real trajectories. Measure one- and three-step errors on each incoming batch **before** fitting to it, alongside a persistence control.
- Hold the fitted dynamics and value weights fixed. Start at real states, simulate four decisions (1.2 seconds) and maximize discounted model rewards plus the terminal value, entropy and a penalty for leaving the sampling policy. Backpropagate through state transitions. The straight-through Gumbel softmax selects a discrete one-hot in the forward pass and uses a soft surrogate in the backward pass. The gradient is biased. Model errors, especially around collisions and pickups, can compound.
- Return to the engine for the next batch. Greedy evaluation only uses NumPy actor weights. Neither the model nor the critic is in the deployment loop.

## How much of the state error comes from the known action?

The original 48-feature local-state curves compare the complete predictor against holding all local features at their starting values. Two of those features, columns 18 and 19 counting from zero, store the previous tactic's lateral and pace commands. The model writes both directly from the supplied action. Holding the starting state incurs an error whenever either command changes. This gives the complete predictor an advantage even before it learns any dynamics.

The [known-action audit](../scripts/known_actions.py) examines all three world-only runs on the **last incoming batch**. Each model predicts batch 64 after training through batch 63. The saved buffer provides the action changes for those same windows. The check uses the [original pre-update errors](../results/efficiency/updates.csv).

After dropping the two command features, three-step mean absolute error on the other 46 features was **0.188, 0.207 and 0.198** for the three models, versus **0.348, 0.351 and 0.344** for holding the starting state. This [advantage on recorded trajectories](../results/efficiency/known-actions.csv) can coexist with [poor estimates of how actions differ](branches.md). The [world-37 investigation](directions.md) examines a single run selected for its unusually severe drop in wins from batch 2 to batch 8.

For each race with `D` decisions, use `max(D − 4, 0)` four-decision windows, excluding the terminal transition. At step 1 or 3, compare the two starting commands to those at the prediction target. Each command is −1, 0 or 1. The counts `d0` through `d4` give the number of windows at each absolute error summed over both commands.

```text
N = windows = d0 + d1 + d2 + d3 + d4
abs_error_sum = d1 + 2 × d2 + 3 × d3 + 4 × d4
C = action_mae_48 = abs_error_sum / (48 × N)
model_mae_46 = 48 × model_mae_48 / 46
hold_mae_46  = 48 × (hold_mae_48 − C) / 46
```

The subtraction uses the exact counts. Original float32 means were logged to eight decimal places, so the converted means inherit that rounding. The audit checks the window counts against the timing study’s `train.csv` and recomputes all reported quantities from the histogram and logged means. Recreating the histogram itself requires the local training buffer.

```bash
# Check the released histogram without training snapshots.
python -m scripts.known_actions --verify --out results/efficiency
# After training and exporting your own study, regenerate its histogram.
python -m scripts.known_actions --source runs/efficiency --out runs/efficiency-eval
```

## Decision rule fixed before evaluation

Screen batches **1, 2, 4, 8, 16, 32, 48 and 64** on the same 48 new engine seeds at each level. Reserve the next 100 for testing at both levels. Candidate wrapper seeds start at 41,000. Reject all engine-seed collisions with the earlier training, evaluation, development and recording panels.

We completed all 12 runs and read the first confirming pair from each curve. The 18,432 training races exclude 9,216 screening races. For each downloadable driver we chose the strongest fixed-budget actor on the **screen** by finish count, wins, lower rank, then lower time, with seed order breaking ties.

The selected [PPO 37](../agents/ppo-short.zip), [clone 73](../agents/clone.zip), [world 37](../agents/world.zip) and [warm 17](../agents/warm.zip) won **60, 59, 59 and 50** of the 100 hard test races respectively. These are individual models. The method comparison above includes all three runs per method.

**Timing boundary.** The timer includes rollouts, replacement workers during collection, data transfer and optimization on this shared machine. It excludes initial pool and learner creation, checkpoint writes, evaluation, downtime and discarded work after interruption. For initialization 37 the clone, world and warm runs resumed from batch 40. Batches 41–43 in each ran twice, adding 216 extra starts. The recorded race rows and non-timing update fields matched on replay. The totals count the retained pass once. These are active training costs. A live stopping procedure would also need to run the screens.

See the [settings](../configs/imagination.json), [model](../src/imagination.py), [training loop](../scripts/efficiency.py) and [evaluation rules](../scripts/time_eval.py).

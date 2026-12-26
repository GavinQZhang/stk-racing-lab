# Can short imagined rollouts save PPO training time?

[SuperMimic](https://arxiv.org/abs/2610.28480) and the [authors' project discussion](https://bairblog.github.io/2026/12/14/supermimic/) motivated a racing experiment. The idea here is **online alternation between environment interaction, learning a differentiable simulator and optimizing actions through that simulator**. The original task involves continuous humanoid control and reference motions. This implementation has a different task, state, action distribution, model and estimator. It uses no motion dataset and makes no claim to reproduce the original speedup.

## Four arms

All four use the [Sprint](sprint-protocol.md) actor, steering layer, actual simulator, rewards and a 64-batch budget. Each batch contains 12 medium and 12 hard races. Per initialization seed (17, 37 and 73), all receive the same first 1,536 race assignments from the mixed schedule. A shared pool runs jobs of four races each. Arm order rotates after every batch. Each arm occupies each time slot equally often over training.

| Name | First stage | Remaining budget |
| --- | --- | --- |
| `ppo` | PPO from random weights | PPO |
| `clone` | 24 teacher races and 14 cross-entropy passes over their decisions | PPO from batch 2 |
| `world` | Fit dynamics, value and actor using fresh races | Repeat the model-based update |
| `warm` | Eight model-based batches (192 races) | Transfer actor and value weights to PPO with new optimizers for 56 batches |

The cloning arm queries the already available frozen DDQN tactic head on the Sprint steering layer. Its budget includes collecting all demonstrations and fitting the student. Earlier teacher development is an additional sunk cost, excluded from the student timer. Neither model-based arm uses any demonstration or DDQN parameters. The two model-based prefixes are run and timed independently. Before the handoff they should produce identical policies and trajectories. The first rollout of PPO and both model arms should also agree.

## Model and gradients

- One action lasts up to 0.3 seconds. A residual MLP reads the same 92 numbers as the actor, a one-hot tactic and the race difficulty. The model has access to difficulty only during training. The actor and value network do not receive it. The model predicts changes to local features, progress relative to a constant-velocity approximation, and reward relative to a progress term. Two previous-action channels and a periodic track basis are updated analytically.
- Fit three successive transitions autoregressively from up to 18,000 recent four-step windows. Exclude windows containing a race boundary. Terminal bonuses, timeouts and the final stretch still train the value network through GAE on full real trajectories. Measure one- and three-step errors on each incoming batch **before** fitting to it, alongside a persistence control.
- Hold the fitted dynamics and value weights fixed. Start at real states, simulate four decisions (1.2 seconds) and maximize discounted model rewards plus the terminal value, entropy and a penalty for leaving the sampling policy. Backpropagate through state transitions. The straight-through Gumbel softmax selects a discrete one-hot in the forward pass and uses a soft surrogate in the backward pass. The gradient is biased. Model errors, especially around collisions and pickups, can compound.
- Return to the engine for the next batch. Greedy evaluation only uses NumPy actor weights. Neither the model nor the critic is in the deployment loop.

## How much of the state error comes from the known action?

The original 48-feature local-state curves compare the complete predictor against holding all local features at their starting values. Two of those features, columns 18 and 19 counting from zero, store the previous tactic's lateral and pace commands. The model writes both directly from the supplied action. Holding the starting state incurs an error whenever either command changes. This gives the complete predictor an advantage even before it learns any dynamics.

The [46-feature check](../results/efficiency/known-actions.csv) covers all three world-only runs on the **last incoming batch**. Each model had trained through batch 63 when it predicted batch 64. The saved buffer provides the action changes for those same windows. The check uses the original pre-update errors from [updates.csv](../results/efficiency/updates.csv), without evaluating the updated weights on their own training data.

For each race with `D` decisions, use `max(D − 4, 0)` four-decision windows, excluding the terminal transition. At step 1 or 3, compare the two starting commands to those at the prediction target. Each command is −1, 0 or 1. The counts `d0` through `d4` give the number of windows at each absolute error summed over both commands.

```text
N = windows = d0 + d1 + d2 + d3 + d4
abs_error_sum = d1 + 2 × d2 + 3 × d3 + 4 × d4
C = action_mae_48 = abs_error_sum / (48 × N)
model_mae_46 = 48 × model_mae_48 / 46
hold_mae_46  = 48 × (hold_mae_48 − C) / 46
```

The subtraction uses the exact counts. Original float32 means were logged to eight decimal places, so the converted means inherit that rounding. The public audit checks the window counts against [train.csv](../results/efficiency/train.csv) and recomputes all reported quantities from the histogram and logged means. Recreating the histogram itself requires the local training buffer.

```bash
# Recheck the public table using only the Python standard library.
python -m scripts.known_actions --verify --out results/efficiency
# Regenerate from all three final local snapshots after training.
python -m scripts.known_actions --source runs/efficiency --out runs/efficiency-eval
```

## Decision rule fixed before evaluation

Screen batches **1, 2, 4, 8, 16, 32, 48 and 64** on the same 48 new engine seeds at each level. Reserve the next 100 for testing at both levels. Candidate wrapper seeds start at 41,000. Reject all engine-seed collisions with the earlier training, evaluation, development and recording panels.

1. For each training seed, a checkpoint clears the gate at ≥95% overall completion, ≥50% wins across levels and ≥40% hard wins. Require **two adjacent saved checkpoints** to clear it. Charge elapsed time, races and engine ticks to the **second** checkpoint. Report failures as unreached. If the warm-start arm confirms by batch 8, the model-based stage alone met the target. PPO had made zero updates at that point.
2. Report time-to-gate alongside per-seed outcomes. Timing covers fresh rollouts, data transfer and optimization, including demonstration collection, BC and fitting the world model. Each worker handles one four-race job. The timer includes waiting for replacement workers during collection. Initial pool creation, learner initialization before training, checkpoint writes and separate evaluation are excluded. The reported seconds measure active training on this shared machine.
3. Freeze the gate-confirming checkpoint per run (use batch 64 for censored runs). Test those and the fixed-budget final checkpoints on the independent 100-seed panel. Keep a fixed Sprint control. For every group compare both difficulties, with paired uncertainty over the same races and all three training seeds visible. Treat small estimated differences cautiously. With three training seeds there is limited evidence about training variance.
4. For a playable model choose the strongest fixed-budget actor of each arm on the **screen**, by finish count, wins, lower rank, then lower time, with seed order breaking ties. Never use the test panel to choose weights.

See [settings](../configs/imagination.json), [the model](../src/imagination.py) and [training](../scripts/efficiency.py). The timing and generalization questions are separate. Reaching an operating point sooner does not guarantee a higher final win rate.

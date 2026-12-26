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

## Decision rule fixed before evaluation

Screen batches **1, 2, 4, 8, 16, 32, 48 and 64** on the same 48 new engine seeds at each level. Reserve the next 100 for testing at both levels. Candidate wrapper seeds start at 41,000. Reject all engine-seed collisions with the earlier training, evaluation, development and recording panels.

1. For each training seed, a checkpoint clears the gate at ≥95% overall completion, ≥50% wins across levels and ≥40% hard wins. Require **two adjacent saved checkpoints** to clear it. Charge elapsed time, races and engine ticks to the **second** checkpoint. Report failures as unreached. Avoid extrapolation from a single early spike.
2. Report time-to-gate alongside per-seed outcomes. Timing covers fresh rollouts, data transfer and optimization, including demonstration collection, BC and fitting the world model. Pool creation, loading initial models, checkpoint writes and separate evaluation are excluded. This measures active training on shared hardware. It is not a full job runtime or a universal hardware benchmark.
3. Freeze the gate-confirming checkpoint per run (use batch 64 for censored runs). Test those and the fixed-budget final checkpoints on the independent 100-seed panel. Keep a fixed Sprint control. For every group compare both difficulties, with paired uncertainty over the same races and all three training seeds visible. Treat small estimated differences cautiously. With three training seeds there is limited evidence about training variance.
4. For a playable model choose the strongest fixed-budget actor of each arm on the **screen**, by finish count, wins, lower rank, then lower time, with seed order breaking ties. Never use the test panel to choose weights.

See [settings](../configs/imagination.json), [the model](../src/imagination.py) and [training](../scripts/efficiency.py). The timing and generalization questions are separate. Reaching an operating point sooner does not guarantee a higher final win rate.

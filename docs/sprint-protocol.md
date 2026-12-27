# Learning to race at two difficulties

> **Follow-up protocol.** The schedule and selection rules below define the experiment. The race budgets describe the planned design. Outcome comparisons require the completed qualification and test tables.

The first [Double DQN study](protocol.md) used level 1 for training. Its frozen policy won 18/30 at level 1 but only 7/30 at level 2. In the [line study](line-study.md), tuning just the steering controller helped the win count, yet the same line with a constant tactic was competitive. The follow-up asks whether an actor trained directly in harder races improves on equivalent fixed controls and whether the order of difficulty matters.

## Matched interventions

A 2 × 2 experiment crosses **PPO vs discrete SAC** with **mixed vs staged** difficulty. Each cell gets three initialization seeds (17, 37, 73). Both optimizers use the same architecture for their actor, episode reward, action count, steering controller and set of 4,608 training races per seed. All start in fourth behind the same GNU, Konqi and Xue drivers. Each optimizer has its own update schedule. Gradient counts and elapsed time can differ even with matched races.

Difficulty changes both the behavior of the other drivers and the kart physics. All policy comparisons hold the difficulty fixed within a pair of test races.

| Quarter of training | Mixed, level 1 + level 2 per batch | Staged, level 1 + level 2 per batch |
| --- | --- | --- |
| 1 | 12 + 12 | 24 + 0 |
| 2 | 12 + 12 | 16 + 8 |
| 3 | 12 + 12 | 8 + 16 |
| 4 | 12 + 12 | 0 + 24 |

Each quarter has 48 batches. The order within a batch is shuffled. Per initialization the multiset of **(difficulty, engine seed)** pairs is identical across all four cells. One training process handles a group of four races, then exits. The first benchmark documented residual state after resets. Every validation and test race still starts in its own fresh process.

## What's shared and what changed

The same three lateral choices now adjust the inside line by up to 1.6 m. Three pace modes change drift initiation, speed limits and nitro permission. The steering layer uses a longer preview, selected during exploratory controller tuning on development seeds. The fixed Sprint baseline always selects the center residual and attack mode.

The 92 inputs combine 40 local features, eight motion and road features and a triangular basis over 44 segments at 20 m spacing on Lighthouse. The policy sees the current track distance, never the difficulty, seed or race rank. This is a **track-specific** experiment. The original Double DQN did not have this position basis. Its seventh input used `attachment != 0`, which only distinguishes the parachute from all other values in the pinned engine. This was preserved so released weights keep their original semantics. The new feature compares with `NOTHING = 9` and has a binding-level test.

For each active 100 ms tick, use 0.12 × (clipped forward progress in metres − 2.45), plus 0.25 per place gained, minus 0.10 per off-road tick and 2 per rescue activation. Forward progress is clipped to ±4 m. Finishers receive 1.5 × (4 − final rank) plus 1.5 if first. Sum the rewards over up to three ticks. The training logs also retain the original auditor's reward for comparison. This design values time and rank while keeping sustained passes as an evaluation metric.

- **PPO** samples from the categorical actor, computes generalized advantage estimates separately within each race and optimizes a clipped probability ratio. The critic fits the return target. Reaching the time limit allows bootstrapping, with no advantage carried across the reset.
- **Discrete SAC** stores transitions in replay, fits twin critics and updates slow targets. Both the soft value and actor loss sum the exact categorical expectation over all nine actions. The entropy temperature decays on a fixed schedule.
- **Deployment** takes the maximum-probability action, with no exploration. A voting model averages probability vectors from its members on the same observation and takes a single action for a shared controller.

## Selection and evaluation

The split starts at wrapper seed 31,000 and skips used 16-bit engine seeds, including the original training pool, reserved evaluation splits, camera runs and line study. Keep the first 16 unique seeds for screening, the next 40 for qualification, then 150 for the final test. Reuse each seed at both levels. The next 48 are only for recording.

1. For each run, screen epochs 32, 64, 96, 128, 160 and 192. Choose one checkpoint per run on the 32 races across both levels.
2. Qualify the twelve winners, four three-member probability averages (one for each cell) and an average of all twelve. Freeze one overall winner on the pooled 80 races and a specialist for each difficulty on its own 40 races. A specialist may coincide with the overall winner. For both stages maximize completion, wins, negative mean rank, then negative mean time with 150 seconds for a timeout. Break an exact tie by the first candidate in the saved order.
3. Test every finalist and probability average on the same fresh panel. Include the native AI, initial rule, frozen Double DQN, two line-study variants and shared Sprint rule. The overall qualification winner is the primary single policy. Report level-specific winners separately. There is no selection from test outcomes.
4. Compare methods within difficulty using paired race-seed bootstrap intervals. For algorithm and schedule comparisons average the three training replicates on each race seed before resampling. The four cells share input, action and steering definitions. Comparisons to the original Double DQN measure the entire new system, so they cannot isolate an optimizer effect.

Raw logs, model decisions and scores will be archived with the experiment. This is a follow-up to the original benchmark, with fresh validation and test sets.

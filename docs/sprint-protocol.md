# Learning to race at two difficulties

**Sprint's level 2 qualifier was the [mixed discrete SAC ensemble](../agents/level-2.zip).** Starting fourth on Lighthouse, it finished all 150 held-out races, made at least one confirmed pass in every race and won 100. The strong fixed rule using the same steering controller won 69. The paired win-rate difference was **+20.7 percentage points** (95% CI +11.3 to +30.7). [Watch the selected race](../media/hard.mp4) or [check how it was chosen](recordings.md).

The first [Double DQN study](protocol.md) used level 1 for training. Its frozen policy won 18/30 at level 1 but only 7/30 at level 2. In the [line study](line-study.md), tuning just the steering controller helped the win count, yet the same line with a constant tactic was competitive. The follow-up asks whether an actor trained directly in harder races improves on equivalent fixed controls and whether the order of difficulty matters.

## What qualified and how it raced

The [qualification races](../results/sprint/qualify.csv) determined the [frozen entries](../results/sprint/frozen.json) before testing. The staged PPO ensemble won 60/80 overall and 35/40 at level 1. The [overall](../agents/sprint.zip) and [level 1](../agents/level-1.zip) downloads are identical. At level 2 the mixed SAC ensemble and its individual member trained with seed 73 each won 31/40. The ensemble won the tie on mean rank (1.350 vs 1.375).

| Entry | Level 1 wins / 150 | Level 2 wins / 150 | Level 2 mean rank | Level 2 mean time |
| --- | ---: | ---: | ---: | ---: |
| Mixed SAC ensemble, level 2 qualifier | 102 | **100** | 1.68 | 35.29 s |
| Staged PPO ensemble, overall qualifier | **108** | 84 | 1.82 | 35.83 s |
| Mixed SAC, individual seed 73 | 107 | 92 | 1.72 | 35.50 s |
| Fixed Sprint rule | 100 | 69 | 2.05 | 36.62 s |
| Original Double DQN | 73 | 43 | 2.39 | 37.77 s |
| Native AI | 42 | 37 | 2.51 | 38.39 s |

All six entries finished every race. The [pass counter](../src/metrics.py) requires a lead of more than 0.5 m for one full second after trailing a rival. Each rival counts once. At level 2 the specialist averaged 2.62 confirmed passes per race. Its mean off-road fraction was 1.93% against the fixed rule's 5.14%, and it finished 1.34 s sooner on average (95% CI 0.80 to 1.89 s).

At level 2 the specialist gained 10.7 points over the overall qualifier [+0.7, +20.7] and 42.0 over native AI [+32.0, +52.0]. At level 1 the overall qualifier's edge over the fixed rule was less clear at +5.3 points [−3.3, +14.0].

The [full table of 23 entries](../results/sprint/summary.csv) shows that the 12-actor ensemble won 111 level 2 races and the individual mixed SAC actor trained with seed 37 won 107. Choosing either on those scores would use the test data for selection. The published qualification result stays fixed.

## Does staging help?

The [cell means](../results/sprint/cells.csv) average the win rates of three actors racing separately. An ensemble averages their action probabilities while driving. Differences below use unrounded rates.

| Level | Algorithm | Mixed | Staged | Staged minus mixed, points [95% CI] |
| ---: | --- | ---: | ---: | ---: |
| 1 | PPO | 74.2% | 73.6% | −0.7 [−6.0, +4.7] |
| 1 | SAC | 68.2% | 73.1% | +4.9 [−0.7, +10.4] |
| 2 | PPO | 58.9% | 52.4% | −6.4 [−12.7, −0.2] |
| 2 | SAC | 66.7% | 65.8% | −0.9 [−6.0, +4.2] |

Increasing the difficulty in stages showed no consistent advantage. With mixed training, SAC beat PPO by 7.8 points [+2.0, +13.6] at level 2. All [paired intervals](../results/sprint/paired.csv) use 10,000 bootstrap resamples of the same 150 race seeds within difficulty. They are pointwise, conditional on the fitted actors, with no adjustment for multiple comparisons. They do not quantify uncertainty across new training runs.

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
3. Test every finalist and probability average on the same fresh panel. Include the native AI, initial rule, frozen Double DQN, two line-study variants and shared Sprint rule. The overall qualifier is the primary entry for use across levels. Report level-specific winners separately. There is no selection from test outcomes.
4. Compare methods within difficulty using paired race-seed bootstrap intervals. For algorithm and schedule comparisons average the three training replicates on each race seed before resampling. The four cells share input, action and steering definitions. Comparisons to the original Double DQN measure the entire new system, so they cannot isolate an optimizer effect.

## Check the results

The logs contain [55,296 training starts](../results/sprint/train.csv), [2,304 screening races](../results/sprint/screen.csv), 1,360 qualification races and [6,900 test races](../results/sprint/test.csv). The [update log](../results/sprint/updates.csv) tracks optimization steps and losses but lacks wall-clock timings. Equal race budgets cannot establish a training speedup. The [short-budget study](imagination.md) measures time separately.

From the repository root, rebuild the three tables and run a single level 2 test seed.

```bash
python -m scripts.sprint_analysis --out results/sprint --dest runs/sprint-summary
python -m scripts.play --method specialist --difficulty 2 --seed 31067
```

# Race protocol and decision rules

## Question

Do opponent observations and longer credit assignment improve decisions above a tuned path tracker? The policy has access to local track geometry, motion and item data from the simulator. Camera images are for people watching the race. Every learning run uses Lighthouse, one lap, level 1, a fixed grid of GNU, Konqi, Xue and Tux (all medium class), with Tux in fourth. The engine drives the first three karts. Only the native reference sets `use_ai=True` for Tux. The reference uses the engine's own observations and controls.

## Controls

- **Pursuit** follows the center at full throttle with pickup use and a stuck-kart rescue. No deliberate inside line or drift.
- **Rule** uses the tuned curvature-dependent inside line and drift, holding center residual and attack pace. This is the strongest fixed comparator, chosen during development. It shares the learned agent's entire low-level controller.
- **Random** samples a uniform lane/pace combination every three ticks. It still has the competent low-level controller. It is a test of tactical selection.
- **AI** gives the last kart to another native bot.
- **Full / Masked** both use Double DQN. The latter trains and evaluates with the twelve opponent features set to zero. All other inputs, rewards and controller logic are shared. Prior interactions can still affect the vehicle and pickup observations.
- **Full5 / Masked5** change only the TD return horizon to five tactical decisions. This spans 1.5 seconds, long enough to cover the 1 s confirmation used in pass scoring. The replay queue is flushed on race boundaries.

## Split and model selection

Each learned variant gets training seeds 17, 37, 73. An optimizer seed controls network initialization, replay, exploration and the race order. Each gets 90,000 decisions. Each race may last up to 1,500 simulator steps at 0.1 s. The final partial training episode is retained and flagged. Approximately every 10,000 decisions, at the next race boundary, evaluate greedily on 8000–8009. Keep the best checkpoint per run by higher finish fraction, lower penalized rank, higher win fraction, then lower mean time including a 150 s cost for DNF. Earliest wins an exact tie.

The wrapper draws a 16-bit seed from the supplied integer. Deduplicate using the actual engine seeds, including on the training side. Reserve 9000–9029 for testing. From 11000 upward, skipping all previous engine seeds, set aside 40 new seeds for deployment selection between the six full-observation finalists by the same rule. Keep the next 120 unseen seeds for a supplementary level-1 comparison. A generation script persists all splits and model hashes before any test result is inspected.

## Locked evaluation

- The primary test runs 16 policies on the same 30 race seeds for each of levels 0, 1 and 2. Level 1 is primary. Difficulty also affects vehicle physics. A solo completion check uses the selected full model, 30 level-1 seeds.
- Supplementary testing pairs the rule and 12 training runs over 120 additional level-1 seeds. Pool the 30 and 120 only for clearly labeled 150-seed analyses.
- Primary outcomes are completion, fraction with at least one confirmed pass, final rank and wins over all attempts. Use finishing time on completions only. Mark DNF as 5 for four-kart rank aggregates, 2 for solo. Also report off-road tick fraction and passes after 5 s. A high reward alone cannot certify a win.
- Compare fixed models by paired differences using the same race seeds. Compare variants by averaging their three training runs on each race seed before resampling paired race seeds. Use 10,000 paired bootstrap samples and percentile intervals. These describe variation across race seeds conditional on these trained models. Three training seeds give limited information about optimizer variability. Never count repeated evaluation on the same seed as extra independent track layouts.

## What counts as a pass

Track each rival by kart ID. Unwrap changes in distance along the track over the start line. Arm a duel when behind by over 0.5 m and lower in rank. Require more than 0.5 m ahead and a better rank for at least 1 s. A rescue input, a position jump over 6 m in a tick or a finished rival breaks confirmation. Count each rival at most once per race. This conservative measure can miss launch passes and passes right before the finish. It includes advances after a rival makes a mistake or is hit by an item. It does not establish a collision-free passing maneuver. Net rank change and this count answer different questions.

## Evidence boundaries

The visualization run can use three 1/30-second physics steps per 10 Hz steering command. It has its own telemetry and may differ from the 10 Hz benchmark. Presentation footage is never substituted for a benchmark row. A second recording at the benchmark tick rate can be checked against the corresponding row. These experiments are on a single track, a single start grid and one engine version. They cannot establish transfer to new tracks, vision-only driving or real-world vehicles.

## Process isolation

A development probe repeated seed 601 with the rule controller. Reusing an engine process did not always reproduce the same trajectory. The underlying cause is unresolved. Training and its periodic checkpoint validation run in one process per training run, so this validation is only a screening signal. For the 40-seed deployment panel, all formal tests and the extra evaluation, each race runs once in a fresh process. The Linux fork server warms the numeric coordinate transforms only. The engine starts inside the child. See [the repeated-reset audit](../results/repeatability.csv).

## Additional diagnostics

These checks are independent of selection and of the primary targets. They use the frozen deployment and the original 30 matched seeds at level 1.

- On Lighthouse, replay the chosen policy. At every tactical decision compute a second forward pass on the same observation with the opponent block zeroed. Report how often the greedy action changes. Split by whether any rival is within 10 m in the kart's local horizontal plane. These are repeated observations within trajectories, not independent samples.
- Rerun the same weights with that block zeroed for the whole race. This input intervention can induce distribution shift. Compare it separately from training a masked agent from scratch.
- Transfer the frozen deployment and the fixed rule to Hacienda and Snow Peak for one lap each. Keep the controller, physics step, grid, clock and timeout unchanged. These two layouts are exploratory stress tests. Report all results by track with no retraining or data-dependent track selection.
- Select a presentation run from a separate set of 48 fresh engine seeds starting at 12000. Prefer a win with three confirmed passes and a close contest. Save the candidate table and identify the chosen seed. No footage is used to select a model or infer an aggregate win rate.

# Follow-up study · Lighthouse racing line

The original benchmark stays fixed. Two observations motivated a follow-up. The tuned rule matched the selected Double DQN's 18 wins over 30 level-1 races. It also won more often at level 2. This raised a practical question. Can better steering and drift timing improve the same frozen policy?

## What changes

Keep the trained `full-73` parameters, 40 policy inputs, greedy nine-way decision and three-tick hold. In the **control layer only**, add 22 piecewise-linear lateral corrections at 40 m intervals of the Lighthouse circuit. The Gym observation exposes current distance down the track. It indexes the correction, wrapping after 880 m. There is no query for seed, rank, future kart positions or test outcomes. The controller still follows local geometry and respects the road width. The tuned line is for this track only.

The other 15 variables control a bend-dependent offset, preview, steering gain, skid threshold and duration, drift cooldown, nitro, lateral slew, edge clearance, lane shift and speed thresholds. The zero vector recovers the original settings. See [physical units and bounds](../src/line.py).

## Optimization and model selection

A diagonal Gaussian cross-entropy search samples 32 parameter vectors per generation, including the current mean and the original controller. Measure the eight best candidates by mean cost, then smooth the mean and standard deviation estimates. Use one search seed, 426. The first 12 generations use a solo lap on levels 1 and 2. The next 16 use three paired race seeds per generation on both levels with three native rivals. The initial policy is frozen throughout. Search workers can reuse engine processes, so search scores are only a training signal.

A finish costs its time in seconds, or 150 for a timeout, plus eight times the off-road fraction and four per rescue. Traffic adds 1.8 times finishing positions below first and 0.7 for missing the win. These are episode costs for direct policy search. No gradients are propagated through the simulator.

After fitting, compare five controllers on 20 new seeds at both levels, in independent processes. Candidates are the original, the mean after solo generation 12, and means after traffic generations 4, 10 and 16. Order by completion, win rate, lower mean rank and lower mean time, in that order. Keep the first exact tie. Freeze the result with the winning parameters before testing.

## Fresh test

Disjoint engine seeds start from wrapper seed 21000, excluding the initial experiment, camera seeds and development probes. The first 60 unique seeds are for fitting, the next 20 for validation and the following 100 for the new test. Report the four cells of a factorial design with the same seeds per level.

| Low-level control | Fixed center / attack | Frozen Double DQN |
| --- | --- | --- |
| Original | rule | deployed |
| Validation-selected profile | line-rule | line-ddqn |

This is 800 test races. Bootstrap paired seeds, independently per difficulty. This follow-up is track-specific, conditional on one fitted profile, and was designed after the original study. Do not pool the two studies or infer cross-track transfer for the line profile.

## Separate initialization diagnostic

The untrained version of the selected network also won the 30 fps showcase seed. To avoid drawing a conclusion from one entertaining run, reconstruct the three one-step full-observation networks at initialization, before gradient updates. Greedy actors retain the same controller. Compare against their trained versions on the original 150 paired level-1 seeds. This is an explicitly post-hoc check. It does not enter either deployment decision.

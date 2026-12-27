# Does reacting to traffic help at eight key points?

> **Follow-up protocol.** The [solo search](../results/solo.npz) and [development sweep](../results/sector-dev.csv) are available for inspection. They support the choice of controls. Claims about learned behavior require the separate qualification and test stages below.

This follow-up races from fourth on Lighthouse against three native drivers at level 2. It asks two questions in order.

1. Does a PPO policy that can see traffic, items and vehicle state win more often than the same steering controller with its default options?
2. Is that policy better than a PPO policy that sees only which gate it has reached?

Both policies use the same responsive steering and item safeguards. Even the gate-only policy can react through that shared control layer. The second comparison isolates access to context at the **option selection** stage. It cannot identify the contribution of any particular sensor.

## Where the controller comes from

The [solo search](../scripts/solo_search.py) explored 100 continuous controls in a one-kart level-1 setting. Twelve global parameters govern steering, drift and boost. The other 88 adjust offset and drift thresholds at 20 m knots. The [search archive](../results/solo.npz) retains 85 populations of 21 candidates and their six elites. Replaying the search with the saved scores reconstructs all proposals and the original log digest. Those races reused three simulator processes. A new simulation can diverge even at a fixed seed.

The fixed **ARC** control blends the best profiles from zero-based generations 12 and 84 over 275–300 m. It aims at the twin nitro pickups, limits the rate of boost requests, and steers through the late chicane before drifting into the last hairpin. We developed these heuristics using the training pool. Solo time, profile choice and development wins do not count as evidence on the evaluation panel.

The **safe** control adds item handling. It can change line if a switch has turned a pickup into a hazard, delay a speed boost while turning, wait briefly for a target, and release the fire button between requests. The name describes intent. Collisions and missed pickups still occur. This control always chooses option 0. It is the direct baseline for PPO. The ARC comparison changes several heuristics at once.

## Eight choices per lap

The first observed crossing of each threshold triggers one choice. Backtracking never resamples it. The [controller](../src/sectors.py) updates steering every 100 ms while respecting the chosen option. Distances are specific to this track and describe the triggering observation, with up to one control tick of overshoot.

| Trigger | 0 · default | 1 | 2 |
| ---: | --- | --- | --- |
| 72 m | Apex | Tighter entry | Wider entry |
| 135 m | Normal arc | Inside bottle | Outside line |
| 219 m | Normal arc | Left bottle | Wider exit |
| 300 m | Normal arc | Delay drift | Turn later |
| 478 m | Read the items | Commit to the bottle line | Aim through the gap |
| 520 m | Early attack | Delay drift | Save boost for the exit |
| 684 m | Normal arc | Earlier left | Hold right |
| 755 m | Cut inside | Skip drift | Late apex |

The input contains eight gate indicators plus 56 features from the current observation and controller history. These include forward and side speed, heading, upcoming bends, energy, drift cooldown, inventory, nearby items, and relative position and motion for up to three karts. Neither variant observes the race seed, engine rank, global pose or final result. In the static variant the last 56 inputs are zero for the policy and value networks. The driver still observes the road. Both variants use two tanh hidden layers of widths 64 and 32. The initial policy favors option 0 with probabilities (0.75, 0.125, 0.125).

## Learning from the finishing position

Each arm gets three initialization seeds (17, 37 and 73), each with 128 batches of 32 complete races at level 2. The same 4,096 training seeds are shuffled per initialization and shared across arms. The safe baseline runs once per seed. All 28,672 starts use independent engine processes, including the 4,096 baseline races. Development simulations, validation, tests and the earlier solo search are extra.

Only first place is rewarded. Timeouts count as losses. Each visited gate receives the same terminal target, equivalent to an undiscounted return with no intermediate rewards. Let W be the sampled win indicator and B the fixed safe driver's win on that engine seed. The target is

```text
Y = W − β (B − mean_past(B))
β = clip(cov_past(W, B) / var_past(B), 0, 1)
```

Use β = 0 for the first 128 races and when past B has zero variance. The coefficient and centering mean use earlier batches of that run only. B is independent of the learner's sampled action for that seed. Subtracting it can reduce variability when outcomes correlate. Clipping, normalization and the learned critic mean there is no guarantee of variance reduction. There is no bonus for passing, drifting or taking a pickup. The fixed control and the other drivers' results are never required at inference.

The critic fits Y. PPO standardizes the pre-update advantage Y − V(s) across visited gates and uses the clipped probability ratio with an annealed entropy bonus. The sampled KL estimate is checked after each minibatch. Its threshold stops further updates and can be crossed by the last step. See the [settings](../configs/sectors.json), [PPO update](../src/sector_ppo.py) and [training loop](../scripts/train_sectors.py).

## Freeze before testing

Use distinct 16-bit engine identities after removing the training pool and all previous development, validation, test and camera panels. The [split generator](../scripts/sector_eval.py) starts at wrapper seed 61,000. Use the same fresh races for every method within each stage.

| Stage | Engine seeds | Entries | Races |
| --- | ---: | ---: | ---: |
| Screen | 96 | 4 checkpoints × 6 runs | 2,304 |
| Qualify | 192 | 6 selected runs + 2 within-mode votes | 1,536 |
| Test | 1,000 | 8 finalists + 5 references | 13,000 |
| Camera | 40 | Context winner, separate 30 Hz scout | 40 |

Screen batches 32, 64, 96 and 128 within each run. For both stages maximize finishes, wins, lower rank and lower time in order, counting a timeout as 150 seconds. Resolve exact ties by the saved order. Votes average the three members' probability vectors before taking the argmax. Freeze the best context candidate and best static candidate at qualification. Report the overall qualification winner separately. No test statistic participates in selection. All learned entrants use greedy actions in formal evaluation.

Each finished sector race must record exactly eight options. A timeout can record a prefix. Reference drivers without gate decisions leave this field empty. Once testing completes, `tested.json` binds the SHA-256 digests of `frozen.json` and `test.csv`. A partial or changed table then fails verification.

The five references are safe, ARC, the earlier fixed Sprint rule, its level-2 qualification winner, and the built-in AI driving the same last-place kart. The last three help compare entire systems. Steering, training budgets and action frequency differ across systems.

The primary endpoint is the paired win-rate difference between the frozen context winner and safe. The secondary contrast compares the two mode winners. Compute percentile intervals with 10,000 bootstrap resamples of engine seeds. Use the exact two-sided McNemar test on discordant wins for single policies. Additional comparisons are exploratory and p-values unadjusted. For mode means, average three non-voting policies on each seed before resampling. Intervals describe uncertainty over race scenarios for these fitted policies. A win on a selected camera run has no bearing on these estimates.

## Reproduce

```bash
python -m scripts.solo_test results/solo.npz
python -m scripts.train_sectors --smoke --workers 2
python -m scripts.train_sectors --workers 6
python -m scripts.train_sectors --export runs/sectors-eval
python -m scripts.sector_eval --workers 6 --out runs/sectors-eval
python -m scripts.sector_analysis --out runs/sectors-eval
```

Use `--resume` to replay completed training batches and continue. Evaluation requires the earlier Sprint bundle in `results/sprint/`. After exporting the sector data, `python -m scripts.train_sectors --verify runs/sectors-eval` replays the logged behavior probabilities, sampling RNG, return calculation and every PPO update without the game. It checks exact actor bytes at the archived checkpoints. This replay requires the same numerical stack and a compatible CPU. It verifies optimization against the stored transitions. Independent simulator reruns test the transitions themselves.

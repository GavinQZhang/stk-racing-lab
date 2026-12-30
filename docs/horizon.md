# Does a short lead survive the rest of the race?

The [split-screen film](../media/horizon.mp4) shows a kart losing ground under a lift command and then moving ahead once the policy resumes. The pair was picked because of that outcome. It motivates a post hoc check on the entire existing [held-action panel](branches.md). These comparisons describe a frozen policy and 12 engine seeds. They do not estimate a new driver's overall win probability.

**Nine of 192 splits reversed. All nine had the same win or loss outcome for both tactics.** Lift was behind at 1.2 seconds in 118 splits. Of these, nine moved ahead by 3.0 seconds. In seven of the nine, both branches went on to win their respective race. In the other two, neither won. The nine examples cover six distinct engine seeds. That is too little evidence to rule out a change in the eventual winner in other races.

![All 192 comparisons with the finish results of the nine reversals](../media/horizon.png)

| Difficulty | Early deficit | Reversal among all | Reversal among deficits | Both won after reversal | Neither won after reversal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 41/96 | 5/96 | 5/41 | 4/5 | 1/5 |
| 2 | 77/96 | 4/96 | 4/77 | 3/4 | 1/4 |
| Together | 118/192 | 9/192 | 9/118 | 7/9 | 2/9 |

Across all starts the frequency is 4.7% (95% interval 2.1–7.8%). Among early deficits it is 7.6% (3.3–11.9%). Looking at **all** 192 finish pairs, lift alone won 12 and cruise alone won 25, both won 95 and neither won 60. [Counts and intervals](../results/held-finish/reversal.csv) · [Individual splits](../results/held-finish/contexts.csv) · [All 1,728 races](../results/held-finish/races.csv)

## When different tactics send the same controls

Replaying actions 3 and 4 for every split produced 384 fresh starts. At **27 of 192** points the two labels led to identical steering, throttle, brake, nitro, drift, fire and rescue requests on every one of the 12 ticks. The remaining 90 features after removing the previous action and the four step rewards agreed exactly. This happened at 20 points on level 1 and seven on level 2.

The model still preferred cruise at 26 of those 27 points. Its average absolute predicted gap was **0.7273** in units of discounted reward, against zero measured difference. For instance, on level 1, seed 51000, after ten decisions, the model favored cruise by 0.9243. A distinct tactic label can have zero short-term effect when the controller never acts on its different settings. The model receives the label at each step and has no constraint enforcing equal predictions in such cases.

This is a post hoc check on a subset identified from the observations. Identical requests over 1.2 seconds do not imply that the complete hidden engine states or all subsequent actions match. The previous action is part of the next policy input. [Per-pair control differences](../results/held-controls/contexts.csv) · [Raw control arrays](../results/held-controls/controls.npz) · [Field order and source hashes](../results/held-controls/tested.json)

## What counts as a reversal?

At the same starting point, compare two options with the same baseline lateral target. Action 3 uses the lift preset and action 4 uses cruise. The [controller](../src/sprint.py) sets their speed thresholds to 24 and 31 m/s respectively. Above that threshold it releases the throttle and a further 5 m/s triggers braking. Only cruise allows a new drift or nitro use in this pair. An existing drift can continue under either preset. The difference therefore includes several control changes. Both branches continue to steer from their own observations.

1. After four decisions (1.2 s), mark the lift branch as behind if its measured discounted reward is lower by more than 0.000001 **and** it trails the cruise branch by more than 0.5 m of track progress.
2. Restore the frozen actor for both runs. After ten decisions in total (3.0 s), count a reversal if the previously trailing lift branch is now more than 0.5 m ahead.
3. Record which runs win at the finish. Possible paired outcomes are lift only, cruise only, both and neither. Each branch races the same field of native opponents in its own process. The two player karts never race against one another.

Use all 192 starting points as the main denominator. Also report the conditional rates among the points with an early deficit and among the reversals. Keep the two difficulty levels visible. A lead at 3.0 s is an intermediate outcome. It carries no guarantee of a later win.

## Four ways to choose a tactic

Choosing the top forecast increased the initial 1.2-second reward by 0.101 over an equal mix of the nine options. On these same starts, the win-rate change was +1.22 percentage points (95% interval −2.49 to +4.57). Relative to fixed attack it was −1.04 points (−5.73 to +4.17). Even choosing by *measured* short reward, which uses future information, gave only +1.22 points versus the equal mix (−2.37 to +4.86). The [paired results](../results/held-finish/gains.csv) leave open whether this short score improves final win rates.

Each of 12 engine seeds is used at two levels and eight prefix lengths. At each of these 192 points all nine tactics are available. Replay the approach independently for every tactic and check the recorded context hash, five state vectors and four rewards against the original archive. A mismatch stops the run. All nine continuations use the same greedy actor from the fifth decision to the finish.

- **Model** maximizes the forecast over four repeated commands. Use unrounded predictions and break ties by lowest action index.
- **Actor** repeats the deployed actor's initial preferred tactic four times. During normal racing it could reconsider after each decision.
- **Fixed 5** holds baseline attack.
- **Measured top** maximizes the observed reward over the initial four commands. This retrospective reference requires information from the future. Average over exact ties without looking at later race results.

For each choice compare its four-step reward, return from intervention to finish, win indicator and final rank with the mean over the nine actions. Also compare the model directly with the two available controls. All differences are oriented so that positive favors the selected tactic. For rank this means reference rank minus selected rank. The four-step score reads the original float32 rewards. The full remaining return starts at the split, uses native double rewards, discounts by 0.993 per decision and includes the actual training finish bonus.

Group the eight prefixes and both difficulties by engine identity when drawing the 10,000 paired bootstrap samples. A small conditional group may have too few distinct identities for a useful interval. Report empty denominators as missing and retain the number of valid bootstrap draws.

## Repeat the check

Run in the [pinned environment](reproduce.md) with the game data installed. Use a separate output directory. The second command recomputes the original unrounded model forecasts and checks the four-step paired gains against the earlier study. The commands with `--verify` work on stored data.

```bash
python -m scripts.held_finish --out runs/held-finish --workers 3
python -m scripts.held_analysis --out runs/held-finish
python -m scripts.held_finish --out runs/held-finish --verify
python -m scripts.held_analysis --out runs/held-finish --verify
python -m scripts.held_controls --out runs/held-controls --workers 2
python -m scripts.held_controls --out runs/held-controls --verify
```

The [collector](../scripts/held_finish.py) saves the raw rewards and control-step traces in non-pickle arrays. The [analysis](../scripts/held_analysis.py) preserves the paired results by context. The headless panel uses 10 Hz engine steps. The illustrative film uses three 30 Hz substeps per control period and separate reserved camera seeds.

Read `return_4` in `races.csv` for the four-decision score. Use `tail_return` for the full discounted score from the split, including those four decisions. Both use the training reward. The columns `reward` and `env_return` refer to the entire race using the shared race audit and Gym reward respectively. Neither enters the reported return contrasts.

# The Lighthouse Cup

[**Watch the qualified driver**](https://gavinqzhang.github.io/stk-racing-lab/media/podium.mp4) · [Run a rematch](reproduce.md) · [Inspect any draw](https://gavinqzhang.github.io/stk-racing-lab/compare.html?p=cup&d=2&lang=en) · [Download sectors.zip](../agents/sectors.zip)

**Which package should start fourth?** We registered [the entries and draw counts](../configs/cup.json) before the Cup. The [qualification ledger](../results/cup/qualify.csv) has 3,072 starts. Context PPO won 199 of 256 races, gate-only PPO won 184 and the level-2 Sprint specialist won 175. We [locked the choice](../results/cup/frozen.json) and evaluated all 12 packages plus three controls on the same 1,000 new engine identities. The [150-draw Sprint study](sprint-protocol.md) and [earlier sector study](sectors.md) use separate panels.

## Level 2 on Lighthouse

| Driver | Wins | Finishes | Mean rank ↓ | Passes per lap | Off road |
| --- | ---: | ---: | ---: | ---: | ---: |
| Context PPO, qualified pick | 801 | 1000 | 1.370 | 2.780 | 4.18% |
| Gate-only PPO | 766 | 1000 | 1.435 | 2.736 | 4.31% |
| Safe | 748 | 1000 | 1.482 | 2.733 | 4.51% |
| Sprint level-2 SAC | 649 | 1000 | 1.665 | 2.631 | 2.02% |
| Sprint rule | 532 | 1000 | 1.898 | 2.524 | 5.24% |
| Native AI in fourth | 260 | 1000 | 2.418 | 2.247 | 1.88% |

**Primary comparison.** The pick and Safe share steering and item safeguards. Safe always requests the default choice at the eight gates. Both won 706 starts. Only the pick won on 95, only Safe on 42 and neither on 157. The difference was **+5.3 percentage points** (paired 95% interval +3.0 to +7.6). The selected driver finished 1,000 times and completed three confirmed passes in 813 races. Off-road time averaged 4.18% versus 4.51% for Safe. Each race is one lap, so longer-term safety, other tracks and new training runs remain open questions.

The earlier [sector panel](../results/sectors/paired.csv) gave the same 53-win difference, with 96 gains and 43 losses. Here the corresponding counts are 95 and 42. The two sets of 1,000 engine identities are disjoint. They test the same trained drivers, so this is a replication over race conditions only.

[![The 12 packages and three controls, with identical packages grouped](../media/cup.png)](../results/cup/summary.csv)

[Raw races](../results/cup/test.csv) · [Test digests](../results/cup/tested.json) · [Paired intervals](../results/cup/paired.csv) · [Split and package hashes](../results/cup/manifest.json)

On the very first draw, [70310](https://gavinqzhang.github.io/stk-racing-lab/compare.html?p=cup&d=2&s=70310&lang=en), Safe won while the pick finished third. [70327](https://gavinqzhang.github.io/stk-racing-lab/compare.html?p=cup&d=2&s=70327&lang=en) is the first example in the opposite direction. These examples are selected for inspection and carry no extra statistical weight. The [rematch tool](../scripts/cup_rematch.py) verifies the files and compares each replay field, including pass timestamps.

```bash
python -m scripts.cup --verify
python -m scripts.cup_rematch --seed 70310 70327
```

## Register the drivers

| Download | How the actor qualified |
| --- | --- |
| `stk-racing-lab.zip` and `lighthouse.zip` | Same [Double DQN](protocol.md), with original and [optimized steering](line-study.md) |
| `sprint.zip`, `level-1.zip`, `level-2.zip` | Overall and difficulty-specific [Sprint selections](sprint-protocol.md) |
| `ppo-short.zip`, `clone.zip`, `world.zip`, `warm.zip` | One screen-selected actor per [timing arm](imagination.md) |
| `adapt.zip` | Qualified after [level-2 adaptation](transfer.md) |
| `sectors.zip` and `sectors-static.zip` | [Eight decisions](sectors.md) with context or gate identity alone |

The overall and level-1 Sprint files are byte-for-byte identical. Both race in
full. The verifier requires their ordered outcomes to match. This gives twelve
packages representing eleven distinct drivers. The [single-run line
probe](line-probe.md) and the larger six-run protocol are separate from the cup.

## Lock one recommendation

1. Rebuild each package from frozen local weights and compare the complete ZIP.
   Run the official actor on every control tick. The [race worker](../scripts/cup_race.py)
   runs the corresponding source actor on those same observations and rejects
   any command disagreement. Each start gets a fresh process.
2. Start fourth against three native drivers on Lighthouse for one lap at level 2.
   Use the same 256 qualification draws per package. Maximize finishes first,
   then wins, then minimize rank sum and total time. Count a timeout as rank
   five and 150 seconds. Exact ties use registration order.
3. Record the selected name, scores and input digests **before** starting the
   test. Test all downloads and three controls on the same 1,000 new draws.
   Never replace the qualified choice with the best score on this panel.
   Reserve another 48 identities for possible filming. The [split
   generator](../scripts/cup.py) excludes earlier panels at the 16-bit engine
   level. These draws test scenarios on the same track and difficulty.
4. Use [Safe](sectors.md), the fixed Sprint tactic and the engine AI as separate
   references for the fourth kart. The primary endpoint is the qualification
   winner's win rate minus Safe's. Only some policies share Safe's steering
   layer. Differences between systems also reflect steering and training budget.
   The other comparisons are descriptive.

Individual win intervals are Wilson 95% intervals. Differences use 10,000
paired bootstrap samples of engine identities. They measure variation over
these scenarios for these trained actors. Repeating the training can produce
different policies. A confirmed pass requires at least a second in front of a
rival and is counted once per rival. Three passes do not guarantee a win.

## Reproduce

The small smoke test uses two original ZIPs and familiar draws. It exercises
the loader and freeze boundary. It cannot be counted as a cup result.

```bash
python -m scripts.cup --smoke --out runs/cup-smoke --workers 2
python -m scripts.cup --smoke --out runs/cup-smoke --verify
```

With all registered ZIPs and study files installed, run 3,072 qualification
starts and 15,000 test starts. Use a new directory for an independent rerun.
The same command resumes only a continuous, verified prefix of the race table.

```bash
python -m scripts.cup --out runs/cup --stage qualify --workers 6
python -m scripts.cup --out runs/cup --workers 6
python -m scripts.cup --out runs/cup --verify
```

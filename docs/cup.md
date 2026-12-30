# The Lighthouse Cup

Which downloadable driver would you choose before seeing the race? This protocol
fixes the [entry list and draw counts](../configs/cup.json) before the cup begins.
Testing requires every registered package, including the transfer and sector
finalists. The [150-draw Sprint results](sprint-protocol.md) measure a separate
competition.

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

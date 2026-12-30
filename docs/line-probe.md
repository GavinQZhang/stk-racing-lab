# Does a lap objective move the racing line near 300 m?

This single-run probe uses the first run of the [whole-line design](free-line.md).
The [registered choice](../configs/line_probe.json) fixes the race objective,
initialization 17 and final batch 128 before training. No checkpoint, direction
or region is selected by looking at its test score. The larger comparison of
two objectives with three runs each remains a separate protocol.

Start with the safe steering controller and 44 zero corrections, one every 20 m.
At each update, perturb the whole track in 16 directions. Evaluate both signs
of each direction from the same grid. Apply the [optimizer](../src/free_line.py)
to the paired returns. This takes 4,096 starts on 2,048 distinct engine seeds.
The objective includes wins, finish position, time and time off the road.
The training inputs contain neither the hand-coded gate-four correction nor a
reward for any particular corner. The steering layer already knows the track.

On the 512 engine identities reserved for the whole-line test, race the final
line, the unchanged safe controller and the same final line with just the
300, 320, 340 and 360 m knots set back to zero. Each trial begins in fourth
against three native drivers at level 2. The primary contrast is the win-rate
difference against safe. The secondary contrast measures the effect of retaining
the four knots, including effects on subsequent traffic. Interpolation also
changes the adjacent intervals. Use paired 95% bootstrap intervals over engine
seeds. Report the learned signs and magnitudes whether or not the car improves.

This panel is reserved in the cup split. Reusing it in a larger whole-line
study would make that study dependent on this one. The learned target is a
correction to a track profile. It neither specifies an actual wheel trajectory
nor proves that the kart delayed the start of its turn.

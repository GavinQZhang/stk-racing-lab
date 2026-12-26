"""Verify that actions reach the last kart and check the optional camera."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.race import command, make_race, reset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path)
    args = p.parse_args()
    env = make_race(render="offscreen" if args.image else "none")
    base = env.unwrapped
    try:
        s = reset(env, 42)
        print(
            "Initial world",
            base.track.length,
            base.config.seed,
            [(k.id, k.position, k.kart_type, k.location) for k in base.world.karts],
        )
        print("Space", env.action_space)
        print("Observation", sorted(s.keys()), s["paths_width"][:2], s["paths_end"][:3])
        assert base.num_kart == 4 and not base.agent.use_ai
        assert env.action_space.contains(command())
        assert "action" not in s
        print("phase, time, steer, local speed, center offset, distance, position")
        xs = []
        start = time.monotonic()
        for steer in [0.0, -0.7, 0.7]:
            s = reset(env, 42)
            passed = 0
            for step in range(70):
                running = s["phase"] >= 2
                passed += int(running)
                a = command(steer if passed > 12 else 0, float(running))
                s, _, done, trunc, info = env.step(a)
                if step % 5 == 0:
                    print(
                        s["phase"],
                        round(base.world.time, 2),
                        float(a["steer"][0]),
                        s["velocity"],
                        s["center_path_distance"],
                        round(info["distance"], 2),
                        info["position"],
                    )
                if passed == 17:
                    xs.append(float(s["center_path_distance"][0]))
                    if args.image and steer == 0:
                        from PIL import Image

                        frame = np.array(base._stk.race.render_data[0].image)
                        print(
                            "frame stats",
                            frame.shape,
                            frame.min(),
                            frame.max(),
                            frame.std(),
                        )
                        Image.fromarray(frame).save(args.image)
                        assert frame.std() > 5
                    break
                assert not (trunc or done)
            assert info["distance"] > 0
        print("signed offsets", xs)
        assert len(xs) == 3 and (xs[1] - xs[0]) * (xs[2] - xs[0]) < 0
        print(json.dumps({"result": "SMOKE OK", "elapsed": time.monotonic() - start}))
    finally:
        env.close()


if __name__ == "__main__":
    main()

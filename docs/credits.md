# Credits and sources

SuperTuxKart contributors created the game, track, vehicles and artwork visible in this project. The recordings use SuperTuxKart 1.5 data and the Python engine bindings. The repository includes the racing policies, training code, experiment records and silent captures. Install the game data separately using the [setup guide](reproduce.md#setup). No game executable, soundtrack, game data pack or third-party trained policy is bundled.

## Where the demonstrations come from

- **Races.** The [race setup](../src/race.py) puts Tux fourth behind GNU, Konqi and Xue. Native opponents use the simulator's AI. The [pass counter](../src/metrics.py) uses race progress and rank. The [Cup](cup.md) races the packaged drivers and checks their commands against the Python implementations.
- **Training.** The [demonstration arm](../scripts/efficiency.py) uses the project's frozen Double DQN policy with Sprint steering as its teacher. The [solo search](../scripts/solo_search.py) supplies steering profiles for [Sector PPO](sectors.md) and the [whole-line probe](line-probe.md). The eight gate locations and their options are hand-designed. The context policy learns which option to request.
- **Interactive pages.** The [comparison page](../scripts/explorer.py) reads saved race rows. The [lap challenge](challenge.md) combines trajectories recorded from 6,561 plans on one draw. The [nine-way comparison](choices.md) shows separate engine runs with matching histories. These pages work offline from the archived data.
- **Editing.** The project adds telemetry panels, captions, chapter titles and synchronized views. The GIFs use frames from the race captures. The [recording notes](recordings.md) distinguish scouting runs, recorded takes, slow motion and holds. The [82-second film's edit list](../media/story.json) identifies the source clips and frame ranges.

## Artwork visible in the recordings

Paths below are relative to `data/` in the [SuperTuxKart 1.5 distribution](https://supertuxkart.net/Download). The table summarizes the track and kart notices. Consult the individual files for the terms attached to each asset.

| Component | Artists and contributors | Source in the 1.5 data tree |
| --- | --- | --- |
| Lighthouse | Jean-Manuel Clémençon, Matthew Trescott and the track team | `tracks/lighthouse/licenses.txt` · CC BY-SA 4.0 |
| Tux | Julian Schönbächler, Anthony Carré, Benau | `karts/tux/licenses.txt` · CC BY-SA 3.0, GPL 2.0 and public domain |
| GNU | ZAQraven, Typhon306, Anthony Carré | `karts/gnu/licenses.txt` · public domain and GPL 2.0 |
| Konqi | ZAQraven and Benau | `karts/konqi/licenses.txt` · CC BY-SA 3.0 |
| Xue | JunglePenguin, Jean-Manuel Clémençon, Allegorithmic, Totoplus62, Néd J. Édoire, Vincent Lejeune and the SuperTuxKart team | `karts/xue/licenses.txt` · CC BY-SA 3.0 and 4.0 |

The notices refer to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and [GPL 2.0](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html). The overlays use locally installed Lato, DejaVu Sans Mono and Noto Sans CJK.

## Software

- [SuperTuxKart](https://supertuxkart.net/) and [PySuperTuxKart2 0.7.4](https://pypi.org/project/PySuperTuxKart2/0.7.4/) provide the simulator. The [skidding implementation](https://github.com/bpiwowar/pystk2/blob/v0.7.4/src/karts/skidding.cpp) informed the low-level steering compensation.
- [pystk2-gymnasium 0.10.1](https://pypi.org/project/pystk2-gymnasium/0.10.1/) provides the environment, observation interface and standard ZIP-agent launcher. See its [race source](https://github.com/bpiwowar/pystk2-gymnasium/blob/v0.10.1/src/pystk2_gymnasium/envs.py).
- Gymnasium's [time-limit guidance](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) informs bootstrapping at truncation.
- PyTorch trains the networks, NumPy runs the exported policies, and Matplotlib and Pillow generate figures and overlays. [Pinned Python versions](../configs/linux-cpu.lock) accompany the repository. FFmpeg encodes and decodes the movies, and FFprobe checks the stream metadata.

## Methods and reading

- **Steering and Q-learning.** R. Craig Coulter's [pure pursuit report](https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/) describes the tracking principle. Hado van Hasselt, Arthur Guez and David Silver's [Double Q-learning paper](https://arxiv.org/abs/1509.06461) informs the [first benchmark](protocol.md).
- **Actor–critic training.** The [Sprint learners](../src/actor_critic.py) draw on John Schulman and colleagues' [PPO](https://arxiv.org/abs/1707.06347) and [generalized advantage estimation](https://arxiv.org/abs/1506.02438), Tuomas Haarnoja and colleagues' [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) and Petros Christodoulou's [discrete SAC](https://arxiv.org/abs/1910.07207).
- **Learning through a model.** Qiayuan Liao and colleagues' [SuperMimic](https://arxiv.org/abs/2610.28480) inspired alternating real simulator data collection, dynamics fitting and actor updates through short forecasts. The [racing experiment](imagination.md) uses discrete actions and trains its own model. Its straight-through estimator draws on Eric Jang, Shixiang Gu and Ben Poole's [Gumbel-Softmax](https://arxiv.org/abs/1611.01144). Training times here apply to the racing setup alone.
- **Model-assisted transfer.** Shixiang Gu and colleagues' [Q-Prop](https://arxiv.org/abs/1611.02247) motivates an action-dependent control variate. The [level-transfer study](transfer.md) uses a [one-step table over nine actions](../src/control_variate.py) with separate PPO clips. Difficulty changes both opponents and kart physics.

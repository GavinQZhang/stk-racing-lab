# Credits and sources

The project records the SuperTuxKart 1.5 world using the supplied game data and the Python engine bindings. SuperTuxKart and the related artwork belong to their respective contributors. No game data pack, soundtrack, executable or third-party trained model is included. The MP4s are silent captures, with a custom timing panel. The GIF is a short conversion of the same race. The montage adds editorial cards and a synchronized comparison.

## Artwork visible in the recordings

The notices below refer to the per-file credits in the [SuperTuxKart data distribution](https://supertuxkart.net/Download). Check the indicated files for the complete per-asset terms. The credits do not relicense the upstream work.

| Component | Artists and contributors | Source in the 1.5 data tree |
| --- | --- | --- |
| Lighthouse | Jean-Manuel Clémençon, Matthew Trescott and the track team | `tracks/lighthouse/licenses.txt` · CC BY-SA 4.0 |
| Tux | Julian Schönbächler, Anthony Carré, Benau | `karts/tux/licenses.txt` · CC BY-SA 3.0, GPL 2.0 and public domain |
| GNU | ZAQraven, Typhon306, Anthony Carré | `karts/gnu/licenses.txt` · public domain and GPL 2.0 |
| Konqi | ZAQraven and Benau | `karts/konqi/licenses.txt` · CC BY-SA 3.0 |
| Xue | JunglePenguin, Jean-Manuel Clémençon, Allegorithmic, Totoplus62, Néd J. Édoire, Vincent Lejeune and the SuperTuxKart team | `karts/xue/licenses.txt` · CC BY-SA 3.0 and 4.0 |

For the applicable game artwork, see [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and [GPL 2.0](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html). Fonts in the overlays use locally installed Lato, DejaVu Sans Mono and Noto Sans CJK.

## Software and technical reading

- [SuperTuxKart](https://supertuxkart.net/) and [PySuperTuxKart2 0.7.4](https://pypi.org/project/PySuperTuxKart2/0.7.4/) provide the simulator. The [skidding implementation](https://github.com/bpiwowar/pystk2/blob/v0.7.4/src/karts/skidding.cpp) informed the low-level steering compensation.
- [pystk2-gymnasium 0.10.1](https://pypi.org/project/pystk2-gymnasium/0.10.1/) provides the environment, observation interface and standard ZIP-agent launcher. See its [race source](https://github.com/bpiwowar/pystk2-gymnasium/blob/v0.10.1/src/pystk2_gymnasium/envs.py).
- Hado van Hasselt, Arthur Guez and David Silver, [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461).
- Gymnasium, [Handling Time Limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
- R. Craig Coulter, [Implementation of the Pure Pursuit Path Tracking Algorithm](https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/).
- John Schulman and colleagues, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) and [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
- Tuomas Haarnoja and colleagues, [Soft Actor-Critic](https://arxiv.org/abs/1801.01290), and Petros Christodoulou, [Soft Actor-Critic for Discrete Action Settings](https://arxiv.org/abs/1910.07207).
- Qiayuan Liao and colleagues, [SuperMimic](https://arxiv.org/abs/2610.28480). The racing adaptation uses learned transition gradients and validates the policies in the game.
- Eric Jang, Shixiang Gu and Ben Poole, [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144).
- Shixiang Gu and colleagues, [Q-Prop](https://arxiv.org/abs/1611.02247), for the idea of an analytic control term in a sampled policy gradient. The harder-opponent study uses a model-derived discrete control table with separate PPO clips.

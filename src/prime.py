"""Warm only numeric kernels in the Linux fork server, never the STK world."""

import numpy as np
from pystk2_gymnasium.utils import rotate, rotate_batch

q = np.array([1, 0, 0, 0], np.float32)
rotate(np.zeros(3, np.float32), q)
rotate_batch(np.zeros((3, 3), np.float32), q)

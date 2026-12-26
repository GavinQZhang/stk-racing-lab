"""Keep every item, steering and drift rule fixed while the racing line changes."""

from scripts.sector_rollout import sample as race
from src.free_line import apply


def sample(job):
    profiles, residual, seed = job
    row, _ = race((apply(profiles, residual), "safe", (), seed, None))
    return row

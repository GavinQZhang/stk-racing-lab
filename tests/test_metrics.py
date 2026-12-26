from src.metrics import Duel, wrap
from src.race import TEST, VALID, race_seed, training_seeds


def test_crossing_line_in_both_directions():
    assert wrap(1 - 599, 600) == 2
    assert wrap(599 - 1, 600) == -2


def test_no_credit_for_flicker_or_double_count():
    d = Duel()
    seq = [
        (-3, False),
        (2, True),
        (-1, False),
        (1, True),
        (2, True),
        (3, True),
        (-2, False),
        (1, True),
        (2, True),
        (2, True),
    ]
    assert [i for i, (x, a) in enumerate(seq) if d.update(x, a, i / 2)] == [5]


def test_lap_time_or_shortcuts_are_not_a_pass():
    d = Duel(armed=True)
    assert not d.update(5, True, 1)
    assert not d.update(6, True, 2, valid=False)
    assert not d.update(5, True, 3)


def test_disjoint_engine_seeds():
    ids = [race_seed(i) for i in (*training_seeds(), *VALID, *TEST)]
    assert len(set(ids)) == len(ids)

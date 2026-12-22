import numpy as np

from tpeleak.data import split_per_person

LABELS = np.repeat(np.arange(5), [20, 23, 31, 40, 40])


def test_split_is_a_partition_with_everyone_on_both_sides():
    tr, te = split_per_person(LABELS, 0.25, 0)
    assert np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(len(LABELS)))
    for person in np.unique(LABELS):
        n = (LABELS == person).sum()
        assert (LABELS[te] == person).sum() == int(round(n * 0.25))
        assert (LABELS[tr] == person).any()


def test_split_follows_the_seed():
    a, b = split_per_person(LABELS, 0.25, 1), split_per_person(LABELS, 0.25, 1)
    assert np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], split_per_person(LABELS, 0.25, 2)[1])

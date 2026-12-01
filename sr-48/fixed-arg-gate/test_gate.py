import numpy as np
from gate import keep_pointer, validation_plan


def test_fixed_plan():
    offsets = [(0, 64), (64, 84), (84, 85), (85, 149)]
    cats = np.zeros(149, dtype=np.uint8)
    cats[1:64:2] = 6
    cats[86::2] = 7
    def plan(docs):
        return validation_plan(offsets, cats, docs, 16, 48, 5)
    a = plan(range(4))
    assert a == plan([3, 2, 1, 0, 0]) == plan([0, 1]) + plan([2, 3])
    assert [doc for doc, *_ in a] == [0, 3]
    for doc, lo, hi, pos in a:
        assert offsets[doc][0] <= lo < hi <= offsets[doc][1] and hi-lo == 16
        assert len(pos) == len(set(pos)) == 5
        assert all(0 <= p < hi-lo-1 and cats[lo+p+1] in (6, 7) for p in pos)
    assert not plan([1, 2])


def test_gate():
    assert keep_pointer(10, 9, 3)
    for a, b, n in [(10, 9, 0), (10, 10, 1), (9, 10, 1), (float('nan'), 9, 1), (10, float('inf'), 1)]:
        assert not keep_pointer(a, b, n)


def test_holdout_mapping():
    from gate import reserve_sources, retained_holdout
    a = reserve_sources(99, 12, 48)
    assert len(set(a)) == 12 and a == reserve_sources(99, 12, 48)
    kept = [i for i in reversed(range(99)) if i != a[1]]
    hold = retained_holdout(a, kept)
    assert tuple(kept[i] for i in hold) == a[:1] + a[2:]
    assert not set(kept[i] for i in hold).intersection(set(range(99)) - set(a))
    assert retained_holdout((), kept) == ()
    try:
        retained_holdout(a, [1, 1])
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate source row accepted')

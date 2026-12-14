import random

import numpy as np

from ragscope.seed import set_seed


def test_set_seed_reproducible():
    set_seed(7)
    a = (np.random.rand(3), random.random())
    set_seed(7)
    b = (np.random.rand(3), random.random())
    assert np.array_equal(a[0], b[0])
    assert a[1] == b[1]

"""StaticArray: content hashing, equality, immutability."""

import numpy as onp
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from formax.statics import StaticArray

int_arrays = hnp.arrays(
    dtype=onp.int64,
    shape=hnp.array_shapes(max_dims=2, max_side=6),
    elements=st.integers(-1000, 1000),
)


@given(int_arrays)
def test_equal_content_means_equal_hash_and_eq(a):
    x, y = StaticArray(a.copy()), StaticArray(a.copy())
    assert x == y
    assert hash(x) == hash(y)


@given(int_arrays)
def test_changed_content_breaks_equality(a):
    b = a.copy()
    b.flat[0] += 1
    assert StaticArray(a) != StaticArray(b)


def test_different_dtype_breaks_equality():
    a = onp.array([1, 2, 3])
    assert StaticArray(a) != StaticArray(a.astype(onp.float64))


def test_wrapped_array_is_immutable():
    x = StaticArray(onp.arange(3))
    with pytest.raises(ValueError):
        x.a[0] = 7


def test_asarray_round_trip():
    a = onp.array([[1.0, 2.0], [3.0, 4.0]])
    assert onp.array_equal(onp.asarray(StaticArray(a)), a)


def test_not_equal_to_raw_array():
    assert StaticArray(onp.arange(3)) != onp.arange(3)

"""Immutable, hashable numpy arrays for static pytree fields."""

import numpy as onp


class StaticArray:
    """An immutable numpy array that hashes by content.

    Wrapping index arrays in StaticArray is what lets FunctionSpace and
    Problem be leafless AND hashable pytrees, so they pass through ``jax.jit``
    as ordinary arguments (PHILOSOPHY §3). The hash is computed once at
    construction because ``__hash__`` runs on every jit dispatch.

    Attributes:
        a: The wrapped, read-only numpy array.
    """

    __slots__ = ("_a", "_h")

    def __init__(self, a: onp.ndarray) -> None:
        self._a = onp.ascontiguousarray(a)
        self._a.setflags(write=False)
        self._h = hash((self._a.shape, str(self._a.dtype), self._a.tobytes()))

    @property
    def a(self) -> onp.ndarray:
        return self._a

    def __array__(self, dtype=None, copy=None) -> onp.ndarray:
        del copy  # the wrapped array is immutable; sharing it is safe
        return self._a if dtype is None else self._a.astype(dtype)

    def __hash__(self) -> int:
        return self._h

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, StaticArray)
            and self._h == other._h
            and onp.array_equal(self._a, other._a)
        )

    def __repr__(self) -> str:
        return f"StaticArray(shape={self._a.shape}, dtype={self._a.dtype})"

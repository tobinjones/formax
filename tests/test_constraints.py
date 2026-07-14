"""Constraints: the affine prolongation and its deterministic transpose."""

import jax.numpy as jnp
import numpy as onp
import pytest
from hypothesis import given
from hypothesis import strategies as st

from formax import P1, Constraints, build_space, prolong, restrict, unit_square

NX, NY = 4, 3


def _setup(dirichlet):
    space, groups, coords0 = build_space(unit_square(NX, NY), P1)
    return space, coords0, Constraints.build(space, groups, dirichlet=dirichlet)


def linear_in_y(x, params):
    return x[:, 1]


def test_fixed_and_free_counts():
    space, _, cons = _setup({"left": 0.0, "right": 1.0})
    assert len(cons.fixed_idx.a) == 2 * (NY + 1)
    assert cons.n_free == space.n_dofs - 2 * (NY + 1)


def test_prolong_applies_scalar_values():
    space, coords0, cons = _setup({"left": 0.0, "right": 1.0})
    u = prolong(jnp.zeros(cons.n_free), coords0, space, cons, {})
    x = onp.asarray(coords0)
    assert onp.allclose(onp.asarray(u)[x[:, 0] == 0], 0.0)
    assert onp.allclose(onp.asarray(u)[x[:, 0] == 1], 1.0)


def test_prolong_applies_callable_values_at_dof_positions():
    space, coords0, cons = _setup({"left": linear_in_y})
    u = prolong(jnp.zeros(cons.n_free), coords0, space, cons, {})
    x = onp.asarray(coords0)
    left = x[:, 0] == 0
    assert onp.allclose(onp.asarray(u)[left], x[left, 1])


def test_conflicting_corner_values_are_loud():
    with pytest.raises(ValueError, match="conflicting Dirichlet"):
        _setup({"bottom": 0.0, "left": 1.0})  # they share the corner (0, 0)


def test_equal_corner_values_merge():
    _, _, cons = _setup({"bottom": 0.5, "left": 0.5})
    assert len(cons.fixed_idx.a) == (NX + 1) + (NY + 1) - 1  # corner counted once


def test_unknown_group_lists_available_names():
    with pytest.raises(KeyError, match=r"outer.*Available.*left"):
        _setup({"outer": 0.0})


def test_round_trip_restrict_prolong():
    space, coords0, cons = _setup({"left": 0.0, "top": 0.0})
    u = jnp.arange(1.0, cons.n_free + 1)
    assert (restrict(prolong(u, coords0, space, cons, {}), cons) == u).all()


@given(st.integers(0, 2**32 - 1))
def test_restrict_is_the_adjoint_of_prolong(seed):
    space, coords0, cons = _setup({"left": 0.0, "right": 0.0})
    rng = onp.random.default_rng(seed)
    u = jnp.asarray(rng.normal(size=cons.n_free))
    r = jnp.asarray(rng.normal(size=space.n_dofs))
    lhs = jnp.vdot(prolong(u, coords0, space, cons, {}), r)  # g == 0 here
    rhs = jnp.vdot(u, restrict(r, cons))
    assert float(abs(lhs - rhs)) < 1e-12 * max(1.0, float(abs(lhs)))


def test_restrict_matches_naive_scatter_bitwise():
    space, _, cons = _setup({"bottom": 0.0})
    rng = onp.random.default_rng(7)
    r = rng.normal(size=space.n_dofs)
    src = cons.src.a
    naive = onp.zeros(cons.n_free)
    onp.add.at(naive, src[src >= 0], (cons.sign.a * r)[src >= 0])
    assert (onp.asarray(restrict(jnp.asarray(r), cons)) == naive).all()

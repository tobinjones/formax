"""cell_geometry / physical_grads against analytic affine maps.

The randomized-affine cells are the point: structured meshes have
symmetric per-cell Jacobians and hide the einsum-transpose bug named in
the design docs.
"""

import jax.numpy as jnp
import numpy as onp
import pytest

from formax.assemble import cell_geometry, physical_grads
from formax.elements import P1, tabulate

REF_VERTS = onp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


def _random_affine(rng):
    """A random orientation-preserving affine map x = a @ xi + t."""
    theta = rng.uniform(0, 2 * onp.pi)
    rot = onp.array([[onp.cos(theta), -onp.sin(theta)], [onp.sin(theta), onp.cos(theta)]])
    shear = onp.array(
        [[rng.uniform(0.3, 2.0), rng.uniform(-1.0, 1.0)], [0.0, rng.uniform(0.3, 2.0)]]
    )
    return rot @ shear, rng.uniform(-1, 1, 2)


def test_physical_grads_match_analytic_affine():
    ref = tabulate(P1, 2)
    rng = onp.random.default_rng(0)
    for _ in range(100):
        a, t = _random_affine(rng)
        x_cell = jnp.asarray(REF_VERTS @ a.T + t)
        inv_jac, jxw, det = cell_geometry(x_cell, ref)
        got = physical_grads(jnp.asarray(ref.grads_ref.a), inv_jac)
        want = ref.grads_ref.a @ onp.linalg.inv(a)
        assert onp.allclose(onp.asarray(got), want, atol=1e-12)
        assert onp.allclose(onp.asarray(det), onp.linalg.det(a), atol=1e-12)
        assert float(jxw.sum()) == pytest.approx(0.5 * onp.linalg.det(a), rel=1e-12)


def test_inverted_cell_is_loud():
    ref = tabulate(P1, 2)
    flipped = jnp.asarray(REF_VERTS[[0, 2, 1]])  # negative orientation
    with pytest.raises(Exception, match="inverted"):
        cell_geometry(flipped, ref)


def test_inverted_cell_with_on_fail_nan_poisons_only_itself():
    ref = tabulate(P1, 2)
    flipped = jnp.asarray(REF_VERTS[[0, 2, 1]])
    _, jxw, det = cell_geometry(flipped, ref, on_fail="nan")
    assert bool(jnp.isnan(det).all()) and bool(jnp.isnan(jxw).all())
    _, jxw_ok, _ = cell_geometry(jnp.asarray(REF_VERTS), ref, on_fail="nan")
    assert bool(jnp.isfinite(jxw_ok).all())

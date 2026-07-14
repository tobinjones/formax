"""build_space: edge enumeration, dofmaps, static/leafless spaces."""

import jax
import numpy as onp
import pytest

from formax.elements import P0, P1
from formax.mesh import unit_square
from formax.space import build_space


def test_edge_count_matches_euler_formula():
    # Disk-like domain: V - E + (T + 1) = 2, so E = V + T - 1.
    data = unit_square(4, 3)
    space, _, _ = build_space(data, P1)
    n_verts, n_tris = len(data.points), len(data.cells)
    assert len(space.edges.a) == n_verts + n_tris - 1


def test_p1_dofmap_is_the_cells():
    data = unit_square(3, 3)
    space, _, coords0 = build_space(data, P1)
    assert onp.array_equal(space.dofmap.a, data.cells)
    assert space.n_dofs == len(data.points)
    assert onp.array_equal(onp.asarray(space.dof_coords(coords0)), data.points)


def test_p0_dofmap_is_one_dof_per_cell():
    data = unit_square(3, 3)
    space, _, coords0 = build_space(data, P0)
    assert space.n_dofs == len(data.cells)
    centroids = data.points[data.cells].mean(axis=1)
    assert onp.allclose(onp.asarray(space.dof_coords(coords0)), centroids)


def test_space_is_leafless_and_hashable():
    space, _, _ = build_space(unit_square(2, 2), P1)
    assert jax.tree_util.tree_leaves(space) == []
    assert hash(space) == hash(space)


def test_non_ccw_cells_are_loud():
    data = unit_square(2, 2)
    flipped = data.cells.copy()
    flipped[0] = flipped[0, ::-1]
    bad = type(data)(
        points=data.points,
        cells=flipped,
        cell_groups=data.cell_groups,
        facet_groups=data.facet_groups,
    )
    with pytest.raises(ValueError, match="CCW"):
        build_space(bad, P1)

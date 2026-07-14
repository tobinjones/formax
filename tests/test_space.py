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


def test_p2_dofmap_edges_and_counts():
    from formax.elements import LOCAL_FACET_VERTS, P2

    data = unit_square(3, 2)
    space, _, _coords0 = build_space(data, P2)
    n_verts, n_edges = len(data.points), len(space.edges.a)
    assert space.n_dofs == n_verts + n_edges
    dm = space.dofmap.a
    assert dm.shape == (len(data.cells), 6)
    assert dm.min() >= 0 and dm.max() < space.n_dofs
    # vertex columns are the cells; edge dof 3+k spans local facet k's edge
    assert onp.array_equal(dm[:, :3], data.cells)
    for k in range(3):
        pair = onp.sort(data.cells[:, LOCAL_FACET_VERTS[k]], axis=1)
        assert onp.array_equal(space.edges.a[dm[:, 3 + k] - n_verts], pair)
    # neighbouring cells agree on their shared edge dof: every edge dof id
    # appears once per adjacent cell, and there are exactly n_edges of them
    assert len(onp.unique(dm[:, 3:])) == n_edges


def test_p2_dof_coords_are_vertices_then_midpoints():
    data = unit_square(2, 2)
    from formax.elements import P2

    space, _, coords0 = build_space(data, P2)
    xd = onp.asarray(space.dof_coords(coords0))
    assert onp.array_equal(xd[: len(data.points)], data.points)
    mids = data.points[space.edges.a].mean(axis=1)
    assert onp.allclose(xd[len(data.points) :], mids)


def test_p2_space_is_leafless_and_hashable():
    from formax.elements import P2

    space, _, _ = build_space(unit_square(2, 2), P2)
    assert jax.tree_util.tree_leaves(space) == []
    assert hash(space) == hash(space)


@pytest.mark.parametrize("nx,ny", [(3, 2)])
def test_facet_dofs(nx, ny):
    from formax.elements import P2
    from formax.space import facet_dofs

    data = unit_square(nx, ny)
    space1, groups, _ = build_space(data, P1)
    space2, _, _ = build_space(data, P2)
    left = groups.facets["left"]
    d1 = facet_dofs(space1, left)
    assert len(d1) == ny + 1  # the left wall's vertices
    x = data.points[d1]
    assert (x[:, 0] == 0).all()
    d2 = facet_dofs(space2, left)
    assert len(d2) == (ny + 1) + ny  # vertices plus edge dofs
    xd = onp.concatenate([data.points, data.points[space2.edges.a].mean(axis=1)])
    assert (xd[d2][:, 0] == 0).all()

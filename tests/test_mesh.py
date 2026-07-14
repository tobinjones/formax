"""unit_square: counts, orientation, facet groups."""

import numpy as onp

from formax.mesh import facet_vertices, unit_square

NX, NY = 3, 5


def test_counts():
    data = unit_square(NX, NY)
    assert data.points.shape == ((NX + 1) * (NY + 1), 2)
    assert data.cells.shape == (2 * NX * NY, 3)
    assert set(data.cell_groups) == {"domain"}
    assert len(data.cell_groups["domain"]) == 2 * NX * NY


def test_all_cells_ccw():
    data = unit_square(NX, NY)
    v = data.points[data.cells]
    a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    assert (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0).all()


def test_facet_group_sizes():
    data = unit_square(NX, NY)
    sizes = {name: len(f) for name, f in data.facet_groups.items()}
    assert sizes == {"left": NY, "right": NY, "bottom": NX, "top": NX}


def test_facets_lie_on_their_side():
    data = unit_square(NX, NY)
    on = {"left": (0, 0.0), "right": (0, 1.0), "bottom": (1, 0.0), "top": (1, 1.0)}
    for name, (axis, value) in on.items():
        xy = data.points[facet_vertices(data.cells, data.facet_groups[name])]
        assert (xy[..., axis] == value).all()


def test_boundary_facets_cover_the_boundary_once():
    data = unit_square(NX, NY)
    all_pairs = onp.concatenate(list(data.facet_groups.values()))
    assert len(all_pairs) == 2 * (NX + NY)
    assert len(onp.unique(all_pairs, axis=0)) == len(all_pairs)

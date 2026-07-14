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


# ---- disk ---------------------------------------------------------------------
def test_disk_counts_and_groups_partition_the_cells():
    from formax.mesh import disk

    data = disk({"wire": 0.01, "air": 0.1}, n_theta=8, n_rings={"wire": 2, "air": 3})
    n_rings_total = 2 + 3
    assert data.points.shape == (1 + n_rings_total * 8, 2)
    assert data.cells.shape == (8 * (2 * n_rings_total - 1), 3)
    ids = onp.concatenate([data.cell_groups["wire"], data.cell_groups["air"]])
    assert onp.array_equal(onp.sort(ids), onp.arange(len(data.cells)))
    # region boundary is exact: wire cells inside r = 0.01, air outside
    r_max = onp.linalg.norm(data.points[data.cells], axis=2).max(axis=1)
    assert (r_max[data.cell_groups["wire"]] <= 0.01 + 1e-15).all()
    r_min = onp.linalg.norm(data.points[data.cells], axis=2).min(axis=1)
    assert (r_min[data.cell_groups["air"]] >= 0.01 - 1e-15).all()


def test_disk_cells_are_ccw_and_center_is_vertex_zero():
    from formax.mesh import disk

    data = disk({"wire": 1.0, "air": 2.0}, n_theta=12, n_rings={"wire": 2, "air": 2})
    assert onp.array_equal(data.points[0], [0.0, 0.0])
    v = data.points[data.cells]
    a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    assert (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0).all()


def test_disk_outer_facets_sit_on_the_rim():
    from formax.mesh import disk

    data = disk({"wire": 0.5, "air": 2.0}, n_theta=16, n_rings={"wire": 1, "air": 2})
    assert set(data.facet_groups) == {"outer"}
    assert len(data.facet_groups["outer"]) == 16
    xy = data.points[facet_vertices(data.cells, data.facet_groups["outer"])]
    assert onp.allclose(onp.linalg.norm(xy, axis=2), 2.0, atol=1e-12)


def test_disk_validation_is_loud():
    import pytest

    from formax.mesh import disk

    with pytest.raises(ValueError, match="increasing"):
        disk({"a": 2.0, "b": 1.0}, n_theta=8, n_rings={"a": 1, "b": 1})
    with pytest.raises(ValueError, match="n_rings"):
        disk({"a": 1.0}, n_theta=8, n_rings={"zzz": 1})

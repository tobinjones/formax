"""Adapters: the shared finisher via hand-built meshio meshes, then gmsh.

The finisher (orientation repair, facet matching, diagnostics) is fully
testable through from_meshio with no gmsh session; the gmsh tests then
cover only what a live session adds.
"""

import subprocess
import sys

import meshio
import numpy as onp
import pytest

from formax import P1, P2, build_space, from_meshio
from formax.mesh import facet_vertices

# The hand-built squares mostly leave their boundary untagged on purpose;
# the warning itself is asserted once, explicitly, below.
pytestmark = pytest.mark.filterwarnings("ignore:.*boundary facets belong to no facet group")

SQUARE_PTS = onp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def square_mesh(cells=((0, 1, 2), (0, 2, 3)), lines=(), line_tags=(), points=SQUARE_PTS):
    """Two triangles over the unit square, one physical group each."""
    blocks = [("triangle", onp.array([cells[0]])), ("triangle", onp.array([cells[1]]))]
    cell_data = [onp.array([1]), onp.array([2])]
    field_data = {"lower": onp.array([1, 2]), "upper": onp.array([2, 2])}
    if len(lines):
        blocks.append(("line", onp.array(lines)))
        cell_data.append(onp.array(line_tags))
        field_data["side"] = onp.array([7, 1])
    return meshio.Mesh(
        points, blocks, cell_data={"gmsh:physical": cell_data}, field_data=field_data
    )


def test_orientation_repair_makes_a_cw_cell_ccw():
    data = from_meshio(square_mesh(cells=((0, 1, 2), (0, 3, 2))))
    build_space(data, P1)  # raises on any non-CCW cell
    assert sorted(data.cell_groups) == ["lower", "upper"]
    assert onp.array_equal(data.cells[1], [0, 2, 3])


def test_facet_matching_runs_after_repair():
    """A line tagged on the flipped cell still resolves to the edge with
    the right vertices — matching is against the repaired cells."""
    data = from_meshio(square_mesh(cells=((0, 1, 2), (0, 3, 2)), lines=[(3, 2)], line_tags=[7]))
    (row,) = data.facet_groups["side"]
    assert row[0] == 1  # owned by the (repaired) second cell
    assert sorted(facet_vertices(data.cells, data.facet_groups["side"])[0].tolist()) == [2, 3]


def test_an_interior_tagged_line_names_interface():
    with pytest.raises(NotImplementedError, match="interface"):
        from_meshio(square_mesh(lines=[(0, 2)], line_tags=[7]))


def test_a_tagged_line_that_is_no_edge_is_loud():
    with pytest.raises(ValueError, match="regenerated"):
        from_meshio(square_mesh(lines=[(1, 3)], line_tags=[7]))


def test_missing_cell_groups_name_the_fix():
    mesh = square_mesh()
    mesh.cell_data = {}
    with pytest.raises(ValueError, match="addPhysicalGroup"):
        from_meshio(mesh)


def test_an_unnamed_physical_tag_is_loud():
    mesh = square_mesh()
    mesh.field_data = {"lower": onp.array([1, 2])}  # tag 2 now unnamed
    with pytest.raises(ValueError, match="no name"):
        from_meshio(mesh)


def test_ungrouped_cells_warn_about_saveall():
    mesh = square_mesh()
    mesh.cell_data["gmsh:physical"][1] = onp.array([0])  # tag 0 = untagged in gmsh
    mesh.field_data = {"lower": onp.array([1, 2]), "zero": onp.array([0, 2])}
    del mesh.field_data["zero"]
    mesh.cell_data["gmsh:physical"] = [onp.array([1]), None]
    with pytest.warns(UserWarning, match="Mesh.SaveAll"):
        data = from_meshio(mesh)
    assert list(data.cell_groups) == ["lower"]


def test_untagged_boundary_facets_warn_with_the_count():
    with pytest.warns(UserWarning, match="3 boundary facets"):
        from_meshio(square_mesh(lines=[(0, 1)], line_tags=[7]))


def test_a_nonplanar_mesh_is_loud():
    pts = onp.concatenate([SQUARE_PTS, onp.array([[0.0], [0.0], [0.1], [0.0]])], axis=1)
    with pytest.raises(ValueError, match="planar"):
        from_meshio(square_mesh(points=pts))


def test_a_zero_area_cell_is_loud():
    with pytest.raises(ValueError, match="zero area"):
        from_meshio(square_mesh(cells=((0, 1, 2), (3, 3, 3))))


def test_second_order_triangles_strip_midpoints_and_compact_nodes():
    # One triangle6 over vertices 0,1,2 with midpoints 4,5,6 (node 3 is
    # another corner used by a plain triangle so it must survive).
    pts = onp.concatenate([SQUARE_PTS, [[0.5, 0.0], [1.0, 0.5], [0.5, 0.5]]])
    mesh = meshio.Mesh(
        pts,
        [("triangle6", onp.array([[0, 1, 2, 4, 5, 6]])), ("triangle", onp.array([[0, 2, 3]]))],
        cell_data={"gmsh:physical": [onp.array([1]), onp.array([2])]},
        field_data={"lower": onp.array([1, 2]), "upper": onp.array([2, 2])},
    )
    with pytest.warns(UserWarning, match="midpoints stripped"):
        data = from_meshio(mesh)
    assert len(data.points) == 4  # midpoints are gone
    assert onp.array_equal(data.cells, [[0, 1, 2], [0, 2, 3]])
    build_space(data, P2)  # P2 re-derives its own midpoints


def test_a_point_group_survives_and_an_orphan_reference_is_loud():
    mesh = square_mesh()
    mesh.cells.append(meshio.CellBlock("vertex", onp.array([[3]])))
    mesh.cell_data["gmsh:physical"].append(onp.array([9]))
    mesh.field_data["sensor"] = onp.array([9, 0])
    data = from_meshio(mesh)
    assert onp.array_equal(data.point_groups["sensor"], [3])

    pts = onp.concatenate([SQUARE_PTS, [[9.0, 9.0]]])
    mesh = square_mesh(points=pts)
    mesh.cells.append(meshio.CellBlock("vertex", onp.array([[4]])))
    mesh.cell_data["gmsh:physical"].append(onp.array([9]))
    mesh.field_data["sensor"] = onp.array([9, 0])
    with pytest.raises(ValueError, match="no triangle uses"):
        from_meshio(mesh)


def test_importing_formax_pulls_in_no_adapters():
    code = "import formax, sys; assert 'gmsh' not in sys.modules and 'meshio' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# Live gmsh sessions. gmsh is process-global: the fixture owns exactly one
# session per test and finalizes it even on failure.
# ---------------------------------------------------------------------------
@pytest.fixture
def gm():
    import gmsh

    if gmsh.isInitialized():  # a leaked session would poison every test after it
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    yield gmsh
    gmsh.finalize()


A_WIRE, R_OUT = 0.01, 0.1


def make_wire_model(gmsh, h=0.02, tag_wire=True):
    """EXAMPLE.py's wire-in-air disk; coarser h for the unit tests here."""
    occ = gmsh.model.occ
    wire = occ.addDisk(0, 0, 0, A_WIRE, A_WIRE)
    outer = occ.addDisk(0, 0, 0, R_OUT, R_OUT)
    occ.fragment([(2, outer)], [(2, wire)])
    occ.synchronize()
    surfs = gmsh.model.getEntities(2)
    wire_s = [t for d, t in surfs if occ.getMass(2, t) < 2 * onp.pi * A_WIRE**2]
    air_s = [t for d, t in surfs if t not in wire_s]
    if tag_wire:
        gmsh.model.addPhysicalGroup(2, wire_s, tag=1, name="wire")
    gmsh.model.addPhysicalGroup(2, air_s, tag=2, name="air")
    bnd = gmsh.model.getBoundary([(2, t) for t in air_s], oriented=False)
    outer_c = [abs(t) for d, t in bnd if occ.getMass(1, abs(t)) > onp.pi * (R_OUT + A_WIRE)]
    gmsh.model.addPhysicalGroup(1, outer_c, tag=1, name="outer")
    pts = gmsh.model.getBoundary([(2, t) for t in wire_s], recursive=True)
    gmsh.model.mesh.setSize(pts, A_WIRE / 6)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(2)


def _areas(data, name):
    v = data.points[data.cells[data.cell_groups[name]]]
    a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    return 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def _canon(data):
    """Ordering-independent summary: node numbering is no adapter contract."""
    return {
        "points": onp.asarray(sorted(map(tuple, onp.round(data.points, 12).tolist()))),
        "cells": {
            name: onp.asarray(
                sorted(map(tuple, onp.round(v.mean(axis=1), 12).tolist()))
            )  # centroids
            for name, v in (
                (n, data.points[data.cells[ids]]) for n, ids in data.cell_groups.items()
            )
        },
        "facets": {
            name: onp.asarray(
                sorted(
                    map(
                        tuple,
                        onp.round(
                            data.points[facet_vertices(data.cells, rows)].mean(axis=1), 12
                        ).tolist(),
                    )
                )
            )  # edge midpoints
            for name, rows in data.facet_groups.items()
        },
    }


def _assert_same_mesh(a, b):
    ca, cb = _canon(a), _canon(b)
    assert onp.allclose(ca["points"], cb["points"])
    assert sorted(ca["cells"]) == sorted(cb["cells"])
    assert sorted(ca["facets"]) == sorted(cb["facets"])
    for name in ca["cells"]:
        assert onp.allclose(ca["cells"][name], cb["cells"][name])
    for name in ca["facets"]:
        assert onp.allclose(ca["facets"][name], cb["facets"][name])


def test_the_wire_model_ingests_with_exact_groups(gm):
    from formax import from_gmsh_model

    make_wire_model(gm)
    data = from_gmsh_model(gm.model)

    ids = onp.concatenate([data.cell_groups["wire"], data.cell_groups["air"]])
    assert onp.array_equal(onp.sort(ids), onp.arange(len(data.cells)))  # a partition
    assert (_areas(data, "wire") > 0).all() and (_areas(data, "air") > 0).all()  # CCW
    assert _areas(data, "wire").sum() == pytest.approx(onp.pi * A_WIRE**2, rel=1e-2)
    assert _areas(data, "air").sum() == pytest.approx(onp.pi * (R_OUT**2 - A_WIRE**2), rel=1e-2)

    rim = facet_vertices(data.cells, data.facet_groups["outer"])
    assert onp.allclose(onp.linalg.norm(data.points[rim], axis=-1), R_OUT, rtol=1e-9)
    _, counts = onp.unique(rim, return_counts=True)
    assert (counts == 2).all()  # a closed loop

    build_space(data, P1)
    build_space(data, P2)


def test_a_second_order_gmsh_mesh_strips_to_the_same_topology(gm):
    from formax import from_gmsh_model

    make_wire_model(gm)
    first = from_gmsh_model(gm.model)
    gm.model.mesh.setOrder(2)
    with pytest.warns(UserWarning, match="midpoints stripped"):
        second = from_gmsh_model(gm.model)
    _assert_same_mesh(first, second)


def test_from_gmsh_file_round_trips_through_msh_and_meshio(gm, tmp_path):
    from formax import from_gmsh_file, from_gmsh_model

    make_wire_model(gm)
    live = from_gmsh_model(gm.model)
    path = tmp_path / "wire.msh"
    gm.write(str(path))

    filed = from_gmsh_file(str(path))  # opens inside the live session, restores it
    _assert_same_mesh(live, filed)
    assert gm.model.getPhysicalGroups(2)  # the caller's model survived

    reread = from_meshio(meshio.read(path))  # the shared-finisher guarantee
    _assert_same_mesh(live, reread)


def test_the_saveall_footgun_is_caught(gm, tmp_path):
    """An untagged region is a warning on the live model and visibly
    missing (with untagged hole-boundary facets) from a written file."""
    from formax import from_gmsh_file, from_gmsh_model

    make_wire_model(gm, tag_wire=False)
    with pytest.warns(UserWarning, match="Mesh.SaveAll"):
        live = from_gmsh_model(gm.model)
    path = tmp_path / "wire.msh"
    gm.write(str(path))
    with pytest.warns(UserWarning, match="boundary facets"):
        filed = from_gmsh_file(str(path))
    assert len(filed.cells) < len(live.cells)  # the wire triangles are gone


def test_setperiodic_becomes_a_periodic_pair(gm):
    from formax import from_gmsh_model

    occ = gm.model.occ
    rect = occ.addRectangle(0, 0, 0, 1, 2)
    occ.synchronize()
    curves = [t for _, t in gm.model.getEntities(1)]
    left = [t for t in curves if abs(occ.getCenterOfMass(1, t)[0]) < 1e-9]
    right = [t for t in curves if abs(occ.getCenterOfMass(1, t)[0] - 1) < 1e-9]
    gm.model.addPhysicalGroup(2, [rect], name="domain")
    gm.model.addPhysicalGroup(1, right, name="rhs")
    shift_x = [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    gm.model.mesh.setPeriodic(1, right, left, shift_x)
    gm.model.mesh.generate(2)

    data = from_gmsh_model(gm.model)
    (pair,) = data.periodic
    assert pair.name == "rhs"  # the slave curve's physical name
    assert len(pair.slave) > 1
    delta = data.points[pair.slave] - data.points[pair.master]
    assert onp.allclose(delta, [1.0, 0.0], atol=1e-9)


def test_an_unmeshed_model_is_loud(gm):
    from formax import from_gmsh_model

    occ = gm.model.occ
    occ.addRectangle(0, 0, 0, 1, 1)
    occ.synchronize()
    with pytest.raises(ValueError, match="generate"):
        from_gmsh_model(gm.model)

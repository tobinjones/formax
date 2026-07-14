"""Mesh adapters: gmsh (primary) and meshio (secondary) -> MeshData.

Phase 1, impure, host-side, runs once. gmsh is imported inside the
functions that need a session, never at module level, so importing formax
pulls in no adapters' dependencies (meshio is duck-typed and needs no
import at all). Both adapters are thin front-ends over one shared
finisher, so orientation repair, facet matching, and the diagnostics are
written once.
"""

import warnings
from typing import Any

import numpy as onp

from formax.elements import LOCAL_FACET_VERTS
from formax.mesh import MeshData, PeriodicPair

_STRIP_WARNING = (
    "second-order mesh: midpoints stripped; formax P2 re-derives midpoints from straight edges"
)


def _finish(
    points: onp.ndarray,
    cells: onp.ndarray,
    cell_groups: dict[str, onp.ndarray],
    tagged_lines: dict[str, onp.ndarray],
    point_groups: dict[str, onp.ndarray],
    periodic: list[PeriodicPair],
) -> MeshData:
    """The shared back half of every adapter.

    Takes triangles and groups in the source's node numbering; compacts
    nodes, repairs orientation, matches tagged lines to (cell,
    local_facet) rows, and runs the loud diagnostics. Facet matching is
    by sorted vertex pair — orientation-independent — against the edge
    table of the *repaired* cells, so it cannot run before repair by
    construction (SKETCH's ordering pin).
    """
    points = onp.asarray(points, dtype=onp.float64)
    if points.shape[1] == 3:
        scale = max(1.0, float(onp.abs(points[:, :2]).max()))
        if len(points) and onp.abs(points[:, 2]).max() > 1e-9 * scale:
            raise ValueError("mesh is not planar (|z| > 0): formax is strictly 2D")
        points = points[:, :2]
    cells = onp.ascontiguousarray(cells, dtype=onp.int64)
    if len(cells) == 0:
        raise ValueError("no triangles in the mesh — generate the 2D mesh first")

    # Compact to the nodes the triangles reference: second-order sources
    # orphan midpoints, and an orphan node would be a zero row (and a zero
    # Jacobi diagonal) downstream.
    used = onp.unique(cells)
    remap = onp.full(len(points), -1, dtype=onp.int64)
    remap[used] = onp.arange(len(used))
    points, cells = points[used], remap[cells]

    def renumber(ids: onp.ndarray, what: str) -> onp.ndarray:
        out = remap[onp.asarray(ids, dtype=onp.int64)]
        if (out < 0).any():
            raise ValueError(f"{what} references a node no triangle uses")
        return out

    # Orientation repair: gmsh orientation is arbitrary; making cells CCW
    # is this function's stated job, so flips are silent.
    v = points[cells]
    a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    area2 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    degenerate = onp.nonzero(area2 == 0.0)[0]
    if len(degenerate):
        raise ValueError(f"cell {degenerate[0]} has zero area")
    flip = area2 < 0
    cells[flip] = cells[flip][:, [0, 2, 1]]

    for name, ids in cell_groups.items():
        ids = onp.asarray(ids, dtype=onp.int64)
        if len(ids) and (ids.min() < 0 or ids.max() >= len(cells)):
            raise ValueError(f"cell group {name!r} has cell ids out of range")
        cell_groups[name] = ids

    # Edge table of the repaired cells; row i of the flattened pairs is
    # (cell i // 3, local facet i % 3).
    edge_pairs = onp.sort(cells[:, LOCAL_FACET_VERTS].reshape(-1, 2), axis=1)
    keys = edge_pairs[:, 0] * len(points) + edge_pairs[:, 1]
    uniq, first, counts = onp.unique(keys, return_index=True, return_counts=True)

    facet_groups = {}
    for name, pairs in tagged_lines.items():
        pairs = onp.sort(renumber(pairs, f"facet group {name!r}"), axis=1)
        k = pairs[:, 0] * len(points) + pairs[:, 1]
        idx = onp.searchsorted(uniq, k)
        if (idx >= len(uniq)).any() or (uniq[onp.minimum(idx, len(uniq) - 1)] != k).any():
            raise ValueError(
                f"a tagged line in {name!r} is not an edge of any cell — "
                "was the mesh regenerated after tagging?"
            )
        if (counts[idx] != 1).any():
            raise NotImplementedError(
                f"facet group {name!r} tags interior edges; only exterior "
                "boundaries are supported until interface() lands"
            )
        rows = first[idx]
        facet_groups[name] = onp.stack([rows // 3, rows % 3], axis=1)

    if not cell_groups:
        raise ValueError(
            "the mesh has no named cell regions — add gmsh physical groups "
            "(addPhysicalGroup); their names are the only region vocabulary formax speaks"
        )
    grouped = onp.zeros(len(cells), dtype=bool)
    for ids in cell_groups.values():
        grouped[ids] = True
    if not grouped.all():
        warnings.warn(
            f"{int((~grouped).sum())} cells belong to no physical group; note that "
            "gmsh.write drops such elements unless Mesh.SaveAll is set",
            stacklevel=3,
        )
    tagged = set()
    for rows in facet_groups.values():
        tagged.update(map(tuple, rows.tolist()))
    boundary = {(int(r // 3), int(r % 3)) for r in first[counts == 1]}
    untagged = len(boundary - tagged)
    if untagged:
        warnings.warn(f"{untagged} boundary facets belong to no facet group", stacklevel=3)

    return MeshData(
        points=points,
        cells=cells,
        cell_groups=cell_groups,
        facet_groups=facet_groups,
        point_groups={n: renumber(ids, f"point group {n!r}") for n, ids in point_groups.items()},
        periodic=[
            PeriodicPair(
                name=p.name,
                master=renumber(p.master, f"periodic pair {p.name!r}"),
                slave=renumber(p.slave, f"periodic pair {p.name!r}"),
            )
            for p in periodic
        ],
    )


def _strip(conn: onp.ndarray, n_corner: int, n_all: int) -> onp.ndarray:
    """First n_corner node columns of a second-order connectivity block."""
    warnings.warn(_STRIP_WARNING, stacklevel=4)
    return conn.reshape(-1, n_all)[:, :n_corner]


def from_gmsh_model(model: Any) -> MeshData:
    """Primary path: read a live gmsh session via its Python API.

    Reads the model, mutates nothing, and neither initializes nor
    finalizes the session — the caller owns it (EXAMPLE.py's phase 1).

    Args:
        model: The `gmsh.model` module of a live session with a 2D mesh.

    Returns:
        The neutral MeshData schema: physical groups of dim 2 become cell
        groups, dim 1 exterior curves become facet groups, dim 0 become
        point groups, and setPeriodic node correspondences become
        PeriodicPairs (named by the slave curve's physical name if it has
        one, else "periodic_<tag>").
    """
    node_tags, xyz, _ = model.mesh.getNodes()
    node_tags = onp.asarray(node_tags, dtype=onp.int64)
    points = onp.asarray(xyz, dtype=onp.float64).reshape(-1, 3)
    # gmsh node tags are 1-based and need not be contiguous.
    node_row = onp.full(int(node_tags.max()) + 1 if len(node_tags) else 1, -1, dtype=onp.int64)
    node_row[node_tags] = onp.arange(len(node_tags))

    def rows_of(tags: onp.ndarray, n_cols: int) -> onp.ndarray:
        return node_row[onp.asarray(tags, dtype=onp.int64).reshape(-1, n_cols)]

    def read_elements(dim: int, tag: int = -1) -> tuple[onp.ndarray, onp.ndarray]:
        """(element tags, corner-node rows) of dim-`dim` elements."""
        corners = {1: (1, 2, 2), 8: (1, 2, 3), 2: (2, 3, 3), 9: (2, 3, 6)}  # by gmsh type
        tags_out, conn_out = [], []
        for etype, etags, enodes in zip(*model.mesh.getElements(dim, tag), strict=True):
            if int(etype) not in corners or corners[int(etype)][0] != dim:
                raise ValueError(f"unsupported dim-{dim} element type {int(etype)}")
            _, n_corner, n_all = corners[int(etype)]
            conn = onp.asarray(enodes, dtype=onp.int64).reshape(-1, n_all)
            if n_all > n_corner:
                conn = _strip(conn, n_corner, n_all)
            tags_out.append(onp.asarray(etags, dtype=onp.int64))
            conn_out.append(rows_of(conn, n_corner))
        if not tags_out:
            return onp.empty(0, dtype=onp.int64), onp.empty((0, dim + 1), dtype=onp.int64)
        return onp.concatenate(tags_out), onp.concatenate(conn_out)

    cell_tags, cells = read_elements(2)
    if len(cells) == 0:
        raise ValueError("no 2D elements in the model — run gmsh.model.mesh.generate(2) first")
    cell_row = onp.full(int(cell_tags.max()) + 1, -1, dtype=onp.int64)
    cell_row[cell_tags] = onp.arange(len(cell_tags))

    def group_name(dim: int, ptag: int) -> str:
        name = model.getPhysicalName(dim, ptag)
        if not name:
            raise ValueError(f"physical group (dim {dim}, tag {ptag}) has no name — name it")
        return name

    cell_groups: dict[str, onp.ndarray] = {}
    tagged_lines: dict[str, onp.ndarray] = {}
    point_groups: dict[str, onp.ndarray] = {}
    for dim, ptag in model.getPhysicalGroups():
        name = group_name(dim, ptag)
        ents = model.getEntitiesForPhysicalGroup(dim, ptag)
        if dim == 2:
            tags = onp.concatenate([read_elements(2, int(e))[0] for e in ents])
            cell_groups[name] = onp.sort(cell_row[tags])
        elif dim == 1:
            pairs = onp.concatenate([read_elements(1, int(e))[1] for e in ents])
            tagged_lines[name] = pairs
        else:
            tags = onp.concatenate(
                [onp.asarray(model.mesh.getNodes(0, int(e))[0], dtype=onp.int64) for e in ents]
            )
            point_groups[name] = node_row[tags]

    periodic = []
    for _, tag in model.getEntities(1):
        master_tag, slave_nodes, master_nodes, _ = model.mesh.getPeriodicNodes(1, tag)
        if int(master_tag) == tag or len(slave_nodes) == 0:
            continue
        ptags = model.getPhysicalGroupsForEntity(1, tag)
        name = group_name(1, int(ptags[0])) if len(ptags) else f"periodic_{tag}"
        periodic.append(
            PeriodicPair(
                name=name,
                master=node_row[onp.asarray(master_nodes, dtype=onp.int64)],
                slave=node_row[onp.asarray(slave_nodes, dtype=onp.int64)],
            )
        )

    return _finish(points, cells, cell_groups, tagged_lines, point_groups, periodic)


def from_gmsh_file(path: str) -> MeshData:
    """Reads a .msh file through a gmsh session it owns.

    If a session is already live (gmsh is process-global), the file is
    opened as a new model and removed after reading, restoring the
    caller's session; otherwise a private session is initialized and
    finalized around the read.
    """
    import gmsh  # deliberately function-local: importing formax pulls in no adapters

    owned = not gmsh.isInitialized()
    if owned:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.open(path)
        try:
            return from_gmsh_model(gmsh.model)
        finally:
            if not owned:
                gmsh.model.remove()
    finally:
        if owned:
            gmsh.finalize()


def from_meshio(mesh: Any) -> MeshData:
    """Secondary path: a meshio.Mesh (any format meshio reads).

    Triangle blocks become cells, "gmsh:physical" cell data plus
    field_data names become cell/facet/point groups. meshio does not
    carry gmsh's periodic node correspondences, so MeshData.periodic is
    always empty on this path.

    Args:
        mesh: A meshio.Mesh (duck-typed; meshio itself is never imported).

    Returns:
        The neutral MeshData schema.
    """
    tag_name = {(int(v[1]), int(v[0])): n for n, v in mesh.field_data.items()}

    def name_of(dim: int, tag: int) -> str:
        if (dim, tag) not in tag_name:
            raise ValueError(f"physical group (dim {dim}, tag {tag}) has no name — name it")
        return tag_name[(dim, tag)]

    phys = mesh.cell_data.get("gmsh:physical", [None] * len(mesh.cells))
    corners = {"line": (1, 2), "line3": (1, 2), "vertex": (0, 1)}
    corners |= {"triangle": (2, 3), "triangle6": (2, 3)}
    cells_list: list[onp.ndarray] = []
    by_group: dict[tuple[int, str], list[onp.ndarray]] = {}
    n_tri = 0
    for block, tags in zip(mesh.cells, phys, strict=True):
        if block.type not in corners:
            raise ValueError(f"unsupported cell block type {block.type!r}")
        dim, n_corner = corners[block.type]
        conn = onp.asarray(block.data, dtype=onp.int64)
        if conn.shape[1] > n_corner:
            conn = _strip(conn, n_corner, conn.shape[1])
        rows = onp.arange(n_tri, n_tri + len(conn))
        if dim == 2:
            cells_list.append(conn)
            n_tri += len(conn)
        if tags is None:
            continue
        tags = onp.asarray(tags, dtype=onp.int64)
        for tag in onp.unique(tags):
            item = rows[tags == tag] if dim == 2 else conn[tags == tag]
            by_group.setdefault((dim, name_of(dim, int(tag))), []).append(item)

    def groups_of(dim: int) -> dict[str, onp.ndarray]:
        return {n: onp.concatenate(v) for (d, n), v in by_group.items() if d == dim}

    return _finish(
        points=onp.asarray(mesh.points, dtype=onp.float64),
        cells=onp.concatenate(cells_list) if cells_list else onp.empty((0, 3), dtype=onp.int64),
        cell_groups=groups_of(2),
        tagged_lines=groups_of(1),
        point_groups={n: ids.ravel() for n, ids in groups_of(0).items()},
        periodic=[],
    )

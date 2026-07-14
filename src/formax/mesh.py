"""Phase-1 mesh data: the neutral ingestion schema and a built-in builder.

Adapters (gmsh, meshio — later plans) produce MeshData; the core consumes
it. Nothing here imports gmsh, and nothing here imports jax: this is all
impure, host-side, runs-once setup.
"""

from dataclasses import dataclass, field

import numpy as onp

from formax.elements import LOCAL_FACET_VERTS


@dataclass(frozen=True)
class PeriodicPair:
    """Matched node ids on a periodic boundary pair.

    No sign field on purpose: periodic vs anti-periodic is a physics choice,
    declared at Constraints.build, never mesh data (PHILOSOPHY appendix).
    """

    name: str
    master: onp.ndarray  # (n_pairs,) node ids
    slave: onp.ndarray  # (n_pairs,) node ids, matched order


@dataclass(frozen=True)
class MeshData:
    """The neutral ingestion schema every adapter produces."""

    points: onp.ndarray  # (n_verts, 2) float
    cells: onp.ndarray  # (n_cells, 3) int, CCW
    cell_groups: dict[str, onp.ndarray]  # name -> (n_c,) cell ids
    facet_groups: dict[str, onp.ndarray]  # name -> (n_f, 2) = (cell, local_facet)
    point_groups: dict[str, onp.ndarray] = field(default_factory=dict)
    periodic: list[PeriodicPair] = field(default_factory=list)


@dataclass(frozen=True)
class Groups:
    """Named static index sets — the only vocabulary the user API speaks."""

    cells: dict[str, onp.ndarray]
    facets: dict[str, onp.ndarray]
    points: dict[str, onp.ndarray]
    periodic: list[PeriodicPair]


def _boundary_facets(cells: onp.ndarray) -> onp.ndarray:
    """(cell, local_facet) pairs whose edge belongs to exactly one cell."""
    n = len(cells)
    cell_ids = onp.repeat(onp.arange(n), 3)
    locs = onp.tile(onp.arange(3), n)
    pairs = onp.sort(cells[:, LOCAL_FACET_VERTS].reshape(-1, 2), axis=1)
    _, inverse, counts = onp.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    on_bnd = counts[inverse] == 1
    return onp.stack([cell_ids[on_bnd], locs[on_bnd]], axis=1)


def facet_vertices(cells: onp.ndarray, facets: onp.ndarray) -> onp.ndarray:
    """Vertex-id pairs of (cell, local_facet) rows, in local CCW order."""
    return onp.take_along_axis(cells[facets[:, 0]], LOCAL_FACET_VERTS[facets[:, 1]], axis=1)


def unit_square(nx: int, ny: int) -> MeshData:
    """Structured triangulation of the unit square.

    Each grid quad splits into two CCW triangles. Cell group "domain"
    covers every cell; facet groups "left", "right", "bottom", "top"
    cover the boundary.

    Args:
        nx: Number of grid quads along x.
        ny: Number of grid quads along y.

    Returns:
        A MeshData with 2*nx*ny cells.
    """
    xs, ys = onp.linspace(0, 1, nx + 1), onp.linspace(0, 1, ny + 1)
    gx, gy = onp.meshgrid(xs, ys, indexing="xy")  # point id = j * (nx + 1) + i
    points = onp.stack([gx.ravel(), gy.ravel()], axis=1)
    cells = []
    for j in range(ny):
        for i in range(nx):
            v00 = j * (nx + 1) + i
            v10, v01 = v00 + 1, v00 + (nx + 1)
            v11 = v01 + 1
            cells += [[v00, v10, v11], [v00, v11, v01]]
    cells = onp.array(cells)

    bnd = _boundary_facets(cells)
    xy = points[facet_vertices(cells, bnd)]  # (n_f, 2 verts, 2)
    sides = {
        "left": (xy[..., 0] == 0).all(axis=1),
        "right": (xy[..., 0] == 1).all(axis=1),
        "bottom": (xy[..., 1] == 0).all(axis=1),
        "top": (xy[..., 1] == 1).all(axis=1),
    }
    return MeshData(
        points=points,
        cells=cells,
        cell_groups={"domain": onp.arange(len(cells))},
        facet_groups={name: bnd[mask] for name, mask in sides.items()},
    )


def disk(regions: dict[str, float], n_theta: int, n_rings: dict[str, int]) -> MeshData:
    """Structured polar disk of concentric annular regions.

    Vertex 0 is the center; each ring carries n_theta vertices. Region
    boundaries fall exactly on rings, so the cell groups are exact by
    construction — no centroid classification. Ring radii are linearly
    spaced within each region. The rim is the facet group "outer".

    Args:
        regions: Region name -> outer radius, in increasing order; the
            first region includes the center.
        n_theta: Number of vertices per ring (and center-fan cells).
        n_rings: Region name -> number of radial cell layers in it.

    Returns:
        A MeshData with n_theta * (2 * total_rings - 1) CCW cells.
    """
    radii_by_region = list(regions.items())
    outer_radii = [r for _, r in radii_by_region]
    if sorted(outer_radii) != outer_radii or min(outer_radii) <= 0:
        raise ValueError(f"region radii must be positive and increasing: {regions}")
    if set(n_rings) != set(regions):
        raise ValueError(f"n_rings keys {sorted(n_rings)} != regions {sorted(regions)}")

    radii, ring_region = [], []  # radius of ring i; region of the band ending there
    r0 = 0.0
    for name, r1 in radii_by_region:
        radii.extend(onp.linspace(r0, r1, n_rings[name] + 1)[1:].tolist())
        ring_region.extend([name] * n_rings[name])
        r0 = r1

    theta = 2 * onp.pi * onp.arange(n_theta) / n_theta
    ring = onp.stack([onp.cos(theta), onp.sin(theta)], axis=1)
    points = onp.concatenate([onp.zeros((1, 2))] + [r * ring for r in radii])

    cells, cell_region = [], []
    for j in range(n_theta):  # center fan: ring 0
        cells.append([0, 1 + j, 1 + (j + 1) % n_theta])
        cell_region.append(ring_region[0])
    for i in range(1, len(radii)):  # band between rings i-1 and i
        inner, outer = 1 + (i - 1) * n_theta, 1 + i * n_theta
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            cells.append([inner + j, outer + j, outer + jn])
            cells.append([inner + j, outer + jn, inner + jn])
            cell_region += [ring_region[i], ring_region[i]]
    cells = onp.array(cells)
    cell_region = onp.array(cell_region)
    return MeshData(
        points=points,
        cells=cells,
        cell_groups={name: onp.nonzero(cell_region == name)[0] for name in regions},
        facet_groups={"outer": _boundary_facets(cells)},
    )

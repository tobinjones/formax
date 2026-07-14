"""Function spaces: static dof bookkeeping over a fixed topology.

A FunctionSpace has no dynamic fields — coordinates are an argument to
every phase-2 function, never stored (PHILOSOPHY §3).
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as onp
from jaxtyping import Array, Float

from formax.elements import LOCAL_FACET_VERTS, P1, Element
from formax.mesh import Groups, MeshData, facet_vertices
from formax.statics import StaticArray

Coords = Float[Array, "n_verts 2"]


class FunctionSpace(eqx.Module):
    """One field's dof bookkeeping. Fully static, hashable, leafless."""

    element: Element = eqx.field(static=True)
    cells: StaticArray = eqx.field(static=True)  # (n_cells, 3)
    dofmap: StaticArray = eqx.field(static=True)  # (n_cells, n_b)
    edges: StaticArray = eqx.field(static=True)  # (n_edges, 2) sorted pairs
    n_verts: int = eqx.field(static=True)
    n_dofs: int = eqx.field(static=True)

    def dof_coords(self, coords: Coords) -> Float[Array, "n_dofs 2"]:
        """Positions of this space's dofs, derived in-trace from coords.

        P2 midpoints assume straight edges — part of the isoparametric
        seam (PHILOSOPHY §5)."""
        if self.element.name == "P1":
            return coords
        if self.element.name == "P0":
            return coords[jnp.asarray(self.cells.a)].mean(axis=1)
        if self.element.name == "P2":
            mid = coords[jnp.asarray(self.edges.a)].mean(axis=1)
            return jnp.concatenate([coords, mid])
        raise NotImplementedError(f"dof_coords for {self.element.name}")


def _check_ccw(points: onp.ndarray, cells: onp.ndarray) -> None:
    v = points[cells]
    a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    area2 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    bad = onp.nonzero(area2 <= 0)[0]
    if len(bad):
        raise ValueError(
            f"{len(bad)} cells are not CCW (first: cell {bad[0]}). "
            "Orientation repair is the mesh adapter's job."
        )


def build_space(data: MeshData, element: Element = P1) -> tuple[FunctionSpace, Groups, Coords]:
    """Phase 1: dof enumeration and group wrapping for one element type.

    Args:
        data: The neutral mesh schema from an adapter or builder.
        element: The field element (P0 or P1 in this plan).

    Returns:
        (space, groups, coords0) — reference coordinates are returned as a
        separate array, never stored on the space.
    """
    cells = onp.ascontiguousarray(data.cells, dtype=onp.int64)
    _check_ccw(data.points, cells)
    edge_pairs = onp.sort(cells[:, LOCAL_FACET_VERTS].reshape(-1, 2), axis=1)
    edges, edge_of = onp.unique(edge_pairs, axis=0, return_inverse=True)
    n_verts = len(data.points)
    if element.name == "P1":
        dofmap, n_dofs = cells, n_verts
    elif element.name == "P0":
        dofmap, n_dofs = onp.arange(len(cells))[:, None], len(cells)
    elif element.name == "P2":
        # Edge dof 3+k sits on local facet k; edge_of follows edge_pairs'
        # (cell, local facet) order, so a reshape is the whole lookup.
        edge_dofs = n_verts + edge_of.reshape(len(cells), 3)
        dofmap = onp.concatenate([cells, edge_dofs], axis=1)
        n_dofs = n_verts + len(edges)
    else:
        raise NotImplementedError(f"build_space for {element.name}")
    space = FunctionSpace(
        element=element,
        cells=StaticArray(cells),
        dofmap=StaticArray(dofmap),
        edges=StaticArray(edges),
        n_verts=n_verts,
        n_dofs=n_dofs,
    )
    groups = Groups(
        cells=dict(data.cell_groups),
        facets=dict(data.facet_groups),
        points=dict(data.point_groups),
        periodic=list(data.periodic),
    )
    return space, groups, jnp.asarray(data.points)


def facet_dofs(space: FunctionSpace, facets: onp.ndarray) -> onp.ndarray:
    """Dof ids touched by (cell, local_facet) rows, sorted and unique.

    This is the one place the "a tagged curve contributes vertex AND edge
    dofs" rule lives: P1 facets touch their two vertices; P2 facets add
    the edge dof (local dof 3+k on facet k).

    Args:
        space: The field's space.
        facets: (n_f, 2) array of (cell, local_facet) rows.

    Returns:
        (n,) sorted unique dof ids.
    """
    verts = facet_vertices(space.cells.a, facets)
    if space.element.name == "P1":
        return onp.unique(verts)
    if space.element.name == "P2":
        edge = space.dofmap.a[facets[:, 0], 3 + facets[:, 1]]
        return onp.unique(onp.concatenate([verts.ravel(), edge]))
    raise NotImplementedError(f"facet dofs for {space.element.name}")


def _topology(fields: dict[str, FunctionSpace | None]) -> StaticArray:
    """Shared cell topology of the named unknowns (asserted at Problem)."""
    for _, fs in sorted(fields.items()):
        if fs is not None:
            return fs.cells
    raise ValueError("no field with a space")

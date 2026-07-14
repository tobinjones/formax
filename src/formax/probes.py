"""Point probes: evaluation of a field (and its gradient) at fixed points.

A probe is located once, in phase 1, against the reference configuration;
evaluation is a pure phase-2 function of (coords, dofs). Point evaluation
is not assembly — no measures, no quadrature, no scatter — so it lives in
its own module and consumes only the element tables and physical_grads.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as onp
from jaxtyping import Array, Float

from formax.assemble import physical_grads
from formax.elements import _BARY_GRADS, _TABLES
from formax.space import FunctionSpace
from formax.statics import StaticArray

Coords = Float[Array, "n_verts 2"]
Dofs = Float[Array, "n_dofs"]

#: Barycentric slack allowed when deciding a point is inside a cell.
#: Barycentric coordinates are dimensionless, so this is scale-free.
_INSIDE_TOL = 1e-9


class Probes(eqx.Module):
    """Point evaluation, fixed in the reference configuration and bound to
    the space it was located against (the (cell, ref_coords) pair is
    meaningless for any other space).

    Two usage notes: grad(u) at a mesh NODE depends on the arbitrary
    owning cell — place B-field sensors interior to (air) cells; and under
    shape optimisation a probe MOVES WITH THE MESH — place probes in
    frozen regions, or the objective's physical location changes as the
    design iterates.

    Beyond (space, cell, ref_coords), the fields are phase-1 derived
    tables: the basis evaluated at the located reference points and the
    owning cells' vertex and dof rows, so `values`/`grads` are one einsum
    each. Fully static — hashable, leafless, jit-stable.
    """

    space: FunctionSpace = eqx.field(static=True)
    cell: StaticArray = eqx.field(static=True)  # (n_p,)
    ref_coords: StaticArray = eqx.field(static=True)  # (n_p, 2)
    shape_vals: StaticArray = eqx.field(static=True)  # (n_p, n_b)
    grads_ref: StaticArray = eqx.field(static=True)  # (n_p, n_b, 2)
    cell_verts: StaticArray = eqx.field(static=True)  # (n_p, 3)
    cell_dofs: StaticArray = eqx.field(static=True)  # (n_p, n_b)

    @classmethod
    def locate(cls, space: FunctionSpace, coords0: Coords, points: onp.ndarray) -> "Probes":
        """Phase 1: find each point's owning cell on the reference mesh.

        Brute force over all cells (probes are few; this runs once): the
        owner is the cell where the point's smallest barycentric
        coordinate is largest — the most-interior cell, which is also a
        deterministic tie-break for points on shared edges or vertices.

        Args:
            space: The field's space; the probe binds to it.
            coords0: Reference coordinates the mesh was built with.
            points: (n_p, 2) physical COORDINATES to probe.

        Returns:
            A Probes bound to `space`.

        Raises:
            ValueError: If a point lies outside every cell.
        """
        pts = onp.asarray(coords0)
        points = onp.atleast_2d(onp.asarray(points))
        cells = space.cells.a
        v = pts[cells]  # (n_cells, 3, 2)
        t = onp.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]], axis=-1)  # (n_cells, 2, 2)
        d = points[:, None, :] - v[None, :, 0, :]  # (n_p, n_cells, 2)
        ref = onp.einsum("cde,pce->pcd", onp.linalg.inv(t), d)  # (n_p, n_cells, 2)
        bary = onp.stack([1 - ref.sum(axis=-1), ref[..., 0], ref[..., 1]], axis=-1)
        worst = bary.min(axis=-1)  # (n_p, n_cells)
        owner = worst.argmax(axis=1)
        inside = worst[onp.arange(len(points)), owner]
        outside = onp.nonzero(inside < -_INSIDE_TOL)[0]
        if len(outside):
            i = outside[0]
            raise ValueError(
                f"probe point {i} at {points[i].tolist()} is outside the mesh "
                f"(best min-barycentric coordinate {inside[i]:.3e})"
            )
        ref_coords = ref[onp.arange(len(points)), owner]
        vals_fn, grads_fn = _TABLES[space.element.name]
        return cls(
            space=space,
            cell=StaticArray(owner),
            ref_coords=StaticArray(ref_coords),
            shape_vals=StaticArray(vals_fn(ref_coords)),
            grads_ref=StaticArray(grads_fn(ref_coords)),
            cell_verts=StaticArray(cells[owner]),
            cell_dofs=StaticArray(space.dofmap.a[owner]),
        )

    def values(self, coords: Coords, dofs: Dofs) -> Float[Array, "n_p vec"]:
        """Field values at the probe points.

        `coords` is accepted and unused: Lagrange point values at fixed
        reference coordinates do not depend on geometry. The argument
        stays for API uniformity with `grads` and the isoparametric seam.
        """
        del coords
        u_e = dofs[jnp.asarray(self.cell_dofs.a)]  # (n_p, n_b)
        return jnp.einsum("pb,pb->p", jnp.asarray(self.shape_vals.a), u_e)[:, None]

    def grads(self, coords: Coords, dofs: Dofs) -> Float[Array, "n_p vec 2"]:
        """Physical field gradients at the probe points.

        Geometry comes from the owning cells' vertex coordinates (straight
        P1 geometry, constant Jacobian per cell) — probes on a deforming
        mesh contribute their shape-derivative terms automatically.
        """
        x_e = coords[jnp.asarray(self.cell_verts.a)]  # (n_p, 3, 2)
        jac = jnp.einsum("bd,pbe->pde", jnp.asarray(_BARY_GRADS), x_e)  # (n_p, 2, 2)
        jac = eqx.error_if(jac, jnp.linalg.det(jac) <= 0.0, "inverted element (detJ <= 0)")
        phys = physical_grads(jnp.asarray(self.grads_ref.a), jnp.linalg.inv(jac))
        u_e = dofs[jnp.asarray(self.cell_dofs.a)]  # (n_p, n_b)
        return jnp.einsum("pb,pbe->pe", u_e, phys)[:, None, :]

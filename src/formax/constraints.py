"""Constraints: one affine prolongation per field.

    u_full = P @ u_free + g(dof_coords(coords), params)

The gather+sign form of P covers Dirichlet now and (anti-)periodic tying
and constant-fixing later; restrict is P^T, so the reduced Jacobian is
P^T J P and SPD survives (PHILOSOPHY appendix).
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as onp
from jaxtyping import Array, Float, PyTree

from formax.mesh import Groups, facet_vertices
from formax.space import Coords, FunctionSpace
from formax.statics import StaticArray

Dofs = Float[Array, "n_dofs"]

DirichletValue = float | Callable[..., Array]


def _compatible(a: DirichletValue, b: DirichletValue) -> bool:
    """Whether two Dirichlet specs may share a dof (equal values merge)."""
    if a is b:
        return True
    if callable(a) or callable(b):
        return False
    return float(a) == float(b)


class Constraints(eqx.Module):
    """The affine prolongation of one field, built once in phase 1.

    Attributes:
        src: (n_dofs,) index into the free vector, or -1 for fixed rows.
        sign: (n_dofs,) +-1 (all +1 until periodic tying lands).
        fixed_idx: (n_fixed,) dof ids filled by bc_value_fn.
        n_free: Number of free dofs.
        perm: (n_dofs,) stable argsort of the restrict segment vector, so
            restrict runs a sorted segment_sum — deterministic, no atomics.
        seg_sorted: (n_dofs,) the segment vector in sorted order.
        bc_value_fn: (x_fixed, params) -> values at the fixed dofs. Built
            once here, so it is identity-stable for the program lifetime.
    """

    src: StaticArray = eqx.field(static=True)
    sign: StaticArray = eqx.field(static=True)
    fixed_idx: StaticArray = eqx.field(static=True)
    n_free: int = eqx.field(static=True)
    perm: StaticArray = eqx.field(static=True)
    seg_sorted: StaticArray = eqx.field(static=True)
    bc_value_fn: Callable = eqx.field(static=True)

    @classmethod
    def build(
        cls,
        space: FunctionSpace,
        groups: Groups,
        *,
        dirichlet: dict[str, DirichletValue],
        periodic: dict[str, int] | None = None,
        fix_constant: bool = False,
    ) -> "Constraints":
        """Phase 1: resolve tagged facet groups to fixed dofs.

        Args:
            space: The field's space (P1 in this plan: facet dofs are its
                vertices).
            groups: Named index sets from build_space.
            dirichlet: Group name -> value. A scalar fixes the dof to that
                constant; a callable is (x, params) -> values, evaluated at
                the (moving) dof positions. Conflicting values at shared
                dofs raise; equal values merge.
            periodic: Not yet implemented (plan 002+).
            fix_constant: Not yet implemented (plan 002+).

        Returns:
            The Constraints for this field.
        """
        if periodic:
            raise NotImplementedError("periodic tying lands in a later plan")
        if fix_constant:
            raise NotImplementedError("constant fixing lands in a later plan")
        if space.element.name != "P1":
            raise NotImplementedError(f"boundary dofs for {space.element.name}")

        claim: dict[int, str] = {}  # dof id -> group that fixed it
        for name, spec in dirichlet.items():
            if not isinstance(spec, float | int) and not callable(spec):
                raise NotImplementedError("per-component Dirichlet tuples need vec > 1")
            if name not in groups.facets:
                raise KeyError(f"unknown facet group '{name}'. Available: {sorted(groups.facets)}")
            verts = facet_vertices(space.cells.a, groups.facets[name])
            for dof in onp.unique(verts).tolist():
                other = claim.get(dof)
                if other is not None and not _compatible(dirichlet[other], spec):
                    raise ValueError(
                        f"conflicting Dirichlet values at dof {dof}: "
                        f"groups '{other}' and '{name}' disagree"
                    )
                claim.setdefault(dof, name)

        fixed = onp.array(sorted(claim), dtype=onp.int64)
        owner = onp.array([claim[d] for d in fixed] or [], dtype=object)
        entries = tuple(
            (onp.nonzero(owner == name)[0], spec)
            for name, spec in dirichlet.items()
            if (owner == name).any()
        )

        def bc_value_fn(x: Float[Array, "n_fixed 2"], params: PyTree) -> Float[Array, "n_fixed"]:
            out = jnp.zeros(x.shape[0], dtype=x.dtype)
            for pos, spec in entries:
                vals = spec if isinstance(spec, float | int) else spec(x[pos], params)
                out = out.at[pos].set(jnp.broadcast_to(jnp.asarray(vals), (len(pos),)))
            return out

        n = space.n_dofs
        src = -onp.ones(n, dtype=onp.int64)
        free_mask = onp.ones(n, dtype=bool)
        free_mask[fixed] = False
        n_free = int(free_mask.sum())
        src[free_mask] = onp.arange(n_free)
        seg = onp.where(src >= 0, src, n_free)
        perm = onp.argsort(seg, kind="stable")
        return cls(
            src=StaticArray(src),
            sign=StaticArray(onp.ones(n)),
            fixed_idx=StaticArray(fixed),
            n_free=n_free,
            perm=StaticArray(perm),
            seg_sorted=StaticArray(seg[perm]),
            bc_value_fn=bc_value_fn,
        )


def prolong(
    u_free: Float[Array, "n_free"],
    coords: Coords,
    space: FunctionSpace,
    cons: Constraints,
    params: PyTree,
) -> Dofs:
    """u_full = P u_free + g(x, params), for one field. Pure."""
    src = jnp.asarray(cons.src.a)
    sign = jnp.asarray(cons.sign.a)
    u = jnp.where(src >= 0, sign * u_free[jnp.clip(src, 0)], 0.0)
    fixed = jnp.asarray(cons.fixed_idx.a)
    xd = space.dof_coords(coords)
    return u.at[fixed].set(cons.bc_value_fn(xd[fixed], params))


def restrict(r_full: Dofs, cons: Constraints) -> Float[Array, "n_free"]:
    """r_free = P^T r_full. Deterministic: the segment vector was argsorted
    in phase 1, so the hot path is a sorted segment_sum — no atomics, no
    runtime sort (PHILOSOPHY §7). Fixed rows land in the discarded trailing
    segment."""
    sign = jnp.asarray(cons.sign.a)
    perm = jnp.asarray(cons.perm.a)
    seg = jnp.asarray(cons.seg_sorted.a)
    out = jax.ops.segment_sum(
        (sign * r_full)[perm],
        seg,
        num_segments=cons.n_free + 1,
        indices_are_sorted=True,
    )
    return out[:-1]

"""Geometry from coordinates, and differentiable assembly of terms.

Geometry is a pure function of the coords argument (PHILOSOPHY §4): nothing
geometric is cached as state, so shape differentiability is a corollary of
the architecture. Assembly is gather -> per-cell (or per-facet) kernel ->
sorted segment_sum per field; the pointwise prologue is one function per
measure type with three consumers — the residual, the scalar assembler,
and the Jacobi diagonal (PHILOSOPHY §7, §8).
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PyTree

from formax.constraints import prolong, restrict
from formax.elements import ReferenceElement
from formax.form import (
    Measure,
    Problem,
    Q,
    _prepare_params,
    _TermPlan,
    field_cons,
    field_space,
)
from formax.space import Coords, FunctionSpace, _topology

Scalar = Float[Array, ""]
Solution = dict[str, Float[Array, "n_dofs"]]


def cell_geometry(
    x_cell: Float[Array, "3 2"], ref: ReferenceElement, *, on_fail: str = "error"
) -> tuple[Float[Array, "n_q 2 2"], Float[Array, "n_q"], Float[Array, "n_q"]]:
    """Returns (invJ, JxW, detJ) — geometry only, shared by every field.

    Uses the P1 geometry basis, never a slice of field tables. The per-quad
    leading axis is kept although J is constant for P1 geometry — that
    slack is the isoparametric seam.

    Args:
        x_cell: The cell's vertex coordinates.
        ref: Reference tables carrying the geometry basis and quadrature.
        on_fail: "error" raises on an inverted cell (default); "nan"
            injects NaN so one bad candidate rejects only itself.

    Returns:
        invJ (n_q, 2, 2), JxW (n_q,), detJ (n_q,). J[d, e] = dx_e / dxi_d.
    """
    g_ref = jnp.asarray(ref.geom_grads_ref.a)  # (n_q, 3, 2)
    q_w = jnp.asarray(ref.q_w.a)
    jac = jnp.einsum("qbd,be->qde", g_ref, x_cell)  # (n_q, 2, 2)
    det = jnp.linalg.det(jac)
    if on_fail == "error":
        det = eqx.error_if(det, det <= 0.0, "inverted element (detJ <= 0)")
    else:
        det = jnp.where(det > 0.0, det, jnp.nan)
    return jnp.linalg.inv(jac), det * q_w, det


def facet_geometry(
    x_cell: Float[Array, "3 2"],
    loc: Int[Array, ""],
    ref: ReferenceElement,
    *,
    on_fail: str = "error",
) -> tuple[Float[Array, "2"], Float[Array, "n_qf"], Float[Array, "n_qf 2"]]:
    """Returns (n, ds_w, x_q) for one facet of one cell.

    Uses vertex coordinates directly — correct for straight (sub-
    parametric) edges, the v1 geometry model; curved boundaries would
    re-route this through geometry-basis tangents (the isoparametric
    seam). Normals and lengths depend on coords, so boundary loads on a
    deforming mesh contribute their shape-derivative terms automatically.

    Args:
        x_cell: The owning cell's vertex coordinates.
        loc: Local facet index in {0, 1, 2}.
        ref: Reference tables carrying the 1D rule and facet convention.
        on_fail: "error" raises on a degenerate (zero-length) facet;
            "nan" poisons only the offending value.

    Returns:
        n (2,) outward unit normal (CCW cells), ds_w (n_qf,) physical
        quadrature weights, x_q (n_qf, 2) quadrature points on the facet.
    """
    lv = jnp.asarray(ref.local_facet_verts.a)[loc]
    v0, v1 = x_cell[lv[0]], x_cell[lv[1]]
    t = v1 - v0
    length = jnp.linalg.norm(t)
    if on_fail == "error":
        length = eqx.error_if(length, length <= 0.0, "degenerate facet (length <= 0)")
    else:
        length = jnp.where(length > 0.0, length, jnp.nan)
    n = jnp.stack([t[1], -t[0]]) / length  # outward <=> CCW cells
    s = 0.5 * (jnp.asarray(ref.facet_q_1d.a) + 1.0)
    x_q = v0 + s[:, None] * t
    ds_w = jnp.asarray(ref.facet_q_w.a) * (length / 2.0)
    return n, ds_w, x_q


def physical_grads(
    grads_ref: Float[Array, "n_q n_b 2"], inv_jac: Float[Array, "n_q 2 2"]
) -> Float[Array, "n_q n_b 2"]:
    """Chain rule: grad_x phi[b, e] = sum_d grad_xi phi[b, d] inv(J)[e, d].

    The e/d order matters: contracting "qbd,qde" uses the transpose and is
    wrong; detJ is unaffected and structured meshes (symmetric per-cell
    Jacobians) hide it. CI: randomized-affine cells vs analytic gradients.
    """
    return jnp.einsum("qbd,qed->qbe", grads_ref, inv_jac)


def _lower_energy(w: Callable, n_fields: int) -> Callable:
    """Per-slot lowering: (f_i, F_i) = (dw/du_i, dw/dDu_i) per field.

    One grad call over all slot argnums, valid for volume and surface
    energies alike.
    """
    argnums = tuple(range(2 * n_fields))

    def flux_kernel(*args):  # (u_1, g_1, ..., u_k, g_k, q, params)
        gs = jax.grad(w, argnums=argnums)(*args)
        return tuple((gs[2 * i], gs[2 * i + 1]) for i in range(n_fields))

    return flux_kernel


def _cell_kernel_inputs(x_e, u_es, plan: _TermPlan):
    """Per-cell prologue: gather -> geometry -> q -> field values.

    Frozen measures stop-gradient the gathered coordinates here — values
    stay live; only the coords cotangent (and its tape) is dropped.

    Returns:
        (q, jxw, kargs, test_pairs) where kargs are the kernel's (u, Du)
        slots and test_pairs the (phi, grads) tables per declared field.
    """
    m = plan.term.measure
    if isinstance(m, Measure) and m.frozen:
        x_e = jax.lax.stop_gradient(x_e)
    inv_jac, jxw, det = cell_geometry(x_e, plan.ref, on_fail=m.on_fail)
    q = Q(x=jnp.asarray(plan.ref.geom_shape_vals.a) @ x_e, detJ=det)
    kargs, test_pairs = [], []
    for name, u_e in zip(plan.term.fields, u_es, strict=True):
        fr = plan.field_refs[name]
        phi = jnp.asarray(fr.shape_vals.a)  # (n_q, n_b)
        grads = physical_grads(jnp.asarray(fr.grads_ref.a), inv_jac)
        kargs += [
            (phi @ u_e)[:, None],  # u_q  (n_q, vec=1)
            jnp.einsum("qbe,b->qe", grads, u_e)[:, None, :],  # (n_q, 1, 2)
        ]
        test_pairs.append((phi, grads))
    return q, jxw, kargs, test_pairs


def _facet_kernel_inputs(x_e, loc, u_es, plan: _TermPlan):
    """Per-facet prologue, the surface twin of _cell_kernel_inputs.

    The cell Jacobian is constant for straight P1 geometry, so it is
    evaluated once from the constant geometry gradients (row 0 of the
    volume table); curved geometry would need per-facet-point geometry
    tables — the isoparametric seam widens here, on purpose.

    Returns:
        (q, ds_w, kargs, test_pairs) with q carrying x and the outward
        normal n (detJ stays None: volume-only state).
    """
    m = plan.term.measure
    n, ds_w, x_q = facet_geometry(x_e, loc, plan.ref, on_fail=m.on_fail)
    g_ref = jnp.asarray(plan.ref.geom_grads_ref.a)[0]  # (3, 2), constant
    jac = jnp.einsum("bd,be->de", g_ref, x_e)
    inv_jac = jnp.broadcast_to(jnp.linalg.inv(jac), (len(ds_w), 2, 2))
    q = Q(x=x_q, n=jnp.broadcast_to(n, x_q.shape))
    kargs, test_pairs = [], []
    for name, u_e in zip(plan.term.fields, u_es, strict=True):
        fr = plan.field_refs[name]
        phi = jnp.asarray(fr.facet_shape_vals.a)[loc]  # (n_qf, n_b)
        grads = physical_grads(jnp.asarray(fr.facet_grads_ref.a)[loc], inv_jac)
        kargs += [
            (phi @ u_e)[:, None],  # u_q  (n_qf, vec=1)
            jnp.einsum("qbe,b->qe", grads, u_e)[:, None, :],  # (n_qf, 1, 2)
        ]
        test_pairs.append((phi, grads))
    return q, ds_w, kargs, test_pairs


def _chunked_map(f: Callable, xs: PyTree, batch_size: int | None) -> PyTree:
    """Memory-bounded per-cell map (PHILOSOPHY §7).

    batch_size=None is a plain vmap. Otherwise fixed-shape chunking: the
    leading axis is padded to a multiple of batch_size by replicating the
    last real cell (a valid cell, so detJ checks never fire on padding;
    the duplicates are sliced off before any scatter), and a checkpointed
    vmap is scanned over the chunks. Exactly one batch shape is compiled,
    and the remat bounds the coords-cotangent tape everywhere.
    """
    if batch_size is None:
        return jax.vmap(f)(xs)
    n = jax.tree_util.tree_leaves(xs)[0].shape[0]
    n_chunks = -(-n // batch_size)
    n_pad = n_chunks * batch_size

    def pad(a):
        if n_pad == n:
            return a
        return jnp.concatenate([a, jnp.repeat(a[-1:], n_pad - n, axis=0)])

    def chunk(a):
        return a.reshape((n_chunks, batch_size, *a.shape[1:]))

    xs_c = jax.tree_util.tree_map(lambda a: chunk(pad(a)), xs)
    ys_c = jax.lax.map(jax.checkpoint(jax.vmap(f)), xs_c)
    return jax.tree_util.tree_map(lambda a: a.reshape((n_pad, *a.shape[2:]))[:n], ys_c)


def _gather(sol: Solution, coords: Coords, fields, plan: _TermPlan):
    """Per-cell arrays of one term: (u_cs, x_c, locs) — locs None on volumes."""
    m = plan.term.measure
    surface = not isinstance(m, Measure)
    cell_ids = jnp.asarray(m.facet_cell.a if surface else m.cells.a)
    locs = jnp.asarray(m.facet_loc.a) if surface else None
    x_c = coords[jnp.asarray(_topology(fields).a)[cell_ids]]  # (n_c, 3, 2)
    u_cs = tuple(
        sol[n][jnp.asarray(field_space(fields, n).dofmap.a)[cell_ids]] for n in plan.term.fields
    )
    return u_cs, x_c, locs


def _local_rows_fn(kernel: Callable, plan: _TermPlan, p_q, p_axes) -> Callable:
    """The per-cell/per-facet local residual rows of one term.

    Returns local_rows(u_es, x_e, loc) -> tuple of (n_b_i,) per declared
    field; loc is None on volume measures (a static distinction).
    """
    n_fields = len(plan.term.fields)
    kq = jax.vmap(kernel, in_axes=(0,) * (2 * n_fields) + (0, p_axes))
    surface = not isinstance(plan.term.measure, Measure)

    def local_rows(u_es, x_e, loc):
        if surface:
            q, w, kargs, pairs = _facet_kernel_inputs(x_e, loc, u_es, plan)
        else:
            q, w, kargs, pairs = _cell_kernel_inputs(x_e, u_es, plan)
        outs = kq(*kargs, q, p_q)  # ((f_i, F_i), ...) with a leading quad axis
        return tuple(
            jnp.einsum("q,qv,qb->b", w, f, phi)  # int f . v
            + jnp.einsum("q,qve,qbe->b", w, big_f, g)  # int F : grad v
            for (f, big_f), (phi, g) in zip(outs, pairs, strict=True)
        )

    return local_rows


def _scatter_rows(plan: _TermPlan, fields, r_cs) -> Solution:
    """Deterministic per-field scatter of local rows to full dof rows."""
    out = {}
    for n, r_c in zip(plan.term.fields, r_cs, strict=True):
        sc = plan.scatter[n]  # phase-1 sorted-scatter product
        out[n] = jax.ops.segment_sum(
            r_c.ravel()[jnp.asarray(sc.perm.a)],
            jnp.asarray(sc.ids.a),
            num_segments=field_space(fields, n).n_dofs,
            indices_are_sorted=True,  # deterministic: no atomics, no sort
        )
    return out


def _term_residual(
    sol: Solution,
    coords: Coords,
    fields: dict[str, FunctionSpace | None],
    kernel: Callable,
    plan: _TermPlan,
    params: PyTree,
) -> Solution:
    """One term's contribution to its declared fields' full rows."""
    m = plan.term.measure
    p_q, p_axes = _prepare_params(params, m.name)
    local_rows = _local_rows_fn(kernel, plan, p_q, p_axes)
    u_cs, x_c, locs = _gather(sol, coords, fields, plan)
    if isinstance(m, Measure):
        r_cs = _chunked_map(lambda a: local_rows(a[0], a[1], None), (u_cs, x_c), m.batch_size)
    else:
        r_cs = jax.vmap(lambda a: local_rows(a[0], a[1], a[2]))((u_cs, x_c, locs))
    return _scatter_rows(plan, fields, r_cs)


def residual_full(sol: Solution, coords: Coords, problem: Problem, params: PyTree) -> Solution:
    """Unrestricted residual rows per field.

    The entries at fixed dofs are the Dirichlet reactions — total
    flux/current/force through constrained boundaries — exposed because
    they are among the most-asked-for engineering outputs.
    """
    dt = jax.tree_util.tree_leaves(sol)[0].dtype
    r = {n: jnp.zeros(fs.n_dofs, dtype=dt) for n, fs in problem.fields.items() if fs is not None}
    for plan in problem.plans:
        t = plan.term
        if not t.fields:
            continue  # purely geometric terms contribute no rows
        k = _lower_energy(t.integrand, len(t.fields)) if t.is_energy else t.integrand
        contrib = _term_residual(sol, coords, problem.fields, k, plan, params)
        for n, c in contrib.items():
            r[n] = r[n] + c
    return r


def residual(
    free: dict[str, Array], coords: Coords, problem: Problem, params: PyTree
) -> dict[str, Array]:
    """The restricted residual: dict of free dofs in, matching dict out.

    Pure — the function every transform guarantee is stated against.
    CI invariant: grad(assemble_scalar . prolong) == residual for
    all-energy problems.
    """
    sol = {
        n: prolong(free[n], coords, fs, field_cons(problem.cons, n), params)
        for n, fs in problem.fields.items()
        if fs is not None
    }
    r = residual_full(sol, coords, problem, params)
    return {n: restrict(r[n], field_cons(problem.cons, n)) for n in r}


def assemble_scalar(
    problem: Problem,
    coords: Coords,
    sol: Solution,
    params: PyTree,
    *,
    terms=None,
) -> Scalar:
    """Sum of energy-style Terms as a scalar — same machinery as residuals.

    Differentiable w.r.t. sol, params, and coords. terms=None uses
    problem.terms; a custom tuple (e.g. only the potential terms, for
    virtual-work forces) is tabulated through the same cache.
    """
    plans = problem.plans if terms is None else tuple(problem._plan(t) for t in terms)
    total = jnp.asarray(0.0, dtype=jax.tree_util.tree_leaves(sol)[0].dtype)
    for plan in plans:
        t = plan.term
        if not t.is_energy:
            raise NotImplementedError("flux functionals: later plan")
        p_q, p_axes = _prepare_params(params, t.measure.name)
        wq = jax.vmap(t.integrand, in_axes=(0,) * (2 * len(t.fields)) + (0, p_axes))
        surface = not isinstance(t.measure, Measure)

        def local_energy(u_es, x_e, loc, _plan=plan, _p=p_q, _wq=wq, _surface=surface):
            if _surface:
                q, w, kargs, _ = _facet_kernel_inputs(x_e, loc, u_es, _plan)
            else:
                q, w, kargs, _ = _cell_kernel_inputs(x_e, u_es, _plan)
            return jnp.sum(w * _wq(*kargs, q, _p))

        u_cs, x_c, locs = _gather(sol, coords, problem.fields, plan)
        if isinstance(t.measure, Measure):
            e = _chunked_map(
                lambda a: local_energy(a[0], a[1], None), (u_cs, x_c), t.measure.batch_size
            )
        else:
            e = jax.vmap(lambda a: local_energy(a[0], a[1], a[2]))((u_cs, x_c, locs))
        total = total + jnp.sum(e)
    return total


def _jacobi_diag(sol: Solution, coords: Coords, problem: Problem, params: PyTree) -> Solution:
    """Full-row diagonal of d residual_full / d sol, for energy terms.

    Per-cell (per-facet) local Hessian diagonals per declared field —
    cross-dof and cross-field entries ignored, which is what Jacobi means
    — scattered through the same phase-1 sorted products, so it is as
    deterministic as the residual. The caller wraps it in stop_gradient:
    a preconditioner may use stale values because only convergence
    depends on them; the answer does not (PHILOSOPHY §4, §9).
    """
    dt = jax.tree_util.tree_leaves(sol)[0].dtype
    diag = {n: jnp.zeros(fs.n_dofs, dtype=dt) for n, fs in problem.fields.items() if fs is not None}
    for plan in problem.plans:
        t = plan.term
        if not t.fields:
            continue  # purely geometric terms have no rows
        if not t.is_energy:
            raise NotImplementedError("Jacobi diagonal for flux terms: later plan")
        kernel = _lower_energy(t.integrand, len(t.fields))
        p_q, p_axes = _prepare_params(params, t.measure.name)
        local_rows = _local_rows_fn(kernel, plan, p_q, p_axes)

        def local_diag(u_es, x_e, loc, _rows=local_rows):
            jac = jax.jacfwd(lambda us: _rows(us, x_e, loc))(u_es)
            return tuple(jnp.diagonal(jac[i][i]) for i in range(len(u_es)))

        u_cs, x_c, locs = _gather(sol, coords, problem.fields, plan)
        if isinstance(t.measure, Measure):
            d_cs = _chunked_map(
                lambda a: local_diag(a[0], a[1], None), (u_cs, x_c), t.measure.batch_size
            )
        else:
            d_cs = jax.vmap(lambda a: local_diag(a[0], a[1], a[2]))((u_cs, x_c, locs))
        for n, c in _scatter_rows(plan, problem.fields, d_cs).items():
            diag[n] = diag[n] + c
    return diag

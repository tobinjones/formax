"""Geometry from coordinates, and differentiable assembly of volume terms.

Geometry is a pure function of the coords argument (PHILOSOPHY §4): nothing
geometric is cached as state, so shape differentiability is a corollary of
the architecture. Assembly is gather -> per-cell kernel (vmap or
fixed-shape chunked scan) -> sorted segment_sum per field; the per-cell
prologue is one function with two consumers, the residual and the scalar
assembler (PHILOSOPHY §7, §8).
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PyTree

from formax.constraints import prolong, restrict
from formax.elements import ReferenceElement
from formax.form import Problem, Q, _prepare_params, _TermPlan, field_cons, field_space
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

    One grad call over all slot argnums, valid for volume and (later)
    surface energies alike.
    """
    argnums = tuple(range(2 * n_fields))

    def flux_kernel(*args):  # (u_1, g_1, ..., u_k, g_k, q, params)
        gs = jax.grad(w, argnums=argnums)(*args)
        return tuple((gs[2 * i], gs[2 * i + 1]) for i in range(n_fields))

    return flux_kernel


def _cell_kernel_inputs(x_e, u_es, plan: _TermPlan):
    """Shared per-cell prologue: gather -> geometry -> q -> field values.

    Frozen measures stop-gradient the gathered coordinates here — values
    stay live; only the coords cotangent (and its tape) is dropped.

    Returns:
        (q, jxw, kargs, test_pairs) where kargs are the kernel's (u, Du)
        slots and test_pairs the (phi, grads) tables per declared field.
    """
    m = plan.term.measure
    if m.frozen:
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


def _volume_term_residual(
    sol: Solution,
    coords: Coords,
    fields: dict[str, FunctionSpace | None],
    kernel: Callable,
    plan: _TermPlan,
    params: PyTree,
) -> Solution:
    """One volume term's contribution to its declared fields' full rows."""
    fnames = plan.term.fields
    m = plan.term.measure
    cell_ids = jnp.asarray(m.cells.a)
    x_c = coords[jnp.asarray(_topology(fields).a)[cell_ids]]  # (n_c, 3, 2)
    p_q, p_axes = _prepare_params(params, m.name)
    spaces = {n: field_space(fields, n) for n in fnames}
    dofmaps = [jnp.asarray(spaces[n].dofmap.a)[cell_ids] for n in fnames]
    u_cs = tuple(sol[n][dm] for n, dm in zip(fnames, dofmaps, strict=True))
    kq = jax.vmap(kernel, in_axes=(0,) * (2 * len(fnames)) + (0, p_axes))

    def cell_residual(args):  # single argument: lax.map compatibility
        u_es, x_e = args
        q, jxw, kargs, pairs = _cell_kernel_inputs(x_e, u_es, plan)
        outs = kq(*kargs, q, p_q)  # ((f_i, F_i), ...) with leading n_q axis
        return tuple(
            jnp.einsum("q,qv,qb->b", jxw, f, phi)  # int f . v
            + jnp.einsum("q,qve,qbe->b", jxw, big_f, g)  # int F : grad v
            for (f, big_f), (phi, g) in zip(outs, pairs, strict=True)
        )

    r_cs = _chunked_map(cell_residual, (u_cs, x_c), m.batch_size)
    out = {}
    for n, r_c in zip(fnames, r_cs, strict=True):
        sc = plan.scatter[n]  # phase-1 sorted-scatter product
        out[n] = jax.ops.segment_sum(
            r_c.ravel()[jnp.asarray(sc.perm.a)],
            jnp.asarray(sc.ids.a),
            num_segments=spaces[n].n_dofs,
            indices_are_sorted=True,  # deterministic: no atomics, no sort
        )
    return out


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
        contrib = _volume_term_residual(sol, coords, problem.fields, k, plan, params)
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
        m = t.measure
        cell_ids = jnp.asarray(m.cells.a)
        x_c = coords[jnp.asarray(_topology(problem.fields).a)[cell_ids]]
        p_q, p_axes = _prepare_params(params, m.name)
        u_cs = tuple(
            sol[n][jnp.asarray(field_space(problem.fields, n).dofmap.a)[cell_ids]] for n in t.fields
        )
        wq = jax.vmap(t.integrand, in_axes=(0,) * (2 * len(t.fields)) + (0, p_axes))

        def cell_energy(args, _plan=plan, _p=p_q, _wq=wq):
            u_es, x_e = args
            q, jxw, kargs, _ = _cell_kernel_inputs(x_e, u_es, _plan)
            return jnp.sum(jxw * _wq(*kargs, q, _p))

        total = total + jnp.sum(_chunked_map(cell_energy, (u_cs, x_c), m.batch_size))
    return total

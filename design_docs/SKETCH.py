"""API sketch — differentiable FEM in JAX.

Purpose: pin architecture, signatures, pytree structure, and array
shapes so the seams can be reviewed before implementation.

Shape vocabulary:
  n_verts   geometry nodes (P1 coords — THE dynamic argument)
  n_dofs_i  dofs of field i (P2: n_verts + n_edges)
  n_cells / n_c   all cells (triangles) / cells of one Measure
  n_f       facets of one FacetMeasure
  n_q/n_qf  volume / facet quadrature points
  n_b_i     basis functions per cell of field i (P0: 1, P1: 3, P2: 6)
  vec       components within ONE field (v1: always 1; fields are the
            heterogeneous named axis, vec the homogeneous one — orthogonal)

Sections: [1] phase-1 data & gmsh  [2] static core (Element/FunctionSpace)
[3] measures  [4] constraints  [5] physics: kernels, q-context, params,
Terms, Problem  [6] geometry  [7] assembly  [8] scalars, probes, projection
[9] solve & solver backends  [10] the shape stack (parametrization,
extension, quality, remesh loop)  [11] end-to-end example.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Literal, Protocol, Any

import numpy as onp  # phase 1 only
import jax
import jax.numpy as jnp
import equinox as eqx
import lineax as lx
import optimistix as optx
from jaxtyping import Array, Float, Int, PyTree

Scalar = Float[Array, ""]
Coords = Float[Array, "n_verts 2"]  # the one dynamic geometry object
Dofs = Float[Array, "n_dofs"]  # one field's dofs. v1: vec == 1.
Solution = dict[str, Dofs]  # named fields; pytree dict ordering is
#   sorted-by-key — deterministic, documented. Future vec > 1 within a field:
#   NODE-MAJOR (interleaved) layout — dof of (node n, comp c) = n*vec + c.

OnFail = Literal["error", "nan"]
# ONE failure-semantics dial, shared by detJ checks (per measure), Newton
# convergence, and solver backends. "error": loud and early (default).
# "nan": the failing candidate poisons only itself — required inside vmapped
# design sweeps and line searches, where a hard error would kill the batch.


# ---------------------------------------------------------------------------
# [0] Static-field plumbing.
# ---------------------------------------------------------------------------
class StaticArray:
    """Immutable, hashable numpy array wrapper for static pytree fields.
    This is what lets FunctionSpace/Problem be leafless AND hashable, so a
    Problem passes through jit as an ordinary argument.

    SCALING CAVEAT (the FEAX/TracedStructure lesson — PHILOSOPHY §3):
    baking is two-tier. Pure-topology arrays (cells, dofmap, edges) stay
    baked; LARGE DERIVED index arrays — the sorted scatter perms
    (_sorted_scatter), any future CSR slot maps, 3D edge-sign/Piola tables
    — are the pre-decided candidates to become traced (never-
    differentiated) leaves if the compile-time-budget CI tripwire fires.
    A known move, not a v2 emergency."""

    def __init__(self, a: onp.ndarray):
        self._a = onp.ascontiguousarray(a)
        self._a.setflags(write=False)
        # Hash cached at construction: __hash__ runs on every jit dispatch.
        self._h = hash(
            (
                self._a.shape,
                str(self._a.dtype),
                hashlib.sha1(self._a.tobytes()).hexdigest(),
            )
        )

    def __array__(self):
        return self._a

    @property
    def a(self) -> onp.ndarray:
        return self._a

    def __hash__(self):
        return self._h

    def __eq__(self, other):
        return (
            isinstance(other, StaticArray)
            and self._h == other._h
            and onp.array_equal(self._a, other._a)
        )


# ===========================================================================
# [1] PHASE 1 — ingestion. Impure, host-side, runs once. No jax needed.
# ===========================================================================
@dataclass(frozen=True)
class PeriodicPair:
    """Node correspondence from gmsh setPeriodic. NOTE: no sign field —
    periodic vs ANTI-periodic is a physics choice (pole symmetry of A_z),
    declared at Constraints.build(periodic={tag: +-1}), never mesh data."""

    name: str
    master: onp.ndarray  # (n_pairs,) node ids
    slave: onp.ndarray  # (n_pairs,) node ids, matched order (gmsh guarantees)


@dataclass(frozen=True)
class MeshData:
    """Neutral ingestion schema. Adapters (gmsh, meshio, builders) produce
    this; the core consumes it. Keeps gmsh out of the core import graph."""

    points: onp.ndarray  # (n_verts, 2) float
    cells: onp.ndarray  # (n_cells, 3) int, CCW after repair
    cell_groups: dict[str, onp.ndarray]
    facet_groups: dict[str, onp.ndarray]  # (n_f, 2) = (cell, local_facet)
    point_groups: dict[str, onp.ndarray]
    periodic: list[PeriodicPair]


def from_gmsh_model(model: Any) -> MeshData:
    """Primary path: read a live gmsh session via its Python API.
    Steps (order matters):
      1. nodes + 2D elements; second-order -> strip midpoints, warn
      2. orientation repair: det(J) > 0 for every cell, flip otherwise  [LOUD]
      3. sorted-edge table (shared with build_space)
      4. tagged 1D line elements -> (cell, local_facet) via edge table
         [MUST run after step 2: flipping permutes local facet indices]
      5. setPeriodic correspondences -> PeriodicPair
      6. diagnostics: boundary facets in no group -> warn / strict error;
         detect the Mesh.SaveAll footgun (missing regions) and say so
    """
    raise NotImplementedError


def from_gmsh_file(path: str) -> MeshData:
    raise NotImplementedError


def from_meshio(mesh: Any) -> MeshData:
    """Secondary path: a meshio.Mesh (any format meshio reads): points and
    triangles, gmsh:physical cell data -> cell_groups, tagged lines ->
    facet_groups, orientation repair as in from_gmsh_model."""
    raise NotImplementedError


def unit_square(nx: int, ny: int) -> MeshData:
    raise NotImplementedError


@dataclass(frozen=True)
class Groups:
    """Named static index sets — the canonical product of gmsh physical
    groups; the only vocabulary the user-facing API speaks. Lookups raise
    with available names listed."""

    cells: dict[str, onp.ndarray]
    facets: dict[str, onp.ndarray]
    points: dict[str, onp.ndarray]
    periodic: list[PeriodicPair]


# ===========================================================================
# [2] STATIC CORE. FunctionSpace has NO dynamic fields; coordinates are an
# argument, never stored. The UNKNOWNS of a problem are declared as a plain
# dict {name: FunctionSpace | None} passed to Problem — the ONLY place the
# set of fields is written down; None entries are reserved for circuit
# globals (see FUTURES.py).
# ===========================================================================
class ReferenceElement(eqx.Module):
    """Reference-triangle tables at a given quadrature degree. All static.
    Built by `Element.tabulate(degree)`; cached per (element, degree)."""

    q_pts: StaticArray = eqx.field(static=True)  # (n_q, 2)
    q_w: StaticArray = eqx.field(static=True)  # (n_q,)
    # FIELD basis tables:
    shape_vals: StaticArray = eqx.field(static=True)  # (n_q, n_b)
    grads_ref: StaticArray = eqx.field(static=True)  # (n_q, n_b, 2)
    # GEOMETRY basis tables (P1 hats at the SAME quad points) — distinct from
    # the field tables. P2 vertex functions are NOT P1 hats: grad[l(2l-1)] =
    # (4l-1) grad l, so slicing grads_ref[:, :3] is WRONG for the Jacobian.
    # This slot is part of the isoparametric seam (with cell_geometry,
    # facet_geometry, and dof_coords — see PHILOSOPHY §5).
    geom_shape_vals: StaticArray = eqx.field(static=True)  # (n_q, 3)
    geom_grads_ref: StaticArray = eqx.field(static=True)  # (n_q, 3, 2)
    # facet tables: 1D Gauss embedded in each of 3 local edges; full n_b
    # columns per edge (zeros where unsupported) => uniform einsums.
    facet_q_1d: StaticArray = eqx.field(static=True)  # (n_qf,) on [-1, 1]
    facet_q_w: StaticArray = eqx.field(static=True)  # (n_qf,)
    facet_shape_vals: StaticArray = eqx.field(static=True)  # (3, n_qf, n_b)
    facet_grads_ref: StaticArray = eqx.field(static=True)  # (3, n_qf, n_b, 2)
    local_facet_verts: StaticArray = eqx.field(static=True)  # (3, 2) CCW convention


class Element(eqx.Module):
    """Basis definition, no mesh attached. v1: P0, P1, P2 Lagrange on
    triangles, vendored closed-form tables (no basix dep). NOTE:
    Element.tabulate is the most-reused stub — implement first."""

    name: str = eqx.field(static=True)
    n_basis_per_cell: int = eqx.field(static=True)
    default_quad_degree: int = eqx.field(static=True)

    def tabulate(self, degree: int) -> ReferenceElement:
        raise NotImplementedError


P0 = Element(name="P0", n_basis_per_cell=1, default_quad_degree=1)
# P0: piecewise constants. Used for material maps and for reference
# geometric data carried as ordinary params (e.g. detJ0 for the inversion
# barrier — see w_barrier below). One basis function; trivially cheap.
P1 = Element(name="P1", n_basis_per_cell=3, default_quad_degree=2)
P2 = Element(name="P2", n_basis_per_cell=6, default_quad_degree=4)

_REF_CACHE: dict[tuple[str, int], ReferenceElement] = {}


def _tabulate(element: Element, degree: int) -> ReferenceElement:
    """Phase-1 (or trace-time) tabulation, cached per (element, degree).
    Pure host numpy; safe to call while tracing because inputs are static."""
    key = (element.name, degree)
    if key not in _REF_CACHE:
        _REF_CACHE[key] = element.tabulate(degree)
    return _REF_CACHE[key]


class FunctionSpace(eqx.Module):
    """ONE field's space over a topology. Every field static; every metric
    quantity is a pure function of a `coords` ARGUMENT."""

    element: Element = eqx.field(static=True)
    cells: StaticArray = eqx.field(static=True)  # (n_cells, 3)
    dofmap: StaticArray = eqx.field(static=True)  # (n_cells, n_b)
    edges: StaticArray = eqx.field(static=True)  # (n_edges, 2) sorted pairs
    n_verts: int = eqx.field(static=True)
    n_dofs: int = eqx.field(static=True)
    # TODO(restricted supports): allow construction over a CELL SUBSET with
    # its own dof numbering (V is meaningless in air). Problem construction
    # then validates measure.cells ⊆ support(field) — loud, listing names.
    # (Whole-mesh pin-to-zero wastes dofs and pollutes conditioning.)

    def dof_coords(self, coords: Coords) -> Float[Array, "n_dofs 2"]:
        """P2 dof positions DERIVED from P1 geometry, in-trace. (Straight
        edges — part of the isoparametric seam.)"""
        if self.element.name == "P1":
            return coords
        if self.element.name == "P0":
            raise NotImplementedError("P0 dof positions: cell centroids")
        mid = coords[jnp.asarray(self.edges.a)].mean(axis=1)
        return jnp.concatenate([coords, mid])


def edge_vertex_incidence(space: FunctionSpace) -> tuple[StaticArray, StaticArray]:
    """Signed edge -> vertex incidence (the discrete gradient G) as a
    phase-1 static product, straight off the sorted-edge table. Consumers:
    tree-cotree gauging (a spanning tree of the edge graph), discrete
    divergence projection of RHS currents, and auxiliary-space (Hiptmair-
    style) preconditioner components. Cheap to produce now; surgical to
    retrofit later. Returns (verts (n_edges, 2), signs (n_edges, 2))."""
    raise NotImplementedError


def _topology(fields: dict[str, FunctionSpace | None]) -> StaticArray:
    """Shared cell topology of the named unknowns (equality across fields is
    asserted at Problem construction). Pytree dict ordering is sorted-by-key:
    deterministic, documented."""
    for _, fs in sorted(fields.items()):
        if fs is not None:
            return fs.cells
    raise ValueError("no field with a space")


def build_space(
    data: MeshData, element: Element = P2
) -> tuple[FunctionSpace, Groups, Coords]:
    """Phase 1: unique sorted-edge enumeration -> dofmap; wrap tag index sets.
    Returns reference coords as a separate array — never stored on the space."""
    raise NotImplementedError


# ===========================================================================
# [3] MEASURES — a static cell/facet subset + quadrature degree + flags.
# Measures are FIELD-AGNOSTIC: reference tables for the fields a term
# touches are tabulated where fields and measures first meet — Problem
# construction. (So measures never go stale when a field is added, and the
# fields dict is written exactly once.)
# ===========================================================================
class Measure(eqx.Module):
    name: str = eqx.field(static=True)  # gmsh tag; PerRegion key
    cells: StaticArray = eqx.field(static=True)  # (n_c,) cell-id subset
    degree: int | None = eqx.field(static=True)  # None -> resolved by Problem
    frozen: bool = eqx.field(static=True)
    # frozen=True applies stop_gradient to this measure's gathered cell
    # coordinates in-trace. Geometry VALUES always track the live coords —
    # a frozen region that moves still integrates correctly; only its
    # contribution to shape gradients (and the corresponding AD tape) is
    # dropped. Memoisation of values from reference coords is NOT offered:
    # a preconditioner may use stale values (only convergence depends on
    # them); geometry may not (the answer does). NOTE the granularity: the
    # saving is real because freezing is per-measure (each measure is its
    # own trace region). Per-cell freezing inside one batched vmap would be
    # mask-then-discard — invisible cotangent sparsity, no saving.
    batch_size: int | None = eqx.field(static=True)  # fixed-shape chunking
    #   dial — see _chunked_map (padded to a multiple; checkpointed body)
    on_fail: str = eqx.field(static=True)  # OnFail, for detJ checks


class FacetMeasure(eqx.Module):
    """Facet incidence + quadrature. ONE type; what varies is which facets
    the phase-1 builder selects: ds() picks tagged exterior facets;
    interface() (future) picks interior facets between two differently-
    tagged regions, one-sided — same (facet_cell, facet_loc) structure, no
    +/- pairing. Two-sided dS (DG) is a v1 non-goal: it needs a fourth
    static table (cell+, cell-, loc+, loc-) plus a quad alignment
    permutation."""

    name: str = eqx.field(static=True)
    facet_cell: StaticArray = eqx.field(static=True)  # (n_f,)
    facet_loc: StaticArray = eqx.field(static=True)  # (n_f,) in {0,1,2}
    degree: int | None = eqx.field(static=True)
    on_fail: str = eqx.field(static=True)


def dx(
    groups: Groups,
    name: str,
    *,
    degree: int | None = None,
    frozen: bool = False,
    batch_size: int | None = None,
    on_fail: str = "error",
) -> Measure:
    if name not in groups.cells:
        raise KeyError(
            f"unknown cell group '{name}'. Available: {sorted(groups.cells)}"
        )
    return Measure(
        name=name,
        cells=StaticArray(groups.cells[name]),
        degree=degree,
        frozen=frozen,
        batch_size=batch_size,
        on_fail=on_fail,
    )


def ds(
    groups: Groups, name: str, *, degree: int | None = None, on_fail: str = "error"
) -> FacetMeasure:
    if name not in groups.facets:
        raise KeyError(
            f"unknown facet group '{name}'. Available: {sorted(groups.facets)}"
        )
    fg = groups.facets[name]
    return FacetMeasure(
        name=name,
        facet_cell=StaticArray(fg[:, 0]),
        facet_loc=StaticArray(fg[:, 1]),
        degree=degree,
        on_fail=on_fail,
    )


def interface(
    groups: Groups, between: tuple[str, str], *, side: str, degree: int | None = None
) -> FacetMeasure:
    """One-sided internal interface (e.g. iron/air coupling): interior
    facets shared by the two named regions, owned by the cells of `side`
    (the side-choice convention is fixed here, at the builder, when this is
    built). Falls out of the phase-1 edge-use tables."""
    raise NotImplementedError


# ===========================================================================
# [4] CONSTRAINTS — per-field affine prolongation:
#     u_full = P @ u_free + g(dof_coords(coords), params)
# gather+sign P covers Dirichlet (src == -1 rows, filled by g), (anti-)
# periodic tying, and constant fixing. restrict = P^T => reduced Jacobian is
# P^T J P (SPD preserved for energy systems). Cross-FIELD ties are a
# documented deferred item — rare, and representable as a joint prolongation
# over concatenated fields when needed.
# ===========================================================================
class Constraints(eqx.Module):
    src: StaticArray = eqx.field(static=True)  # (n_dofs,) free index or -1
    sign: StaticArray = eqx.field(static=True)  # (n_dofs,) +-1
    fixed_idx: StaticArray = eqx.field(static=True)  # (n_fixed,)
    n_free: int = eqx.field(static=True)
    # Deterministic restrict (PHILOSOPHY §7): the segment vector
    # where(src >= 0, src, n_free) is argsorted ONCE at build; restrict()
    # then runs a sorted segment_sum (indices_are_sorted=True) — bitwise-
    # deterministic on GPU, no atomics, no runtime sort.
    perm: StaticArray = eqx.field(static=True)  # (n_dofs,) argsort of seg
    seg_sorted: StaticArray = eqx.field(static=True)  # (n_dofs,) seg[perm]
    # Offset g(x, params): re-evaluated at moved dof positions AND current
    # params (reduced/total potential ties interface dofs with jumps that
    # depend on the source field — FUTURES.py). MUST be identity-stable for
    # the program lifetime: a closure built ONCE by a phase-1 builder is
    # fine; a lambda re-created per call retriggers compilation.
    bc_value_fn: Callable[
        [Float[Array, "n_fixed 2"], PyTree], Float[Array, "n_fixed"]
    ] = eqx.field(static=True)

    @classmethod
    def build(
        cls,
        space: FunctionSpace,
        groups: Groups,
        *,
        dirichlet: dict[str, float | tuple | Callable],
        periodic: dict[str, int] | None = None,  # tag -> +1/-1 (PHYSICS choice)
        fix_constant: bool = False,
    ) -> "Constraints":
        """Phase 1. P2: a tagged curve contributes vertex AND edge dofs.
        Conflicting values at shared corners -> error; equal values merge.
        Also argsorts the restrict segment vector once (perm / seg_sorted)
        so every downstream restrict() is a sorted, deterministic
        segment_sum.

        Dirichlet values (signature pinned for vec > 1, though v1 is
        vec == 1): a scalar applies to all components; a tuple with None
        gaps is per-component ({"outer": (0.0, None)} fixes component 0
        only); a callable is (x, params) -> value(s)."""
        raise NotImplementedError


def prolong(
    u_free: Float[Array, "n_free"],
    coords: Coords,
    space: FunctionSpace,
    cons: Constraints,
    params: PyTree,
) -> Dofs:
    """u_full = P u_free + g(x, params), for ONE field. Pure."""
    src = jnp.asarray(cons.src.a)
    sign = jnp.asarray(cons.sign.a)
    u = jnp.where(src >= 0, sign * u_free[jnp.clip(src, 0)], 0.0)
    fixed = jnp.asarray(cons.fixed_idx.a)
    xd = space.dof_coords(coords)
    return u.at[fixed].set(cons.bc_value_fn(xd[fixed], params))


def restrict(r_full: Dofs, cons: Constraints) -> Float[Array, "n_free"]:
    """r_free = P^T r_full (signed; src == -1 rows land in the discarded
    trailing segment). DETERMINISTIC: the segment vector was argsorted in
    phase 1 (cons.perm / cons.seg_sorted), so the hot path is a sorted
    segment_sum — no atomics, no runtime sort (PHILOSOPHY §7)."""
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


# ===========================================================================
# [5] PHYSICS — {energy, flux} x {volume, surface}, built by energy()/flux().
#
# KERNEL CALLING CONVENTION (closed; every extension is additive):
#     (u_1, Du_1, ..., u_k, Du_k, q, params)
# with one arity rule, 2k + 2, for volume AND surface kernels. Terms DECLARE
# their fields (static tuple); slots arrive in declared order; q is the
# pointwise geometric context (below); params is the user pytree, lowered.
# fields=() is legal: a purely geometric integrand (q, params) — the
# inversion barrier is one.
#
# The test function is never materialised; Jacobians come from AD; coupling
# sparsity is automatic (a term not mentioning "V" contributes nothing to
# V's rows — AD gets the block Jacobian right with no bookkeeping).
#
# RESERVED GENERALIZATION: D is owned by the element family — grad for H1
# (all of v1), curl for H(curl) in 3D. Globals (space-less fields) receive
# their raw vector with NO D slot; for energy terms the circuit rows dPi/dI
# fall out of the SAME lowering (FUTURES.py).
# ===========================================================================
class Q(eqx.Module):
    """Pointwise geometric context, one leading quad axis, passed to every
    kernel as the trailing-but-one argument. POLICY: pointwise geometric
    state lives on q (x always; n on facets; detJ on volumes; h and
    detJ-ratios may be added — additively, no kernel ever changes arity);
    quadrature weights and basis functions never do — scaling by the
    measure and pairing with test functions is assembly's job, not physics'.
    Fields not meaningful for a measure type are None (an empty pytree
    node; vmap in_axes=0 passes it through)."""

    x: Float[Array, "n_q 2"]
    detJ: Float[Array, "n_q"] | None = None  # volume measures
    n: Float[Array, "n_q 2"] | None = None  # facet measures


class FluxForm(Protocol):
    def __call__(self, *slots_q_params) -> tuple:
        """(u_1, Du_1, ..., u_k, Du_k, q, params) ->
           ((f_1, F_1), ..., (f_k, F_k)) meaning sum_i int f_i.v_i + F_i:Dv_i.
        Complex dtypes are supported through THIS protocol only (see
        transform contract): the energy lowering below differentiates w and
        jax.grad of a complex-valued density carries holomorphy fine print
        we refuse to ship."""
        ...


class EnergyForm(Protocol):
    def __call__(self, *slots_q_params) -> Scalar:
        """(u_1, Du_1, ..., u_k, Du_k, q, params) -> pointwise density w,
        REAL dtype. Lowered per slot: (f_i, F_i) = (dw/du_i, dw/dDu_i).
        Symmetric by construction — the RECOMMENDED default for self-adjoint
        problems. NOTE: multi-field energy forms include SADDLE points
        (mixed/Lagrange) — symmetric but indefinite; declare
        structure=Saddle(...) on the Problem (see solve())."""
        ...


# --- parameter kinds: exactly three, all EXPLICIT marker types. -----------
class Spatial(eqx.Module):
    """Parameter kind 2: a spatial callable x -> value, evaluated at quad
    points by the assembler. Explicit marker — the assembler never sniffs
    pytree leaves for callability. fn must be identity-stable (module-level
    or built once in phase 1)."""

    fn: Callable = eqx.field(static=True)


class FieldData(eqx.Module):
    """Parameter kind 3: known dof DATA read by kernels — lowered by
    _prepare_params to a (val, grad) PAIR at quad points. Values are pure
    reference-space interpolation; only the GRADIENT touches coords. The
    space is REQUIRED (no default: an assumed space is a topology-mismatch
    bug generator); it may differ from the unknowns' spaces but must share
    topology (in-trace point location would violate the two-phase rule).
    Also the mechanism for previous-timestep fields and quadrature-point
    state."""

    dofs: Dofs
    space: FunctionSpace = eqx.field(static=True)


class PerRegion(eqx.Module):
    """Parameter kind 1b: per-region constants resolved via measure.name at
    lowering (unknown region -> loud error listing tags). A pytree whose
    VALUES are leaves: grad w.r.t. material constants and vmap over material
    batches come for free. Every region a term integrates over must be
    present — zeros are STATED, never assumed (deliberately no `default=`
    kwarg: a freshly added region silently inheriting zero nu or J is the
    silent-physics bug class the loud error exists to kill). Zero
    ENUMERATION, though, is a smell with a named fix: split the source into
    its own term over its own measure (the split-source pattern,
    PHILOSOPHY §6) and this marker needs one region — or none, a plain
    constant scoped by the measure restriction. Plain constant leaves are
    kind 1a and need no marker."""

    names: tuple[str, ...] = eqx.field(static=True)
    values: Float[Array, "n_regions"]

    def __init__(self, values_by_region: dict[str, float]):
        self.names = tuple(values_by_region.keys())
        self.values = jnp.asarray([values_by_region[k] for k in self.names])


def _prepare_params(
    params: PyTree, measure_name: str, ref_by_space: Callable, coords: Coords
) -> tuple[PyTree, PyTree]:
    """Lower parameter kinds for one measure. Returns (p_q, p_axes):
    p_axes mirrors p_q and is the in_axes pytree for the quadrature vmap —
    None for broadcast leaves (constants, PerRegion scalars), 0 for
    per-quad leaves (lowered Spatial values, FieldData (val, grad) pairs).
    IMPLEMENTED: constants and PerRegion. NOT YET: Spatial -> (n_q, ...)
    arrays at x_q; FieldData -> (val, grad) at quads, using tables for ITS
    space at THIS measure's degree via ref_by_space."""
    is_leaf = lambda l: isinstance(l, (PerRegion, Spatial, FieldData))

    def lower(leaf):
        if isinstance(leaf, PerRegion):
            if measure_name not in leaf.names:
                raise KeyError(
                    f"PerRegion has no value for region "
                    f"'{measure_name}'. Available: {leaf.names}. Zeros are "
                    "stated, never assumed — or restrict the term that "
                    "reads this parameter to its own measure (split-source "
                    "pattern, PHILOSOPHY §6) so absent regions never lower."
                )
            return leaf.values[leaf.names.index(measure_name)]
        if isinstance(leaf, (Spatial, FieldData)):
            raise NotImplementedError("Spatial/FieldData lowering")
        return leaf

    def axis(leaf):
        return 0 if isinstance(leaf, (Spatial, FieldData)) else None

    p_q = jax.tree_util.tree_map(lower, params, is_leaf=is_leaf)
    p_axes = jax.tree_util.tree_map(axis, params, is_leaf=is_leaf)
    return p_q, p_axes


class Term(eqx.Module):
    """One integral: int integrand dmu, touching the DECLARED fields only.
    integrand/fields/is_energy static; measure DYNAMIC (dicts downstream are
    leafless but unhashable). Constructed ONLY via energy()/flux()."""

    measure: Measure | FacetMeasure
    integrand: Callable = eqx.field(static=True)  # identity-stable fn
    fields: tuple[str, ...] = eqx.field(static=True)
    is_energy: bool = eqx.field(static=True)


def energy(
    integrand: Callable, measure: Measure | FacetMeasure, *, fields: tuple[str, ...]
) -> Term:
    return Term(measure=measure, integrand=integrand, fields=fields, is_energy=True)


def flux(
    integrand: Callable, measure: Measure | FacetMeasure, *, fields: tuple[str, ...]
) -> Term:
    return Term(measure=measure, integrand=integrand, fields=fields, is_energy=False)


class Saddle(eqx.Module):
    """Structure declaration for symmetric-indefinite (mixed / Lagrange-
    multiplier / voltage-driven-coupling) energy formulations. Names the
    field partition — which IS the block-preconditioner interface: the
    elliptic block over `primal`, the constraint block over `dual`."""

    primal: tuple[str, ...] = eqx.field(static=True)
    dual: tuple[str, ...] = eqx.field(static=True)


class _Scatter(eqx.Module):
    """Phase-1 deterministic-scatter product for ONE segment_sum consumer
    (PHILOSOPHY §7): perm = stable argsort of the flattened target dof ids,
    ids = the ids in sorted order. Hot path:
        segment_sum(v[perm], ids, indices_are_sorted=True)
    — bitwise-deterministic on GPU, no atomics, no runtime sort. Adopted
    from FEAX's assembler; required for bitwise-stable adjoint dot-product
    CI. These perms are also FIRST on the §3 escape-hatch list: the arrays
    that move from baked constants to traced (never-differentiated) leaves
    if the compile-time budget trips."""

    perm: StaticArray = eqx.field(static=True)  # (n_c * n_b,)
    ids: StaticArray = eqx.field(static=True)  # (n_c * n_b,) sorted


def _sorted_scatter(rows: onp.ndarray) -> _Scatter:
    """Phase 1: rows is the (n_c, n_b) gathered dofmap of one term/field."""
    flat = rows.ravel()
    perm = onp.argsort(flat, kind="stable")
    return _Scatter(perm=StaticArray(perm), ids=StaticArray(flat[perm]))


class _TermPlan(eqx.Module):
    """Derived at Problem construction — the only place fields and measures
    meet, so per-field reference tables are tabulated HERE (cached per
    (element, degree)), never stored on measures — and per-field scatter
    products are argsorted HERE. Internal."""

    term: Term
    ref: ReferenceElement  # geometry + quadrature at resolved degree
    field_refs: dict[str, ReferenceElement]
    scatter: dict[str, _Scatter]  # per declared field; deterministic rows


class Problem(eqx.Module):
    """The phase-1 bundle: unknowns + physics + constraints + structure — a
    problem statement. Leafless pytree — traced inputs are exactly (coords,
    params, sol) — and passable through jit as an argument.

    structure: what the FORMULATION guarantees about the operator — a user
    declaration, because convexity is a property of the formulation the
    user chose, not something inspectable from a jitted kernel. "spd"
    (inferred default for all-energy problems) routes to CG; Saddle(...)
    routes to MINRES + block preconditioning and names the blocks; None
    (non-energy terms present) means no structural guarantee — solve() then
    requires an explicit linear_solver. Consumers beyond routing: the
    adjoint solve (symmetric -> reuse operator and preconditioner setup),
    backend validation (CG on a declared Saddle is a loud construction-time
    error, not a stagnation mystery), Newton globalization (minimisation-
    flavoured descent checks are only meaningful when convex), and CI
    (declared "spd" is a falsifiable claim: v^T K v > 0 on random probes).
    A wrong declaration costs a failed solve and a pointed error via the
    post-solve residual check — never a silent wrong answer."""

    fields: dict[str, FunctionSpace | None]
    cons: dict[str, Constraints | None]  # None for globals
    terms: tuple[Term, ...]
    structure: Any = eqx.field(static=True)  # "spd" | Saddle | None
    plans: tuple[_TermPlan, ...]  # derived, internal

    def __init__(self, fields, cons, terms, structure=None):
        # --- validation: missing physics is a loud error, never a silent
        # zero. A field touched by no term would otherwise yield zero rows
        # and a singular Jacobian whose first symptom is CG stagnation.
        names = set(fields)
        for t in terms:
            unknown = set(t.fields) - names
            if unknown:
                raise ValueError(
                    f"Term declares unknown fields {unknown}. Declared: {sorted(names)}"
                )
            if not t.fields and t.measure.degree is None:
                raise ValueError(
                    "field-free terms must state an explicit "
                    "quadrature degree on their measure"
                )
        touched = {n for t in terms for n in t.fields}
        untouched = {
            n for n, fs in fields.items() if fs is not None and n not in touched
        }
        if untouched:
            raise ValueError(
                f"fields {sorted(untouched)} appear in no term "
                "(singular system). State their physics."
            )
        # TODO: per-field region coverage (union of volume measures vs
        # support); shared-topology assert across spaces (StaticArray hash
        # equality); integrand arity == 2*len(fields) + 2 where inspectable.
        self.fields = fields
        self.cons = cons
        self.terms = terms
        if structure is None and all(t.is_energy for t in terms):
            structure = "spd"  # the convex default; declare Saddle if mixed
        self.structure = structure
        self.plans = tuple(self._plan(t) for t in terms)

    def _plan(self, term: Term) -> _TermPlan:
        deg = term.measure.degree
        if deg is None:
            deg = max(self.fields[n].element.default_quad_degree for n in term.fields)
        m = term.measure
        cell_ids = m.cells.a if isinstance(m, Measure) else m.facet_cell.a
        return _TermPlan(
            term=term,
            ref=_tabulate(P1, deg),
            field_refs={n: _tabulate(self.fields[n].element, deg) for n in term.fields},
            scatter={
                n: _sorted_scatter(self.fields[n].dofmap.a[cell_ids])
                for n in term.fields
            },
        )


# ===========================================================================
# [6] GEOMETRY — pure functions of the coords ARGUMENT; a field-INDEPENDENT
# part (invJ, JxW, detJ) and a per-field derivation (physical_grads).
# ===========================================================================
def cell_geometry(
    x_cell: Float[Array, "3 2"], ref: ReferenceElement, *, on_fail: str = "error"
) -> tuple[Float[Array, "n_q 2 2"], Float[Array, "n_q"], Float[Array, "n_q"]]:
    """Returns (invJ, JxW, detJ) — geometry only, shared by every field on
    the measure. Uses the P1 GEOMETRY basis (never a slice of field tables).
    on_fail: "error" -> eqx.error_if on inversion (loud, default); "nan" ->
    inject NaN so one transiently-inverted candidate rejects only its own
    step/batch-member (line searches, vmapped design sweeps, barrier mode)."""
    g_ref = jnp.asarray(ref.geom_grads_ref.a)  # (n_q, 3, 2)
    q_w = jnp.asarray(ref.q_w.a)
    # J[d, e] = d x_e / d xi_d  (i.e. J = F^T). Per-quad shape kept although
    # constant for P1 geometry — that slack IS the isoparametric seam.
    J = jnp.einsum("qbd,be->qde", g_ref, x_cell)  # (n_q, 2, 2)
    detJ = jnp.linalg.det(J)
    if on_fail == "error":
        detJ = eqx.error_if(detJ, detJ <= 0.0, "inverted element (detJ <= 0)")
    else:
        detJ = jnp.where(detJ > 0.0, detJ, jnp.nan)
    return jnp.linalg.inv(J), detJ * q_w, detJ


def physical_grads(
    grads_ref: Float[Array, "n_q n_b 2"], invJ: Float[Array, "n_q 2 2"]
) -> Float[Array, "n_q n_b 2"]:
    """Chain rule: grad_x phi[b, e] = sum_d grad_xi phi[b, d] (F^-1)[d, e]
                                    = sum_d grad_xi phi[b, d] inv(J)[e, d].
    The e/d order matters: contracting "qbd,qde" uses (F^-1)^T and is WRONG;
    detJ is unaffected, and structured meshes (symmetric per-cell F) hide
    it. CI: randomized-affine cells vs analytic gradients."""
    return jnp.einsum("qbd,qed->qbe", grads_ref, invJ)


def facet_geometry(
    x_cell: Float[Array, "3 2"], loc: Int[Array, ""], ref: ReferenceElement
) -> tuple[Float[Array, "2"], Float[Array, "n_qf"], Float[Array, "n_qf 2"]]:
    """Uses vertex COORDINATES directly — correct for straight (sub-
    parametric) edges, which is the v1 geometry model; curved boundaries
    re-route this through geometry-basis tangents (isoparametric seam)."""
    lv = jnp.asarray(ref.local_facet_verts.a)[loc]
    v0, v1 = x_cell[lv[0]], x_cell[lv[1]]
    t = v1 - v0
    L = jnp.linalg.norm(t)
    n = jnp.stack([t[1], -t[0]]) / L  # outward <= CCW cells
    s = 0.5 * (jnp.asarray(ref.facet_q_1d.a) + 1.0)
    x_q = v0 + s[:, None] * t
    ds_w = jnp.asarray(ref.facet_q_w.a) * (L / 2.0)
    return n, ds_w, x_q
    # Normals/lengths depend on coords => Neumann loads on a deforming
    # boundary contribute correct shape-derivative terms automatically.


def w_barrier(q: Q, p: PyTree) -> Scalar:
    """Inversion barrier as an ORDINARY library energy density — field-free
    (fields=()), reading reference volume as an ordinary param:

        energy(w_barrier, dx(groups, "iron", degree=2, on_fail="nan"),
               fields=())
        params = {**params, "detJ0": FieldData(detj0, space_p0)}

    where detj0 is a phase-1 P0 projection of detJ on reference coords (see
    reference_detj_p0). NaN-as-rejection composes with line searches the
    same way inverted-element checks do. No dedicated barrier mechanism
    exists — this is the q-convention paying rent."""
    return -jnp.log(q.detJ / p["detJ0"])


def reference_detj_p0(
    space_p0: FunctionSpace, coords0: Coords, measure: Measure
) -> FieldData:
    """Phase 1: detJ on reference coords, one value per cell, as P0
    FieldData — the barrier's denominator, and the pattern for any
    reference-configuration quantity a kernel needs."""
    raise NotImplementedError


# ===========================================================================
# [7] ASSEMBLY — gather, per-cell kernel (vmap or FIXED-SHAPE chunked scan),
# SORTED segment_sum PER FIELD. A residual is a fold over problem.plans;
# each term contributes only to its declared fields' rows. The per-cell
# prologue (gather -> geometry -> q -> per-field values/grads) is ONE
# function with two consumers: residual scatter and scalar assembly.
#
# Determinism is not optional: every scatter goes through a phase-1
# (perm, sorted_ids) product (_sorted_scatter) — the adjoint dot-product CI
# tests assume a bitwise-stable forward, and GPU scatter-add atomics would
# make their tolerances soft. Chunking is fixed-shape with remat
# (_chunked_map) — this remat is where the coords-cotangent tape is bounded
# for shape optimisation, unconditionally, before any frozen-region
# successor is contemplated (PHILOSOPHY §4, §7).
# ===========================================================================
def _lower_energy(w: Callable, n_fields: int) -> Callable:
    """Per-slot lowering, valid for volume AND surface energies:
    (f_i, F_i) = (dw/du_i, dw/dDu_i) for each declared field i. One grad
    call over all slot argnums (not one per slot)."""
    argnums = tuple(range(2 * n_fields))

    def flux_kernel(*args):  # (u_1, g_1, ..., u_k, g_k, q, params)
        if not argnums:
            return ()
        gs = jax.grad(w, argnums=argnums)(*args)
        return tuple((gs[2 * i], gs[2 * i + 1]) for i in range(n_fields))

    return flux_kernel


def _cell_kernel_inputs(x_e, u_es, plan: _TermPlan):
    """Shared per-cell prologue. Frozen measures stop-gradient the gathered
    coordinates HERE — values stay live, the coords cotangent (and its tape)
    for this measure is dropped. Returns (q, jxw, kargs, test_pairs)."""
    m = plan.term.measure
    if m.frozen:
        x_e = jax.lax.stop_gradient(x_e)
    invJ, jxw, detJ = cell_geometry(x_e, plan.ref, on_fail=m.on_fail)
    q = Q(x=jnp.asarray(plan.ref.geom_shape_vals.a) @ x_e, detJ=detJ)
    kargs, test_pairs = [], []
    for name, u_e in zip(plan.term.fields, u_es):
        fr = plan.field_refs[name]
        phi = jnp.asarray(fr.shape_vals.a)  # (n_q, n_b_i)
        grads = physical_grads(jnp.asarray(fr.grads_ref.a), invJ)
        kargs += [
            (phi @ u_e)[:, None],  # u_q  (n_q, vec=1)
            jnp.einsum("qbe,b->qe", grads, u_e)[:, None, :],
        ]  # (n_q, 1, 2)
        test_pairs.append((phi, grads))
    return q, jxw, kargs, test_pairs


def _chunked_map(f: Callable, xs: PyTree, batch_size: int | None) -> PyTree:
    """Memory-bounded per-cell map (PHILOSOPHY §7). batch_size=None ->
    plain vmap. Otherwise FIXED-SHAPE chunking: pad the leading axis to a
    multiple of batch_size by REPLICATING THE LAST REAL CELL (a valid cell,
    so detJ checks never fire on padding; the duplicates' outputs are
    sliced off before any scatter), reshape to (n_chunks, batch_size, ...),
    and scan a jax.checkpoint'ed vmap over the chunks. Consequences, which
    are the point: exactly ONE compiled batch shape (peak memory is
    mesh-size-independent), and the remat bounds the coords-cotangent tape
    everywhere, unconditionally."""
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
        return a.reshape((n_chunks, batch_size) + a.shape[1:])

    xs_c = jax.tree_util.tree_map(lambda a: chunk(pad(a)), xs)
    ys_c = jax.lax.map(jax.checkpoint(jax.vmap(f)), xs_c)
    return jax.tree_util.tree_map(
        lambda a: a.reshape((n_pad,) + a.shape[2:])[:n], ys_c
    )


def _volume_term_residual(
    sol: Solution,
    coords: Coords,
    fields: dict[str, FunctionSpace | None],
    kernel: Callable,
    plan: _TermPlan,
    params: PyTree,
) -> Solution:
    """IMPLEMENTED. Returns {name: contribution to that field's FULL rows}
    for the declared fields only. vec == 1 (v1); globals: NotImplemented."""
    fnames = plan.term.fields
    if any(fields[n] is None for n in fnames):
        raise NotImplementedError("space-less (global) kernel slots")
    m = plan.term.measure
    cell_ids = jnp.asarray(m.cells.a)
    x_c = coords[jnp.asarray(_topology(fields).a)[cell_ids]]  # (n_c, 3, 2)
    p_q, p_axes = _prepare_params(params, m.name, None, coords)
    dofmaps = [jnp.asarray(fields[n].dofmap.a)[cell_ids] for n in fnames]
    u_cs = tuple(sol[n][dm] for n, dm in zip(fnames, dofmaps))
    kq = jax.vmap(kernel, in_axes=(0,) * (2 * len(fnames)) + (0, p_axes))

    def cell_residual(args):  # single-arg: lax.map compat
        u_es, x_e = args
        q, jxw, kargs, pairs = _cell_kernel_inputs(x_e, u_es, plan)
        outs = kq(*kargs, q, p_q)  # ((f_i, F_i), ...)
        return tuple(
            jnp.einsum("q,qv,qb->b", jxw, f, phi)  # int f.v
            + jnp.einsum("q,qve,qbe->b", jxw, F, g)  # int F:grad v
            for (f, F), (phi, g) in zip(outs, pairs)
        )

    xs = (u_cs, x_c)
    r_cs = _chunked_map(cell_residual, xs, m.batch_size)  # tuple of (n_c, n_b_i)
    out = {}
    for n, r_c in zip(fnames, r_cs):
        sc = plan.scatter[n]  # phase-1 sorted-scatter product
        out[n] = jax.ops.segment_sum(
            r_c.ravel()[jnp.asarray(sc.perm.a)],
            jnp.asarray(sc.ids.a),
            num_segments=fields[n].n_dofs,
            indices_are_sorted=True,  # deterministic: no atomics, no sort
        )
    return out


def _surface_term_residual(
    sol: Solution,
    coords: Coords,
    fields: dict[str, FunctionSpace | None],
    kernel: Callable,
    plan: _TermPlan,
    params: PyTree,
) -> Solution:
    raise NotImplementedError  # V1 CRITICAL PATH, not an afterthought:
    # Robin/Neumann are v1 scope and the virtual-work force CI cross-check
    # is a Maxwell-stress SURFACE integral — this lands WITH the volume
    # path, not after it. Same skeleton: facet_geometry; facet tables[loc];
    # q = Q(x=x_q, n=n) — identical kernel arity; scatter through
    # plan.scatter (rows gathered over facet_cell) — same determinism.


def residual_full(
    sol: Solution, coords: Coords, problem: Problem, params: PyTree
) -> Solution:
    """UNRESTRICTED residual rows per field. The entries at fixed dofs are
    the Dirichlet REACTIONS — total flux/current/force through constrained
    boundaries — one segment_sum away from being thrown out; exposed because
    they are among the most-asked-for engineering outputs."""
    dt = jax.tree_util.tree_leaves(sol)[0].dtype
    r = {
        n: jnp.zeros(fs.n_dofs, dtype=dt)
        for n, fs in problem.fields.items()
        if fs is not None
    }
    for plan in problem.plans:  # python tuple -> unrolled
        t = plan.term
        k = _lower_energy(t.integrand, len(t.fields)) if t.is_energy else t.integrand
        if isinstance(t.measure, Measure):
            contrib = _volume_term_residual(
                sol, coords, problem.fields, k, plan, params
            )
        else:
            contrib = _surface_term_residual(
                sol, coords, problem.fields, k, plan, params
            )
        for n, c in contrib.items():
            r[n] = r[n] + c
    return r


def residual(
    free: dict[str, Array], coords: Coords, problem: Problem, params: PyTree
) -> dict[str, Array]:
    """Pure; dict in, matching dict out (the Optimistix contract). THE
    function every transform guarantee is stated against. CI invariant:
    grad(assemble_scalar . prolong) == residual for all-energy problems."""
    sol = {
        n: prolong(free[n], coords, fs, problem.cons[n], params)
        for n, fs in problem.fields.items()
        if fs is not None
    }
    r = residual_full(sol, coords, problem, params)
    return {n: restrict(r[n], problem.cons[n]) for n in r}


# ===========================================================================
# [8] NON-RESIDUAL ASSEMBLY — first-class, same machinery, same Term type.
# ===========================================================================
def assemble_scalar(
    problem: Problem,
    coords: Coords,
    sol: Solution,
    params: PyTree,
    *,
    terms: tuple[Term, ...] | None = None,
) -> Scalar:
    """sum int integrand dmu over energy-style Terms -> scalar (total
    potential, flux linkage, error functionals). Differentiable w.r.t. sol,
    params, AND coords. terms=None uses problem.terms; a custom tuple (e.g.
    only the potential terms, for virtual-work forces) is tabulated through
    the same (element, degree) cache. IMPLEMENTED for volume energy terms."""
    plans = problem.plans if terms is None else tuple(problem._plan(t) for t in terms)
    total = jnp.asarray(0.0, dtype=jax.tree_util.tree_leaves(sol)[0].dtype)
    for plan in plans:
        t = plan.term
        if not (t.is_energy and isinstance(t.measure, Measure)):
            raise NotImplementedError("surface/flux functionals")
        m = t.measure
        cell_ids = jnp.asarray(m.cells.a)
        x_c = coords[jnp.asarray(_topology(problem.fields).a)[cell_ids]]
        p_q, p_axes = _prepare_params(params, m.name, None, coords)
        u_cs = tuple(
            sol[n][jnp.asarray(problem.fields[n].dofmap.a)[cell_ids]] for n in t.fields
        )
        wq = jax.vmap(t.integrand, in_axes=(0,) * (2 * len(t.fields)) + (0, p_axes))

        def cell_energy(args, _plan=plan, _p=p_q, _wq=wq):
            u_es, x_e = args
            q, jxw, kargs, _ = _cell_kernel_inputs(x_e, u_es, _plan)
            return jnp.sum(jxw * _wq(*kargs, q, _p))

        xs = (u_cs, x_c)
        total = total + jnp.sum(_chunked_map(cell_energy, xs, m.batch_size))
    return total


class Probes(eqx.Module):
    """Point evaluation, fixed IN THE REFERENCE CONFIGURATION and bound to
    the space it was located against (the (cell, ref_coords) pair is
    meaningless for any other space). Two usage notes: grad(u) at a mesh
    NODE depends on the arbitrary owning cell — place B-field sensors
    interior to (air) cells; and under shape optimisation a probe MOVES
    WITH THE MESH — place probes in frozen regions, or the objective's
    physical location changes as the design iterates."""

    space: FunctionSpace = eqx.field(static=True)
    cell: StaticArray = eqx.field(static=True)  # (n_p,)
    ref_coords: StaticArray = eqx.field(static=True)  # (n_p, 2)

    @classmethod
    def locate(
        cls, space: FunctionSpace, coords0: Coords, points: onp.ndarray
    ) -> "Probes":  # points: COORDINATES
        raise NotImplementedError

    def values(self, coords: Coords, dofs: Dofs) -> Float[Array, "n_p vec"]:
        raise NotImplementedError

    def grads(self, coords: Coords, dofs: Dofs) -> Float[Array, "n_p vec 2"]:
        raise NotImplementedError  # B = (dA/dy, -dA/dx) built on this


def project(
    expr: Callable, coords: Coords, space: FunctionSpace, measure: Measure
) -> Dofs:
    raise NotImplementedError  # L2 projection: mass solve via lx.CG


def norm(
    dofs: Dofs,
    coords: Coords,
    space: FunctionSpace,
    kind: str = "L2",
    exact: Callable | None = None,
) -> Scalar:
    raise NotImplementedError  # MMS on UNSTRUCTURED meshes (CI)


# ===========================================================================
# [9] SOLVE & SOLVER BACKENDS.
#
# The differentiable contract is smaller than "everything is pure": the
# OPERATOR (residual and its JVPs) is pure and matrix-free; the Krylov loop
# and preconditioner are pluggable BACKENDS that may be impure, provided
# they satisfy the backend contract:
#   * solve K x = b to a stated tolerance (which propagates into gradient
#     accuracy — the per-backend adjoint dot-product CI test runs at the
#     backend's shipped default tolerance);
#   * a transpose solve (trivial for symmetric structures — same call);
#   * OnFail failure semantics;
#   * a DECLARED transform-capability row in the contract table (a
#     pure_callback backend degrades vmap to a sequential host loop — a
#     documented regime boundary, not a silent one);
#   * setup/factorisation state lives in an explicitly named third
#     lifetime: a host-side cache inside the backend object, invisible to
#     the trace, with an explicit refresh policy (every call / every Newton
#     solve / user-managed) — unspecified staleness is how shape loops get
#     silently-wrong preconditioners;
#   * granularity is the WHOLE linear solve (one host round-trip per solve),
#     never a per-iteration external preconditioner inside a device loop;
#   * no mutation of Problem/params; determinism declared.
#
# Adjoint machinery lives ONCE, above the backends, in solve()'s implicit-
# function-theorem wrapper: backends are gradient-oblivious. Gradient
# correctness therefore depends only on residual purity and solve accuracy.
# The Lineax CG/MINRES path is one backend among others — distinguished
# only by carrying the full transform row (native vmap) and by being the
# reference oracle every registered backend is CI-checked against. Which
# backend serves which regime (2D contrast sweeps vs 3D curl-curl needing
# external AMS) is assigned by benchmark ladder, not by principle.
#
# DESIGN-LOOP IDIOM (decided now, before the 2D API hardens): vmap is a
# per-backend CAPABILITY (the transform row), never an API guarantee — a
# pure_callback backend (3D curl-curl behind external AMS) degrades vmap
# to a sequential host loop. The canonical batched design sweep is
# therefore stated BOTH ways, both documented, both CI-tested (including
# on_fail="nan" member rejection):
#     jax.vmap(objective)(thetas)     backend transform row permitting
#     jax.lax.map(objective, thetas)  jitted, sequential — survives every
#                                     backend, 2D and 3D alike
# Nothing in coords-as-argument prefers vmap; the docs must never teach
# only the idiom that dies in 3D.
# ===========================================================================
def _jacobi_diag(problem: Problem, coords: Coords, params: PyTree) -> dict[str, Array]:
    """Matrix-free diag(P^T J P): per-cell local Hessian diagonals (vmapped
    jacfwd of the cell kernel w.r.t. its local dofs), segment_sum'd through
    the same phase-1 sorted-scatter products (deterministic), then
    restricted. Periodic master/slave cross-terms are IGNORED (standard
    Jacobi; stated, not silent). Assembled in stop_gradient — a
    preconditioner may use stale/approximate values because only
    convergence depends on them; the answer does not."""
    raise NotImplementedError


def solve(
    problem: Problem,
    coords: Coords,
    params: PyTree,
    u0: Solution | None = None,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_steps: int = 20,
    linear_solver: lx.AbstractLinearSolver | None = None,
    on_fail: str = "error",
) -> Solution:
    """Returns FULL dofs per field (prolonged). Always Newton
    (optx.root_find with implicit differentiation over dict pytrees): on an
    affine residual, Newton from u0 converges in ONE step — one linear
    solve plus one confirming residual evaluation, the identical cost of a
    dedicated linear path, with misdeclared nonlinearity handled by taking
    a second step instead of failing. There is no linear flag.

    Default linear solver, routed by problem.structure:
      "spd"        -> lx.CG with the Jacobi preconditioner from _jacobi_diag
                      (default, not an option: unpreconditioned CG is fine
                      at 4e3 dofs and unusable at 1e5);
      Saddle(...)  -> MINRES with a block preconditioner over the declared
                      (primal, dual) partition — the dict solution preserves
                      exactly the field blocks this needs;
      None         -> no structural guarantee: linear_solver is REQUIRED,
                      loudly, at this call.
    linear_solver= always overrides the routing (any conforming backend,
    including wrapped external solvers per the contract above).

    on_fail: "error" -> loud eqx.error_if on non-convergence (default);
    "nan" -> the failing member poisons only itself (batched design sweeps,
    line searches) — the same dial as Measure.on_fail, same semantics.

    Roadmap: matrix-free two-level P1-in-P2 preconditioner (P1 is embedded
    in P2; restriction is pure static topology) for CG h-scaling at large
    nu contrast; its promotion is governed by the CI iteration-budget
    benchmark, not taste."""
    raise NotImplementedError


# ===========================================================================
# [10] THE SHAPE STACK — theta -> d_bnd -> extension -> coords. A SUBSYSTEM,
# not a utility drawer (PHILOSOPHY §11): this pipeline is the library's
# differentiator and carries contracts of its own.
#   * Regularization lives IN THE MAP: theta is low-dimensional over a
#     smooth control basis; boundary-velocity smoothness is a property of
#     the parametrization, never a filter applied to gradients afterwards.
#     Raw per-node coords gradients remain available (coords is just an
#     argument) but are flagged, not blessed: unfiltered node gradients
#     produce jagged boundaries — that route owns its own smoothing.
#   * Step control is NOT a mechanism: the inversion-barrier Term plus
#     on_fail="nan" line-search rejection IS the step control.
#   * Remesh is a phase-1 event with a DESIGNED outer loop (rebuild,
#     below), not a policy footnote.
#   * Validation: TEAM 25 (die-press shape optimisation) is the end-to-end
#     CI benchmark for this whole stack, alongside per-formulation MMS.
# ===========================================================================
def extend_harmonic(
    fields: dict[str, FunctionSpace | None],
    groups: Groups,
    coords0: Coords,
    d_bnd: Float[Array, "n_m 2"],
    *,
    moving: str,
    fixed: str,
) -> Float[Array, "n_verts 2"]:
    """Boundary displacement -> volume displacement: matrix-free, in-trace —
    two scalar Laplace solves via this library's own solve(), implicit diff
    for free. Contract: d = d_bnd on `moving`, 0 on `fixed`, natural
    (zero-Neumann) elsewhere.

    KNOWN LIMIT, stated not discovered: harmonic extension controls no cell
    quality and tangles under moderate-to-large boundary displacement.
    Recorded successor — an ordinary energy Term through the SAME solve
    machinery: extend_elastic, pseudo-elastic extension with detJ-based
    stiffening (soft far field, stiff near the moving wall), promoted when
    the TEAM-25 / mesh_quality ladder shows harmonic collapse, not before."""
    raise NotImplementedError


def normal_offset_deformation(
    theta: Float[Array, "n_ctrl"],
    coords0: Coords,
    fields: dict[str, FunctionSpace | None],
    design_facets: onp.ndarray,
) -> Float[Array, "n_m 2"]:
    """theta -> displacement of the design boundary's nodes along reference
    facet normals, with theta acting through a SMOOTH low-dimensional
    control basis (clamped B-spline in boundary arc-length; n_ctrl << the
    number of moving nodes). The smoothness of the resulting boundary
    velocity IS the design-regularization layer — baked into the map,
    deliberately not a post-hoc gradient filter. End control points pin to
    the fixed group so the moving/fixed seam stays closed."""
    raise NotImplementedError


def mesh_quality(
    problem: Problem, coords: Coords, params: PyTree, *, measure: Measure
) -> dict[str, Scalar]:
    """In-trace quality report over one measure, assembled through the
    ordinary scalar machinery (§8): min detJ/detJ0 and a worst-angle proxy.
    Consumers: the remesh trigger in the outer loop (rebuild, below) and
    the CI ladder that governs extension-operator promotion."""
    raise NotImplementedError


def rebuild(
    mesher: Callable[[], MeshData],
    element: Element,
    *,
    probe_xy: onp.ndarray | None = None,
) -> tuple[FunctionSpace, Groups, Coords, Probes | None]:
    """Phase-1 REBUILD for remesh-inside-optimization: re-run the mesher,
    re-resolve groups BY TAG (topological selection is what makes this
    well-defined), relocate probes by PHYSICAL COORDINATES against the new
    reference mesh. The caller reconstructs Measures/Constraints/Problem
    from the returned pieces — they are cheap; the expensive thing,
    optimizer state, never lived in them.

    THE OUTER LOOP (the designed structure — PHILOSOPHY §11):

        theta, opt_state = theta0, opt.init(theta0)   # MESH-INDEPENDENT
        step = jax.jit(jax.value_and_grad(objective))  # traced inner loop
        while not converged:
            val, g = step(theta)
            theta, opt_state = opt.update(theta, g, opt_state)
            if quality below threshold:                # mesh_quality trigger
                space, groups, coords0, sensors = rebuild(mesher, P2, ...)
                problem = Problem(...)                 # phase 1 again
                step = jax.jit(...)                    # recompile: PAID
                # opt_state SURVIVES: theta parametrizes the DESIGN, not
                # the mesh — moments/Hessian approximations carry across.

    Small-angle rotor sweeps never hit the branch; pole/slot shaping will."""
    raise NotImplementedError


# ===========================================================================
# [11] END-TO-END EXAMPLE — the review artifact; exercises the dict shapes.
# ===========================================================================
def w_mag(A, grad_A, q, p):  # EnergyForm, fields=("A",)
    """Field energy density 0.5 nu |grad A|^2. Module-level on purpose:
    static integrand fields hash by identity. q unused here."""
    return 0.5 * p["nu"] * (grad_A[0, 0] ** 2 + grad_A[0, 1] ** 2)


def w_source(A, grad_A, q, p):  # EnergyForm, fields=("A",)
    """Source work -J A, as ITS OWN Term over the coil measure only — the
    idiomatic split-source pattern (PHILOSOPHY §6): the measure restriction
    scopes J, so params enumerate no zeros for regions the source never
    touches. A spatially-varying J would read q.x (or be a Spatial)."""
    return -p["J"] * A[0]


def _example():
    import gmsh  # phase 1 only — never imported by the library core

    # ---- phase 1 ---------------------------------------------------------
    gmsh.initialize()
    gmsh.open("magnet.geo")
    gmsh.model.mesh.generate(2)
    data = from_gmsh_model(gmsh.model)
    space_A, groups, coords0 = build_space(data, element=P2)

    # Measures are field-agnostic; frozen=True drops a region's shape
    # gradients (values stay live — a frozen region that moves still
    # integrates correctly). The air gap moves under the extension below,
    # so it is NOT frozen; the far-field air is.
    dx_iron = dx(groups, "iron", degree=6)
    dx_gap = dx(groups, "gap", on_fail="nan")  # morphs; NaN-reject
    dx_coil = dx(groups, "coil", frozen=True)
    dx_air = dx(groups, "air", frozen=True)
    cons = {"A": Constraints.build(space_A, groups, dirichlet={"outer": 0.0})}
    # motor sector: Constraints.build(..., periodic={"sector": -1}) — the -1
    # (anti-periodic) is OUR declaration; gmsh only matched the nodes.

    sensor_xy = data.points[groups.points["sensors"]]  # ids -> COORDINATES
    sensors = Probes.locate(space_A, coords0, sensor_xy)  # interior to gap cells

    # The fields dict is written ONCE, here — Problem owns the field <->
    # measure pairing (tables tabulated at construction) and validates that
    # every field has physics. structure defaults to "spd" (all-energy).
    space_p0 = ...  # build_space(data, P0)
    problem = Problem(
        fields={"A": space_A},
        cons=cons,
        terms=(
            energy(w_mag, dx_iron, fields=("A",)),
            energy(w_mag, dx_gap, fields=("A",)),
            energy(w_mag, dx_coil, fields=("A",)),
            energy(w_mag, dx_air, fields=("A",)),
            energy(w_source, dx_coil, fields=("A",)),  # source: OWN term,
            #   coil measure only — the split-source pattern
            energy(w_barrier, dx(groups, "gap", degree=2, on_fail="nan"), fields=()),
        ),
    )  # geometric term

    params = {
        "nu": PerRegion({"iron": NU_IRON, "gap": NU0, "coil": NU0, "air": NU0}),
        # nu is read by w_mag over all four regions -> four entries, all
        # stated. J is read only by w_source, whose measure is the coil, so
        # a plain constant suffices — no zero enumeration. (A multi-coil
        # machine would write PerRegion({"coil_a": +J_Z, "coil_b": -J_Z}).)
        "J": J_Z,
        "detJ0": reference_detj_p0(space_p0, coords0, dx(groups, "gap", degree=2)),
    }

    # ---- phase 2: one dynamic geometry object, threaded explicitly --------
    def objective(theta):
        d_bnd = normal_offset_deformation(theta, coords0, problem.fields, moving)
        coords = coords0 + extend_harmonic(
            problem.fields, groups, coords0, d_bnd, moving="pole_face", fixed="outer"
        )
        A = solve(problem, coords, params, on_fail="nan")["A"]
        B = sensors.grads(coords, A)
        Bmag = jnp.linalg.norm(B[:, 0, :], axis=-1)
        return jnp.var(Bmag)  # barrier already a term

    val, g = jax.value_and_grad(objective)(theta0)
    # Candidate sweeps — BOTH canonical (section [9] design-loop idiom):
    #   jax.vmap(objective)(thetas)     backend transform row permitting
    #   jax.lax.map(objective, thetas)  jitted sequential; survives every
    #                                   backend (3D curl-curl included)
    # Problem is leafless; on_fail="nan" everywhere hot so one bad member
    # rejects itself, not the batch — same semantics under either idiom.

    # Virtual-work force on the pole via the SAME Term machinery. Pi is the
    # TOTAL POTENTIAL (= -coenergy at constant current — hence the sign): at
    # the solution dPi/dA = 0, so by the envelope theorem F = -dPi/dx.
    # CI cross-checks against a Maxwell-stress surface integral.
    potential_terms = (
        energy(w_mag, dx_iron, fields=("A",)),
        energy(w_mag, dx_gap, fields=("A",)),
        energy(w_mag, dx_coil, fields=("A",)),
        energy(w_mag, dx_air, fields=("A",)),
        energy(w_source, dx_coil, fields=("A",)),  # Pi INCLUDES the source
        #   work — with the source split out, forgetting it here is the new
        #   footgun; the CI Maxwell-stress cross-check is what catches it.
    )
    # F = -jax.grad(lambda c: assemble_scalar(problem, c, {"A": A}, params,
    #                                         terms=potential_terms))(coords)
    #     restricted to the pole body's nodes.

    # Dirichlet reactions (total flux through "outer") come from the rows
    # residual() discards: residual_full({"A": A}, coords, problem, params).


NU0, NU_IRON, J_Z, theta0, moving = ..., ..., ..., ..., ...  # placeholders

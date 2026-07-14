"""Measures, kernel context, parameter markers, Terms, and Problem.

A weak form is a tuple of integral Terms built by exactly two constructors,
energy() and flux(). The kernel calling convention is closed
(PHILOSOPHY §5), with one arity rule:

    (u_1, Du_1, ..., u_k, Du_k, q, params)

- flux:   returns ((f_1, F_1), ..., (f_k, F_k)) meaning sum_i of the
  integrals of f_i . v_i + F_i : Dv_i over the measure
- energy: returns the pointwise density w, lowered per declared slot by
  (f_i, F_i) = (dw/du_i, dw/dDu_i)

Fields and measures meet exactly once, at Problem construction, which
tabulates reference tables and argsorts the deterministic scatter products.
"""

from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as onp
from jaxtyping import Array, Float, PyTree

from formax.constraints import Constraints
from formax.elements import P1, ReferenceElement, tabulate
from formax.mesh import Groups
from formax.space import FunctionSpace
from formax.statics import StaticArray


class Measure(eqx.Module):
    """A tagged static cell subset with a quadrature degree and flags."""

    name: str = eqx.field(static=True)  # gmsh tag; the PerRegion key
    cells: StaticArray = eqx.field(static=True)  # (n_c,) cell-id subset
    degree: int | None = eqx.field(static=True)  # None -> resolved by Problem
    frozen: bool = eqx.field(static=True)
    batch_size: int | None = eqx.field(static=True)
    on_fail: str = eqx.field(static=True)  # "error" | "nan", for detJ checks


class FacetMeasure(eqx.Module):
    """A tagged static facet subset: incidence plus a quadrature degree.

    One type; what varies is which facets the phase-1 builder selects —
    ds() picks tagged exterior facets, interface() (a later plan) picks
    one-sided interior facets. No frozen flag and no batch_size: freezing
    stays per-volume-measure, and the boundary is O(sqrt(n_cells)) — a
    plain vmap needs no chunking.
    """

    name: str = eqx.field(static=True)  # gmsh tag; the PerRegion key
    facet_cell: StaticArray = eqx.field(static=True)  # (n_f,) owning cell
    facet_loc: StaticArray = eqx.field(static=True)  # (n_f,) in {0, 1, 2}
    degree: int | None = eqx.field(static=True)  # None -> resolved by Problem
    on_fail: str = eqx.field(static=True)  # "error" | "nan", degenerate facets


def dx(
    groups: Groups,
    name: str,
    *,
    degree: int | None = None,
    frozen: bool = False,
    batch_size: int | None = None,
    on_fail: str = "error",
) -> Measure:
    """A volume measure over one named cell group.

    Args:
        groups: Named index sets from build_space.
        name: Cell group name; unknown names raise listing what exists.
        degree: Quadrature degree; None defers to the fields' default.
        frozen: Drop this measure's shape gradients (values stay live).
        batch_size: Fixed-shape assembly chunk size; None means one vmap.
        on_fail: "error" raises on inverted cells; "nan" poisons only the
            offending value (for line searches and batched sweeps).

    Returns:
        The Measure.
    """
    if name not in groups.cells:
        raise KeyError(f"unknown cell group '{name}'. Available: {sorted(groups.cells)}")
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
    """An exterior-boundary measure over one named facet group.

    Args:
        groups: Named index sets from build_space.
        name: Facet group name; unknown names raise listing what exists.
        degree: Quadrature degree; None defers to the fields' default.
        on_fail: "error" raises on a degenerate (zero-length) facet; "nan"
            poisons only the offending value.

    Returns:
        The FacetMeasure.
    """
    if name not in groups.facets:
        raise KeyError(f"unknown facet group '{name}'. Available: {sorted(groups.facets)}")
    fg = groups.facets[name]
    return FacetMeasure(
        name=name,
        facet_cell=StaticArray(fg[:, 0]),
        facet_loc=StaticArray(fg[:, 1]),
        degree=degree,
        on_fail=on_fail,
    )


class Q(eqx.Module):
    """Pointwise geometric context passed to every kernel.

    Policy (PHILOSOPHY §5): pointwise geometric state lives on q — x
    always, detJ on volumes, n on facets (plan 002) — added only ever
    additively; quadrature weights and basis functions never do.
    """

    x: Float[Array, "n_q 2"]
    detJ: Float[Array, "n_q"] | None = None  # noqa: N815 — detJ is the FEM name
    n: Float[Array, "n_q 2"] | None = None


class Spatial(eqx.Module):
    """Parameter kind 2: a spatial callable evaluated at quadrature points.

    An explicit marker — the assembler never sniffs leaves for callability.
    Lowering lands in a later plan.
    """

    fn: Callable = eqx.field(static=True)


class FieldData(eqx.Module):
    """Parameter kind 3: known dof data, lowered to (value, gradient) at
    quadrature points before the kernel runs. The space is required and
    must share topology. Lowering lands in a later plan."""

    dofs: Float[Array, "n_dofs"]
    space: FunctionSpace = eqx.field(static=True)


class PerRegion(eqx.Module):
    """Parameter kind 1b: per-region constants resolved by measure name.

    The values are one array leaf, so gradients w.r.t. material constants
    and vmap over material batches come for free. Every region a term
    integrates over must be present — zeros are stated, never assumed, and
    there is deliberately no default.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    values: Float[Array, "n_regions"]

    def __init__(self, values_by_region: dict[str, float]):
        self.names = tuple(values_by_region.keys())
        self.values = jnp.asarray([values_by_region[k] for k in self.names])


def _prepare_params(params: PyTree, measure_name: str) -> tuple[PyTree, PyTree]:
    """Lowers parameter kinds for one measure.

    Returns:
        (p_q, p_axes): p_q with markers resolved, and a mirror pytree of
        vmap in_axes — None for broadcast leaves, 0 for per-quad leaves.
    """

    def is_marker(leaf: Any) -> bool:
        return isinstance(leaf, PerRegion | Spatial | FieldData)

    def lower(leaf: Any) -> Any:
        if isinstance(leaf, PerRegion):
            if measure_name not in leaf.names:
                raise KeyError(
                    f"PerRegion has no value for region '{measure_name}'. "
                    f"Available: {leaf.names}. Zeros are stated, never "
                    "assumed — or restrict the term that reads this "
                    "parameter to its own measure (the split-source "
                    "pattern, PHILOSOPHY §6) so absent regions never lower."
                )
            return leaf.values[leaf.names.index(measure_name)]
        if isinstance(leaf, Spatial | FieldData):
            raise NotImplementedError("Spatial/FieldData lowering: later plan")
        return leaf

    def axis(leaf: Any) -> int | None:
        return 0 if isinstance(leaf, Spatial | FieldData) else None

    p_q = jax.tree_util.tree_map(lower, params, is_leaf=is_marker)
    p_axes = jax.tree_util.tree_map(axis, params, is_leaf=is_marker)
    return p_q, p_axes


class Term(eqx.Module):
    """One integral over one measure, touching the declared fields only.

    Constructed only via energy() and flux(). The integrand must be
    identity-stable for the program lifetime (a module-level function or a
    closure built once in phase 1) — a lambda re-created per call would
    retrigger compilation.
    """

    measure: Measure | FacetMeasure
    integrand: Callable = eqx.field(static=True)
    fields: tuple[str, ...] = eqx.field(static=True)
    is_energy: bool = eqx.field(static=True)


def energy(
    integrand: Callable, measure: Measure | FacetMeasure, *, fields: tuple[str, ...]
) -> Term:
    """An energy Term: the integrand returns a pointwise density."""
    return Term(measure=measure, integrand=integrand, fields=fields, is_energy=True)


def flux(integrand: Callable, measure: Measure | FacetMeasure, *, fields: tuple[str, ...]) -> Term:
    """A flux Term: the integrand returns ((f_i, F_i), ...) per field."""
    return Term(measure=measure, integrand=integrand, fields=fields, is_energy=False)


class Saddle(eqx.Module):
    """Structure declaration for symmetric-indefinite energy formulations.

    Names the field partition, which is also the block-preconditioner
    interface (routing lands in a later plan).
    """

    primal: tuple[str, ...] = eqx.field(static=True)
    dual: tuple[str, ...] = eqx.field(static=True)


class _Scatter(eqx.Module):
    """Phase-1 deterministic-scatter product for one segment_sum consumer:
    perm is the stable argsort of the flattened target dof ids, ids the
    ids in sorted order (PHILOSOPHY §7)."""

    perm: StaticArray = eqx.field(static=True)  # (n_c * n_b,)
    ids: StaticArray = eqx.field(static=True)  # (n_c * n_b,) sorted


def field_space(fields: dict[str, FunctionSpace | None], name: str) -> FunctionSpace:
    """The space of a named field, refusing space-less (global) slots."""
    fs = fields[name]
    if fs is None:
        raise NotImplementedError("space-less (global) fields land with circuit coupling")
    return fs


def field_cons(cons: dict[str, Constraints | None], name: str) -> Constraints:
    """The constraints of a named field, refusing space-less slots."""
    c = cons[name]
    if c is None:
        raise NotImplementedError("space-less (global) fields land with circuit coupling")
    return c


def _sorted_scatter(rows: onp.ndarray) -> _Scatter:
    """Phase 1: rows is the (n_c, n_b) gathered dofmap of one term/field."""
    flat = rows.ravel()
    perm = onp.argsort(flat, kind="stable")
    return _Scatter(perm=StaticArray(perm), ids=StaticArray(flat[perm]))


class _TermPlan(eqx.Module):
    """Derived at Problem construction — the only place fields and measures
    meet: per-field reference tables (cached per element/degree) and
    per-field deterministic scatter products. Internal."""

    term: Term
    ref: ReferenceElement  # geometry + quadrature at the resolved degree
    field_refs: dict[str, ReferenceElement]
    scatter: dict[str, _Scatter]


class Problem(eqx.Module):
    """The phase-1 bundle: unknowns + physics + constraints + structure.

    A leafless pytree — the traced inputs of every phase-2 function are
    exactly (coords, params, solution) — so a Problem passes through jit
    as an ordinary argument.

    structure is a user declaration of what the formulation guarantees:
    "spd" (inferred default for all-energy problems) routes to CG;
    Saddle(...) routes to block solvers (later plan); None means no
    guarantee and solve() requires an explicit linear_solver, loudly.
    """

    fields: dict[str, FunctionSpace | None]
    cons: dict[str, Constraints | None]
    terms: tuple[Term, ...]
    structure: Any = eqx.field(static=True)
    plans: tuple[_TermPlan, ...]

    def __init__(
        self,
        fields: Mapping[str, FunctionSpace | None],
        cons: Mapping[str, Constraints | None],
        terms: tuple[Term, ...],
        structure: Any = None,
    ):
        names = set(fields)
        first = None
        for n, fs in sorted(fields.items()):
            if fs is None:
                continue
            if n not in cons:
                raise ValueError(
                    f"field '{n}' has no Constraints entry. Unconstrained "
                    "fields still declare it: Constraints.build(..., dirichlet={})"
                )
            if first is None:
                first = fs
            elif fs.cells != first.cells:
                raise ValueError(f"field '{n}' lives on a different topology")
        for t in terms:
            unknown = set(t.fields) - names
            if unknown:
                raise ValueError(
                    f"Term declares unknown fields {sorted(unknown)}. Declared: {sorted(names)}"
                )
            if not t.fields and t.measure.degree is None:
                raise ValueError(
                    "field-free terms must state an explicit quadrature degree on their measure"
                )
        touched = {n for t in terms for n in t.fields}
        untouched = {n for n, fs in fields.items() if fs is not None and n not in touched}
        if untouched:
            raise ValueError(
                f"fields {sorted(untouched)} appear in no term (singular "
                "system). State their physics."
            )
        self.fields = dict(fields)
        self.cons = dict(cons)
        self.terms = terms
        if structure is None and terms and all(t.is_energy for t in terms):
            structure = "spd"  # the convex default; declare Saddle if mixed
        self.structure = structure
        self.plans = tuple(self._plan(t) for t in terms)

    def _plan(self, term: Term) -> _TermPlan:
        spaces = {n: field_space(self.fields, n) for n in term.fields}
        deg = term.measure.degree
        if deg is None:
            deg = max(fs.element.default_quad_degree for fs in spaces.values())
        m = term.measure
        cell_ids = m.cells.a if isinstance(m, Measure) else m.facet_cell.a
        return _TermPlan(
            term=term,
            ref=tabulate(P1, deg),
            field_refs={n: tabulate(fs.element, deg) for n, fs in spaces.items()},
            scatter={n: _sorted_scatter(fs.dofmap.a[cell_ids]) for n, fs in spaces.items()},
        )

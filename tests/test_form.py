"""Problem construction: loud validation, static pass-through, scatter."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from formax import (
    P1,
    Constraints,
    PerRegion,
    Problem,
    build_space,
    dx,
    energy,
    flux,
    residual,
    unit_square,
)
from formax.form import _prepare_params, _sorted_scatter
from tests import util


def _pieces():
    space, groups, coords0 = build_space(unit_square(3, 3), P1)
    cons = {"u": Constraints.build(space, groups, dirichlet={"left": 0.0})}
    return space, groups, coords0, cons


def test_unknown_cell_group_lists_available_names():
    _, groups, _, _ = _pieces()
    with pytest.raises(KeyError, match=r"iron.*Available.*domain"):
        dx(groups, "iron")


def test_term_with_unknown_field_is_loud():
    space, groups, _, cons = _pieces()
    with pytest.raises(ValueError, match=r"unknown fields.*'V'"):
        Problem(
            fields={"u": space},
            cons=cons,
            terms=(energy(util.w_mag, dx(groups, "domain"), fields=("V",)),),
        )


def test_field_touched_by_no_term_is_loud():
    space, groups, _, cons = _pieces()
    cons = dict(cons, v=Constraints.build(space, groups, dirichlet={}))
    with pytest.raises(ValueError, match=r"\['v'\] appear in no term"):
        Problem(
            fields={"u": space, "v": space},
            cons=cons,
            terms=(energy(util.w_mag, dx(groups, "domain"), fields=("u",)),),
        )


def test_field_free_term_needs_explicit_degree():
    space, groups, _, cons = _pieces()

    def w_geo(q, p):
        return q.detJ * 0.0

    with pytest.raises(ValueError, match="explicit quadrature degree"):
        Problem(
            fields={"u": space},
            cons=cons,
            terms=(
                energy(util.w_mag, dx(groups, "domain"), fields=("u",)),
                energy(w_geo, dx(groups, "domain"), fields=()),
            ),
        )


def test_missing_constraints_entry_is_loud():
    space, groups, _, _ = _pieces()
    with pytest.raises(ValueError, match="no Constraints entry"):
        Problem(
            fields={"u": space},
            cons={},
            terms=(energy(util.w_mag, dx(groups, "domain"), fields=("u",)),),
        )


def test_structure_defaults_spd_for_all_energy_and_none_otherwise():
    space, groups, _, cons = _pieces()
    m = dx(groups, "domain")
    p_energy = Problem(
        fields={"u": space}, cons=cons, terms=(energy(util.w_mag, m, fields=("u",)),)
    )
    assert p_energy.structure == "spd"

    def k_flux(u, du, q, p):
        return ((jnp.zeros(1), p["nu"] * du),)

    p_flux = Problem(fields={"u": space}, cons=cons, terms=(flux(k_flux, m, fields=("u",)),))
    assert p_flux.structure is None


def test_per_region_missing_region_names_the_split_source_pattern():
    with pytest.raises(KeyError, match="split-source"):
        _prepare_params({"nu": PerRegion({"coil": 1.0})}, "air")


def test_per_region_lowers_by_measure_name():
    p_q, p_axes = _prepare_params({"nu": PerRegion({"coil": 2.0, "air": 3.0}), "J": 1.0}, "air")
    assert float(p_q["nu"]) == 3.0
    assert p_axes == {"nu": None, "J": None}


def test_sorted_scatter_matches_naive_accumulation():
    rng = onp.random.default_rng(3)
    rows = rng.integers(0, 40, size=(60, 3))
    vals = rng.normal(size=rows.size)
    sc = _sorted_scatter(rows)
    got = jax.ops.segment_sum(
        jnp.asarray(vals)[jnp.asarray(sc.perm.a)],
        jnp.asarray(sc.ids.a),
        num_segments=40,
        indices_are_sorted=True,
    )
    naive = onp.zeros(40)
    onp.add.at(naive, rows.ravel(), vals)
    assert onp.array_equal(onp.asarray(got), naive)


def test_problem_is_leafless_and_passes_jit_without_retracing():
    problem, _, _, coords0, params = util.poisson_problem()
    assert jax.tree_util.tree_leaves(problem) == []
    traces = []

    @jax.jit
    def run(pb, free, coords):
        traces.append(1)
        return residual(free, coords, pb, params)["u"]

    n_free = problem.cons["u"].n_free
    run(problem, {"u": jnp.zeros(n_free)}, coords0)
    run(problem, {"u": jnp.ones(n_free)}, coords0)
    assert len(traces) == 1

"""Reference elements: Lagrange basis tables on the reference triangle.

The reference triangle is {(x, y) : x >= 0, y >= 0, x + y <= 1} with area
1/2 and barycentric coordinates (1 - x - y, x, y). All tables are plain
numpy, built host-side and cached per (element, degree): phase-1 data
consumed by phase-2 pure functions.
"""

import equinox as eqx
import numpy as onp

from formax.statics import StaticArray

#: Vertices of local facet k (CCW): facet k is the edge opposite vertex k.
LOCAL_FACET_VERTS = onp.array([[1, 2], [2, 0], [0, 1]])

# Symmetric Gauss rules, keyed by polynomial exactness degree. Weights sum
# to the triangle area 1/2. Degree 4 is Dunavant's 6-point rule; a request
# for degree 3 is served by it (no rule with negative weights is kept).
_B4A, _B4B = 0.445948490915965, 0.091576213509771
_W4A, _W4B = 0.223381589678011 / 2, 0.109951743655322 / 2
_QUAD_RULES = {
    1: (
        onp.array([[1 / 3, 1 / 3]]),
        onp.array([1 / 2]),
    ),
    2: (
        onp.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]),
        onp.full(3, 1 / 6),
    ),
    4: (
        onp.array(
            [
                [_B4A, _B4A],
                [1 - 2 * _B4A, _B4A],
                [_B4A, 1 - 2 * _B4A],
                [_B4B, _B4B],
                [1 - 2 * _B4B, _B4B],
                [_B4B, 1 - 2 * _B4B],
            ]
        ),
        onp.array([_W4A, _W4A, _W4A, _W4B, _W4B, _W4B]),
    ),
}


def _quad_rule(degree: int) -> tuple[onp.ndarray, onp.ndarray]:
    """Returns (points, weights) of the smallest rule exact to `degree`."""
    for d in sorted(_QUAD_RULES):
        if d >= degree:
            return _QUAD_RULES[d]
    raise ValueError(f"no quadrature rule of degree {degree}; max is {max(_QUAD_RULES)}")


def _p1_vals(pts: onp.ndarray) -> onp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return onp.stack([1 - x - y, x, y], axis=1)


def _p1_grads(pts: onp.ndarray) -> onp.ndarray:
    g = onp.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return onp.broadcast_to(g, (len(pts), 3, 2)).copy()


def _p0_vals(pts: onp.ndarray) -> onp.ndarray:
    return onp.ones((len(pts), 1))


def _p0_grads(pts: onp.ndarray) -> onp.ndarray:
    return onp.zeros((len(pts), 1, 2))


_TABLES = {"P0": (_p0_vals, _p0_grads), "P1": (_p1_vals, _p1_grads)}


class ReferenceElement(eqx.Module):
    """Reference-triangle tables at one quadrature degree. Fully static.

    The geometry tables are the P1 hat functions at the same quadrature
    points, distinct from the field tables: the geometry basis is not a
    slice of the field basis (PHILOSOPHY §5, the isoparametric seam).
    Facet tables land with surface assembly (plan 002).
    """

    q_pts: StaticArray = eqx.field(static=True)  # (n_q, 2)
    q_w: StaticArray = eqx.field(static=True)  # (n_q,)
    shape_vals: StaticArray = eqx.field(static=True)  # (n_q, n_b)
    grads_ref: StaticArray = eqx.field(static=True)  # (n_q, n_b, 2)
    geom_shape_vals: StaticArray = eqx.field(static=True)  # (n_q, 3)
    geom_grads_ref: StaticArray = eqx.field(static=True)  # (n_q, 3, 2)
    local_facet_verts: StaticArray = eqx.field(static=True)  # (3, 2)


class Element(eqx.Module):
    """A basis definition with no mesh attached. v1: Lagrange on triangles."""

    name: str = eqx.field(static=True)
    n_basis_per_cell: int = eqx.field(static=True)
    default_quad_degree: int = eqx.field(static=True)

    def tabulate(self, degree: int) -> ReferenceElement:
        """Builds the reference tables at one quadrature degree.

        Args:
            degree: Polynomial degree the quadrature must integrate exactly.

        Returns:
            A ReferenceElement with field and geometry tables at shared
            quadrature points.
        """
        if self.name not in _TABLES:
            raise NotImplementedError(f"element {self.name!r} has no tables yet")
        pts, w = _quad_rule(degree)
        vals_fn, grads_fn = _TABLES[self.name]
        return ReferenceElement(
            q_pts=StaticArray(pts),
            q_w=StaticArray(w),
            shape_vals=StaticArray(vals_fn(pts)),
            grads_ref=StaticArray(grads_fn(pts)),
            geom_shape_vals=StaticArray(_p1_vals(pts)),
            geom_grads_ref=StaticArray(_p1_grads(pts)),
            local_facet_verts=StaticArray(LOCAL_FACET_VERTS),
        )


P0 = Element(name="P0", n_basis_per_cell=1, default_quad_degree=1)
P1 = Element(name="P1", n_basis_per_cell=3, default_quad_degree=2)

_REF_CACHE: dict[tuple[str, int], ReferenceElement] = {}


def tabulate(element: Element, degree: int) -> ReferenceElement:
    """Cached tabulation per (element name, degree). Safe at trace time."""
    key = (element.name, degree)
    if key not in _REF_CACHE:
        _REF_CACHE[key] = element.tabulate(degree)
    return _REF_CACHE[key]

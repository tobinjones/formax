"""formax: a shape-differentiable finite element library in JAX.

Everything is either setup (phase 1: impure, host-side, runs once) or
solve (phase 2: pure, traced). Coordinates are the one dynamic geometry
object, passed as an explicit argument to every phase-2 function.

Run under float64: set ``jax.config.update("jax_enable_x64", True)`` in
your program before solving — the library itself never mutates config.
"""

from formax.adapters import from_gmsh_file, from_gmsh_model, from_meshio
from formax.assemble import assemble_scalar, residual, residual_full
from formax.constraints import Constraints, prolong, restrict
from formax.elements import P1, P2
from formax.form import PerRegion, Problem, ds, dx, energy, flux
from formax.mesh import disk, unit_square
from formax.probes import Probes
from formax.solver import solve
from formax.space import build_space

__all__ = [
    "P1",
    "P2",
    "Constraints",
    "PerRegion",
    "Probes",
    "Problem",
    "assemble_scalar",
    "build_space",
    "disk",
    "ds",
    "dx",
    "energy",
    "flux",
    "from_gmsh_file",
    "from_gmsh_model",
    "from_meshio",
    "prolong",
    "residual",
    "residual_full",
    "restrict",
    "solve",
    "unit_square",
]

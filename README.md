# formax
A shape-differentiable finite element library in JAX

## Using it

Run under float64 — set this in your program before solving (the library
never mutates jax config itself):

```python
import jax
jax.config.update("jax_enable_x64", True)
```

The mesh adapters (`from_gmsh_model`, `from_gmsh_file`, `from_meshio`)
need the `io` extra: `pip install formax[io]`. The core never imports
gmsh or meshio.

## Examples

`examples/` holds literate, runnable walkthroughs. Start with the round-wire
magnetostatics "hello world":

```
uv run python examples/round_wire_magnetostatics/round_wire.py
```

See `examples/round_wire_magnetostatics/README.md` for the theory.

## Developing

```
uv run pytest
uv run ruff check --fix . && uv run ruff format .
uv run ty check
```

Design docs live in `LOCAL/design_docs`; implementation plans in
`LOCAL/plans`.

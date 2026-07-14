# formax
A shape-differentiable finite element library in JAX

## Using it

Run under float64 — set this in your program before solving (the library
never mutates jax config itself):

```python
import jax
jax.config.update("jax_enable_x64", True)
```

## Developing

```
uv run pytest
uv run ruff check --fix . && uv run ruff format .
uv run ty check
```

Design docs live in `LOCAL/design_docs`; implementation plans in
`LOCAL/plans`.

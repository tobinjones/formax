"""Test-session setup: float64 on, hypothesis profile registered.

The library never mutates jax config (PHILOSOPHY §9); tests opt in here,
before any formax import runs a trace.
"""

import jax
from hypothesis import settings

jax.config.update("jax_enable_x64", True)

# JIT compile times violate hypothesis's default per-example deadline.
settings.register_profile("formax", max_examples=50, deadline=None)
settings.load_profile("formax")

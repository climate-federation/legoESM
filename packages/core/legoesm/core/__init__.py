"""Core infrastructure for legoESM."""

# Creates JAX contexts, which must exist before anything is compiled.
from legoesm.core import numerics_mode as numerics_mode
from legoesm.core.cfl import cfl_check_and_adjust, cfl_max_dt
from legoesm.core.field import Field
from legoesm.core.smooth import sigmoid_switch, smooth_max, smooth_min, smooth_clamp, smoothstep_quintic

# Resolved LAZILY (module-level __getattr__): loading legoesm.core.backend
# freezes LEGOESM_XLA_CMDBUF_COLLECTIVES into the XLA flag table, so importing
# legoesm.core alone must not load it.
_BACKEND_REEXPORTS = ("check_spectral_backend", "get_backend")


def __getattr__(name):
    if name in _BACKEND_REEXPORTS:
        from legoesm.core import backend
        return getattr(backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Shared TEOS-10 seawater freezing polynomial from NEMO."""
from __future__ import annotations

import jax.numpy as jnp

from legoesm.core.source_rounding import nemo_source_round

_NEMO_FZP_S0 = 35.16504          # TEOS-10 reference salinity SA0 [g/kg]


_NEMO_FZP_C0 = -5.87701e-2       # eos_fzp polynomial coefficients


_NEMO_FZP_C1 = 2.07679e-2


_NEMO_FZP_C2 = -3.12775e-2


_NEMO_FZP_C3 = 2.28348e-2


_NEMO_FZP_C4 = -9.64972e-3


_NEMO_FZP_C5 = 1.46873e-3


_NEMO_FZP_DEP = -7.53e-4         # [degC/m] freezing-point pressure lowering


def nemo_eos_fzp(S_psu, depth_m=None):
    """Seawater freezing point [°C] — NEMO ``eos_fzp`` (TEOS-10 branch).

    ``T_f(S, z) = S · P(√(S/S0)) − 7.53e-4 · z`` with the eosbn2.F90
    polynomial ``P``; ``depth_m`` positive down (``None`` = surface).
    """
    # At S=0 the full S*P(sqrt(abs(S)/S0)) has derivative P(0), but
    # differentiating the unguarded square root produces 0*inf -> NaN.
    # Guard inside sqrt as well as outside; retain the exact forward value.
    sr = nemo_source_round
    sal = jnp.asarray(S_psu)
    sal = sal.astype(jnp.result_type(sal, float))
    sal_abs = jnp.abs(sal)
    nonzero = sal_abs > 0.0
    z1_s0 = sr(
        jnp.asarray(1.0, dtype=sal.dtype)
        / jnp.asarray(35.16504, dtype=sal.dtype)
    )
    scaled_sal = sr(sal_abs * z1_s0)
    zs = jnp.where(nonzero, jnp.sqrt(jnp.where(
        nonzero, scaled_sal, 1.0)), 0.0)
    poly = sr(sr(jnp.asarray(_NEMO_FZP_C5, sal.dtype) * zs)
              + jnp.asarray(_NEMO_FZP_C4, sal.dtype))
    poly = sr(sr(poly * zs) + jnp.asarray(_NEMO_FZP_C3, sal.dtype))
    poly = sr(sr(poly * zs) + jnp.asarray(_NEMO_FZP_C2, sal.dtype))
    poly = sr(sr(poly * zs) + jnp.asarray(_NEMO_FZP_C1, sal.dtype))
    poly = sr(sr(poly * zs) + jnp.asarray(_NEMO_FZP_C0, sal.dtype))
    tf = sr(poly * sal)
    if depth_m is not None:
        tf = sr(tf + sr(jnp.asarray(_NEMO_FZP_DEP, sal.dtype) * jnp.asarray(depth_m)))
    return tf

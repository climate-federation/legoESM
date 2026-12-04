"""Shared fixed-forcing cases for the slab two-layer soil tests.

``run_baseline_case`` is also what generated
``oracle_fixtures/slab_single_layer_main.npz`` on ``main`` (dd4449c69d, before
the two-layer soil existed): the single-layer default must reproduce it
bit-for-bit.  Regenerate only with the code at that commit:

    JAX_ENABLE_X64=1 .venv/bin/python -m tests.land.unit._slab_two_layer_cases
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.field import Field
from legoesm.land.config import LandConfig
from legoesm.land.slab_land import step_land_with_diagnostics
from legoesm.land.state import LandState
from legoesm.land.surface_scheme import SimpleSEBConfig

FIXTURE = Path(__file__).parent / "oracle_fixtures" / "slab_single_layer_main.npz"
DT = 3600.0


class SlabCanopyParams(NamedTuple):
    """Tropical-forest slab land params (the canopy reads them by name)."""
    LAI: jax.Array
    SAI: jax.Array
    hc: jax.Array
    rz0m: jax.Array
    rd: jax.Array
    d_leaf: jax.Array
    fC4: jax.Array
    W_max: jax.Array


def canopy_params(ncol: int) -> SlabCanopyParams:
    one = jnp.ones(ncol)
    return SlabCanopyParams(LAI=5.0 * one, SAI=1.0 * one, hc=20.0 * one,
                            rz0m=0.055 * one, rd=0.67 * one, d_leaf=0.04 * one,
                            fC4=0.0 * one, W_max=200.0 * one)


def diurnal_forcing(k: int, ncol: int, q: float = 0.013) -> tuple[float, AtmToSurface]:
    """Hour ``k`` of a clean tropical diurnal cycle (T_air 297 +- 3.5 K)."""
    h = (k + 0.5) % 24
    cz = max(math.cos((h - 12) / 12 * math.pi), 0.0)
    Ta = 297.0 + 3.5 * math.sin((h - 9) / 24 * 2 * math.pi)
    one = jnp.ones(ncol)
    return h, AtmToSurface(
        sw_down=900.0 * cz * one, lw_down=410.0 * one, precip_total=0.0 * one,
        precip_snow=0.0 * one, T_lowest=Ta * one, q_lowest=q * one,
        u_lowest=2.0 * one, v_lowest=0.0 * one, p_lowest=1e5 * one,
        p_surface=1e5 * one, rho_lowest=1.17 * one, cos_zenith=cz * one,
        co2_ppmv=355.0 * one, has_radiation=one, has_precipitation=one)


def column_state(ncol: int, T: float, W: float = 150.0,
                 T_low: float | None = None) -> LandState:
    def f(name, v, units):
        return Field(jnp.full((ncol,), v), name=name, dims=("column",), units=units)
    return LandState(
        T_soil=f("T_soil", T, "K"), W_bucket=f("W_bucket", W, "kg/m2"),
        snow_depth=f("snow_depth", 0.0, "kg/m2"), snow_age=f("snow_age", 0.0, "s"),
        runoff=jnp.zeros(ncol),
        T_soil_low=None if T_low is None else f("T_soil_low", T_low, "K"))


def run_baseline_case(scheme: str, n_steps: int = 6) -> dict:
    """Default (single-layer) slab, 3 columns, ``n_steps`` hourly steps from 18 h."""
    ncol = 3
    cfg = LandConfig() if scheme == "canopy" else LandConfig(surface_scheme=SimpleSEBConfig())
    lp = canopy_params(ncol) if scheme == "canopy" else None
    one = jnp.ones(ncol)
    state = LandState(
        T_soil=Field(jnp.array([296.0, 299.0, 302.0]), name="T_soil", dims=("column",), units="K"),
        W_bucket=Field(jnp.array([40.0, 120.0, 190.0]), name="W_bucket", dims=("column",), units="kg/m2"),
        snow_depth=Field(0.0 * one, name="snow_depth", dims=("column",), units="kg/m2"),
        snow_age=Field(0.0 * one, name="snow_age", dims=("column",), units="s"),
        runoff=jnp.zeros(ncol))
    out = {k: [] for k in ("T_soil", "W_bucket", "shflx", "lhflx", "lw_up", "q_surface")}
    for k in range(18, 18 + n_steps):
        _, forc = diurnal_forcing(k, ncol)
        state, resp, _, _ = step_land_with_diagnostics(
            state, forc, cfg, 1.0, DT, lat=0.0 * one, doy=180.0, land_params=lp)
        out["T_soil"].append(state.T_soil.data)
        out["W_bucket"].append(state.W_bucket.data)
        for key in ("shflx", "lhflx", "lw_up", "q_surface"):
            out[key].append(getattr(resp, key))
    return {f"{scheme}_{k}": np.stack([np.asarray(x) for x in v]) for k, v in out.items()}


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    arrays = {**run_baseline_case("canopy"), **run_baseline_case("simple_seb")}
    np.savez(FIXTURE, **arrays)
    print(f"wrote {FIXTURE}: {sorted(arrays)}")

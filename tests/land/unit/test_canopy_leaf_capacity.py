"""Leaf photosynthetic capacity: which table entry a plant type gets, and how it falls through the canopy.

Reference: CLM4.5 technical note (NCAR/TN-503+STR), Table 8.1 (capacity at the canopy top) and
eq. 8.19-8.21: Vcmax25(x) = Vcmax25(0) exp(-Kn x), x = leaf area above the leaf, Kn = 0.30.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.smooth import decay_mean
from legoesm.land.boundary_data._internals import pft_lookup_arrays
from legoesm.land.boundary_data.gap_fill import bare_canopy_params
from legoesm.land.canopy import radiative_transfer as rt
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.surface_params import CLM5_PFT_NAMES
from legoesm.land.surface_scheme import TwoLeafCanopyConfig, two_leaf_canopy

# CLM4.5 Table 8.1, column Vcmax25.  Evergreen shrub (61.7) and C4 crop (100.7) are left out:
# canopy/config.py takes them from Jiang & Ryu (2016) on purpose.
TABLE_8_1 = {
    "needleleaf_evergreen_temperate": 62.5, "needleleaf_evergreen_boreal": 62.6, "needleleaf_deciduous_boreal": 39.1,
    "broadleaf_evergreen_tropical": 55.0, "broadleaf_evergreen_temperate": 61.5,
    "broadleaf_deciduous_tropical": 41.0, "broadleaf_deciduous_temperate": 57.7, "broadleaf_deciduous_boreal": 57.7,
    "broadleaf_deciduous_temperate_shrub": 54.0, "broadleaf_deciduous_boreal_shrub": 54.0,
    "c3_arctic_grass": 78.2, "c3_grass": 78.2, "c4_grass": 51.6, "crop_c3": 100.7,
}


@pytest.fixture(autouse=True)
def _x64():
    """Double precision for these tests only."""
    before = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def test_every_plant_type_gets_its_own_climate_zone():
    lut = pft_lookup_arrays()
    capacity = np.maximum(lut["vc3"], lut["vc4"])
    got = {name: float(capacity[CLM5_PFT_NAMES.index(name)]) for name in TABLE_8_1}
    assert got == TABLE_8_1


@pytest.mark.parametrize("dtype, tol", [(jnp.float64, 1e-9), (jnp.float32, 5e-3)])
def test_mean_decay_and_its_two_derivatives(dtype, tol):
    y = np.array([-0.3, -0.0201, -0.0199, -1e-7, 0.0, 1e-7, 0.0199, 0.0201, 0.3, 5.0])
    s = (np.arange(100_000) + 0.5) / 100_000
    for order, g in enumerate((decay_mean, jax.grad(decay_mean), jax.grad(jax.grad(decay_mean)))):
        want = [np.mean((-s) ** order * np.exp(-v * s)) for v in y]
        np.testing.assert_allclose(jax.vmap(g)(jnp.asarray(y, dtype)), want, rtol=tol, err_msg=f"order {order}")


@pytest.mark.parametrize("scheme", ["ryu", "two_stream"])
def test_capacity_falls_with_the_leaf_area_above(monkeypatch, scheme):
    """Canopy totals against a numerical integral, for prescribed and for overridden leaf area."""
    seen = []
    name = {"ryu": "canopy_shortwave_rt", "two_stream": "canopy_shortwave_two_stream"}[scheme]
    real = getattr(two_leaf_canopy, name)
    def spy(*args):
        seen.append(real(*args))
        return seen[-1]
    monkeypatch.setattr(two_leaf_canopy, name, spy)
    LAI, CI = np.array([0.0, 1e-7, 0.5, 2.0, 4.3, 7.0, 2.0]), np.array([0.75] * 6 + [0.0])
    n, cosz = len(LAI), 0.8
    full = lambda v: jnp.full(n, v)
    lp = bare_canopy_params(n)._replace(
        LAI=jnp.asarray(LAI), FNonVeg=full(0.0), hc=full(5.0), fC4=full(0.0), CI=jnp.asarray(CI), Vcmax25_C3_leaf=full(60.0),
        Vcmax25_C4_leaf=full(40.0), m_C3=full(9.0), TgC=full(20.0),
        **{k: full(v) for k, v in rt.two_stream_leaf_optics("DBF").items()})
    assert lp.kn is None                                 # the gridded lanes leave the decay to the scheme
    forcing = AtmToSurface(
        T_lowest=full(295.0), q_lowest=full(0.010), u_lowest=full(3.0), v_lowest=full(0.0), p_lowest=full(98000.0),
        p_surface=full(1.0e5), rho_lowest=full(1.18), sw_down=full(700.0), lw_down=full(380.0), cos_zenith=full(cosz),
        precip_total=full(0.0), precip_snow=full(0.0), co2_ppmv=full(410.0), has_radiation=True, has_precipitation=False)
    for params, override in ((lp, None), (lp._replace(LAI=full(1.0)), jnp.asarray(LAI))):
        two_leaf_canopy.compute_two_leaf_canopy_fluxes(
            T_soil_top=full(294.0), forcing=forcing, canopy_config=TwoLeafCanopyConfig(sw_scheme=scheme),
            land_config=MultiLayerLandConfig(), canopy_params=params, w_frac_rz=full(1.0), wind_speed=full(3.0),
            wind_dir_x=full(1.0), wind_dir_y=full(0.0), soil_thermal_fn=lambda g, dt_: full(294.0), dt=1800.0,
            LAI_override=override)
    assert len(seen) == 2
    assert all(np.isfinite(v).all() for out in seen for v in (out.Vcmax25_C3Sun, out.Vcmax25_C3Sh))     # also at CI 0
    kb = 0.5 / np.cos(np.arccos(cosz))
    for i, L in enumerate(LAI[:-1]):
        x = (np.arange(200_000) + 0.5) * L / 200_000
        leaf, sunlit = np.exp(-0.3 * x), CI[i] * np.exp(-kb * CI[i] * x)
        dx = L / 200_000
        for out in seen:
            for top, sun, shade in ((60.0, out.Vcmax25_C3Sun, out.Vcmax25_C3Sh), (40.0, out.Vcmax25_C4Sun, out.Vcmax25_C4Sh)):
                np.testing.assert_allclose(sun[i], top * np.sum(leaf * sunlit) * dx, rtol=2e-5, atol=1e-12)
                np.testing.assert_allclose(shade[i], top * np.sum(leaf * (1 - sunlit)) * dx, rtol=2e-5, atol=1e-12)

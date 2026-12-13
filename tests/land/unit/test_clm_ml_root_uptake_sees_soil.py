"""Multilayer canopy (CLM-ML) root uptake reads the soil column the interface installs.

``SoilResistance`` used the soil column and layer count bound at module import
(a placeholder column and ``nlevsoi = -1``), so every layer was masked out:
root-zone water potential sat at the -2 MPa "no uptake" value and the soil
resistance at LAI/1e-30 every step, whatever the soil moisture (measured at
US-MMS 2026-12-10).  With a uniform soil the uptake-weighted root-zone
potential must equal that soil potential, and drier soil must give a lower one.

Run under ``JAX_ENABLE_X64=1``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import legoesm.land.canopy.clm_ml_interface as ifc
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.canopy.clm_ml_backend.clm_src_main.clm_varcon import denh2o, grav
from legoesm.land.canopy.clm_ml_interface import compute_clm_ml_canopy_fluxes
from legoesm.land.canopy.config import CLMMLCanopyConfig
from legoesm.land.config import MultiLayerLandConfig
from legoesm.thermo import saturation_specific_humidity

jax.config.update("jax_enable_x64", True)

_P = 95000.0
_MPA_PER_M = denh2o * grav * 1.0e-6   # CLM-ML's own head conversion [MPa/m]


def _forcing():
    Ta = 295.0
    q = 0.6 * float(saturation_specific_humidity(jnp.asarray(Ta), jnp.asarray(_P)))
    f = lambda v: jnp.full(1, v)  # noqa: E731
    return AtmToSurface(
        sw_down=f(400.0), lw_down=f(320.0), precip_total=f(0.0), precip_snow=f(0.0),
        T_lowest=f(Ta), q_lowest=f(q), u_lowest=f(2.0), v_lowest=f(0.0), p_lowest=f(_P),
        p_surface=f(100000.0), rho_lowest=f(1.15), cos_zenith=f(0.7), co2_ppmv=f(400.0),
        has_radiation=f(1.0), has_precipitation=f(1.0))


def _root_zone(psi_m: float):
    """(psis [MPa], rsoil) after one step over a uniform soil at ``psi_m`` [m]."""
    ifc._last_topology_key = None
    cfg = CLMMLCanopyConfig()
    lc = MultiLayerLandConfig(surface_scheme=cfg)
    Ts, psi, th = (jnp.full((1, 8), v) for v in (290.0, psi_m, 0.30))
    _, st = compute_clm_ml_canopy_fluxes(
        T_soil_top=Ts[:, 0], forcing=_forcing(), canopy_state=None, canopy_config=cfg,
        land_config=lc, land_params=None, dt=1800.0, T_soil=Ts, psi_soil=psi,
        theta_soil=th, lat=jnp.zeros(1), doy=180.0)
    m = st.mlcanopy
    return float(np.asarray(m.psis_soil)[1]), float(np.asarray(m.rsoil_soil)[1])


def test_root_zone_potential_is_the_soil_potential():
    for psi_m in (-0.5, -150.0):   # -50 m would equal the -0.49 MPa padding default
        psis, rsoil = _root_zone(psi_m)
        # stale binding: psis == -2.0 and rsoil ~ 1e30 for both soils
        np.testing.assert_allclose(psis, psi_m * _MPA_PER_M, rtol=1e-9)
        assert np.isfinite(rsoil) and 0.0 < rsoil < 1.0e3, rsoil


def test_drier_soil_gives_lower_root_zone_potential():
    wet, _ = _root_zone(-0.5)
    dry, _ = _root_zone(-150.0)
    assert dry < wet


def test_all_roots_sit_in_active_layers(monkeypatch):
    """The extra CLM layers below the legoESM column (masked from uptake) carry no
    root fraction; before, the deepest fraction was replicated into them and
    ~17% of the roots (8 of 20 layers active) were lost from uptake."""
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import MLCanopyFluxesMod as M
    seen = []
    real = M.SoilResistance

    def spy(num, filt, soil, water, ml, grid=None):
        seen.append(np.asarray(soil.rootfr_patch)[1])
        return real(num, filt, soil, water, ml, grid=grid)
    monkeypatch.setattr(M, "SoilResistance", spy)
    _root_zone(-0.5)
    r = seen[0]
    np.testing.assert_allclose(r[1:9].sum(), 1.0, rtol=1e-12)   # 8 legoESM layers
    assert np.all(r[9:] == 0.0), r[9:]

"""CLM-ML soil evaporative resistance: Swenson & Lawrence (2014), the CLM5 form.

Until 2026-12-10 the multilayer canopy used a fixed 2000 s/m whatever the soil
water, so its soil evaporation was about zero at a wet site.  SL14 is now the
default (user decision).  Its switches on traced soil water are C1 smooth
(RULE 5); width 0 is CLM's hard form.

KNOWN DIFFERENCE (RULE 5), measured 2026-12-10 at the default widths (1% of each
switch's scale): the smooth form equals CLM exactly outside each switch's band
and differs only inside it, by at most width/8 in the switch's units.  The
per-case gaps are pinned in ``_GAP``.  Widths 0 recover CLM (``test_hard_*``).

Run under ``JAX_ENABLE_X64=1``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.land.canopy.clm_ml_backend.clm_src_biogeophys.SurfaceResistanceMod import (
    soil_resistance_sl14)
from legoesm.land.canopy.config import CLMMLCanopyConfig

jax.config.update("jax_enable_x64", True)

_DZ = 0.025
# name: (vwc [m3/m3], watsat, aird, bsw, T [K])
_CASES = {
    "wet": (0.38, 0.43, 0.05, 5.0, 295.0),
    "mid": (0.20, 0.43, 0.05, 5.0, 295.0),
    "dry": (0.06, 0.43, 0.05, 5.0, 295.0),
    "deficit_floor": (0.8 * 0.43 - 0.001 - 2e-6, 0.43, 0.05, 5.0, 295.0),
    "liquid_floor": (1.0e-6 / (_DZ * 1000.0) * 1.0000001, 0.43, 0.05, 5.0, 295.0),
    "both_caps": (0.30667, 0.40, 0.32, 3.0, 295.0),
    # dry-layer cap binds (dsl = 200 mm) while resistance stays below its cap
    "dsl_cap": (0.4533333, 0.60, 0.478, 12.0, 295.0),
    # resistance cap band (rs 2000 s/m below 1e6) while dsl is far below its cap
    "rs_cap": (0.4702319, 0.60, 0.478, 3.0, 295.0),
}
# smooth-default minus hard (dsl [mm], soil resistance [s/m]), measured 2026-12-10
# (job 19).  Zero outside every switch band (C1 helpers are exact there).
_GAP = {"wet": (0.0, 0.0), "mid": (0.0, 0.0), "dry": (0.0, 0.0),
        "deficit_floor": (2.2959183673419703e-05, 0.0070595640713406738),
        "liquid_floor": (-2.5509194756523357e-09, -7.8436460171360523e-07),
        "both_caps": (-0.22562500000046271, 0.0),
        "dsl_cap": (-0.2498750156253493, -1030.6916257299017),  # job 24, 2026-12-11
        "rs_cap": (0.0, -449.31119701918215)}                   # job 27, 2026-12-11

_C = CLMMLCanopyConfig()
_W = dict(w_liq=_C.sl14_liq_floor_width_kg_m2, w_num=_C.sl14_deficit_floor_width,
          w_dsl=_C.sl14_dsl_cap_width_mm, w_rs=_C.sl14_rs_cap_width_s_m)


def _args(case):
    v, ws, ad, b, T = _CASES[case]
    return v * _DZ * 1000.0, _DZ, ws, ws, ad, b, T


def _clm(liq, dz, eff, ws, ad, b, T):
    """CLM5 calc_soil_resistance_sl14, Fortran lines 97-107, in numpy."""
    vwc = max(liq, 1e-6) / (dz * 1000.0)
    d0 = 2.12e-5 * (T / constants.T_freeze) ** 1.75
    eps = ws - ad
    tort = eps * eps * (eps / ws) ** (3.0 / max(3.0, b))
    dsl = 15.0 * max(0.001, 0.8 * eff - vwc) / max(0.001, 0.8 * ws - ad)
    dsl = min(max(dsl, 0.0), 200.0)
    return dsl, min(1.0e6, dsl / (d0 * tort * 1.0e3) + 20.0)


@pytest.mark.parametrize("case", list(_CASES))
def test_hard_limit_matches_clm(case):
    dsl, rs = soil_resistance_sl14(*_args(case))
    ref = _clm(*_args(case))
    np.testing.assert_allclose([float(dsl), float(rs)], ref, rtol=1e-13)


@pytest.mark.parametrize("case", list(_CASES))
def test_smooth_default_gap_per_case(case):
    hard = np.asarray(soil_resistance_sl14(*_args(case)), float)
    soft = np.asarray(soil_resistance_sl14(*_args(case), **_W), float)
    np.testing.assert_allclose(soft - hard, _GAP[case], rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("case", ["mid", "deficit_floor", "liquid_floor", "dsl_cap", "rs_cap"])
def test_gradient_through_switches_at_default(case):
    liq, *rest = _args(case)
    f = lambda x: soil_resistance_sl14(x, *rest, **_W)[1]  # noqa: E731
    g = float(jax.grad(f)(liq))
    assert np.isfinite(g) and g != 0.0, g
    # FD step 1e-6 kg/m2: the default 1e-4 straddles the deficit-floor band (~2.5e-4);
    # central FD converged to grad at 1e-5..1e-7 (measured 2026-12-11).
    check_grads(f, (liq,), order=1, modes=("fwd", "rev"), rtol=1e-4, eps=1e-6)


def test_resistance_falls_as_the_soil_wets():
    rs = [float(soil_resistance_sl14(*_args(c), **_W)[1]) for c in ("dry", "mid", "wet")]
    assert rs[0] > rs[1] > rs[2] >= 20.0, rs


def test_config_default_is_sl14_and_unknown_scheme_raises():
    assert CLMMLCanopyConfig().soil_resistance_scheme == "sl14"
    with pytest.raises(ValueError, match="soil_resistance_scheme"):
        CLMMLCanopyConfig(soil_resistance_scheme="sl41").validate()
    with pytest.raises(ValueError, match="sl14_rs_cap_width_s_m"):
        CLMMLCanopyConfig(sl14_rs_cap_width_s_m=-1.0).validate()
    # V35: a band wider than 10% of the switch scale lets the smooth cap undershoot
    for f, hi in (("sl14_liq_floor_width_kg_m2", 1e-7), ("sl14_deficit_floor_width", 1e-4),
                  ("sl14_dsl_cap_width_mm", 20.0), ("sl14_rs_cap_width_s_m", 1e5)):
        CLMMLCanopyConfig(**{f: hi}).validate()
        with pytest.raises(ValueError, match=f"{f} must be <="):
            CLMMLCanopyConfig(**{f: 1.01 * hi}).validate()


# ---- the land column: the default responds to soil water; budgets close ----
_P, _DT = 95000.0, 1800.0


def _day_forcing(Ta=298.0):
    from legoesm.core.coupling_fields import AtmToSurface
    from legoesm.thermo import saturation_specific_humidity
    q = 0.5 * float(saturation_specific_humidity(jnp.asarray(Ta), jnp.asarray(_P)))
    f = lambda v: jnp.full(1, v)  # noqa: E731
    return AtmToSurface(
        sw_down=f(600.0), lw_down=f(350.0), precip_total=f(0.0), precip_snow=f(0.0),
        T_lowest=f(Ta), q_lowest=f(q), u_lowest=f(2.0), v_lowest=f(0.0), p_lowest=f(_P),
        p_surface=f(100000.0), rho_lowest=f(1.12), cos_zenith=f(0.8), co2_ppmv=f(400.0),
        has_radiation=f(1.0), has_precipitation=f(1.0))


def _column(theta, **cc):
    """3 sunny steps; per step: soil resistance [s/m], ground energy residual
    [W/m2], land + atmosphere water residual [kg/m2], LE_soil - lhsoi [W/m2],
    soil storage residual [W/m2] (heat gained - ground flux - geothermal) and the
    geothermal flux it includes [W/m2]."""
    from legoesm.land.soil_thermal import compute_heat_capacity
    from legoesm.land.config import MultiLayerLandConfig
    from legoesm.land.multilayer_land import (init_multilayer_land_state,
                                              step_multilayer_land_with_diagnostics)
    from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
    cfg = MultiLayerLandConfig(soil_grid=SoilGridConfig(n_layers=8, total_depth=3.0),
                               surface_scheme=CLMMLCanopyConfig(**cc).validate())
    dz = np.asarray(make_soil_grid(cfg.soil_grid).dz)
    st = init_multilayer_land_state(1, cfg, T_init=293.0, theta_init=theta)

    def water(s):
        return float((np.sum(dz * np.asarray(s.theta_soil)[0]) + float(s.surface_water[0]))
                     * constants.rho_water + float(s.snow_depth[0]))
    rows = []
    for _ in range(3):
        s2, r, _, out = step_multilayer_land_with_diagnostics(
            st, _day_forcing(), cfg, 1.0, _DT, lat=jnp.zeros(1), doy=180.0)
        m = s2.canopy_state.mlcanopy
        e = float(m.rnsoi_soil[1] - m.shsoi_soil[1] - m.lhsoi_soil[1] - m.gsoi_soil[1])
        w = (water(s2) - water(st) + float(r.surface_mass_flux[0]) * _DT
             + float(s2.runoff_surface[0] + s2.runoff_subsurface[0]) * _DT)
        # Storage at the post-hydrology water the solver uses (water leaving by
        # evaporation/uptake carries no sensible heat in this column's convention).
        C = compute_heat_capacity(s2.theta_soil, cfg.hydraulics, cfg.thermal) * dz
        q_geo = cfg.thermal.Q_geothermal
        store = (float(jnp.sum(C * (s2.T_soil - st.T_soil))) / _DT
                 - float(m.gsoi_soil[1]) - q_geo)
        rows.append((float(m.soilres_soil[1]), e, w,
                     float(out.LE_soil[0]) - float(m.lhsoi_soil[1]), store, q_geo))
        st = s2
    return np.asarray(rows)


@pytest.fixture(scope="module")
def columns():
    return {"dry": _column(0.12), "wet": _column(0.35),
            "fixed": _column(0.35, soil_resistance_scheme="fixed")}


@pytest.mark.slow
def test_default_soil_resistance_follows_soil_water(columns):
    """Fails on revert to the fixed 2000 s/m (both columns would read 2000)."""
    dry, wet = columns["dry"][:, 0], columns["wet"][:, 0]
    assert np.all(dry > 5.0 * wet), (dry, wet)
    assert np.all(wet < 2000.0), wet
    np.testing.assert_array_equal(columns["fixed"][:, 0], 2000.0)


@pytest.mark.slow
@pytest.mark.parametrize("col", ["dry", "wet", "fixed"])
def test_ground_energy_and_land_water_close(columns, col):
    rows = columns[col]
    assert np.all(np.isfinite(rows)), rows
    assert np.abs(rows[:, 1]).max() < 1e-9, rows[:, 1]   # ground Rn - H - LE - G
    assert np.abs(rows[:, 2]).max() < 1e-12, rows[:, 2]  # land + atmosphere water
    assert np.abs(rows[:, 3]).max() < 1e-9, rows[:, 3]   # LE_soil sent == lhsoi
    # soil heat storage == ground flux + geothermal (measured <= 1.5e-10 W/m2)
    assert np.abs(rows[:, 4]).max() < 1e-8, rows[:, 4]
    # planted violation: dropping the 0.05 W/m2 geothermal term must trip the check
    assert np.abs(rows[:, 4] + rows[:, 5]).min() > 1e-8, rows[:, 4] + rows[:, 5]

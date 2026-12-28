"""Water and energy cross the surface interface with ONE latent heat.

Every tile charges its latent heat at ``L(T_sfc, phase)`` (legoesm.thermo) and
publishes the water flux it lost; the atmosphere takes that water directly and
books ``lhflx - L_v * E`` (the gap to its constant-L moist enthalpy) into its
heat lower boundary.  These tests pin that contract at the tile and kernel level;
the pipeline-level kick is pinned in test_air_sea_flux_coupling_conservation.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
from legoesm.atmosphere.physics.turbulence.surface_layer import (
    latent_enthalpy_correction,
    surface_moisture_flux,
)
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.thermo import (
    latent_heat_sublimation,
    latent_heat_vaporization,
    surface_latent_heat,
)

jax.config.update("jax_enable_x64", True)

SHAPE = (2, 3)


def _forcing(T_lowest=300.0, q_lowest=0.012):
    o = jnp.ones(SHAPE)
    z = jnp.zeros(SHAPE)
    return AtmToSurface(
        sw_down=400.0 * o, lw_down=380.0 * o, precip_total=z, precip_snow=z,
        T_lowest=T_lowest * o, q_lowest=q_lowest * o, u_lowest=6.0 * o, v_lowest=z,
        p_lowest=9.8e4 * o, p_surface=1.0e5 * o, rho_lowest=1.15 * o,
        cos_zenith=0.6 * o, co2_ppmv=400.0 * o, has_radiation=o, has_precipitation=o)


def test_ocean_tile_water_is_its_latent_heat_over_L_v_at_the_sst():
    """Warm ocean: the published mass flux and latent heat are the same flux,
    related by L_v(SST), not by the constant (3 % apart at 30 degC)."""
    from legoesm.coupler.coupler import CouplerConfig, ocean_tile_response
    sst = jnp.full(SHAPE, constants.T_freeze + 30.0)
    z = jnp.zeros(SHAPE)
    r = ocean_tile_response(_forcing(), sst, z, z, CouplerConfig())
    assert float(jnp.min(r.lhflx)) > 10.0   # evaporating, so the test is not vacuous
    np.testing.assert_allclose(np.asarray(r.surface_mass_flux * latent_heat_vaporization(sst)),
                               np.asarray(r.lhflx), rtol=1e-12)
    # ...and NOT the constant: a consumer dividing by L_v would lose ~3 % of the water.
    assert float(jnp.max(jnp.abs(r.surface_mass_flux * constants.L_v / r.lhflx - 1.0))) > 0.02


@pytest.mark.parametrize("T_epi, frozen", [(constants.T_freeze + 12.0, 0.0),
                                           (constants.T_freeze - 8.0, 1.0)])
def test_lake_tile_charges_the_phase_at_its_temperature(T_epi, frozen):
    """Open lake evaporates at L_v(T); frozen lake sublimates at L_s(T); the
    published water flux inverts exactly the latent heat that was charged."""
    from legoesm.core.field import Field
    from legoesm.coupler.lake.two_layer_lake import LakeConfig, LakeState, step_lake
    state = LakeState(T_epi=Field(jnp.full(SHAPE, T_epi), name="T_epi", dims=("y", "x"), units="K"),
                      T_hypo=Field(jnp.full(SHAPE, T_epi - 4.0), name="T_hypo", dims=("y", "x"), units="K"))
    _, r = step_lake(state, _forcing(T_lowest=T_epi - 2.0, q_lowest=0.002), LakeConfig(),
                     U_min=1.0, dt=600.0)
    L = surface_latent_heat(jnp.full(SHAPE, T_epi), frozen)
    assert float(jnp.min(jnp.abs(r.lhflx))) > 1.0
    np.testing.assert_allclose(np.asarray(r.surface_mass_flux * L), np.asarray(r.lhflx), rtol=1e-12)
    want = latent_heat_sublimation if frozen else latent_heat_vaporization
    np.testing.assert_allclose(np.asarray(L), np.asarray(want(jnp.full(SHAPE, T_epi))), rtol=1e-14)


def test_kernel_moisture_bc_is_the_prescribed_water_or_the_exact_inverse():
    """The kernels' moisture BC: the coupler's water when folded in, else the
    inverse of the SAME L_v(T_sfc) the bulk law charged; and the heat BC gains
    exactly what closes the column's energy intake to shflx + lhflx."""
    T_sfc = jnp.array([constants.T_freeze + 28.0, constants.T_freeze - 5.0])
    E = jnp.array([4.0e-5, 5.0e-6])
    lhflx = E * latent_heat_vaporization(T_sfc)          # what a bulk law charges
    cfg = SurfaceLayerConfig()
    np.testing.assert_allclose(np.asarray(surface_moisture_flux(cfg, lhflx, T_sfc)), np.asarray(E), rtol=1e-14)
    cfg_w = cfg._replace(prescribed_evap_kg_m2_s=2.0 * E)
    np.testing.assert_allclose(np.asarray(surface_moisture_flux(cfg_w, lhflx, T_sfc)), np.asarray(2.0 * E), rtol=1e-14)
    # Energy closure: heat BC + reference latent credit == physical shflx + lhflx.
    shflx = jnp.array([20.0, -5.0])
    heat_bc = shflx + latent_enthalpy_correction(lhflx, E)
    np.testing.assert_allclose(np.asarray(heat_bc + constants.L_v * E), np.asarray(shflx + lhflx), rtol=1e-13)
    # ...and the correction is exactly zero when the surface charged the constant.
    assert float(jnp.max(jnp.abs(latent_enthalpy_correction(constants.L_v * E, E)))) == 0.0


def test_bulk_charge_and_kernel_inverse_round_trip_exactly():
    """The atmosphere's OWN bulk law (compute_surface_fluxes) charges L_v(T_sfc)
    and the kernel's fallback inverse recovers the water it moved.  The water
    reference is INDEPENDENT of the temperature-dependent branch: the same
    constant-coefficient law evaluated with an explicit constant L, divided by
    that constant -- so a charge reverted to the constant fails here (the
    inverse would then return E * L_v / L_v(T), 2 % off at 28 degC)."""
    from legoesm.atmosphere.physics.turbulence.surface_layer import compute_surface_fluxes
    from legoesm.core.bulk_flux import simple_bulk_fluxes
    n = 4
    T_sfc = jnp.array([301.0, 295.0, 285.0, 271.0])
    u, v = jnp.full((n,), 5.0), jnp.zeros((n,))
    T_air, q_v, q_sfc, rho = T_sfc - 1.5, jnp.full((n,), 0.008), jnp.full((n,), 0.02), jnp.full((n,), 1.15)
    for conv in ("legoesm", "aerobulk"):
        cfg = SurfaceLayerConfig(bulk_scheme="constant", thermo_convention=conv)
        _, _, _, lhflx, _ = compute_surface_fluxes(u, v, T_air, q_v, T_sfc, q_sfc, rho, cfg)
        assert float(jnp.min(jnp.abs(lhflx))) > 1.0
        E = surface_moisture_flux(cfg, lhflx, T_sfc)
        # Independent water: the constant-coefficient law with an EXPLICIT constant L.
        wind = jnp.sqrt(u ** 2 + v ** 2 + 1e-4)
        _, _, _, lh_const = simple_bulk_fluxes(u, v, T_air, q_v, T_sfc, q_sfc, rho, wind,
                                               cfg.Cd_neutral, cfg.Ch_neutral, L_latent=constants.L_v)
        E_ref = lh_const / constants.L_v
        np.testing.assert_allclose(np.asarray(E), np.asarray(E_ref), rtol=1e-12)
        # ...and the charge itself is L_v(T_sfc) * E_ref, not L_v * E_ref.
        np.testing.assert_allclose(np.asarray(lhflx), np.asarray(E_ref * latent_heat_vaporization(T_sfc)), rtol=1e-12)
        assert float(jnp.abs(lhflx[0] / (constants.L_v * E_ref[0]) - 1.0)) > 0.02

    # The iterative MOST/COARE law too: its explicit-L evaluation is the
    # independent water reference (compute_most_fluxes(L_latent=...) wins).
    from legoesm.core.bulk_flux import compute_most_fluxes
    for conv in ("legoesm", "aerobulk"):
        cfg = SurfaceLayerConfig(bulk_scheme="coare3", z0=1e-4, z_ref=10.0, bulk_n_iter=5,
                                 thermo_convention=conv)
        _, _, _, lhflx, _ = compute_surface_fluxes(u, v, T_air, q_v, T_sfc, q_sfc, rho, cfg)
        E = surface_moisture_flux(cfg, lhflx, T_sfc)
        lh_const = compute_most_fluxes(
            u, v, T_air, q_v, T_sfc, q_sfc, rho, z_ref=cfg.z_ref, z0_init=cfg.z0,
            scheme="coare3", n_iter=cfg.bulk_n_iter, thermo_convention=conv,
            L_latent=constants.L_v)[3]
        E_ref = lh_const / constants.L_v
        np.testing.assert_allclose(np.asarray(E), np.asarray(E_ref), rtol=1e-10)
        np.testing.assert_allclose(np.asarray(lhflx), np.asarray(E_ref * latent_heat_vaporization(T_sfc)), rtol=1e-10)


def test_coupled_hook_hands_the_tiles_water_flux():
    """The coupled driver hands back (shflx, physical lhflx, mass flux, stress),
    the segment mean the segment hook accumulates, and refuses a response
    without the water flux (F38 moved both into _segment_hook)."""
    import inspect
    from legoesm.driver import coupled_esm_driver as m
    src = inspect.getsource(m)
    hook = src[src.index("def _coupled_get_sfc_flux_override(day):"):]
    hook = hook[:hook.index("self._atm.get_sfc_flux_override = ")]
    seg = src[src.index("def _segment_hook("):src.index("def _log_coupled_diag(")]
    assert "return hb" in hook
    assert ("_m.shflx, _m.lhflx, _m.surface_mass_flux, _m.tau_x, _m.tau_y"
            in seg)
    assert "carries no " in seg and "surface_mass_flux;" in seg
    for body in (hook, seg):
        assert "* constants.L_v" not in body and "/ constants.L_v" not in body


def test_cesm_ocean_law_water_inverts_with_the_constant_it_charges():
    """The CESM shr_flux_atmOcn port (``large_yeager_cesm``) charges its
    oracle's CONSTANT L_v (compute_sam_oceflx_fluxes), so the atmosphere's
    water from it -- single-surface kernel BC and the mosaic blend -- is
    lhflx / L_v, not lhflx / L_v(T_sfc) (2.7 % more water at 301 K)."""
    from legoesm.atmosphere.physics.turbulence.surface_layer import (
        SurfaceTileSpec, compute_surface_fluxes, compute_tiled_surface_fluxes)
    n = 3
    T_sfc = jnp.array([301.0, 295.0, 285.0])
    u, v = jnp.full((n,), 6.0), jnp.full((n,), 1.0)
    T_air, q_v, q_sfc, rho = T_sfc - 1.5, jnp.full((n,), 0.008), jnp.full((n,), 0.02), jnp.full((n,), 1.15)
    cfg = SurfaceLayerConfig(bulk_scheme="large_yeager_cesm", z_ref=10.0)
    _, _, _, lhflx, _ = compute_surface_fluxes(u, v, T_air, q_v, T_sfc, q_sfc, rho, cfg,
                                               t_bot=T_air)
    assert float(jnp.min(jnp.abs(lhflx))) > 1.0
    E_ref = lhflx / constants.L_v
    np.testing.assert_allclose(np.asarray(surface_moisture_flux(cfg, lhflx, T_sfc)),
                               np.asarray(E_ref), rtol=1e-12)
    # Non-vacuous: the Kirchhoff inverse is a different number here.
    assert float(jnp.abs(lhflx[0] / latent_heat_vaporization(T_sfc[0]) / E_ref[0] - 1.0)) > 0.02
    # Mosaic: a pure-ocean CESM tile's water is its lhflx / L_v too.
    one, zero = jnp.ones(n), jnp.zeros(n)
    tiles = SurfaceTileSpec(frac_ocean=one, frac_ice=zero, frac_land=zero,
                            T_ocean=T_sfc, T_ice=T_sfc, T_land=T_sfc,
                            q_sfc_ocean=q_sfc, q_sfc_ice=q_sfc, q_sfc_land=q_sfc)
    other = SurfaceLayerConfig(bulk_scheme="constant")
    (_, _, _, lh_t, _), water = compute_tiled_surface_fluxes(
        u, v, T_air, q_v, rho, tiles, cfg, other, other, return_water=True)
    np.testing.assert_allclose(np.asarray(water), np.asarray(lh_t / constants.L_v), rtol=1e-12)


# --- water that leaves snow or ice -------------------------------------------------------


def test_the_heat_of_fusion_stays_with_the_ice():
    """The atmosphere counts snow at -L_f per kilogram, so does the store it falls on, and the
    store that sublimates pays L_s: of that the air takes up L_v alone.  Frost is the mirror.
    With CAM6's constant latent heats nothing is added to the sensible heat at all."""
    evap = jnp.asarray([3.0e-5, -2.0e-5, 1.0e-5])
    frozen = jnp.asarray([3.0e-5, -2.0e-5, 0.4e-5])
    cfg = SurfaceLayerConfig(prescribed_frozen_evap_kg_m2_s=frozen)
    lhflx = constants.L_v * (evap - frozen) + constants.L_s * frozen
    np.testing.assert_allclose(latent_enthalpy_correction(lhflx, evap, cfg), 0.0, atol=1e-10)
    np.testing.assert_allclose(latent_enthalpy_correction(lhflx, evap),          # not told
                               constants.L_f * frozen, rtol=1e-9)
    # one closed system: the ice store loses `frozen` counted at -L_f and pays lhflx
    T = 255.0
    paid = latent_heat_sublimation(T) * frozen
    store = -paid + constants.L_f * frozen
    air = constants.L_v * frozen + latent_enthalpy_correction(paid, frozen, cfg)
    np.testing.assert_allclose(store + air, 0.0, atol=1e-10)


@pytest.mark.parametrize("key", ["evap_land_frozen", "evap_frozen_hb"])
@pytest.mark.parametrize("scheme", ["louis", "clubb_lite", "clubb"])
def test_the_column_is_not_warmed_by_the_fusion_heat_of_sublimated_ice(scheme, key, monkeypatch):
    """MPAS lane: the part of the land's (or the coupler's) water that left ice lowers the
    column's heat by L_f per kilogram; no reported flux and no vapour moves."""
    from legoesm.atmosphere.physics.turbulence import config as tcfg
    from tests.unit.test_column_lane_handback import _hb_keys, _mpas_case, _turb
    from tests.unit.test_coupled_water_heat import _column_heat
    real = tcfg.TurbulenceConfig
    monkeypatch.setattr(tcfg, "TurbulenceConfig", lambda **kw: real(**{**kw, "scheme": scheme}))
    case = _mpas_case()
    _, sigma, state, ncol = case
    sst, full = jnp.full((ncol,), 301.0), lambda x: jnp.full((ncol,), x)  # noqa: E731
    f_land = np.linspace(0.0, 1.0, ncol)
    base = {"T_sfc": sst, "T_sfc_ocean": sst, "shflx_land": full(40.0), "lhflx_land": full(60.0),
            "evap_land": full(2.0 ** -15)}
    share = f_land
    if key == "evap_frozen_hb":
        base.update(_hb_keys(ncol, jnp.asarray(0.6 * (1.0 - f_land))))
        share = 1.0
    frozen = jnp.linspace(-1.0e-5, 3.0e-5, ncol)
    a, b = _turb(f_land, base, case), _turb(f_land, {**base, key: frozen}, case)
    gain = _column_heat(b, sigma, state.p_s.data) - _column_heat(a, sigma, state.p_s.data)
    np.testing.assert_allclose(gain, -constants.L_f * share * np.asarray(frozen), atol=1e-8,
                               rtol=1e-5 if scheme == "clubb_lite" else 1e-8)
    for name in ("shflx_sfc", "lhflx_sfc", "evap_sfc"):
        np.testing.assert_allclose(getattr(b, name).data, getattr(a, name).data, rtol=1e-12,
                                   err_msg=name)
    # told on, for the energy budget of the run
    assert a.evap_frozen_sfc is None
    np.testing.assert_allclose(b.evap_frozen_sfc.data, share * np.asarray(frozen), rtol=1e-12)


@pytest.mark.parametrize("surface", ["cice", "ice_most", "tiled", "prescribed_land"])
@pytest.mark.parametrize("q_air", [2.0e-4, 2.5e-3])
def test_each_frozen_surface_tells_its_water(surface, q_air, monkeypatch):
    """The ice laws that charge L_s and the prescribed land below freezing report their water as
    ice's, in both directions; the tiled ice law charges L_v and reports none."""
    from legoesm.atmosphere.physics.turbulence import integration as ti
    from legoesm.atmosphere.physics.turbulence import louis
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.thermo import prescribed_land_frozen_fraction, prescribed_land_latent_heat
    from tests.unit.test_column_lane_handback import _mpas_case
    mesh, sigma, state, ncol = _mpas_case()
    state = state._replace(T=state.T.replace(data=jnp.full_like(state.T.data, 258.0)),
                           tracers={"q_v": state.T.replace(data=jnp.full_like(state.T.data, q_air))})
    told = []
    real = louis.latent_enthalpy_correction

    def spy(lhflx, evap, config=None):
        told.append((evap, config.prescribed_frozen_evap_kg_m2_s))
        return real(lhflx, evap, config)
    monkeypatch.setattr(louis, "latent_enthalpy_correction", spy)
    law = surface if surface != "prescribed_land" else "ocean"
    tc = ti.materialize_sub_config(TurbulenceConfig(scheme="louis"))
    tc = tc._replace(louis=tc.louis._replace(surface=tc.louis.surface._replace(sea_ice_tile_law=law)))
    f_land, cover = jnp.linspace(0.0, 0.8, ncol), jnp.linspace(0.9, 0.1, ncol)
    full = lambda x: jnp.full((ncol,), x)  # noqa: E731
    if surface == "prescribed_land":
        forcing = {"T_sfc": full(256.0), "T_sfc_land": full(256.0), "T_sfc_nonland": full(272.0),
                   "prescribed_land_z0_m": jnp.asarray(0.1),
                   "prescribed_land_phase_width_K": jnp.asarray(1.0)}
    else:
        z = jnp.zeros(ncol)
        forcing = {"T_sfc": full(256.0), "T_sfc_ocean": full(262.0), "sea_ice_frac": cover,
                   "T_sfc_ice": full(255.0), "T_sfc_water": full(271.5),
                   "shflx_land": z, "lhflx_land": z, "evap_land": z}
    fn = ti.make_turbulence_physics(tc, model_type="mpas", dt=600.0, f_land=f_land)
    out = fn(state, mesh, sigma, forcing=forcing)
    out = out[0] if isinstance(out, tuple) else out
    (_, frozen), = told
    if surface == "tiled":
        assert frozen is None
        return
    if surface == "prescribed_land":
        T = full(256.0)
        want = f_land * prescribed_land_frozen_fraction(T) * out.lhflx_land.data / prescribed_land_latent_heat(T)
        assert float(prescribed_land_frozen_fraction(T).min()) > 0.99
    else:
        L = constants.L_s if surface == "cice" else latent_heat_sublimation(255.0)
        want = (1.0 - f_land) * cover * out.lhflx_ice.data / L
    np.testing.assert_allclose(frozen, want, rtol=1e-12)
    assert np.all(np.sign(np.asarray(want)[1:-1]) == (1.0 if q_air < 1.0e-3 else -1.0))

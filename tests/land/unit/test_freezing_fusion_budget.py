"""#2973: freezing-point fusion wiring and the actual land energy stores.

Fusion at freezing is numerically identical to the old constant.  The budget
alone therefore cannot distinguish a reversion: the real-helper spy also
requires each migrated site to use the canonical family at freezing.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land import multilayer_land as ml, slab_land as slab, snow_budget
from legoesm.land.soil_grid import make_soil_grid
from legoesm.land.soil_thermal import compute_heat_capacity
from legoesm.land.surface_scheme import SimpleSEBConfig
from legoesm.thermo import latent_heat_fusion
from tests.land.unit.test_slab_two_layer import _cfg, _closure_state, _lp
from tests.land.unit._slab_two_layer_cases import DT, diurnal_forcing
from tests.land.unit.test_snow_latent_charged_heat import _forcing


pytestmark = pytest.mark.usefixtures("float64")


@pytest.fixture
def fusion_calls(monkeypatch):
    calls = []

    def spy(T):
        # A scalar, state-independent freezing reference must be used even
        # when the soil is warmer or the melt trigger is configured otherwise.
        assert T == constants.T_freeze
        calls.append(T)
        return latent_heat_fusion(T)

    def install(module):
        monkeypatch.setattr(module, "latent_heat_fusion", spy, raising=False)
        return calls

    return install


@pytest.mark.parametrize("scheme", ["simple_seb", "canopy"])
def test_slab_melt_closes_energy_with_freezing_helper(scheme, fusion_calls, capsys, monkeypatch):
    """Reuse the two-layer column ledger, including the canopy Robin return."""
    calls = fusion_calls(slab)
    cfg, s0 = _cfg(scheme), _closure_state(3)
    _, forc = diurnal_forcing(12, 3)
    def step(forcing):
        return slab.step_land_with_diagnostics(
            s0, forcing, cfg, 1.0, DT, lat=jnp.zeros(3), doy=180.0,
            land_params=_lp(scheme, 3))

    result = step(forc)
    s1, resp, _, so = result
    dT = s1.T_soil.data - s0.T_soil.data
    stored = cfg.C_soil * (cfg.d_top * dT + (cfg.d_soil - cfg.d_top)
                          * (s1.T_soil_low.data - s0.T_soil_low.data))
    sublim = jnp.where(s0.snow_depth.data > 1e-6, resp.surface_mass_flux, 0.0) * DT
    melt = s0.snow_depth.data + forc.precip_snow * DT - s1.snow_depth.data - sublim
    # SH is positive up: the implicit surface correction returns heat to air.
    incoming = DT * (so.G_soil + so.lhflx - resp.lhflx - (resp.shflx - so.shflx))
    residual = incoming - latent_heat_fusion(constants.T_freeze) * melt - stored
    # Subtracting O(300 K) temperatures limits the storage resolution.
    roundoff = 64 * np.finfo(float).eps * cfg.C_soil * cfg.d_soil * 300.0
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=roundoff)
    assert float(melt[2]) > 0.0
    # Planted accounting violation: omit the nonzero fusion payment. The same
    # roundoff gate must reject this ledger, without perturbing thermodynamics.
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(incoming - stored, 0.0, rtol=0, atol=roundoff)
    def temperature(sw):
        return jnp.sum(step(forc._replace(sw_down=jnp.full(3, sw)))[0].T_soil.data)

    g = jax.grad(temperature)(forc.sw_down[0])
    assert np.isfinite(g) and float(g) != 0.0
    with capsys.disabled():
        print(f"FUSION slab {scheme}: melt_Wm2={float(melt[2])*constants.L_f/DT:.12g} "
              f"dT_K={float(dT[2]):.12g} residual_Wm2={float(residual[2])/DT:.12g} "
              f"grad={float(g):.12g}")
    assert calls, "slab melt sink bypassed latent_heat_fusion"
    # Evaluate the old constant expression without loading an old git revision.
    with monkeypatch.context() as legacy:
        legacy.setattr(slab, "latent_heat_fusion", lambda T: constants.L_f)
        for actual, old in zip(jax.tree.leaves(result), jax.tree.leaves(step(forc)), strict=True):
            np.testing.assert_array_equal(actual, old)


def test_multilayer_melt_closes_energy_with_freezing_helper(fusion_calls, capsys, monkeypatch):
    calls = fusion_calls(ml)
    cfg = ml.MultiLayerLandConfig(surface_scheme=SimpleSEBConfig(), snow_scheme="bulk")
    s0 = ml.init_multilayer_land_state(
        1, cfg, T_init=constants.T_freeze, dtype=jnp.float64)
    s0 = s0._replace(snow_depth=jnp.full(1, 0.1))
    forc = _forcing(1, T_air=constants.T_freeze + 3.0, q=0.002)
    forc = forc._replace(sw_down=jnp.full(1, 300.0), lw_down=jnp.full(1, 300.0))
    dt = 1800.0

    def step(sw):
        return ml.step_multilayer_land_with_diagnostics(
            s0, forc._replace(sw_down=jnp.full(1, sw)), cfg, 1.0, dt, lat=jnp.zeros(1))

    result = step(300.0)
    s1, resp, _, so = result
    grid = make_soil_grid(cfg.soil_grid)
    Cg = compute_heat_capacity(s1.theta_soil, cfg.hydraulics, cfg.thermal) * grid.dz
    C0 = compute_heat_capacity(s0.theta_soil, cfg.hydraulics, cfg.thermal) * grid.dz
    stored = jnp.sum(Cg * (s1.T_soil - constants.T_freeze)
                     - C0 * (s0.T_soil - constants.T_freeze), axis=-1)
    melt = s0.snow_depth - s1.snow_depth - resp.surface_mass_flux * dt
    incoming = dt * (so.G_soil + so.lhflx - resp.lhflx
                     - (resp.shflx - so.shflx) + cfg.thermal.Q_geothermal)
    residual = incoming - latent_heat_fusion(constants.T_freeze) * melt - stored
    roundoff = 64 * np.finfo(float).eps * float(jnp.sum(Cg)) * 300.0
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=roundoff)
    assert float(melt[0]) > 0.0
    with pytest.raises(AssertionError):  # planted missing fusion payment
        np.testing.assert_allclose(incoming - stored, 0.0, rtol=0, atol=roundoff)
    # Mass-limited pack: sunlight perturbations leave the temperature trigger
    # fixed. Differentiate the real soil solve, including this melt sink.
    g = jax.grad(lambda sw: jnp.sum(step(sw)[0].T_soil))(300.0)
    assert np.isfinite(g) and float(g) != 0.0
    with capsys.disabled():
        print(f"FUSION multilayer: melt_Wm2={float(melt[0])*constants.L_f/dt:.12g} "
              f"dT_K={float(s1.T_soil[0,0]-s0.T_soil[0,0]):.12g} "
              f"residual_Wm2={float(residual[0])/dt:.12g} grad={float(g):.12g}")
    # Existing bulk hydrology has no sensible-heat advection partner
    # (soil_thermal.moisture_fusion_heat_source documents this).  At Tf its
    # capacity-change energy is zero.  Quantify the warm-column residual too;
    # do not confuse C(theta_new)*dT with a full storage change there.
    warm = s0._replace(T_soil=s0.T_soil + 1.0)
    w1, wr, _, ws = ml.step_multilayer_land_with_diagnostics(
        warm, forc, cfg, 1.0, dt, lat=jnp.zeros(1))
    Cw = compute_heat_capacity(w1.theta_soil, cfg.hydraulics, cfg.thermal) * grid.dz
    warm_stored = jnp.sum(Cw * (w1.T_soil - constants.T_freeze)
                         - C0 * (warm.T_soil - constants.T_freeze), axis=-1)
    warm_melt = warm.snow_depth - w1.snow_depth - wr.surface_mass_flux * dt
    warm_in = dt * (ws.G_soil + ws.lhflx - wr.lhflx
                    - (wr.shflx - ws.shflx) + cfg.thermal.Q_geothermal)
    warm_residual = warm_in - constants.L_f * warm_melt - warm_stored
    assert np.all(np.isfinite(warm_residual))
    with capsys.disabled():
        print(f"RETAINED warm bulk hydrology: full_residual_Wm2={float(warm_residual[0])/dt:.12g} "
              f"capacity_shift_Wm2={float(jnp.sum((Cw-C0)*(warm.T_soil-constants.T_freeze)))/dt:.12g}")
    assert calls, "multilayer melt sink bypassed latent_heat_fusion"
    with monkeypatch.context() as legacy:
        legacy.setattr(ml, "latent_heat_fusion", lambda T: constants.L_f)
        for actual, old in zip(jax.tree.leaves(result), jax.tree.leaves(step(300.0)), strict=True):
            np.testing.assert_array_equal(actual, old)


def test_snow_energy_allocator_uses_freezing_helper(fusion_calls, capsys):
    calls = fusion_calls(snow_budget)
    dt, Q = 1800.0, jnp.asarray([100.0, 100.0])
    snow = jnp.asarray([10.0, 0.1])  # energy-limited and mass-limited

    def melt(q):
        return snow_budget.update_snow(
            snow, jnp.zeros(2), jnp.full(2, constants.T_freeze + 1.0),
            jnp.zeros(2), dt, Q_net=q, snow_age_activation_K=0.0)[2]

    melted = melt(Q)
    # Independent end condition: enough snow consumes all incoming energy;
    # exhausting the thin pack leaves the heat beyond its known fusion cost.
    remaining = jnp.maximum(Q * dt - snow * constants.L_f, 0.0)
    np.testing.assert_allclose(Q * dt - remaining - constants.L_f * melted,
                               0.0, rtol=0, atol=1e-10)
    with pytest.raises(AssertionError):  # planted missing fusion storage
        np.testing.assert_allclose(Q * dt - remaining, 0.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(melted, jnp.minimum(snow, Q * dt / constants.L_f),
                               rtol=0, atol=0)
    g = jax.grad(lambda q: jnp.sum(melt(q)))(Q)
    assert np.all(np.isfinite(g)) and float(g[0]) > 0.0
    with capsys.disabled():
        print(f"FUSION allocator: helper={latent_heat_fusion(constants.T_freeze)} "
              f"constant={constants.L_f} "
              f"relative_diff={latent_heat_fusion(constants.T_freeze)/constants.L_f-1} "
              f"melt_Wm2={melted*constants.L_f/dt} "
              f"remaining_Wm2={remaining/dt} grad={g}")
    _report_retained_sites(capsys)
    assert calls, "snow melt allocator bypassed latent_heat_fusion"


def _report_retained_sites(capsys):
    """Measure the two retained debts through their actual functions.

    Diagnostic only: a precipitation-enthalpy repair is outside these four
    identity migrations.  No assertion blesses the existing non-closure.
    """
    from types import SimpleNamespace
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.forcing.jra55_do import jra55_to_freshwater
    from legoesm.thermo import latent_heat_vaporization, saturation_mixing_ratio

    dt, ps = 1800.0, jnp.asarray([1e5])
    lay = create_sigma_coordinate(1, dtype=jnp.float64)
    T = jnp.full((1, 1), 300.0)
    q = saturation_mixing_ratio(T, lay.pressure_at_full(ps)) + 1e-4
    raw = {"q_v": q, "q_c": jnp.zeros_like(q), "q_r": jnp.zeros_like(q)}
    out = {}
    driver = SimpleNamespace(
        sigma=lay, state=SimpleNamespace(p_s=SimpleNamespace(data=ps)),
        config=SimpleNamespace(energy_consistent_moisture_clip=False),
        grid=None, _qv_smooth_coeff=0.0, _water_mass_names=lambda: tuple(raw),
        _per_step_moist=lambda: raw,
        _set_per_step_moist=lambda moist, p: out.update(moist, p_s=p))
    physics = SimpleNamespace(**{f"d{k}_dt": jnp.zeros_like(v) for k, v in raw.items()})

    def update(t):
        return ModelDriver._per_step_moisture_update(
            driver, physics, t, dt, lay.dsigma, sat_adjust=True,
            hyperdiffusion_3d=lambda q, grid, coeff: jnp.zeros_like(q))

    T1, rain = update(T)
    # Atmospheric reference energy (no winds, no surface geopotential).
    before = jnp.sum(lay.layer_thickness_dp(ps) / constants.g
                     * (constants.c_pd * T + constants.L_v * q))
    after = jnp.sum(lay.layer_thickness_dp(out["p_s"]) / constants.g
                    * (constants.c_pd * T1 + constants.L_v * out["q_v"]))
    L = latent_heat_vaporization(T)
    gap_K = (L - constants.L_v) * 1e-4 / constants.c_pd
    gradient = jax.grad(lambda t: jnp.sum(update(jnp.full((1, 1), t))[0]))(300.0)
    # This converter reads only these three slice fields; no disk/cache fixture
    # or its optional xarray/zarr import-skips are needed for a heat inverse.
    slc = SimpleNamespace(prra=jnp.zeros((1, 1)), prsn=jnp.zeros((1, 1)),
                          friver=jnp.zeros((1, 1)))
    fw = jra55_to_freshwater(slc, jnp.full((1, 1), 100.0))
    forcing_gap = 100.0 - L * fw.evap
    eg = jax.grad(lambda heat: jnp.sum(jra55_to_freshwater(
        slc, jnp.full((1, 1), heat)).evap))(100.0)
    assert np.isfinite(gradient) and np.isfinite(eg)
    with capsys.disabled():
        print(f"RETAINED driver: T=300 helper={float(L[0,0]):.12g} "
              f"relative_diff={float(L[0,0]/constants.L_v-1):.12g} "
              f"dT_K={float(T1[0,0]-T[0,0]):.12g} "
              f"helper_only_gap_K={float(gap_K[0,0]):.12g} "
              f"helper_only_gap_Wm2={float(jnp.sum(gap_K*constants.c_pd*lay.layer_thickness_dp(ps)))/constants.g/dt:.12g} "
              f"unrouted_reference_loss_Wm2={float(before-after)/dt:.12g} "
              f"rain_kgm2s={float(rain[0]):.12g} grad={float(gradient):.12g}")
        print(f"RETAINED JRA: heat_Wm2=100 T_assumed_only_for_comparison=300 "
              f"evap_kgm2s={float(fw.evap[0,0]):.12g} "
              f"helper_only_gap_Wm2={float(forcing_gap[0,0]):.12g} grad={float(eg):.12g}")

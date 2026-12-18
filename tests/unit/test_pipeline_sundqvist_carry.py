"""Issue #2781: the compiled-lane physics pipeline threads Sundqvist's
Zhao-Carr gscond previous-step carry (zc_T_prev, zc_q_v_prev, zc_p_s_prev).

Before the fix the pipeline never passed the carry, so every lat-lon / cube
compiled run with microphysics='sundqvist' (the run_amip default) refused at
trace time.  These tests drive ``physics_step_no_rad`` / ``step_unified`` on a
lat-lon grid and the ``SegmentCarry`` seed helper.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants
from legoesm.driver.compiled_segments import (
    SegmentCarry, pack_carry, sundqvist_carry_seeds,
)
from legoesm.driver.config import ExperimentConfig, GridConfig
from legoesm.driver.physics_pipeline import build_physics_pipeline
from legoesm.grids.latlon import create_latlon_grid

NLEV = 6
DT = 600.0
_KEYS = ("zc_T_prev", "zc_q_v_prev", "zc_p_s_prev")


class _Sigma:
    sigma_full = jnp.linspace(0.1, 0.95, NLEV)
    sigma_half = jnp.linspace(0.05, 1.0, NLEV + 1)
    dsigma = jnp.diff(jnp.linspace(0.05, 1.0, NLEV + 1))

    def pressure_at_full(self, p_s):
        return p_s[..., None] * self.sigma_full

    def pressure_at_half(self, p_s):
        return p_s[..., None] * self.sigma_half

    def layer_thickness_dp(self, p_s):
        return p_s[..., None] * self.dsigma


@pytest.fixture(scope="module")
def pipe():
    grid = create_latlon_grid(4, 8)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=4, nlev=NLEV),
        radiation="none", convection="none", microphysics="sundqvist",
        diurnal_cycle=False)
    return build_physics_pipeline(grid, _Sigma(), cfg)


def _inputs(pipe):
    s2 = pipe.adapter.shape_2d
    s3 = (*s2, NLEV)
    rng = np.random.default_rng(0)
    Tprof = np.linspace(230.0, 295.0, NLEV)
    T = jnp.asarray(np.broadcast_to(Tprof, s3) + rng.normal(0, 0.5, s3))
    # near-saturated moist profile so gscond condenses
    qprof = np.linspace(2e-4, 1.6e-2, NLEV)
    q_v = jnp.asarray(np.broadcast_to(qprof, s3) * (1 + 0.05 * rng.normal(0, 1, s3)))
    z2, z3 = jnp.zeros(s2), jnp.zeros(s3)
    return dict(T=T, p_s=jnp.full(s2, 1.0e5), q_v=q_v,
                q_c=jnp.full(s3, 1e-5), q_r=z3,
                u=jnp.full(s3, 3.0), v=z3,
                sst=jnp.full(s2, 300.0), sic=z2, lat=jnp.zeros(s2),
                z2=z2, z3=z3)


def _step(pipe, f, prev):
    return pipe.physics_step_no_rad(
        f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
        f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
        f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"],
        sundqvist_prev=prev)


def _fresh(f):
    return {"zc_T_prev": jnp.zeros_like(f["T"]),
            "zc_q_v_prev": jnp.zeros_like(f["T"]),
            "zc_p_s_prev": jnp.zeros_like(f["p_s"])}


def test_pipeline_without_carry_refuses(pipe):
    f = _inputs(pipe)
    with pytest.raises(ValueError, match="previous step's carry"):
        _step(pipe, f, None)


def test_pipeline_returns_next_step_carry(pipe):
    """The carry rides PhysicsOutput in grid shape; zc_p_s_prev is this
    step's p_s (zhaocarr_gscond.f:513-522)."""
    f = _inputs(pipe)
    out = _step(pipe, f, _fresh(f))
    c = out.sundqvist_carry
    assert set(c) == set(_KEYS)
    assert c["zc_T_prev"].shape == f["T"].shape
    assert c["zc_q_v_prev"].shape == f["T"].shape
    np.testing.assert_array_equal(np.asarray(c["zc_p_s_prev"]),
                                  np.asarray(f["p_s"]))
    assert np.all(np.isfinite(np.asarray(c["zc_T_prev"])))


def test_carry_reaches_gscond(pipe, monkeypatch):
    """The scheme receives exactly the carry passed in (flattened to
    columns), and a non-fresh carry (other processes moistened the columns
    since the last call) changes the condensation."""
    f = _inputs(pipe)
    seen = {}
    real = pipe.micro_fn

    def spy(*a, **kw):
        seen.update(kw.get("prev_state") or {})
        return real(*a, **kw)

    monkeypatch.setattr(pipe, "micro_fn", spy)
    prev = {"zc_T_prev": f["T"] - 1.0, "zc_q_v_prev": 0.5 * f["q_v"],
            "zc_p_s_prev": f["p_s"]}
    moist = _step(pipe, f, prev)
    ncol = f["p_s"].size
    for k, v in prev.items():
        np.testing.assert_array_equal(
            np.asarray(seen[k]),
            np.asarray(v).reshape((ncol,) if k == "zc_p_s_prev" else (ncol, -1)))
    fresh = _step(pipe, f, _fresh(f))
    assert float(jnp.abs(moist.dT_dt - fresh.dT_dt).max()) > 0.0


def test_column_water_closes_with_carry(pipe):
    """RULE 0: column water change from the Sundqvist step equals surface
    evaporation minus surface precipitation, per column, to round-off (x64),
    for both a fresh and a non-fresh carry."""
    f = _inputs(pipe)
    dp_g = _Sigma().layer_thickness_dp(f["p_s"]) / constants.g
    for prev in (_fresh(f), {"zc_T_prev": f["T"] - 1.0,
                             "zc_q_v_prev": f["q_v"] * 0.98,
                             "zc_p_s_prev": f["p_s"]}):
        out = _step(pipe, f, prev)
        dq = sum(getattr(out, n) for n in (
            "dq_v_dt", "dq_c_dt", "dq_r_dt", "dq_i_dt", "dq_s_dt", "dq_g_dt"))
        d_store = jnp.sum(dq * dp_g, axis=-1)
        evap = out.evap_sfc if out.evap_sfc is not None else 0.0
        resid = d_store - (evap - out.precip)
        scale = float(jnp.abs(out.precip).max()) + float(jnp.abs(d_store).max())
        assert scale > 0.0
        assert float(jnp.abs(resid).max()) <= 1e-12 * scale, float(
            jnp.abs(resid).max())


def test_seeds_cold_restore_and_partial():
    q, ps = jnp.ones((2, 3, 4)), jnp.ones((2, 3))
    assert sundqvist_carry_seeds("kessler", q, ps) == {}
    s = sundqvist_carry_seeds("sundqvist", q, ps)
    assert s["zc_T_prev"].shape == q.shape and s["zc_p_s_prev"].shape == ps.shape
    assert not any(np.any(np.asarray(v)) for v in s.values())
    prev = (jnp.full(q.shape, 2.0), jnp.full(q.shape, 3.0), jnp.full(ps.shape, 4.0))
    r = sundqvist_carry_seeds("sundqvist", q, ps, prev=prev)
    assert all(r[k] is p for k, p in zip(_KEYS, prev))
    assert set(sundqvist_carry_seeds("sundqvist", q, ps,
                                     prev=(None, None, None))) == set(_KEYS)
    with pytest.raises(ValueError, match="only some of"):
        sundqvist_carry_seeds("sundqvist", q, ps, prev=(prev[0], None, None))


def test_segment_carry_holds_the_carry():
    assert set(_KEYS) <= set(SegmentCarry._fields)
    assert all(SegmentCarry._field_defaults[k] is None for k in _KEYS)
    import inspect
    assert set(_KEYS) <= set(inspect.signature(pack_carry).parameters)


def test_learned_rebuild_publishes_the_physical_carry():
    """The learned rain-survival rebuild rescales only precipitation
    evaporation, so it must publish the same gscond carry as the physical
    scheme (else the compiled lane's finalizer refuses)."""
    from legoesm.atmosphere.physics.microphysics.config import SundqvistConfig
    from legoesm.atmosphere.physics.microphysics.output import (
        make_zero_hydrometeors)
    from legoesm.atmosphere.physics.microphysics.sundqvist import (
        sundqvist_microphysics)
    from legoesm.atmosphere.physics.ml_parameterization import (
        apply_predicted_sundqvist_rain_survival_fraction)
    T = jnp.asarray([[250.0, 285.0]])
    q = jnp.asarray([[5e-4, 1.2e-2]])
    hyd = make_zero_hydrometeors(1, 2)._replace(q_c=jnp.full((1, 2), 2e-4))
    args = (T, q, hyd, jnp.asarray([[5e4, 9e4]]), jnp.asarray([[3e4, 7e4, 1e5]]),
            jnp.ones((1, 2)), jnp.full((1, 2), 1e3), 600.0, SundqvistConfig())
    prev = {"zc_T_prev": T - 0.5, "zc_q_v_prev": 0.9 * q,
            "zc_p_s_prev": jnp.asarray([1e5])}
    phys = sundqvist_microphysics(*args, cell_area=1e10, prev_state=prev)
    ml = apply_predicted_sundqvist_rain_survival_fraction(
        jnp.asarray([0.5]), T=T, q_v=q, hydrometeors=hyd,
        p_full=args[3], p_half=args[4], rho=args[5], dz=args[6], dt=600.0,
        config=SundqvistConfig(), carries_q_i=False, cell_area=1e10,
        prev_state=prev)
    assert set(ml.carry) == set(_KEYS)
    for k in _KEYS:
        np.testing.assert_array_equal(np.asarray(ml.carry[k]),
                                      np.asarray(phys.carry[k]))


# ---------------------------------------------------------------------------
# Cloud ice from WRF Tiedtke on the Sundqvist lane (#2781 follow-up)
# ---------------------------------------------------------------------------
NLEV_T = 30


def _tiedtke_setup(T_top=200.0):
    """Moist, conditionally unstable column (index -1 = surface) whose top is
    cold enough (200 K) for WRF Tiedtke to detrain ice in every column."""
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_latlon_grid(4, 8)
    sigma = create_sigma_coordinate(NLEV_T, sigma_top=0.02, dtype=jnp.float64)
    s2 = grid.grid_lat.shape
    s3 = (*s2, NLEV_T)
    rng = np.random.default_rng(0)
    Tprof = 300.0 - (300.0 - T_top) * np.linspace(0, 1, NLEV_T)[::-1]
    T = jnp.asarray(np.broadcast_to(Tprof, s3) + rng.normal(0, 0.3, s3))
    qprof = 18e-3 * np.exp(-3 * np.linspace(0, 1, NLEV_T)[::-1])
    q_v = jnp.asarray(np.broadcast_to(qprof, s3) * (1 + 0.05 * rng.normal(0, 1, s3)))
    z2, z3 = jnp.zeros(s2), jnp.zeros(s3)
    lev = jnp.arange(NLEV_T) >= NLEV_T - 4          # low-level convergence
    f = dict(T=T, p_s=jnp.full(s2, 1.0e5), q_v=q_v, q_c=z3, q_r=z3,
             u=z3, v=z3, sst=jnp.full(s2, 302.0), sic=z2,
             lat=jnp.asarray(grid.grid_lat), z2=z2, z3=z3,
             dqdyn=jnp.broadcast_to(jnp.where(lev, 3.0e-8, 0.0), s3),
             turb=z3, evap=jnp.full(s2, 3.0e-5))
    return grid, sigma, f


def _tiedtke_pipe(grid, sigma, convection, microphysics):
    # turbulence off: it mixes dry static energy, not c_pd T, and would hide
    # the enthalpy budget; surface exchange is overridden to zero below.
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=4, nlev=NLEV_T),
        radiation="none", convection=convection, microphysics=microphysics,
        turbulence="none", diurnal_cycle=False)
    return build_physics_pipeline(grid, sigma, cfg)


def _tiedtke_step(pipe, f, q_i, q_c=None):
    z2 = f["z2"]
    s3 = f["T"].shape
    prev = {"zc_T_prev": jnp.zeros(s3), "zc_q_v_prev": jnp.zeros(s3),
            "zc_p_s_prev": jnp.zeros(z2.shape)}
    return pipe.physics_step_no_rad(
        f["T"], f["p_s"], f["q_v"], f["q_c"] if q_c is None else q_c, f["q_r"],
        None, f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
        f["z3"], z2, z2, z2, z2, z2, q_i=q_i,
        dq_v_dt_dyn=f["dqdyn"], turb_dq_v_prev=f["turb"], evap_sfc_prev=f["evap"],
        # no surface exchange: the column is closed but for precipitation
        sfc_shflx_override=z2, sfc_lhflx_override=z2, sfc_evap_override=z2,
        sfc_taux_override=z2, sfc_tauy_override=z2, sundqvist_prev=prev)


def _budgets(out, f, sigma):
    """Per-column water residual int(dq_all) dp/g + precip [kg/m2/s], its
    scale int|dq_v| dp/g, and the frozen moist enthalpy tendency
    int(c_pd dT + L_v dq_v - L_f dq_frozen) dp/g [W/m2] with its scale."""
    dp_g = sigma.layer_thickness_dp(f["p_s"]) / constants.g
    dW = jnp.sum((out.dq_v_dt + out.dq_c_dt + out.dq_r_dt + out.dq_i_dt
                  + out.dq_s_dt + out.dq_g_dt) * dp_g, axis=-1)
    dH = jnp.sum((constants.c_pd * out.dT_dt + constants.L_v * out.dq_v_dt
                  - constants.L_f * (out.dq_i_dt + out.dq_s_dt + out.dq_g_dt))
                 * dp_g, axis=-1)
    return (dW + out.precip, jnp.sum(jnp.abs(out.dq_v_dt) * dp_g, axis=-1),
            dH, jnp.sum(jnp.abs(constants.c_pd * out.dT_dt) * dp_g, axis=-1))


def test_registry_carries_ice_for_sundqvist_with_tiedtke():
    """Tiedtke detrains cloud ice, so the pair carries q_i in slot [3]."""
    from legoesm.driver.physics_pipeline import moisture_registry_for
    warm = moisture_registry_for("sundqvist").names
    assert "q_i" not in warm
    pair = moisture_registry_for("sundqvist", convection="tiedtke").names
    assert tuple(pair) == (*warm, "q_i")
    for other in ("kain_fritsch", "sbm", None):
        assert moisture_registry_for("sundqvist", convection=other).names == warm
    assert (moisture_registry_for("kessler", convection="tiedtke").names
            == moisture_registry_for("kessler").names)


@pytest.mark.parametrize("T_top", [200.0, 240.0])
def test_tiedtke_with_sundqvist_closes_water_and_fusion_enthalpy(T_top):
    """RULE 0, x64: the B17 release condition (#2850, #2911).  Deep convection
    (200 K top) detrains ice and tests the fusion heat; weak convection (240 K)
    tests water where the surface rain is clipped.  Before #2935 the worst
    columns were off by 283 W/m2 and 4.6e-5 kg/m2/s."""
    grid, sigma, f = _tiedtke_setup(T_top)
    pair = _tiedtke_pipe(grid, sigma, "tiedtke", "sundqvist")
    alone = _tiedtke_pipe(grid, sigma, "none", "sundqvist")
    out = _tiedtke_step(pair, f, f["z3"])
    if T_top == 200.0:
        assert float(jnp.max(out.dq_i_dt)) > 0.0
    # Sundqvist alone is dry here, so the rain (and ice) is Tiedtke's.
    assert float(jnp.max(_tiedtke_step(alone, f, f["z3"]).precip)) == 0.0
    assert float(jnp.max(out.precip)) > 0.0
    rw, scale, dH, h_scale = _budgets(out, f, sigma)
    assert float(jnp.max(jnp.abs(rw)) / jnp.max(scale)) <= 1e-12
    assert float(jnp.max(jnp.abs(dH)) / jnp.max(h_scale)) <= 1e-12

    # With carried condensate Sundqvist alone leaves up to 1.8e-3 W/m2 at cold
    # tops; convection must add nothing to it.
    cold = (f["T"] < constants.T_freeze).astype(f["T"].dtype)
    q_i, q_c = 2e-5 * cold, 2e-5 * (1 - cold)
    rw_p, _, dH_p, h_scale = _budgets(_tiedtke_step(pair, f, q_i, q_c=q_c), f, sigma)
    _, _, dH_s, _ = _budgets(_tiedtke_step(alone, f, q_i, q_c=q_c), f, sigma)
    assert float(jnp.max(jnp.abs(rw_p)) / jnp.max(scale)) <= 1e-12
    assert float(jnp.max(jnp.abs(dH_p - dH_s)) / jnp.max(h_scale)) <= 1e-12


def test_driver_carries_ice_for_sundqvist_with_tiedtke(tmp_path):
    """The production driver passes its convection scheme to the registry."""
    from legoesm.driver.model_driver import ModelDriver
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=4, nlev=NLEV_T),
        radiation="none", convection="tiedtke", microphysics="sundqvist",
        turbulence="none", diurnal_cycle=False)
    assert "q_i" in ModelDriver(cfg, output_dir=str(tmp_path)).tracer_registry.names


def test_sundqvist_carried_ice_closes_water_and_fusion_enthalpy():
    """RULE 0, x64: Sundqvist condensing / re-splitting carried ice (no
    convection, no surface exchange, no snow reaching the ground at this 240 K
    top) closes column water as the warm lane does, and conserves
    c_pd T + L_v q_v - L_f q_i, all to round-off."""
    grid, sigma, f = _tiedtke_setup(T_top=240.0)
    pipe = _tiedtke_pipe(grid, sigma, "none", "sundqvist")
    cold = (f["T"] < constants.T_freeze).astype(f["T"].dtype)
    out = _tiedtke_step(pipe, f, 2e-5 * cold, q_c=1e-5 * (1 - cold))
    warm = _tiedtke_step(pipe, f, None, q_c=1e-5 * (1 - cold) + 2e-5 * cold)
    assert float(jnp.max(jnp.abs(out.dq_i_dt))) > 0.0
    rw, scale, dH, h_scale = _budgets(out, f, sigma)
    rw_warm, _, _, _ = _budgets(warm, f, sigma)
    assert float(jnp.max(jnp.abs(rw) / scale)) <= 1e-12
    assert float(jnp.max(jnp.abs(rw_warm) / scale)) <= 1e-12
    assert float(jnp.max(jnp.abs(dH) / h_scale)) <= 1e-12

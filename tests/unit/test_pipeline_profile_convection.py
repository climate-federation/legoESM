"""Unified-pipeline wiring tests for the profile-prognostic convection
schemes (tiedtke / zhang_mcfarlane / kain_fritsch / emanuel / bechtold),
Kuo's moisture-convergence plumbing, and the p3 / ml_emulator
microphysics (all wired 2026-06-10; previously bridge-factory-only).

The load-bearing check is BRIDGE EQUIVALENCE: for an identical state the
pipeline's convection increment must match
``make_convection_physics("hydrostatic")`` to roundoff — the two paths
share the scheme traits and input plumbing, and this test keeps them
from drifting.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.core.field import Field
from legoesm.core.state import HydrostaticState
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
from legoesm.driver.physics_pipeline import build_physics_pipeline
from legoesm.atmosphere.physics.convection.config import ConvectionConfig
from legoesm.atmosphere.physics.convection.integration import (
    make_convection_physics,
)
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.vertical import make_hybrid_levels

NLEV = 8
DT = 600.0
# tiedtke (WRF port) has its own contract (pure-sigma omega, dynamics and
# lagged turbulence inputs, cloud ice): test_tiedtke_pipeline_matches_bridge.
PROFILE_SCHEMES = (
    "zhang_mcfarlane", "kain_fritsch", "emanuel", "bechtold",
)


@pytest.fixture(scope="module")
def setup():
    return _make_setup(NLEV)


def _make_setup(nlev):
    grid = create_cubed_sphere(4)
    sigma = make_hybrid_levels(nlev)
    s2 = grid.grid_lat.shape
    s3 = (*s2, nlev)
    rng = np.random.default_rng(0)
    # Moist, conditionally unstable tropical-ish column (index -1 = surface)
    Tprof = 300.0 - 60.0 * np.linspace(0, 1, nlev)[::-1]
    T = jnp.asarray(np.broadcast_to(Tprof, s3).copy() + rng.normal(0, 0.3, s3))
    qprof = 18e-3 * np.exp(-3 * np.linspace(0, 1, nlev)[::-1])
    q_v = jnp.asarray(np.broadcast_to(qprof, s3) * (1 + 0.05 * rng.normal(0, 1, s3)))
    u = jnp.asarray(8.0 * np.sin(2 * np.asarray(grid.grid_lon))[..., None]
                    * np.ones(s3))
    v = jnp.asarray(8.0 * np.cos(2 * np.asarray(grid.grid_lat))[..., None]
                    * np.ones(s3))
    fields = dict(
        T=T, p_s=jnp.full(s2, 1.0e5), q_v=q_v,
        q_c=jnp.zeros(s3), q_r=jnp.zeros(s3),
        u=u, v=v,
        sst=jnp.full(s2, 302.0), sic=jnp.zeros(s2),
        lat=jnp.asarray(grid.grid_lat),
        z2=jnp.zeros(s2), z3=jnp.zeros(s3),
    )
    d3 = ("face", "x", "y", "level")
    d2 = ("face", "x", "y")
    state = HydrostaticState(
        u=Field(u, name="u", dims=d3, units="m/s"),
        v=Field(v, name="v", dims=d3, units="m/s"),
        T=Field(T, name="T", dims=d3, units="K"),
        p_s=Field(fields["p_s"], name="p_s", dims=d2, units="Pa"),
        phis=Field(jnp.zeros(s2), name="phis", dims=d2, units="m2/s2"),
        tracers={"q_v": Field(q_v, name="q_v", dims=d3, units="kg/kg")},
    )
    return grid, sigma, fields, state


def _pipeline_step(grid, sigma, f, scheme, conv_prog=None, **step_kw):
    # The fixture is all ocean with no land fraction: ZM must be told it runs
    # an aquaplanet (its land-fraction policy otherwise refuses, aae8053ba3).
    zm_kw = ({"zm_land_fraction": "none"} if scheme == "zhang_mcfarlane"
             else {})
    config = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
        convection=scheme, radiation="none", microphysics="none", **zm_kw,
    )
    config.validate_strict()
    if scheme == "zhang_mcfarlane":
        # ZM reads the carried PBL height; CAM's cold start (pblh = 0).
        step_kw.setdefault("pblh_prev", jnp.zeros_like(f["p_s"]))
    pipe = build_physics_pipeline(grid, sigma, config)
    return pipe.physics_step_no_rad(
        f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], conv_prog,
        f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
        f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"], **step_kw,
    )


def test_zm_cloud_fraction_carry_reaches_rain_evaporation(setup):
    """CAM6 ZM evaporates convective rain at ``ke*(1-cldfrc)*(1-RH)*sqrt(flx)``
    with the previous step's total cloud fraction.  The pipeline threads the
    ``cloud_fraction`` carry into ``physics_step_no_rad`` (codex round 1);
    a half-cloudy carry must halve the evaporation relative to ``None``."""
    grid, sigma, f, _ = setup
    ncol = 6 * 4 * 4
    base = _pipeline_step(grid, sigma, f, "zhang_mcfarlane")
    cloudy = _pipeline_step(grid, sigma, f, "zhang_mcfarlane",
                            cloud_fraction=jnp.full((ncol, NLEV), 0.5))
    assert float(jnp.abs(base.precip).max()) > 0.0, "ZM must fire on this column"
    d = float(jnp.abs(cloudy.dq_v_dt - base.dq_v_dt).max())
    assert d > 0.0, "the cloud-fraction carry did not reach the rain evaporation"
    # less evaporation aloft -> more rain reaches the surface
    assert float((cloudy.precip - base.precip).sum()) > 0.0


def _zm_pipeline_land_step(grid, sigma, f, f_land, pblh, enable_cmt=True,
                           turbulence="none", convection="zhang_mcfarlane",
                           gravity_wave_drag="none"):
    """ZM on the PhysicsPipeline with the lane's own land fraction and the
    carried PBL height (no validate_strict: this fixture uses the column-lane
    discretization only to build the pipeline)."""
    config = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
        convection=convection, radiation="none", microphysics="none",
        turbulence=turbulence, gravity_wave_drag=gravity_wave_drag,
    )
    pipe = build_physics_pipeline(grid, sigma, config)
    pipe.f_land = f_land
    if not enable_cmt and convection == "zhang_mcfarlane":
        pipe.convection_config = pipe.convection_config._replace(enable_cmt=False)
    return pipe.physics_step_no_rad(
        f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
        f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
        f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"],
        pblh_prev=pblh)


@pytest.fixture
def fp64():
    """fp64 precision policy for the RULE 0 closures (JAX_ENABLE_X64 alone
    leaves the pipeline's storage policy at fp32), restored afterwards."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(prev)


@pytest.fixture(scope="module")
def zm_land(setup):
    """The shared convecting state with VERTICALLY SHEARED winds (CMT acts on
    shear; the shared fixture's winds are uniform in height), a half-land
    land fraction and a carried PBL height."""
    grid, sigma, f, state = setup
    shear = jnp.linspace(2.0, -0.5, NLEV)          # index -1 = surface
    fs = dict(f, u=f["u"] * shear, v=f["v"] * shear[::-1])
    state_s = state._replace(
        u=Field(fs["u"], name="u", dims=state.u.dims, units="m/s"),
        v=Field(fs["v"], name="v", dims=state.v.dims, units="m/s"))
    f_land = jnp.where(jnp.asarray(grid.grid_lon) > np.pi, 1.0, 0.0)
    pblh = jnp.full(f["p_s"].shape, 3000.0)
    # the vertical coordinate in fp64 too (the shared one is built under the
    # default fp32 policy)
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        sigma64 = make_hybrid_levels(NLEV)
    finally:
        set_policy(prev)
    return f_land, pblh, fs, state_s, sigma64


def test_zm_cmt_reaches_pipeline_winds(setup, zm_land, fp64):
    """The cube / lat-lon PhysicsPipeline sums ZM's momtran CMT into its wind
    tendency: equal to the hydrostatic bridge's du/dv for the same columns,
    land fraction and carried PBL height, and non-zero on this sheared
    state.  Reverting the pipeline wiring zeroes the wind tendency."""
    grid = setup[0]
    f_land, pblh, f, state, sigma = zm_land
    out = _zm_pipeline_land_step(grid, sigma, f, f_land, pblh)
    base = _pipeline_step(grid, sigma, f, "none")   # bulk surface exchange
    du, dv = out.du_dt - base.du_dt, out.dv_dt - base.dv_dt

    from legoesm.atmosphere.physics.convection.config import ZhangMcFarlaneConfig
    from tests._zm_cold_start import cold_phys_state
    ncol = int(np.prod(f["p_s"].shape))
    ps = cold_phys_state(state.T.data)
    ps = ps._replace(pblh=pblh.reshape(ncol),
                     conv_prog_profile=jnp.zeros((ncol, NLEV)))
    res = make_convection_physics(
        ConvectionConfig(scheme="zhang_mcfarlane",
                         zhang_mcfarlane=ZhangMcFarlaneConfig()),
        model_type="hydrostatic", dt=DT)(
            state, grid._replace(land_frac=f_land.reshape(ncol)), sigma, ps)
    tend = res[0] if isinstance(res, tuple) else res
    for pipe, ref in ((du, tend.du_dt.data), (dv, tend.dv_dt.data)):
        scale = float(jnp.max(jnp.abs(ref)))
        assert scale > 0.0, "ZM CMT must act on this sheared column"
        assert float(jnp.max(jnp.abs(pipe - ref))) <= 1e-12 + 1e-9 * scale
    scale = float(jnp.max(jnp.abs(tend.dT_dt.data)))
    assert (float(jnp.max(jnp.abs(out.dT_dt - base.dT_dt - tend.dT_dt.data)))
            <= 1e-12 + 1e-9 * scale)


def test_zm_pipeline_reads_and_publishes_pblh(setup, zm_land):
    """The carried PBL height reaches ZM unchanged (spy on the scheme call)
    and, with no turbulence scheme, is published unchanged for the next step
    (column-lane semantics); a missing carry refuses rather than running
    without it."""
    grid = setup[0]
    f_land, pblh, f, _, sigma = zm_land
    config = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
        convection="zhang_mcfarlane", radiation="none", microphysics="none",
    )
    pipe = build_physics_pipeline(grid, sigma, config)
    pipe.f_land = f_land
    seen = {}
    real = pipe.convection_fn

    def spy(**kw):
        seen["pblh"] = kw.get("pblh")
        return real(**kw)

    pipe.convection_fn = spy

    def run(h):
        return pipe.physics_step_no_rad(
            f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
            f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
            f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"], pblh_prev=h)

    out = run(pblh)
    np.testing.assert_array_equal(np.asarray(seen["pblh"]),
                                  np.asarray(pblh).reshape(-1))
    np.testing.assert_array_equal(np.asarray(out.pblh), np.asarray(pblh))
    with pytest.raises(ValueError, match="pblh"):
        run(None)


def test_zm_cmt_column_momentum_and_energy_close(setup, zm_land, fp64):
    """RULE 0 on the pipeline lane, float64.  Momentum: ZM's CMT is flux
    form with no surface source, so each column's sum(du*dp) is zero to
    round-off.  Energy: CMT-on minus CMT-off, the heating it adds (momtran's
    seten, KE dissipation) plus the kinetic-energy change of the winds it
    applies (end-of-step winds, as CAM's ketend) integrates to zero per
    column.  Before the wiring the lane kept the heating and dropped the
    momentum change, so the energy residual was the whole seten."""
    grid = setup[0]
    f_land, pblh, f, _, sigma = zm_land
    on = _zm_pipeline_land_step(grid, sigma, f, f_land, pblh)
    off = _zm_pipeline_land_step(grid, sigma, f, f_land, pblh, enable_cmt=False)
    from legoesm import constants
    dp = sigma.layer_thickness_dp(f["p_s"])
    du, dv = on.du_dt - off.du_dt, on.dv_dt - off.dv_dt

    def rel(terms):
        tot = sum(terms)
        mag = sum(jnp.abs(t) for t in terms)
        num = jnp.abs(jnp.sum(tot * dp, axis=-1))
        den = jnp.sum(mag * dp, axis=-1)
        assert float(jnp.max(den)) > 0.0
        return float(jnp.max(num / jnp.maximum(den, 1e-300)))

    # vote V9a: the sheared fixture must give a real CMT, not round-off
    assert float(jnp.max(jnp.abs(du))) > 1e-7 and float(jnp.max(jnp.abs(dv))) > 1e-7
    assert rel([du]) < 1e-12 and rel([dv]) < 1e-12
    heat = constants.c_pd * (on.dT_dt - off.dT_dt)
    u, v = f["u"], f["v"]
    dke = (((u + DT * du) ** 2 - u ** 2) + ((v + DT * dv) ** 2 - v ** 2)) / (2 * DT)
    assert rel([heat, dke]) < 1e-10   # vote V5: author 1e-12, codex+GLM 1e-10


def test_zm_cmt_split_cross_work_heated_with_turbulence(setup, zm_land, fp64):
    """RULE 0, #2846, float64: with Louis turbulence acting on the same input
    winds, CMT-on minus CMT-off energy (heating + end-of-step KE change) still
    closes per column.  Without the lane's splitting closure the residual is
    the unbooked cross-work dt*(du_cmt*du_turb + dv_cmt*dv_turb)."""
    grid = setup[0]
    f_land, pblh, f, _, sigma = zm_land
    kw = dict(turbulence="louis")
    on = _zm_pipeline_land_step(grid, sigma, f, f_land, pblh, **kw)
    off = _zm_pipeline_land_step(grid, sigma, f, f_land, pblh,
                                 enable_cmt=False, **kw)
    from legoesm import constants
    dp = sigma.layer_thickness_dp(f["p_s"])
    du, dv = on.du_dt - off.du_dt, on.dv_dt - off.dv_dt
    # non-vacuity: the cross-work this test pins is not round-off
    cross = DT * (du * off.du_dt + dv * off.dv_dt)          # [W/kg]
    cross_col = jnp.abs(jnp.sum(cross * dp, axis=-1)) / constants.g
    assert float(jnp.max(cross_col)) > 1e-6                 # [W/m2]
    heat = constants.c_pd * (on.dT_dt - off.dT_dt)
    u, v = f["u"], f["v"]

    def ke(a, b):
        return ((u + DT * a) ** 2 + (v + DT * b) ** 2) / (2 * DT)

    dke = ke(on.du_dt, on.dv_dt) - ke(off.du_dt, off.dv_dt)
    tot = jnp.sum((heat + dke) * dp, axis=-1)
    den = jnp.sum((jnp.abs(heat) + jnp.abs(dke)) * dp, axis=-1)
    # columns where ZM does not fire have den == 0 (same guard as above)
    assert float(jnp.max(jnp.abs(tot) / jnp.maximum(den, 1e-300))) < 1e-10


def test_split_cross_work_heats_every_wind_pair(setup, zm_land, fp64):
    """#2846: the closure covers every pair of wind parts, not only ZM's.
    Turbulence (A) and orographic GWD (B) without convection: the heating
    interaction c_pd*(dT_AB - dT_A - dT_B + dT_0) equals the pair's
    cross-work -dt*(du_A*du_B + dv_A*dv_B), and that cross-work is real."""
    grid = setup[0]
    f_land, pblh, f, _, sigma = zm_land
    from legoesm import constants

    def run(turb, gwd):
        return _zm_pipeline_land_step(
            grid, sigma, f, jnp.ones_like(f_land), pblh, convection="none",
            turbulence=turb, gravity_wave_drag=gwd)

    o0, oa, ob, oab = (run("none", "none"), run("louis", "none"),
                       run("none", "mcfarlane"), run("louis", "mcfarlane"))
    dua, dva = oa.du_dt - o0.du_dt, oa.dv_dt - o0.dv_dt
    dub, dvb = ob.du_dt - o0.du_dt, ob.dv_dt - o0.dv_dt
    # the four runs are additive in winds (process split on the same input)
    np.testing.assert_allclose(np.asarray(oab.du_dt - o0.du_dt),
                               np.asarray(dua + dub), rtol=0, atol=1e-14)
    expect = -DT * (dua * dub + dva * dvb)                   # [W/kg]
    assert float(jnp.max(jnp.abs(expect))) > 1e-10
    got = constants.c_pd * (oab.dT_dt - oa.dT_dt - ob.dT_dt + o0.dT_dt)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expect),
                               rtol=1e-8, atol=1e-14)


class TestBridgeEquivalence:

    @pytest.mark.parametrize("scheme", PROFILE_SCHEMES + ("kuo",))
    def test_pipeline_matches_bridge(self, setup, scheme):
        grid, sigma, f, state = setup
        base = _pipeline_step(grid, sigma, f, "none")
        out = _pipeline_step(grid, sigma, f, scheme)
        pipe_dT = out.dT_dt - base.dT_dt
        pipe_dq = out.dq_v_dt - base.dq_v_dt

        conv_cfg = ConvectionConfig(scheme=scheme)
        if scheme == "zhang_mcfarlane":   # aquaplanet, as in _pipeline_step
            conv_cfg = conv_cfg._replace(zhang_mcfarlane=(
                conv_cfg.zhang_mcfarlane._replace(land_fraction="none")))
        bridge_fn = make_convection_physics(
            conv_cfg, model_type="hydrostatic", dt=DT,
        )
        ncol = int(np.prod(f["p_s"].shape))
        if scheme == "kuo":
            res = bridge_fn(state, grid, sigma)
        else:
            phys_state = SimpleNamespace(
                conv_prog_profile=jnp.zeros((ncol, NLEV)),
                conv_stoch_state=jnp.zeros((ncol,)),
                prng_key=jax.random.PRNGKey(0),
                pblh=jnp.zeros((ncol,)),   # CAM cold start, as _pipeline_step
            )
            res = bridge_fn(state, grid, sigma, phys_state)
        tend = res[0] if isinstance(res, tuple) else res
        bridge_dT = tend.dT_dt.data
        bridge_dq = tend.tracer_tendencies["q_v"].data if hasattr(
            tend, "tracer_tendencies") and tend.tracer_tendencies else None

        scale = float(jnp.max(jnp.abs(bridge_dT))) + 1e-30
        assert float(jnp.max(jnp.abs(pipe_dT - bridge_dT))) <= 1e-12 + 1e-9 * scale
        if bridge_dq is not None:
            qscale = float(jnp.max(jnp.abs(bridge_dq))) + 1e-30
            assert (float(jnp.max(jnp.abs(pipe_dq - bridge_dq)))
                    <= 1e-12 + 1e-9 * qscale)


def test_kf_wrf_variant_pipeline_matches_bridge(setup):
    """The opt-in WRF KF-Eta variant (PR #2249) gets the real winds on both
    paths: pipeline (ExperimentConfig.kain_fritsch_variant) and bridge
    (KainFritschConfig.variant) agree to roundoff."""
    from legoesm.atmosphere.physics.convection.config import KainFritschConfig
    grid, sigma, f, state = setup

    def step(scheme):
        config = ExperimentConfig(
            grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
            dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
            convection=scheme, radiation="none", microphysics="none",
            kain_fritsch_variant="wrf_kfeta",
        )
        config.validate_strict()
        pipe = build_physics_pipeline(grid, sigma, config)
        return pipe.physics_step_no_rad(
            f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
            f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
            f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"])

    pipe_dT = step("kain_fritsch").dT_dt - step("none").dT_dt
    bridge_fn = make_convection_physics(
        ConvectionConfig(scheme="kain_fritsch",
                         kain_fritsch=KainFritschConfig(variant="wrf_kfeta")),
        model_type="hydrostatic", dt=DT)
    ncol = int(np.prod(f["p_s"].shape))
    phys_state = SimpleNamespace(conv_prog_profile=jnp.zeros((ncol, NLEV)),
                                 conv_stoch_state=jnp.zeros((ncol,)),
                                 prng_key=jax.random.PRNGKey(0))
    res = bridge_fn(state, grid, sigma, phys_state)
    bridge_dT = (res[0] if isinstance(res, tuple) else res).dT_dt.data
    assert bool(jnp.all(jnp.isfinite(pipe_dT)))
    scale = float(jnp.max(jnp.abs(bridge_dT))) + 1e-30
    assert float(jnp.max(jnp.abs(pipe_dT - bridge_dT))) <= 1e-12 + 1e-9 * scale


class TestCarryAndFiring:

    @pytest.mark.parametrize("scheme", PROFILE_SCHEMES)
    def test_profile_carry_shape_stable(self, setup, scheme):
        grid, sigma, f, _ = setup
        ncol = int(np.prod(f["p_s"].shape))
        out1 = _pipeline_step(grid, sigma, f, scheme)
        assert out1.conv_prog.shape == (ncol, NLEV)
        out2 = _pipeline_step(grid, sigma, f, scheme, conv_prog=out1.conv_prog)
        assert out2.conv_prog.shape == (ncol, NLEV)
        assert bool(jnp.all(jnp.isfinite(out2.conv_prog)))

    @pytest.mark.parametrize(
        "scheme", ["zhang_mcfarlane", "kain_fritsch", "bechtold"],
    )
    def test_scheme_fires_on_unstable_column(self, setup, scheme):
        grid, sigma, f, _ = setup
        base = _pipeline_step(grid, sigma, f, "none")
        out = _pipeline_step(grid, sigma, f, scheme)
        assert float(jnp.max(jnp.abs(out.dT_dt - base.dT_dt))) > 1e-12

    def test_kuo_receives_moisture_convergence(self, setup):
        """Regression: the pipeline used to call Kuo without MC, leaving
        it permanently quiescent on resolved grids (fixed 2026-06-10)."""
        grid, sigma, f, _ = setup
        base = _pipeline_step(grid, sigma, f, "none")
        out = _pipeline_step(grid, sigma, f, "kuo")
        assert float(jnp.max(jnp.abs(out.dT_dt - base.dT_dt))) > 1e-12

    def test_bechtold_stochastic_rejected_at_build(self, setup):
        from legoesm.driver import physics_pipeline as pp

        config = ExperimentConfig(
            grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
            dycore=DycoreConfig(
                model_type="hydrostatic", discretization="fv3_duo"),
            convection="bechtold", radiation="none",
        )
        # Deterministic default resolves fine.
        fn, conv_cfg = pp._resolve_convection(config)
        assert callable(fn)
        assert conv_cfg.enable_stochastic is False
        # The build-time guard rejects the stochastic mode (PRNG-key
        # carry not threaded by the driver).
        with pytest.raises(NotImplementedError, match="PRNG"):
            pp._check_pipeline_convection_supported(
                "bechtold", conv_cfg._replace(enable_stochastic=True),
            )


class TestMicrophysicsWiring:

    @pytest.mark.parametrize("scheme", ["p3", "ml_emulator"])
    def test_micro_steps_finite(self, setup, scheme):
        grid, sigma, f, _ = setup
        config = ExperimentConfig(
            grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
            dycore=DycoreConfig(
                model_type="hydrostatic", discretization="fv3_duo"),
            convection="none", radiation="none", microphysics=scheme,
        )
        config.validate_strict()
        pipe = build_physics_pipeline(grid, sigma, config)
        z3 = f["z3"]
        out = pipe.physics_step_no_rad(
            f["T"], f["p_s"], f["q_v"], f["q_c"] + 1e-4, f["q_r"], None,
            f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
            z3, f["z2"], f["z2"], f["z2"], f["z2"], f["z2"],
            q_i=z3 + 1e-5, q_s=z3, q_g=z3,
            N_c=z3 + 5e7, N_r=z3, N_i=z3 + 1e3,
        )
        for arr in (out.dT_dt, out.dq_v_dt, out.dq_c_dt, out.dq_i_dt,
                    out.dq_s_dt, out.dq_g_dt):
            assert bool(jnp.all(jnp.isfinite(arr)))
        # The scheme must actually act on this cloudy state.
        assert float(jnp.max(jnp.abs(out.dT_dt))) > 0.0


def test_tiedtke_pipeline_matches_bridge():
    """WRF Tiedtke through the driver pipeline and through the hydrostatic
    bridge, on the same columns and inputs (pure-sigma coordinate: the port's
    omega is diagnosed by sigma continuity): heating, drying and the cumulus
    friction the pipeline now applies to the resolved winds agree to
    round-off, and the scheme fires (heating and CMT non-zero)."""
    from legoesm.grids.vertical import create_sigma_coordinate
    # 30 levels: the 8-level module column never triggers the WRF scheme
    # (its lowest layer is ~1 km deep; probed, ldcum=0 for every forcing)
    NLEV = 30
    grid, _, f, state = _make_setup(NLEV)
    sigma = create_sigma_coordinate(NLEV, sigma_top=0.02)
    s3 = f["T"].shape
    ncol = int(np.prod(f["p_s"].shape))
    lev = jnp.arange(NLEV) >= NLEV - 4               # low-level convergence
    dqdyn = jnp.broadcast_to(jnp.where(lev, 3.0e-8, 0.0), s3)
    turb = jnp.zeros(s3)
    evap = jnp.full(f["p_s"].shape, 3.0e-5)
    z3 = f["z3"]

    def step(scheme):
        config = ExperimentConfig(
            grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
            dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
            convection=scheme, radiation="none", microphysics="none",
            turbulence="louis",   # tiedtke reads its lagged qvpblten / qfx
        )
        config.validate_strict()
        pipe = build_physics_pipeline(grid, sigma, config)
        return pipe.physics_step_no_rad(
            f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
            f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
            z3, f["z2"], f["z2"], f["z2"], f["z2"], f["z2"], q_i=z3,
            dq_v_dt_dyn=dqdyn, turb_dq_v_prev=turb, evap_sfc_prev=evap)

    base, out = step("none"), step("tiedtke")
    bridge_fn = make_convection_physics(
        ConvectionConfig(scheme="tiedtke"), model_type="hydrostatic", dt=DT)
    st = state._replace(tracers={**state.tracers,
                                 "q_i": Field(z3, name="q_i", dims=state.T.dims)})
    ps = SimpleNamespace(conv_prog_profile=jnp.zeros((ncol, NLEV)),
                         dyn_tendency_qv=dqdyn, turb_tendency_qv=turb,
                         evap_sfc=evap)
    res = bridge_fn(st, grid, sigma, ps)
    tend = res[0] if isinstance(res, tuple) else res
    for pipe_x, bridge_x in ((out.dT_dt - base.dT_dt, tend.dT_dt.data),
                             (out.du_dt - base.du_dt, tend.du_dt.data),
                             (out.dv_dt - base.dv_dt, tend.dv_dt.data)):
        scale = float(jnp.max(jnp.abs(bridge_x)))
        assert scale > 0.0, "tiedtke did not fire / no cumulus friction"
        assert float(jnp.max(jnp.abs(pipe_x - bridge_x))) <= 1e-12 + 1e-9 * scale


def _bechtold_step_pe(grid, sigma, f, precip_efficiency):
    """One Bechtold pipeline step at a given convective rain-split efficiency
    (microphysics='none', so surface precip == the in-updraft convective rain).
    ``precip_efficiency=None`` leaves the ExperimentConfig knob unset -> Bechtold
    keeps its OWN 0.7 default (#929)."""
    config = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
        convection="bechtold", radiation="none", microphysics="none",
        convective_precip_efficiency=precip_efficiency,
        # PE-split ISOLATION (the 2026-07-17 default flips turned on the
        # snow/melt march + downdraft + capdcycl + land-RHEBC, which emit
        # surface precip independent of the PE rain species and would
        # break the PE=0 -> zero-precip premise):
        bechtold_use_ifs_snow_melt=False,
        bechtold_use_ifs_downdraft=False,
        bechtold_use_ifs_capdcycl=False,
        bechtold_use_ifs_land_rhebc=False,
        # In-plume rain (default ON since 2026-07-16) forms rain independent
        # of precip_efficiency, so it too must be off for the PE=0 premise.
        bechtold_use_ifs_inplume_precip=False,
    )
    config.validate_strict()
    pipe = build_physics_pipeline(grid, sigma, config)
    return pipe.physics_step_no_rad(
        f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
        f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
        f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"])


def test_bechtold_precip_efficiency_threads_from_experiment_config_929(setup):
    """#929: the shared ExperimentConfig.convective_precip_efficiency knob must
    reach Bechtold's precip_efficiency in _resolve_convection (it was previously
    threaded to Tiedtke ONLY, so Bechtold ignored the CLI and PE 0/0.2/1 all
    resolved to 0.7).  ``None`` (the default sentinel) keeps the scheme default
    0.7 (ON, the #929 anvil-drain fix); an EXPLICIT value overrides it (0.0 =
    legacy detrain-all)."""
    from legoesm.driver import physics_pipeline as pp

    def _pe_of(knob):
        cfg = ExperimentConfig(
            grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
            dycore=DycoreConfig(
                model_type="hydrostatic", discretization="fv3_duo"),
            convection="bechtold", radiation="none",
            convective_precip_efficiency=knob,
        )
        _, conv_cfg = pp._resolve_convection(cfg)
        return conv_cfg.precip_efficiency

    assert _pe_of(None) == 0.7   # unset -> Bechtold scheme default (ON)
    assert _pe_of(0.0) == 0.0    # explicit 0 -> legacy detrain-all (dq_r None)
    assert _pe_of(0.5) == 0.5    # explicit override reaches the scheme
    assert _pe_of(1.0) == 1.0


def test_bechtold_convective_rain_reaches_surface_precip_929(setup):
    """#929 end-to-end: with the rain split ON (PE=0.7, the default) Bechtold's
    in-updraft rain (dq_r_conv_dt) reaches surface precip; with it EXPLICITLY
    OFF (PE=0.0) no separate rain species is produced (dq_r None) so — under
    microphysics='none' — convective surface precip is zero (the legacy path);
    and UNSET (None) behaves like the ON default, NOT like 0.0.  Pins all three
    so the test is non-vacuous and the sentinel is verified end-to-end."""
    grid, sigma, f, _state = setup

    out_on = _bechtold_step_pe(grid, sigma, f, 0.7)
    precip_on = np.asarray(out_on.precip)
    assert np.all(np.isfinite(precip_on)), "convective-rain precip non-finite"
    assert float(np.sum(np.maximum(precip_on, 0.0))) > 0.0, (
        "Bechtold in-updraft rain (dq_r_conv_dt) did not reach surface precip "
        "at precip_efficiency=0.7 -- the #929 rain-split routing regressed"
    )
    assert float(np.max(precip_on)) < 1.0e-3, (
        f"convective-rain precip unphysically large: {float(np.max(precip_on)):.3e}"
    )

    # PE=0 explicitly threaded -> legacy detrain-all, no rain species -> zero
    # convective surface precip under microphysics='none'.
    out_off = _bechtold_step_pe(grid, sigma, f, 0.0)
    assert float(np.sum(np.maximum(np.asarray(out_off.precip), 0.0))) == 0.0, (
        "with convective_precip_efficiency=0 Bechtold must emit no rain species "
        "(dq_r None), so surface precip stays zero under microphysics='none'"
    )

    # Unset (None) must keep the ON default (0.7), NOT resolve to 0.0.
    out_default = _bechtold_step_pe(grid, sigma, f, None)
    assert float(np.sum(np.maximum(np.asarray(out_default.precip), 0.0))) > 0.0, (
        "unset knob must keep Bechtold's 0.7 default ON (#929), not disable it"
    )


def test_pipeline_stateless_gwd_composite_runs_and_sums(setup):
    """#834 (codex adversarial finding 1): a stateless '+'-composite
    (``hines+mcfarlane``) through the coupler ``PhysicsPipeline`` must set
    ``_gwd_composite`` (NOT ``_gwd_prognostic``), unpack the combined executor's
    ``(GWDOutput, None)`` tuple in the composite branch, and sum both sources'
    momentum tendencies.  Regresses the ``TypeError: _combined_gwd() missing 1
    required positional argument: 'spectrum_in'`` that the plain single-return
    else-path raised before the fix.
    """
    grid, sigma, f, state = setup

    def _gwd_step(scheme):
        config = ExperimentConfig(
            grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
            dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
            convection="none", radiation="none", microphysics="none",
            gravity_wave_drag=scheme,
        )
        config.validate_strict()
        pipe = build_physics_pipeline(grid, sigma, config)
        # all land: CAM6 gw_oro needs the land fraction (lf = 1 is its
        # unscaled drag)
        pipe.f_land = jnp.ones_like(f["sst"])
        out = pipe.physics_step_no_rad(
            f["T"], f["p_s"], f["q_v"], f["q_c"], f["q_r"], None,
            f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
            f["z3"], f["z2"], f["z2"], f["z2"], f["z2"], f["z2"],
        )
        return pipe, out

    pipe_c, out_c = _gwd_step("hines+mcfarlane")
    # The flag wiring that routes to the composite (tuple-unpacking) branch.
    assert pipe_c._gwd_composite is True
    assert pipe_c._gwd_prognostic is False
    # Runs without the pre-fix TypeError and stays finite.
    assert bool(jnp.all(jnp.isfinite(out_c.du_dt)))
    assert bool(jnp.all(jnp.isfinite(out_c.dv_dt)))

    # Driver-path sum contract: composite GWD tendency == hines + mcfarlane,
    # each measured against the no-GWD baseline (exact arithmetic regardless of
    # how strongly either source is active on this column).
    _, out_h = _gwd_step("hines")
    _, out_m = _gwd_step("mcfarlane")
    _, out_n = _gwd_step("none")
    du_composite = out_c.du_dt - out_n.du_dt
    du_sum = (out_h.du_dt - out_n.du_dt) + (out_m.du_dt - out_n.du_dt)
    assert jnp.allclose(du_composite, du_sum, atol=1e-10)


@pytest.mark.parametrize("scheme,ccn", [("thompson", False), ("morrison", False),
                                        ("p3", False), ("seifert_beheng", False),
                                        ("morrison", True)])
def test_pipeline_numbers_match_bridge(scheme, ccn):
    """Each double-moment scheme through the driver pipeline and through the
    hydrostatic bridge on the same columns: the pipeline converts its
    per-mass N_c/N_r carry to the schemes' per-volume numbers and back, as
    the bridge does, so the rain-number tendency agrees and is non-zero
    (thompson: vote Y1b; the others fed the raw carry until this fix).
    thompson also refuses a carry without the full registry (vote Y2a)."""
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.physics.microphysics.config import (
        MicrophysicsConfig,
        MorrisonConfig,
    )
    from legoesm.atmosphere.physics.microphysics.integration import (
        make_microphysics_physics,
    )
    NLEV = 30
    grid, _, f, state = _make_setup(NLEV)
    sigma = create_sigma_coordinate(NLEV, sigma_top=0.02)
    z3 = f["z3"]
    # A saturated 20-level rain layer (rain survives the step, so the number
    # response is non-linear in N_r and a wrong conversion does not cancel)
    # with a non-zero droplet number (vote U2a).
    from legoesm.thermo import saturation_mixing_ratio
    low = jnp.arange(NLEV) >= NLEV - 20
    q_v = jnp.where(low, saturation_mixing_ratio(
        f["T"], sigma.sigma_full * f["p_s"][..., None]), f["q_v"])
    q_c = jnp.broadcast_to(jnp.where(low, 1.0e-4, 0.0), z3.shape)
    q_r = jnp.broadcast_to(jnp.where(low, 3.0e-4, 0.0), z3.shape)
    n_r = jnp.broadcast_to(jnp.where(low, 2.0e4, 0.0), z3.shape)   # per kg
    n_c = jnp.broadcast_to(jnp.where(low, 1.0e8, 0.0), z3.shape)   # per kg
    config = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=4, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="fv3_duo"),
        convection="none", radiation="none", microphysics=scheme,
        # morrison's default warm rain needs CLUBB's relvar (not on this lane)
        **({"morrison_warm_rain_scheme": "kk2000"} if scheme == "morrison" else {}),
        # aerosol-CCN specified N_c: already per volume, must pass through
        # unconverted on both lanes (GLM review)
        **({"nc_from_aerosol": True, "aerosol_forcing": "external"} if ccn else {}),
    )
    config.validate_strict()
    pipe = build_physics_pipeline(grid, sigma, config)

    def step(**kw):
        return pipe.physics_step_no_rad(
            f["T"], f["p_s"], q_v, q_c, q_r, None,
            f["u"], f["v"], f["sst"], f["sic"], f["lat"], DT,
            z3, f["z2"], f["z2"], f["z2"], f["z2"], f["z2"], **kw)

    ncol = int(np.prod(f["p_s"].shape))
    # non-uniform per-layer AOD, column 0.3 (GLM final review)
    w_aod = jnp.linspace(0.2, 1.8, NLEV)
    aod = jnp.broadcast_to(0.3 * w_aod / jnp.sum(w_aod), (ncol, NLEV))
    full = dict(q_i=z3, q_s=z3, q_g=z3, N_c=n_c, N_r=n_r, N_i=z3,
                **({"aerosol_od": aod} if ccn else {}))
    out = step(**full)
    bridge = make_microphysics_physics(
        MicrophysicsConfig(scheme=scheme,
                           morrison=MorrisonConfig(warm_rain_scheme="kk2000",
                                                   nc_from_aerosol=ccn)),
        model_type="hydrostatic", dt=DT)
    d3 = state.T.dims
    tr = {k: Field(x, name=k, dims=d3) for k, x in (
        ("q_v", q_v), ("q_c", q_c), ("q_r", q_r), ("q_i", z3),
        ("q_s", z3), ("q_g", z3), ("N_c", n_c), ("N_r", n_r), ("N_i", z3))}
    tend = bridge(state._replace(tracers=tr), grid, sigma,
                  forcing={"aerosol_od": aod} if ccn else None)
    for pipe_x, ref, what in (
            (out.dN_r_dt, tend.tracer_tendencies["N_r"].data, "dN_r"),
            (out.dq_r_dt, tend.tracer_tendencies["q_r"].data, "dq_r"),
            (out.dq_c_dt, tend.tracer_tendencies["q_c"].data, "dq_c"),
            (out.precip, tend.precip.data, "precip")):
        scale = float(jnp.max(jnp.abs(ref)))
        assert scale > 0.0, f"no {what}"
        assert float(jnp.max(jnp.abs(pipe_x - ref))) <= 1e-9 * scale, what
    if ccn:      # the activated number actually drives the answer
        tend0 = bridge(state._replace(tracers=tr), grid, sigma,
                       forcing={"aerosol_od": 3.0 * aod})
        assert not np.allclose(np.asarray(tend0.tracer_tendencies["q_c"].data),
                               np.asarray(out.dq_c_dt), rtol=1e-6, atol=0.0)
        out3 = step(**{**full, "aerosol_od": 3.0 * aod})   # and on the pipeline
        np.testing.assert_allclose(np.asarray(out3.dq_c_dt),
                                   np.asarray(tend0.tracer_tendencies["q_c"].data),
                                   rtol=1e-9, atol=1e-30)
    if scheme == "thompson":
        with pytest.raises(ValueError, match="N_i"):
            step(**{**full, "N_i": None})


# RULE 0 closure of the lat-lon C-grid physics wind lift (#2862): the schemes
# close their heating against the CELL kinetic energy; the lift is
# mass-weighted (face column momentum = mean of the cells' column momenta,
# the polar filter acting on the face momentum) and returns the heating
# -(dK_face - dK_cell)/c_pd, so energy closes against the dycore's TRiSK FACE
# kinetic energy per column.  Before the fix (2-point average, no heating;
# 16x32 L8, 600 s, filter off): energy -2.6e-4 W/m2 global / 0.56 W/m2 max
# column, face column momentum 3.4 % (seten 0.086 W/m2).  Votes on every
# detail (scope, filter operand, finite-step form, ledger, test, pole faces):
# author / codex / GLM all A; per-column tolerance (T1) A / A / A.


def zm_cmt_latlon_lift_case(polar_filter):
    """Fixture of the #2862 closure test (also drives
    ``scripts/plot/plot_latlon_wind_lift_closure.py``): the 16x32 L8 lat-lon
    model and state and the ZM CMT on-minus-off cell tendencies (fp64)."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
        face_to_cell_winds)
    from legoesm.grids.latlon import create_latlon_grid

    nlat, nlon = 16, 32
    grid = create_latlon_grid(nlat, nlon, dtype=jnp.float64)
    sigma = make_hybrid_levels(NLEV)
    model = CGridLatLonPrimitiveEquationModel(
        grid, sigma, dt=DT, config=CGridLatLonPrimitiveEquationConfig(
            use_polar_filter=polar_filter, polar_filter_cutoff_deg=35.9041))
    rng = np.random.default_rng(0)
    s2, s3 = (nlat, nlon), (nlat, nlon, NLEV)
    T = jnp.asarray(np.broadcast_to(300.0 - 60.0 * np.linspace(0, 1, NLEV)[::-1], s3)
                    + rng.normal(0, 0.3, s3))
    q_v = jnp.asarray(np.broadcast_to(18e-3 * np.exp(-3 * np.linspace(0, 1, NLEV)[::-1]), s3)
                      * (1 + 0.05 * rng.normal(0, 1, s3)))
    p_s = jnp.asarray(1.0e5 + 800.0 * rng.normal(0, 1, s2))
    shear = np.linspace(2.0, -0.5, NLEV)
    lat_u = np.asarray(grid.lat)[:, None, None]
    lon_u = (np.arange(nlon + 1) * float(grid.dlon))[None, :, None]
    u_f = jnp.asarray((10 * np.cos(lat_u) + 5 * np.sin(2 * lon_u)) * shear
                      + rng.normal(0, 1.0, (nlat, nlon + 1, NLEV)))
    u_f = u_f.at[:, -1].set(u_f[:, 0])
    v_f = jnp.asarray(4 * np.sin(np.asarray(grid.lon))[None, :, None]
                      * np.cos(np.asarray(grid.lat_v))[:, None, None] * shear[::-1]
                      + rng.normal(0, 1.0, (nlat + 1, nlon, NLEV)))
    v_f = model.wall_v(v_f)
    u_c, v_c = face_to_cell_winds(u_f, v_f)
    config = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=nlat, nlev=NLEV),
        dycore=DycoreConfig(model_type="hydrostatic"),
        convection="zhang_mcfarlane", radiation="none", microphysics="none")
    z2, z3 = jnp.zeros(s2), jnp.zeros(s3)

    def step(cmt):
        pipe = build_physics_pipeline(grid, sigma, config)
        pipe.f_land = jnp.where(jnp.asarray(grid.lon2d) > np.pi, 1.0, 0.0)
        pipe.convection_config = pipe.convection_config._replace(enable_cmt=cmt)
        return pipe.physics_step_no_rad(
            T, p_s, q_v, z3, z3, None, u_c, v_c, jnp.full(s2, 302.0), z2,
            jnp.asarray(grid.lat2d), DT, z3, z2, z2, z2, z2, z2,
            pblh_prev=jnp.full(s2, 3000.0))

    on, off = step(True), step(False)
    return SimpleNamespace(
        grid=grid, sigma=sigma, model=model, u_f=u_f, v_f=v_f, p_s=p_s,
        du=on.du_dt - off.du_dt, dv=on.dv_dt - off.dv_dt,
        heat=constants.c_pd * (on.dT_dt - off.dT_dt))


@pytest.mark.parametrize("polar_filter", [False, True])
def test_zm_cmt_latlon_face_lift_closes(fp64, polar_filter):
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_trisk_kinetic_energy)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_face_ke_weights)

    cs = zm_cmt_latlon_lift_case(polar_filter)
    grid, sigma, model = cs.grid, cs.sigma, cs.model
    u_f, v_f, p_s, du, dv, heat = cs.u_f, cs.v_f, cs.p_s, cs.du, cs.dv, cs.heat
    assert (model._polar_mask is not None) == polar_filter
    du_f, dv_f, dT_lift = model.lift_wind_increment(
        DT * du, DT * dv, u_f, v_f, p_s, own_polar_masks=True)
    du_f, dv_f = du_f / DT, dv_f / DT
    heat = heat + constants.c_pd * dT_lift / DT
    dp = sigma.layer_thickness_dp(p_s)
    w = jnp.asarray(grid.area)[..., None] * dp / constants.g
    A_u, A_v = latlon_face_ke_weights(grid)

    def ke(uu, vv):
        return latlon_trisk_kinetic_energy(uu, vv, A_u, A_v, grid.area)

    dke_face = (ke(u_f + DT * du_f, v_f + DT * dv_f) - ke(u_f, v_f)) / DT
    area = float(jnp.sum(grid.area))
    seten = float(jnp.sum(w * heat)) / area
    assert seten > 1e-2                       # CMT acts (non-vacuous)
    # closes per column against the face TRiSK KE (the norm the core carries)
    col = jnp.sum(w * (heat + dke_face), axis=-1) / grid.area
    # round-off scale = the largest column heating (T1 vote A/A/A)
    col_heat = float(jnp.max(jnp.sum(w * jnp.abs(heat), axis=-1) / grid.area))
    assert float(jnp.max(jnp.abs(col))) < 1e-12 * col_heat
    assert abs(float(jnp.sum(w * (heat + dke_face))) / area) < 1e-12 * seten
    # the face column momentum is closed at every face
    dp_pad = jnp.concatenate([dp[:, -1:], dp], axis=1)
    dp_u = 0.5 * (dp_pad[:, :-1] + dp_pad[:, 1:])
    dp_u = jnp.concatenate([dp_u, dp_u[:, :1]], axis=1)
    dp_v = jnp.concatenate([dp[:1], 0.5 * (dp[:-1] + dp[1:]), dp[-1:]], axis=0)
    # (round-off scale = the largest face column |momentum|, as T1: a face
    # the filter only touches at FFT round-off has no meaningful own scale)
    for d, m in ((du_f, dp_u), (dv_f, dp_v)):
        res = float(jnp.max(jnp.abs(jnp.sum(d * m, -1))))
        assert res < 1e-10 * float(jnp.max(jnp.sum(jnp.abs(d) * m, -1)))
    # the filter changes the lifted increment where it acts (non-vacuous ON)
    if polar_filter:
        raw = model.lift_wind_increment(DT * du, DT * dv, u_f, v_f, p_s)[0]
        assert float(jnp.max(jnp.abs(raw / DT - du_f))) > 1e-3 * float(
            jnp.max(jnp.abs(du_f)))

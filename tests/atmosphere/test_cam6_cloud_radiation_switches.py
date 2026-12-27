"""Default-off CAM6 cloud optics: liquid table and smooth Mitchell ice cap."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.clouds import subcolumns as sub
from legoesm.atmosphere.physics.clouds.config import CloudConfig, build_cloud_config
from legoesm.atmosphere.physics.radiation import integration as rad_int
from legoesm.atmosphere.physics.radiation.config import RadiationConfig
from legoesm.atmosphere.physics.radiation.rrtmgp import rrtmgp as rrtmgp_mod
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import cam6_liquid_optics as clo
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import cloud_optics
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_cloud_optics as L
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import mitchell_ice_optics as mio
from legoesm.driver.config import ExperimentConfig
from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment

jax.config.update("jax_enable_x64", True)

# ---- synthetic liquid table: 3 shapes x 4 slopes, values varying in both ----
_MU = np.array([2.0, 5.0, 12.0])
_LAM = np.array([[4.0e6, 1.0e6, 3.0e5, 1.0e5]] * 3) * np.array([[1.0], [1.5], [2.5]])
_B14 = 1.0 + 0.05 * np.arange(14)[:, None, None]
_B16 = 1.0 + 0.03 * np.arange(16)[:, None, None]
_SHAPE = (np.arange(3)[:, None] + 1.0) * (np.arange(4)[None, :] + 2.0)
_LIQ = clo.Cam6LiquidOptics(
    g_mu=jnp.asarray(_MU), g_lambda=jnp.asarray(_LAM),
    sw_ext=jnp.asarray(20.0 * _B14 * _SHAPE), sw_ssa=jnp.asarray(0.99 - 0.004 * _B14 * _SHAPE),
    sw_asm=jnp.asarray(0.70 + 0.01 * _B14 * _SHAPE), lw_abs=jnp.asarray(8.0 * _B16 * _SHAPE))
# numpy, as the real loader returns it (a traced band index must still work)
_ICE = mio.MitchellIceOptics(
    d_eff=np.asarray([5.0, 50.0, 500.0]),
    sw_ext=np.full((14, 3), 30.0), sw_ssa=np.full((14, 3), 0.9),
    sw_asm=np.full((14, 3), 0.8), lw_abs=np.full((16, 3), 20.0))
_R = jnp.array([[6e-6, 10e-6, 14e-6], [8e-6, 12e-6, 20e-6]])
_MUC = jnp.array([[2.0, 3.5, 7.0], [2.0, 9.0, 4.0]])
_PATH = jnp.array([[0.0, 0.05, 0.1], [0.02, 0.0, 0.08]])     # kg/m2, two off cells


def _solver(monkeypatch, **exp):
    monkeypatch.setattr(clo, "load_cam6_liquid_optics", lambda path, dtype=None: _LIQ)
    monkeypatch.setattr(mio, "load_mitchell_ice_optics", lambda path, dtype=None: _ICE)
    cfg = rrtmgp_config_from_experiment(ExperimentConfig(**exp), include_clouds=True)
    rrtmgp_mod._legoesm_optics_cache.clear()
    return rrtmgp_mod.RRTMGP.from_legoesm_config(cfg)


_LIQ_ON = dict(rrtmgp_liquid_optics="cam6_gammadist", rrtmgp_cam6_liquid_file="unused.nc")


def _lamc():
    return (_MUC + 3.0) / (2.0 * _R)


def test_liquid_table_reaches_cloud_optics_and_matches_the_all_band_port(monkeypatch):
    """Builder -> optics object -> cloud optics.  Hard limit: the liquid phase
    equals the all-band CAM port (oracle-tested in test_cam6_liquid_optics) at
    lambda = (mu+3)/(2 r).  Fails if any link is removed (RRTMGP's table answers)."""
    s = _solver(monkeypatch, **_LIQ_ON)
    assert s.optics_lib.cam6_liquid is _LIQ
    z = jnp.zeros_like(_PATH)
    tau, tau_w, tau_w_g, _ = clo.cam6_liquid_sw_optics(_LIQ, _PATH, _lamc(), _MUC)
    absod = clo.cam6_liquid_lw_abs_od(_LIQ, _PATH, _lamc(), _MUC)
    size = cloud_optics.LiquidSize(_R, _MUC)
    for b in (0, 3, 13):
        sw = s.optics_lib.cloud_properties_fn(b, False)(size, _PATH, z + 30e-6, z)
        np.testing.assert_allclose(sw["optical_depth"], tau[b], rtol=1e-12)
        on = np.asarray(_PATH) > 0
        np.testing.assert_allclose(np.asarray(sw["ssa"])[on], np.asarray(tau_w[b] / tau[b])[on], rtol=1e-12)
        np.testing.assert_allclose(np.asarray(sw["asymmetry_factor"])[on],
                                   np.asarray(tau_w_g[b] / tau_w[b])[on], rtol=1e-12)
        assert not np.asarray(sw["optical_depth"])[~on].any()
    for b in (0, 7, 15):
        lw = s.optics_lib.cloud_properties_fn(b, True)(size, _PATH, z + 30e-6, z)
        np.testing.assert_allclose(lw["optical_depth"], absod[b], rtol=1e-12)


def test_default_keeps_the_rrtmgp_liquid_table(monkeypatch):
    s = _solver(monkeypatch)
    assert s.optics_lib.cam6_liquid is None
    z = jnp.zeros_like(_PATH)
    lk = L.from_data_file(rrtmgp_mod._DEFAULT_SW_CLOUD)
    got = s.optics_lib.cloud_properties_fn(3, False)(_R, _PATH, z + 30e-6, z)
    want = cloud_optics.compute_optical_properties(lk, _PATH, z, _R, z + 30e-6, ibnd=3)
    for k in want:
        assert np.array_equal(np.asarray(got[k]), np.asarray(want[k]))


def test_liquid_optics_refuse_a_missing_shape(monkeypatch):
    lk = L.from_data_file(rrtmgp_mod._DEFAULT_SW_CLOUD)
    z = jnp.zeros_like(_PATH)
    with pytest.raises(ValueError, match="droplet shape"):
        cloud_optics.compute_optical_properties(lk, _PATH, z, _R, z + 30e-6, ibnd=3, cam6_liquid=_LIQ)
    s = _solver(monkeypatch, **_LIQ_ON)
    with pytest.raises(ValueError, match="cloud_liq_mu"):
        s.solve_columns(**_column_inputs())


def test_off_cell_with_zero_radius_has_a_finite_gradient():
    """A clear cell handed radius 0 must not poison the radius gradient."""
    lk = L.from_data_file(rrtmgp_mod._DEFAULT_SW_CLOUD)
    path = jnp.array([[0.0, 0.05]])
    z = jnp.zeros_like(path)

    def f(r):
        return cloud_optics.compute_optical_properties(
            lk, path, z, cloud_optics.LiquidSize(r, z + 3.5), z + 30e-6, ibnd=2,
            cam6_liquid=_LIQ)["optical_depth"].sum()
    g = jax.grad(f)(jnp.array([[0.0, 9e-6]]))
    assert np.isfinite(g).all() and float(g[0, 0]) == 0.0 and float(g[0, 1]) != 0.0


def test_gradient_through_the_liquid_table_is_finite_and_nonzero():
    lk = L.from_data_file(rrtmgp_mod._DEFAULT_SW_CLOUD)
    z = jnp.zeros((1, 1))

    def f(r, mu):
        return cloud_optics.compute_optical_properties(
            lk, z + 0.05, z, cloud_optics.LiquidSize(r, mu), z + 30e-6, ibnd=2,
            cam6_liquid=_LIQ)["optical_depth"].sum()
    r0, mu0 = jnp.full((1, 1), 9e-6), jnp.full((1, 1), 3.5)
    for g in jax.grad(f, argnums=(0, 1))(r0, mu0):
        assert np.isfinite(g).all() and float(jnp.abs(g).sum()) > 0
    check_grads(lambda m: f(r0, m), (mu0,), order=1, modes=("rev",), rtol=1e-4)


def _column_inputs():
    ncol, nlev = 2, 8
    p_half = jnp.broadcast_to(jnp.array([225.5, 503.0, 1.5e3, 5e3, 1.5e4, 3.5e4, 6e4, 8.5e4, 1e5]),
                              (ncol, nlev + 1))
    return dict(T=jnp.broadcast_to(jnp.array([255., 240., 225., 215., 220., 250., 275., 290.]), (ncol, nlev)),
                p_full=0.5 * (p_half[:, 1:] + p_half[:, :-1]), p_half=p_half,
                sfc_temperature=jnp.full((ncol,), 290.0), q_v=jnp.full((ncol, nlev), 3e-6),
                cos_zenith=jnp.full((ncol,), 0.6),
                cloud_path_liq=jnp.zeros((ncol, nlev)).at[:, 6].set(0.05),
                cloud_path_ice=jnp.zeros((ncol, nlev)).at[:, 4].set(0.02).at[:, 5].set(0.01),
                cloud_r_eff_liq=jnp.full((ncol, nlev), 10e-6), cloud_r_eff_ice=jnp.full((ncol, nlev), 30e-6))


def test_liquid_solve_closes_the_layer_energy_budget(monkeypatch):
    """RULE 0: with the CAM liquid table, every layer's heating equals its net
    flux convergence (SW and LW); the fluxes differ from the default solve; the
    default solve ignores a shape it is handed."""
    from legoesm.atmosphere.physics.radiation.rrtmgp import constants as C
    inp = _column_inputs()
    mu = jnp.full(inp["T"].shape, 3.5)
    dp = np.asarray(inp["p_half"][:, 1:] - inp["p_half"][:, :-1])
    cam = _solver(monkeypatch, **_LIQ_ON).solve_columns(**inp, cloud_liq_mu=mu)
    base = _solver(monkeypatch)
    ref = base.solve_columns(**inp)
    ref_mu = base.solve_columns(**inp, cloud_liq_mu=mu)
    for sw in (True, False):
        dn, up, hr = ((cam.sw_flux_down, cam.sw_flux_up, cam.sw_heating_rate) if sw
                      else (cam.lw_flux_down, cam.lw_flux_up, cam.lw_heating_rate))
        net = np.asarray(dn - up)
        gap = (net[:, :-1] - net[:, 1:]) - np.asarray(hr) * dp * C.CP_D / C.G
        assert np.max(np.abs(gap)) < 1e-6, gap
    assert not np.allclose(np.asarray(cam.sw_flux_up[:, 0]), np.asarray(ref.sw_flux_up[:, 0]), rtol=1e-6)
    assert np.array_equal(np.asarray(ref.sw_flux_up), np.asarray(ref_mu.sw_flux_up))
    assert np.array_equal(np.asarray(ref.lw_flux_up), np.asarray(ref_mu.lw_flux_up))


# ---- Mitchell cloud-ice LW cap ----

def _ice_lw(solver, path):
    z = jnp.zeros_like(path)
    return np.asarray(solver.optics_lib.cloud_properties_fn(5, True)(
        z + 10e-6, z, z + 40e-6, path)["optical_depth"])


_ICE_ON = dict(rrtmgp_ice_optics="cam6_mitchell", rrtmgp_mitchell_ice_file="unused.nc")
# raw absorption depth 20*path at [0, 49, 50, 51, 100]
_CAP_PATH = jnp.array([[0.0, 2.45, 2.5, 2.55, 5.0]])


# smooth-cap gaps at the default width 0.25, per case (raw depth 0, 49, 50, 51, 100)
_CAP_GAP = np.array([0.0, -0.004537481979451, -0.173286795139986, -0.004537481979451, 0.0])


def test_ice_lw_cap_hard_limit_and_default_gap(monkeypatch):
    """cloud_rad_props.F90:654, min(abs_od, 50): width 0 is CAM's hard min;
    the default width keeps the recorded per-case gap."""
    raw = 20.0 * np.asarray(_CAP_PATH)
    hard = np.minimum(raw, 50.0)
    got = _ice_lw(_solver(monkeypatch, **_ICE_ON, rrtmgp_ice_lw_cap_width=0.0), _CAP_PATH)
    np.testing.assert_allclose(got, hard, rtol=1e-12)
    got = _ice_lw(_solver(monkeypatch, **_ICE_ON), _CAP_PATH)
    np.testing.assert_allclose(got - hard, _CAP_GAP[None], rtol=1e-6, atol=1e-12)


def test_ice_lw_cap_is_taken_before_the_snow_overlap_weight(monkeypatch):
    """CAM caps the in-cloud depth, then weights it (cloud_rad_props.F90:654,
    radiation.F90:1065): weight 0.1 on raw depth 100 gives 5, not 10; and the
    cap width is part of the optics cache key."""
    hard = _solver(monkeypatch, **_ICE_ON, rrtmgp_ice_lw_cap_width=0.0)
    path = jnp.array([[0.1 * 5.0]])                                   # weighted path: raw depth 100 in cloud
    z = jnp.zeros_like(path)
    got = hard.optics_lib.cloud_properties_fn(5, True)(
        z + 10e-6, z, cloud_optics.IceSize(z + 40e-6, z + 0.1), path)["optical_depth"]
    np.testing.assert_allclose(got, 5.0, rtol=1e-12)
    # smooth default: the weighted depth is weight * softmin(in-cloud depth, 50), never negative
    soft = _solver(monkeypatch, **_ICE_ON)
    w = jnp.array([[1.0e-6, 0.1, 1.0]])
    got = np.asarray(soft.optics_lib.cloud_properties_fn(5, True)(
        w * 0 + 10e-6, w * 0, cloud_optics.IceSize(w * 0 + 40e-6, w), w * 2.5)["optical_depth"])
    np.testing.assert_allclose(got, np.asarray(w) * (50.0 + _CAP_GAP[2]), rtol=1e-9)
    assert (got > 0).all()
    k = rrtmgp_mod.RRTMGP._optics_cache_key
    c = rrtmgp_config_from_experiment(ExperimentConfig(**_ICE_ON), include_clouds=True)
    assert k(c) != k(c._replace(ice_lw_cap_width=0.0))


def test_ice_lw_cap_gradient_at_the_default_width():
    f = lambda raw: mio.cap_lw_abs_od(raw, 50.0, 0.25).sum()
    x = jnp.array([10.0, 49.5, 50.0, 50.5])
    g = jax.grad(f)(x)
    assert np.isfinite(g).all() and (np.asarray(g) > 0).all()
    check_grads(f, (x,), order=2, modes=("rev",))
    out = mio.cap_lw_abs_od(jnp.asarray([1.0e6], jnp.float32), jnp.float32(50.0), 0.25)
    assert out.dtype == jnp.float32 and float(out[0]) == 50.0          # no cancellation far above


def test_ice_lw_cap_is_never_negative_at_any_accepted_width():
    """The offset smooth form gives f(0) = 0 and f > 0 above it at the widest
    accepted width (the plain softplus form gives -0.067 at 0, width 10)."""
    raw = jnp.array([0.0, 1.0e-6, 0.01, 1.0, 49.0, 1.0e3])
    for w in (0.25, 1.0, 10.0):
        out = np.asarray(mio.cap_lw_abs_od(raw, 50.0, w))
        assert out[0] == 0.0 and (out[1:] > 0).all() and (np.diff(out) > 0).all(), (w, out)


def test_ice_lw_cap_is_taken_before_the_mcica_mask(monkeypatch):
    """A smooth McICA mask m multiplies the ice path, so the cap weight is
    sampled with it: m min(p a, 50).  Pinned mask 0.5, in-cloud raw depth 100,
    hard cap: the McICA solve equals the plain solve of path 0.5 p with cap
    weight 0.5 (with an unsampled weight it would see min(50, 50))."""
    monkeypatch.setattr(sub, "generate_subcolumns",
                        lambda cf, n, shift=None, width=None: jnp.full((n,) + cf.shape, 0.5))
    s = _solver(monkeypatch, **_ICE_ON, rrtmgp_ice_lw_cap_width=0.0)
    inp = _column_inputs()
    ice = jnp.zeros_like(inp["cloud_path_ice"]).at[:, 4].set(5.0)
    one = jnp.ones_like(ice)
    inp.update(cloud_path_liq=jnp.zeros_like(ice))
    ref = s.solve_columns(**{**inp, "cloud_path_ice": 0.5 * ice}, cloud_ice_weight=0.5 * one)
    # no weight handed (no snow): the solver carries 1 and samples it; also
    # with the clear-sky diagnostics on
    for clr in (False, True):
        mc = s.solve_columns(**{**inp, "cloud_path_ice": ice}, clear_sky=clr,
                             mcica_cloud_fraction=0.5 * one, mcica_mask_width=0.1)
        np.testing.assert_allclose(np.asarray(mc.lw_flux_up), np.asarray(ref.lw_flux_up), rtol=1e-10)
        np.testing.assert_allclose(np.asarray(mc.lw_flux_down), np.asarray(ref.lw_flux_down), rtol=1e-10)


def test_max_random_lane_hands_the_mask_as_ice_cap_weight(monkeypatch):
    """max_random subcolumns: the solver gets the subcolumn mask as the
    Mitchell ice cap weight (absent with the RRTMGP ice table)."""
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    monkeypatch.setattr(sub, "generate_subcolumns",
                        lambda cf, n, shift=None, width=None: jnp.full((n,) + cf.shape, 0.3))
    q = jnp.asarray(_Q)
    cc = CloudConfig(scheme="sundqvist", cloud_vertical_overlap_optics="max_random",
                     cloud_subcolumn_mask_width=0.1)
    on = _backend_paths(cc, monkeypatch, q, rrtmgp=RRTMGPConfig(ice_optics="cam6_mitchell"))
    off = _backend_paths(cc, monkeypatch, q)
    assert "cloud_ice_weight" not in off
    w = np.asarray(on["cloud_ice_weight"])
    assert w.shape == np.asarray(on["cloud_path_ice"]).shape
    np.testing.assert_allclose(w, 0.3, rtol=1e-12)
    # two_region: the mask is inside the gamma scaling of the path; the cap
    # weight is still the mask
    tr = _backend_paths(cc._replace(cloud_optics_inhomogeneity="two_region"), monkeypatch, q,
                        rrtmgp=RRTMGPConfig(ice_optics="cam6_mitchell"))
    np.testing.assert_allclose(np.asarray(tr["cloud_ice_weight"]), 0.3, rtol=1e-12)


_G = constants.g
_DP = jnp.array([[2.0e3, 5.0e3, 1.0e4, 1.0e4, 5.0e3]])
_CF = jnp.array([[2.0e-5, 5.0e-4, 0.01, 0.5, 1.0]])
_Q = jnp.array([[1.0e-6, 1.0e-5, 2.0e-4, 1.0e-3, 0.0]])      # grid-mean kg/kg


class _Stop(Exception):
    pass


def _backend_paths(cc, monkeypatch, q_cloud, **rad):
    """What the real radiation backend hands the solver, cloud fraction pinned."""
    seen = {}

    class _Solver:
        def solve_columns(self, **kw):
            seen.update(kw)
            raise _Stop()

    ncol, nlev = 1, 5
    p_half = jnp.concatenate([jnp.array([[2.0e4]]), 2.0e4 + jnp.cumsum(_DP, axis=1)], axis=1)
    cfg = RadiationConfig(scheme="rrtmgp", cloud_scheme="sundqvist", cloud_config=cc, **rad)
    real = rad_int.compute_cloud_properties
    monkeypatch.setattr(rad_int, "compute_cloud_properties",
                        lambda *a, **k: real(*a, **k)._replace(cloud_fraction=_CF))
    with pytest.raises(_Stop):
        rad_int._call_radiation_backend(
            cfg, T=jnp.full((ncol, nlev), 280.0), p_full=0.5 * (p_half[:, 1:] + p_half[:, :-1]),
            p_half=p_half, sfc_temperature=jnp.full(ncol, 285.0), lat=jnp.zeros(ncol),
            q_v=jnp.full((ncol, nlev), 1e-3), insolation=jnp.zeros(ncol),
            q_cloud=q_cloud, q_ice=jnp.zeros((ncol, nlev)), rrtmgp_solver=_Solver())
    return seen


def test_floor_at_cams_value_is_cams_division():
    """cloud_diagnostics.F90:391: q / max(1e-4, cld) (the 5 g/kg cap lives in
    main's conv-water path, cloud_fraction.cam6 conv_water_in_rad)."""
    lwp, iwp = _Q * _DP / _G, 0.3 * _Q * _DP / _G
    got = sub.in_cloud_paths(_CF, lwp, iwp, cf_floor=1.0e-4)
    want = np.asarray(lwp) / np.maximum(1.0e-4, np.asarray(_CF))
    np.testing.assert_allclose(got[0], want, rtol=1e-13)
    np.testing.assert_allclose(got[1], 0.3 * want, rtol=1e-13)
    assert np.asarray(got[0])[0, 4] == 0.0


def test_defaults_are_the_pre_switch_paths():
    lwp, iwp = _Q * _DP / _G, 0.3 * _Q * _DP / _G
    a = sub.in_cloud_paths(_CF, lwp, iwp)
    cc = CloudConfig(scheme="sundqvist")
    b = sub.in_cloud_paths(_CF, lwp, iwp, cf_floor=float(cc.rad_incloud_cf_floor))
    assert cc.rad_incloud_cf_floor == 1.0e-3
    want = (lwp / jnp.maximum(_CF, 1.0e-3), iwp / jnp.maximum(_CF, 1.0e-3))
    for x, y, w in zip(a, b, want):
        assert np.array_equal(np.asarray(x), np.asarray(w))
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_backend_applies_the_configured_floor(monkeypatch):
    """The floor reaches the paths the solver is handed (fails with the
    forwarding removed); without subcolumns it is refused, not ignored."""
    q = jnp.asarray(_Q)
    mk = lambda **kw: CloudConfig(scheme="sundqvist", cloud_vertical_overlap_optics="mcica",
                                  cloud_subcolumn_mask_width=0.0, **kw)
    base = _backend_paths(mk(), monkeypatch, q)
    cam = _backend_paths(mk(rad_incloud_cf_floor=1.0e-4), monkeypatch, q)
    lwp = np.asarray(base["cloud_path_liq"]) * np.maximum(np.asarray(_CF), 1.0e-3)   # the grid-mean path
    np.testing.assert_allclose(cam["cloud_path_liq"], lwp / np.maximum(np.asarray(_CF), 1.0e-4), rtol=1e-12)
    assert not np.allclose(np.asarray(cam["cloud_path_liq"]), np.asarray(base["cloud_path_liq"]))
    with pytest.raises(ValueError, match="in-cloud"):
        _backend_paths(CloudConfig(scheme="sundqvist", rad_incloud_cf_floor=1.0e-4), monkeypatch, q)


def test_mpas_lane_forwards_the_incloud_floor():
    from legoesm.driver.model_driver import _standalone_cloud_config

    class _Cfg:
        cloud_rad_incloud_cf_floor = 1.0e-4

    assert _standalone_cloud_config(_Cfg(), "sundqvist").rad_incloud_cf_floor == 1.0e-4
    assert build_cloud_config("sundqvist").rad_incloud_cf_floor == 1.0e-3




def _default_reference_outputs():
    """Inputs also executable on pre-extraction main, without any new fields.

    Capture full column flux/heating arrays (including clear-sky diagnostics),
    plain and McICA solves, and cloud radii on tracer/aerosol number paths.
    Thin ice exercises the existing aerosol branch below SAM's ice threshold.
    """
    from legoesm.atmosphere.physics.clouds.cloud_fraction import compute_cloud_properties
    from tests.unit import _cam6_rad_columns as cc

    out = {}
    cfg = rrtmgp_config_from_experiment(ExperimentConfig(), include_clouds=True)
    rrtmgp_mod._legoesm_optics_cache.clear()
    solver = rrtmgp_mod.RRTMGP.from_legoesm_config(cfg)
    inp = _column_inputs()
    for mcica in (False, True):
        extra = (dict(mcica_cloud_fraction=jnp.full_like(inp["T"], 0.5),
                      mcica_mask_width=0.1) if mcica else {})
        result = solver.solve_columns(**inp, clear_sky=True, **extra)
        for k, v in result._asdict().items():
            if v is not None:
                out[f"solve_{mcica}_{k}"] = np.asarray(v)
    c = cc.columns(6)
    for aerosol in (False, True):
        for thin in (False, True):
            props = compute_cloud_properties(
                c["T"], c["p_full"], c["q_v"], c["p_half"][:, 1:] - c["p_half"][:, :-1],
                cc.cloud_config(), q_cloud=c["q_c"],
                q_ice=jnp.full_like(c["q_i"], 1e-16) if thin else c["q_i"],
                n_ice=jnp.full_like(c["n_i"], 5e-7) if thin else c["n_i"],
                n_cloud=c["n_c_tracer"], n_cloud_in_cloud=aerosol,
                cloud_fraction_override=c["alst"], lat=c["lat"],
                conv_mass_flux_up=c["conv_mass_flux_up"], conv_icwmr=c["conv_icwmr"],
                p_half=c["p_half"], clubb_config=cc.CLUBB,
                mg2_ice_dcs_m=500e-6, mg2_ice_slope_log_width=0.01)
            for k in ("r_eff_liq", "r_eff_ice", "lwp", "iwp", "ast"):
                out[f"cloud_{aerosol}_{thin}_{k}"] = np.asarray(getattr(props, k))
    return out


@pytest.fixture(scope="module")
def main_reference(tmp_path_factory):
    """Run pinned main in a separate process; follow the existing git-archive
    comparison pattern in test_si3_o6_rdgrft_cor._parent_rheo_leaves.
    No captured binary is required before the test can run.
    """
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    tmp = tmp_path_factory.mktemp("cam6_main_reference")
    parent = tmp / "main"
    parent.mkdir()
    archive = subprocess.run(
        ["git", "archive", "42d7eb86c7", "src", "packages",
         "tests/__init__.py", "tests/unit/__init__.py", "tests/unit/_cam6_rad_columns.py"],
        cwd=root, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(parent)], input=archive, check=True)
    # The longwave source of a layer was corrected after the pin.  The pinned tree
    # gets that one correction, so every other default still has to match.
    rte = "packages/atmosphere/legoesm/atmosphere/physics/radiation/rrtmgp/rte/"
    formula = rte + "monochromatic_two_stream.py"
    (parent / formula).write_bytes((root / formula).read_bytes())
    solver = parent / rte / "two_stream.py"
    call = "lw_diffusive_factor=lw_diffusive_factor,\n  )\n  src_and_properties["
    assert solver.read_text().count(call) == 1
    solver.write_text(solver.read_text().replace(call, call.replace(
        "\n  )", "\n      layer_src=planck_srcs['planck_src'],\n  )")))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        str(p) for p in (parent / "src", parent, *sorted((parent / "packages").iterdir()))),
        "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "1"}
    child = r"""
import importlib.util
import pathlib
import sys
import numpy as np
spec = importlib.util.spec_from_file_location('reference_inputs', sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
out = m._default_reference_outputs()
root = pathlib.Path.cwd().resolve()
for name, module in tuple(sys.modules.items()):
    path = getattr(module, '__file__', None)
    if name.startswith('legoesm.') and path:
        assert pathlib.Path(path).resolve().is_relative_to(root), (name, path)
np.savez(sys.argv[2], source_commit=np.asarray('42d7eb86c7'), **out)
"""
    output = tmp / "reference.npz"
    subprocess.run([sys.executable, "-c", child, str(Path(__file__).resolve()), str(output)],
                   cwd=parent, env=env, check=True)
    with np.load(output) as ref:
        assert str(ref["source_commit"]) == "42d7eb86c7"
        return {k: ref[k] for k in ref.files if k != "source_commit"}


def test_defaults_are_bitwise_pre_extraction_main(main_reference):
    """Default-off dtype, shape AND bytes must match pinned main (with today's
    longwave layer source), including signed zeros. Independent archived package
    imports are checked in child.
    """
    out = _default_reference_outputs()
    assert set(main_reference) == set(out)
    for k, actual in out.items():
        expected = main_reference[k]
        assert actual.dtype == expected.dtype, k
        assert actual.shape == expected.shape, k
        assert actual.tobytes() == expected.tobytes(), k


def test_main_byte_reference_rejects_enabled_optics(monkeypatch, main_reference):
    """Positive activation control: changing optics must break the OFF reference."""
    inp = _column_inputs()
    solver = _solver(monkeypatch, **_LIQ_ON, **_ICE_ON)
    result = solver.solve_columns(**inp, cloud_liq_mu=jnp.full_like(inp["T"], 3.5), clear_sky=True)
    for k in ("sw_flux_up", "lw_flux_up"):
        actual, expected = np.asarray(getattr(result, k)), main_reference[f"solve_False_{k}"]
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() != expected.tobytes(), k


def test_liquid_validation_and_cli():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args

    for kw, msg in (
        (dict(rrtmgp_liquid_optics="gamma"), "rrtmgp_liquid_optics"),
        (dict(rrtmgp_liquid_optics="cam6_gammadist", radiation="rrtmg"), "rrtmgp_cam6_liquid_file"),
        (dict(rrtmgp_liquid_optics="cam6_gammadist", rrtmgp_cam6_liquid_file="x", radiation="gray"),
         "rrtmgp_liquid_optics"),
        (dict(rrtmgp_liquid_optics="cam6_gammadist", rrtmgp_cam6_liquid_file="x"), "native MPAS column"),
        (dict(rrtmgp_ice_lw_cap_width=-1.0), "rrtmgp_ice_lw_cap_width"),
        (dict(rrtmgp_ice_lw_cap_width=11.0), "rrtmgp_ice_lw_cap_width"),
        (dict(cloud_rad_incloud_cf_floor=0.0), "cloud_rad_incloud_cf_floor"),
        (dict(cloud_rad_incloud_cf_floor=1.0e-4), "native MPAS column"),      # default lane is not MPAS
        (dict(cloud_rad_incloud_cf_floor=1.0e-4, radiation="gray"), "rrtmg/rrtmgp"),
        (dict(cloud_rad_incloud_cf_floor=1.0e-4, cloud_scheme="none"), "needs clouds in radiation"),
    ):
        with pytest.raises(ValueError, match=msg):
            ExperimentConfig(**kw).validate_strict()
    for kw, msg in ((dict(liquid_optics="x"), "unknown RRTMGP cloud liquid optics"),
                    (dict(liquid_optics="cam6_gammadist"), "cam6_liquid_file")):
        with pytest.raises(ValueError, match=msg):
            rrtmgp_mod.RRTMGP._build_optics_and_vmr(
                rrtmgp_config_from_experiment(ExperimentConfig())._replace(**kw))
    p = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(p.parse_args(["--dataset", "analytical"]), p))
    assert (cfg.rrtmgp_liquid_optics, cfg.rrtmgp_cam6_liquid_file,
            cfg.cloud_cam6_rad_prognostic_nc, cfg.rrtmgp_ice_lw_cap_width) == ("rrtmgp", "", False, 0.25)
    assert cfg.cloud_rad_incloud_cf_floor is None
    cfg = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--rrtmgp-liquid-optics", "cam6_gammadist",
         "--rrtmgp-cam6-liquid-file", "/x/F.nc", "--rrtmgp-ice-optics", "cam6_mitchell",
         "--rrtmgp-mitchell-ice-file", "/x/ice.nc", "--rrtmgp-ice-lw-cap-width", "0.0",
         "--cloud-cam6-rad-prognostic-nc", "--cloud-rad-incloud-cf-floor", "1e-4"]), p))
    r = rrtmgp_config_from_experiment(cfg)
    assert (r.liquid_optics, r.cam6_liquid_file, r.ice_optics, r.mitchell_ice_file, r.ice_lw_cap_width) == (
        "cam6_gammadist", "/x/F.nc", "cam6_mitchell", "/x/ice.nc", 0.0)
    assert cfg.cloud_cam6_rad_prognostic_nc
    assert cfg.cloud_rad_incloud_cf_floor == 1.0e-4

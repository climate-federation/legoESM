"""CAM6 cloud-radiation switches, each off by default:
``rrtmgp_liquid_optics="cam6_gammadist"`` (CAM6 gamma-distribution liquid table),
``cloud_rad_incloud_cf_floor`` (CAM's floor on the cloud fraction dividing the water
path radiation sees) and ``rrtmgp_ocean_emissivity`` (open water); the Mitchell cloud
ice carries CAM's cap of 50 on its LW absorption depth."""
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


def _cam_path(q, cf, dp):
    """cloud_diagnostics.F90:391-398."""
    return np.minimum(np.asarray(q) / np.maximum(1.0e-4, np.asarray(cf)), 5.0e-3) * np.asarray(dp) / _G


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


# ---- open-water emissivity, wiring, validation, CLI ----

def test_sea_radiating_surface_adds_the_open_water_tiles_own_change():
    """Limits, and the solver boundary eps*sigma*T^4 + (1-eps)*La moves by
    exactly (1-sic)*(E_ocean-E_ice)*(sigma*SST^4 - La): the open water's own
    grey-body change at ITS temperature, at any La and any ice temperature."""
    from legoesm.driver.model_driver import land_radiating_surface, sea_radiating_surface
    sb = constants.sigma_sb
    sic = jnp.array([0.0, 0.25, 0.7, 1.0])
    sst = jnp.array([290.0, 272.0, 271.5, 271.35])
    t_ice = jnp.array([260.0, 255.0, 240.0, 235.0])
    t_sea = sst + sic * (t_ice - sst)                      # the lane's linear blend
    T, eps = sea_radiating_surface(t_sea, 0.98, 1.0, sic, sst)
    np.testing.assert_allclose(eps, 0.98 + 0.02 * (1.0 - np.asarray(sic)), rtol=1e-15)
    assert float(T[0]) == 290.0 and float(eps[0]) == 1.0          # open ocean: black at SST
    np.testing.assert_allclose(float(T[3]), float(t_sea[3]), rtol=1e-15)   # full ice: unchanged
    for la in (150.0, 350.0):
        new = np.asarray(eps) * sb * np.asarray(T) ** 4 + (1.0 - np.asarray(eps)) * la
        old = 0.98 * sb * np.asarray(t_sea) ** 4 + 0.02 * la
        np.testing.assert_allclose(new - old, (1.0 - np.asarray(sic)) * 0.02 * (sb * np.asarray(sst) ** 4 - la),
                                   rtol=1e-10, atol=1e-10)
    # open ocean with no land: the boundary is sigma*SST^4 at any La (CESM)
    Tg, eg = land_radiating_surface(T[:1], jnp.array([0.0]), eps[:1], jnp.array([280.0]), jnp.array([0.95]))
    np.testing.assert_allclose(float(eg[0]) * sb * float(Tg[0]) ** 4 + (1.0 - float(eg[0])) * 350.0,
                               sb * 290.0 ** 4, rtol=1e-14)
    # a pure-land cell is untouched by the sea pair
    Tl, el = land_radiating_surface(T[:1], jnp.array([1.0]), eps[:1], jnp.array([280.0]), jnp.array([0.95]))
    np.testing.assert_allclose([float(Tl[0]), float(el[0])], [280.0, 0.95], rtol=1e-14)


def test_mpas_lane_forwards_the_incloud_floor():
    from legoesm.driver.model_driver import _standalone_cloud_config

    class _Cfg:
        cloud_rad_incloud_cf_floor = 1.0e-4

    assert _standalone_cloud_config(_Cfg(), "sundqvist").rad_incloud_cf_floor == 1.0e-4
    assert build_cloud_config("sundqvist").rad_incloud_cf_floor == 1.0e-3


def test_validation_and_cli():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    bad = [
        (dict(rrtmgp_liquid_optics="gamma"), "rrtmgp_liquid_optics"),
        (dict(rrtmgp_liquid_optics="cam6_gammadist", radiation="rrtmg"), "rrtmgp_cam6_liquid_file"),
        (dict(rrtmgp_liquid_optics="cam6_gammadist", rrtmgp_cam6_liquid_file="x", radiation="gray"),
         "rrtmgp_liquid_optics"),
        (dict(rrtmgp_ocean_emissivity=1.2, radiation="rrtmg"), "rrtmgp_ocean_emissivity"),
        (dict(rrtmgp_ocean_emissivity=1.0, radiation="gray"), "rrtmgp_ocean_emissivity"),
        (dict(cloud_rad_incloud_cf_floor=0.0), "cloud_rad_incloud_cf_floor"),
        (dict(cloud_rad_incloud_cf_floor=1.0e-4), "native MPAS column"),      # default lane is not MPAS
        (dict(cloud_rad_incloud_cf_floor=1.0e-4, radiation="gray"), "rrtmg/rrtmgp"),
        (dict(rrtmgp_ocean_emissivity=1.0, radiation="rrtmg"), "native MPAS column"),
    ]
    for kw, msg in bad:
        with pytest.raises(ValueError, match=msg):
            ExperimentConfig(**kw).validate_strict()
    for kw, msg in ((dict(liquid_optics="x"), "unknown RRTMGP cloud liquid optics"),
                    (dict(liquid_optics="cam6_gammadist"), "cam6_liquid_file")):
        with pytest.raises(ValueError, match=msg):
            rrtmgp_mod.RRTMGP._build_optics_and_vmr(
                rrtmgp_config_from_experiment(ExperimentConfig())._replace(**kw))
    p = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(p.parse_args(["--dataset", "analytical"]), p))
    assert (cfg.rrtmgp_liquid_optics, cfg.rrtmgp_cam6_liquid_file, cfg.rrtmgp_ocean_emissivity,
            cfg.cloud_rad_incloud_cf_floor) == ("rrtmgp", "", None, None)
    cfg = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--rrtmgp-liquid-optics", "cam6_gammadist",
         "--rrtmgp-cam6-liquid-file", "/x/F.nc", "--rrtmgp-ice-optics", "cam6_mitchell",
         "--rrtmgp-mitchell-ice-file", "/x/ice.nc",
         "--rrtmgp-ocean-emissivity", "1.0", "--cloud-rad-incloud-cf-floor", "1e-4"]), p))
    r = rrtmgp_config_from_experiment(cfg)
    assert (r.liquid_optics, r.cam6_liquid_file, r.ice_optics, r.mitchell_ice_file) == (
        "cam6_gammadist", "/x/F.nc", "cam6_mitchell", "/x/ice.nc")
    assert (cfg.rrtmgp_ocean_emissivity, cfg.cloud_rad_incloud_cf_floor) == (1.0, 1.0e-4)

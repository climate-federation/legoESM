"""legoESM (NEMO-card) TKE closure on FESOM node columns
(``vertical_mixing/fesom_integration.py`` + the fesom_jax ``vertical_mixing``
injection seam + ``FesomOceanConfig.vertical_mixing='legoesm_tke'``).

Layout contracts pinned here: fesom ``Kv[:, k]`` is the interface ABOVE layer
``k`` (``tracer_diff.py:39-40``), so ``Kv[:, 0] == 0`` (no flux through the
surface), ``Kv[:, 1:nlev]`` carries the closure's ``nlev-1`` half-levels and
everything at/below the pad slot is 0; ``Av`` is the node ``K_M`` averaged
onto elements; prognostic TKE rides in ``inner.tke`` with the same indexing.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

fesom_jax = pytest.importorskip("fesom_jax")
import jax.numpy as jnp  # noqa: E402

from legoesm.ocean.state import OceanSurfaceForcing  # noqa: E402
from legoesm.ocean.dynamics.ocean_model_fesom import FesomOceanConfig, FesomOceanModel, create_rest_state
from legoesm.grids.fesom import build_flat_bottom_mesh  # noqa: E402
from legoesm.ocean.physics.vertical_mixing.config import (  # noqa: E402
    TKEConfig,
    VerticalMixingConfig,
)
from legoesm.ocean.physics.vertical_mixing.fesom_integration import (  # noqa: E402
    fesom_zgeom,
    make_tke_profiles_fesom,
)

DT = 900.0
NLEV = 6
H_MAX = 600.0
TAU = 0.1


@pytest.fixture(scope="module")
def flat_mesh():
    try:
        from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
        pi = load_mesh(mesh_dir=DEFAULT_PI_MESH_DIR)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"packaged pi mesh unavailable: {exc}")
    return build_flat_bottom_mesh(pi, H_max=H_MAX, nlev=NLEV)


@pytest.fixture(scope="module")
def z_shim(flat_mesh):
    z = np.asarray(flat_mesh.Z, dtype=np.float64)
    return SimpleNamespace(z_full_ref=z, n_levels=int(z.size))


def _vmix():
    return VerticalMixingConfig(scheme="tke", tke=TKEConfig(prognostic=True))


def _model(flat_mesh, z_shim, mode="legoesm_tke", vmix="auto"):
    cfg = FesomOceanConfig(dt=DT, vertical_coordinate="zstar",
                           constants="fesom", vertical_mixing=mode)
    return FesomOceanModel(flat_mesh, z_shim, cfg,
                           vmix_config=(_vmix() if vmix == "auto" else vmix))


def _wind(mesh):
    n = int(mesh.nod2D)
    return OceanSurfaceForcing(tau_x=jnp.full((n,), TAU), tau_y=jnp.zeros((n,)),
                               q_net=jnp.zeros((n,)), sw_down=jnp.zeros((n,)))


def test_zgeom_ladders(flat_mesh):
    zg = fesom_zgeom(flat_mesh)
    assert zg.n_levels == NLEV
    np.testing.assert_allclose(float(jnp.sum(zg.dz_ref)), H_MAX, rtol=1e-10)
    assert zg.dz_half_ref.shape == (NLEV - 1,)
    assert float(zg.t_depth_ref[0]) > 0.0 and float(zg.w_depth_ref[0]) == 0.0


def test_profiles_layout_and_wind_response(flat_mesh, z_shim):
    model = _model(flat_mesh, z_shim)
    state = create_rest_state(flat_mesh, z_shim, stratified=True,
                              vertical_coordinate="zstar")
    zg = fesom_zgeom(flat_mesh)
    fn = make_tke_profiles_fesom(_vmix())
    Kv, Av, tke = fn(state, flat_mesh, zg, _wind(flat_mesh), dt_tke=DT)
    n, e, nl = int(flat_mesh.nod2D), int(flat_mesh.elem2D), int(flat_mesh.nl)
    assert Kv.shape == (n, nl) and tke.shape == (n, nl) and Av.shape == (e, nl)
    assert np.isfinite(np.asarray(Kv)).all() and np.isfinite(np.asarray(Av)).all()
    assert float(jnp.abs(Kv[:, 0]).max()) == 0.0          # surface: no flux
    assert float(jnp.abs(Kv[:, NLEV:]).max()) == 0.0      # at/below bottom
    assert float(Kv.min()) >= 0.0 and float(Av.min()) >= 0.0
    # wind-driven surface TKE: the first interior interface mixes harder than
    # the closure's background floor, and so does the element viscosity.
    tk = TKEConfig()
    assert float(jnp.median(Kv[:, 1])) > tk.kappaH_min * 1.5
    assert float(jnp.median(tke[:, 1])) > tk.tke_background
    # calm ocean: nothing above the floors
    Kv0, _, _ = fn(state, flat_mesh, zg, None, dt_tke=DT)
    assert float(jnp.median(Kv0[:, 1])) <= float(jnp.median(Kv[:, 1]))
    # the model carries the same function
    assert model._tke_profiles_fn is not None


def test_langmuir_rhs_coupling_reaches_the_fesom_kernel(flat_mesh):
    """The FESOM bridge hands config.tke straight to tke_vertical_mixing, so
    the NEMO Langmuir/dissipation ordering must change the forced profiles
    (identical profiles = the knob was dropped on this grid).  Needs a column
    that resolves the Langmuir layer: the module's 6-level / 600 m mesh puts
    it inside the 100 m top cell and is inert by construction."""
    from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
    from scripts.run.run_omip_core2 import orca1_zdftke_config
    mesh = build_flat_bottom_mesh(load_mesh(mesh_dir=DEFAULT_PI_MESH_DIR), H_max=200.0, nlev=20)
    z = np.asarray(mesh.Z, dtype=np.float64)
    zs = SimpleNamespace(z_full_ref=z, n_levels=int(z.size))
    state = create_rest_state(mesh, zs, stratified=True, vertical_coordinate="zstar")
    zg = fesom_zgeom(mesh)
    flat_mesh = mesh

    def run(c):
        vm = VerticalMixingConfig(scheme="tke", tke=orca1_zdftke_config(
            prognostic=True)._replace(eice=0, tke_langmuir_rhs_coupling=c))
        return make_tke_profiles_fesom(vm)(state, flat_mesh, zg, _wind(flat_mesh), dt_tke=DT)
    Kv_s, _, tke_s = run("separate")
    Kv_s2, _, _ = run("separate")
    Kv_p, _, tke_p = run("nemo_pre_solve")
    assert bool(jnp.all(Kv_s2 == Kv_s))
    assert float(jnp.max(jnp.abs(tke_p - tke_s))) > 0.0


def test_model_step_injects_and_carries_tke(flat_mesh, z_shim):
    model = _model(flat_mesh, z_shim)
    state = create_rest_state(flat_mesh, z_shim, stratified=True,
                              vertical_coordinate="zstar")
    assert float(jnp.abs(jnp.asarray(state.inner.tke)).max()) == 0.0
    s1 = model.step(state, DT, surface_forcing=_wind(flat_mesh))
    assert np.isfinite(np.asarray(s1.inner.T)).all()
    tke1 = np.asarray(s1.inner.tke)
    assert tke1.shape == (int(flat_mesh.nod2D), int(flat_mesh.nl))
    assert float(np.abs(tke1[:, 0]).max()) == 0.0 and float(tke1[:, 1].max()) > 0.0
    # fesom's own closure leaves inner.tke untouched (its TKE scheme is off)
    m0 = _model(flat_mesh, z_shim, mode="fesom", vmix=None)
    s0 = m0.step(state, DT, surface_forcing=_wind(flat_mesh))
    assert float(np.abs(np.asarray(s0.inner.tke)).max()) == 0.0
    assert not np.allclose(np.asarray(s0.inner.T), np.asarray(s1.inner.T))


def test_config_guards(flat_mesh, z_shim):
    with pytest.raises(ValueError, match="vmix_config"):
        _model(flat_mesh, z_shim, mode="legoesm_tke", vmix=None)
    with pytest.raises(ValueError, match="silently ignored"):
        _model(flat_mesh, z_shim, mode="fesom", vmix=_vmix())
    with pytest.raises(ValueError, match="vertical_mixing"):
        _model(flat_mesh, z_shim, mode="cvmix", vmix=None)
    with pytest.raises(NotImplementedError, match="PROGNOSTIC"):
        make_tke_profiles_fesom(
            VerticalMixingConfig(scheme="tke", tke=TKEConfig(prognostic=False)))
    with pytest.raises(ValueError, match="scheme='tke'"):
        make_tke_profiles_fesom(VerticalMixingConfig(scheme="none"))


def test_eice_card_runs_unforced_and_fails_fast_forced_without_ice(flat_mesh, z_shim):
    """The ORCA1 card sets eice=3 (under-ice attenuation). Unforced (the B1
    smoke: no fluxes, no ice) must run; forced WITHOUT an ice field must raise
    rather than silently skip the attenuation (codex 9600324 CRITICAL)."""
    cfg = VerticalMixingConfig(scheme="tke", tke=TKEConfig(prognostic=True, eice=3))
    fn = make_tke_profiles_fesom(cfg)
    zg = fesom_zgeom(flat_mesh)
    state = create_rest_state(flat_mesh, z_shim, stratified=True,
                              vertical_coordinate="zstar")
    Kv, _, _ = fn(state, flat_mesh, zg, None, dt_tke=DT)
    assert np.isfinite(np.asarray(Kv)).all()
    with pytest.raises(ValueError, match="ice_concentration"):
        fn(state, flat_mesh, zg, _wind(flat_mesh), dt_tke=DT)
    n = int(flat_mesh.nod2D)
    sf = _wind(flat_mesh)._replace(ice_concentration=jnp.full((n,), 0.9))
    Kv_ice, _, _ = fn(state, flat_mesh, zg, sf, dt_tke=DT)
    Kv_open, _, _ = fn(state, flat_mesh, zg, _wind(flat_mesh)._replace(
        ice_concentration=jnp.zeros((n,))), dt_tke=DT)
    # 90% ice attenuates the wind-driven surface mixing (eice=3: 1-4A -> 0)
    assert float(jnp.median(Kv_ice[:, 1])) <= float(jnp.median(Kv_open[:, 1]))


def test_iwm_splices_additively_and_only_when_enabled(flat_mesh, z_shim):
    """NEMO zdfiwm (ln_zdfiwm=T on ORCA1) is ADDITIVE on top of the closure,
    the same single-owner kernel the other two lanes call. Enabling it must
    raise K everywhere it is active and change nothing when disabled."""
    from legoesm.ocean.physics.vertical_mixing.config import IWMConfig
    state = create_rest_state(flat_mesh, z_shim, stratified=True,
                              vertical_coordinate="zstar")
    zg = fesom_zgeom(flat_mesh)
    base = _vmix()
    off = make_tke_profiles_fesom(base)
    on = make_tke_profiles_fesom(
        base._replace(iwm=IWMConfig(enabled=True)))
    Kv0, Av0, _ = off(state, flat_mesh, zg, _wind(flat_mesh), dt_tke=DT)
    Kv1, Av1, _ = on(state, flat_mesh, zg, _wind(flat_mesh), dt_tke=DT)
    d = np.asarray(Kv1 - Kv0)
    assert np.all(d >= -1e-15)                       # additive, never removes
    assert float(d.max()) > 0.0                      # and it actually fires
    assert float(np.abs(np.asarray(Kv1[:, 0])).max()) == 0.0   # surface stays 0
    assert np.isfinite(np.asarray(Av1)).all()
    # the momentum viscosity gets the same addition (NEMO adds to avm and avt)
    assert float(np.asarray(Av1 - Av0).max()) > 0.0


def test_run_manifest_records_the_card_and_resolved_mixing(flat_mesh, z_shim,
                                                           tmp_path):
    """#2102: the OMIP FESOM lanes' manifest records the TKE card the model
    ran, the k_ver/a_ver it resolved (fesom_jax defaults here), and the final
    state digest written at run end."""
    from fesom_jax import config as fconfig

    from legoesm.driver.restart import read_run_manifest
    from legoesm.ocean.config import ocean_config_from_dict
    from scripts.run import run_omip_core2

    model = _model(flat_mesh, z_shim)
    assert model.vmix_config == _vmix()
    args = SimpleNamespace(
        emp_freshwater=False, dm2dc=False, sw_rgb_chl=False,
        prognostic_sea_ice=False, sss_restore=False, sss_restore_channel=None,
        runoff=False, nemo_monthly_init=None, woa_init=False)
    path = run_omip_core2._write_fesom_manifest(
        tmp_path, args, model, "fesom_b1_unforced", n_steps=1, dt=DT,
        total_days=DT / 86400.0)
    rec = ocean_config_from_dict(
        read_run_manifest(path)["config"]["resolved_config"])
    assert rec.vmix_config == _vmix()
    assert (rec.k_ver, rec.a_ver) == (float(fconfig.K_VER),
                                      float(fconfig.A_VER))
    run_omip_core2._record_final_state_digest(
        path, create_rest_state(flat_mesh, z_shim, vertical_coordinate="zstar"))
    assert read_run_manifest(path)["result"]["state_digest"]


def test_run_manifest_records_overridden_k_ver_a_ver(flat_mesh, z_shim, tmp_path):
    from legoesm.driver.restart import read_run_manifest
    from legoesm.ocean.config import ocean_config_from_dict
    from scripts.run import run_omip_core2

    cfg = FesomOceanConfig(dt=DT, k_ver=2.5e-5, a_ver=3.5e-4,
                           vertical_coordinate="zstar", constants="fesom")
    model = FesomOceanModel(flat_mesh, z_shim, cfg)
    args = SimpleNamespace(
        emp_freshwater=False, dm2dc=False, sw_rgb_chl=False,
        prognostic_sea_ice=False, sss_restore=False, sss_restore_channel=None,
        runoff=False, nemo_monthly_init=None, woa_init=False)
    path = run_omip_core2._write_fesom_manifest(
        tmp_path, args, model, "fesom_b1_unforced", n_steps=1, dt=DT,
        total_days=DT / 86400.0)
    rec = ocean_config_from_dict(
        read_run_manifest(path)["config"]["resolved_config"])
    assert (rec.k_ver, rec.a_ver) == (2.5e-5, 3.5e-4)
    assert rec.vmix_config is None
def test_iwm_n2_mode_is_consumed_on_fesom(flat_mesh, z_shim):
    """FESOM's IWM splice honours n2_mode: nemo_bn2 (default) and insitu give
    different K, and an unknown mode raises instead of falling back."""
    from legoesm.ocean.physics.vertical_mixing.config import IWMConfig
    state = create_rest_state(flat_mesh, z_shim, stratified=True, vertical_coordinate="zstar")
    zg = fesom_zgeom(flat_mesh)
    K = {}
    for mode in ("nemo_bn2", "insitu"):
        prof = make_tke_profiles_fesom(_vmix()._replace(iwm=IWMConfig(
            enabled=True, n2_mode=mode, power_nsq_wm2=1.0e-3, power_cri_wm2=1.0e-3,
            power_bot_wm2=1.0e-3)))
        K[mode] = np.asarray(prof(state, flat_mesh, zg, _wind(flat_mesh), dt_tke=DT)[0])
        assert np.isfinite(K[mode]).all()
    assert float(np.abs(K["nemo_bn2"] - K["insitu"]).max()) > 0.0
    bad = make_tke_profiles_fesom(_vmix()._replace(iwm=IWMConfig(
        enabled=True, n2_mode="potential", power_nsq_wm2=1.0e-3)))
    with pytest.raises(ValueError, match="unknown on the FESOM lane"):
        bad(state, flat_mesh, zg, _wind(flat_mesh), dt_tke=DT)


def test_nemo_evd_replaces_the_closure_before_iwm(flat_mesh, z_shim):
    """NEMO zdfphy order on the FESOM bridge: closure, then zdf_evd REPLACES
    avt with rn_evd where bn2 fires (zdfevd.F90:107-110), then zdf_iwm ADDS.
    A warm layer planted under a cold one at every node must read exactly
    rn_evd + K_iwm there, and the evd card must change nothing elsewhere."""
    import dataclasses
    from legoesm.ocean.physics.convection.config import EnhancedDiffusionConfig
    from legoesm.ocean.physics.vertical_mixing.config import IWMConfig
    state = create_rest_state(flat_mesh, z_shim, stratified=True,
                              vertical_coordinate="zstar")
    T = np.array(state.inner.T, dtype=np.float64)
    T[:, 2] = T[:, 1] + 3.0                      # warm below cold: iface 1 unstable
    state = dataclasses.replace(
        state, inner=dataclasses.replace(state.inner, T=jnp.asarray(T)))
    evd = EnhancedDiffusionConfig(
        K_conv=100.0, K_bg=0.0, nu_conv=0.0, nu_bg=0.0, n2_mode="nemo_bn2",
        n2_eos_form="teos10", smooth_transition=False, n2_threshold=-1e-12,
        evd_composition="nemo_replace")
    zg = fesom_zgeom(flat_mesh)
    base = _vmix()._replace(iwm=IWMConfig(enabled=True))
    f = _wind(flat_mesh)
    Kv_off, Av_off, _ = make_tke_profiles_fesom(base)(state, flat_mesh, zg, f, dt_tke=DT)
    Kv_on, Av_on, _ = make_tke_profiles_fesom(base, evd_config=evd)(
        state, flat_mesh, zg, f, dt_tke=DT)
    noiwm = _vmix()
    Kv_cl, _, _ = make_tke_profiles_fesom(noiwm)(state, flat_mesh, zg, f, dt_tke=DT)
    k_iwm = np.asarray(Kv_off - Kv_cl)
    on, off = np.asarray(Kv_on), np.asarray(Kv_off)
    fired = np.abs(on - off) > 0.0
    # Kv slot j is legoESM interface j-1 (surface slot 0): iface 1 -> slot 2
    expected = np.zeros_like(fired)
    expected[:, 2] = True
    np.testing.assert_array_equal(fired, expected)   # only the planted interface
    np.testing.assert_allclose(on[:, 2], 100.0 + k_iwm[:, 2], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(Av_on), np.asarray(Av_off))  # nn_evdm=0

"""CAM6 MG2 in-cloud warm rain on the Morrison lane (``warm_rain_incloud``).

Oracle: a line-by-line numpy transcription of CAM6 MG2
(docs/references/cam6/src/physics/cam/micro_mg2_0.F90:878 lcldm,
:1224-1236 qcic/ncic, :1256-1266 precip_frac 'in_cloud', :1312-1322 qric,
micro_mg_utils.F90 kk2000_liq_autoconversion :689-736 and
accrete_cloud_water_rain :1292-1337, grid tendency = in-cloud rate x lcldm
at :1666/:1890) compared with the APPLIED autoconversion / accretion of
``morrison_microphysics``.  Every test that exercises cf<1 fails with the
in-cloud mapping reverted to the grid-mean state.
"""
from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from scripts.validate.amip_bias import mg2_incloud_oracle as probe
from scripts.validate.amip_bias.mg2_incloud_oracle import (
    MINCLD, QSMALL, _columns, _var_coef, mg2_oracle, mg2_size_bounded_ncic,
)


def _run(mcfg, cf, qc, qr, qi, rho, dt=1.0e-3, N_c=None, jit=False):
    from legoesm.atmosphere.physics.microphysics.morrison import (
        morrison_microphysics,
    )
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
    shape = qc.shape
    z = jnp.zeros(shape)
    f = dict(q_c=jnp.asarray(qc), q_r=jnp.asarray(qr), q_i=jnp.asarray(qi),
             N_r=jnp.full(shape, 1e5), N_i=jnp.full(shape, 1e4))
    if N_c is not None:
        f["N_c"] = jnp.asarray(N_c)
    hyd = HydrometeorState(**{k: f.get(k, z) for k in HydrometeorState._fields})
    # q_v supersaturated (q_sat ~ 1.1e-2 at 285 K, 800 hPa): no cloud
    # evaporation sink, so at dt = 1e-3 s the q_c donor clamp cannot bind and
    # the published terms ARE the kernel rates.
    # interfaces hydrostatic with the 200 m layers (the MG2 ice sedimentation
    # takes its layer masses from them, as MG2 does from pdel)
    from legoesm import constants
    pdel = np.asarray(rho) * constants.g * 200.0
    p_half = 8.0e4 + np.concatenate([np.zeros((shape[0], 1)), np.cumsum(pdel, axis=1)], axis=1)
    args = (jnp.full(shape, 285.0), jnp.full(shape, 1.5e-2), hyd,
            jnp.full(shape, 8.0e4), jnp.asarray(p_half),
            jnp.asarray(rho), jnp.full(shape, 200.0), dt)
    kw = {} if cf is None else {"cloud_fraction": jnp.asarray(cf)}
    fn = morrison_microphysics
    if jit:
        fn = jax.jit(morrison_microphysics, static_argnums=(7, 8))
    return fn(*args, mcfg._replace(publish_qc_budget=True), **kw)


def _cfg(**kw):
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    return MorrisonConfig(**kw)


@pytest.mark.parametrize("scheme,law", [("kk2000_cam6", "mg2"), ("kk2000", "sam")])
@pytest.mark.parametrize("relvar", [10.0, 1.0])
def test_rates_match_the_mg2_transcription(scheme, law, relvar):
    cf, qc, qr, qi, rho = _columns()
    nc = 7.0e7
    cfg = _cfg(warm_rain_scheme=scheme, warm_rain_incloud=True, Nc_0=nc,
               kk2000_cam6_relvar=relvar, accre_enhan_fact=1.3,
               mg2_drop_early_reset_log_width=0.0)
    b = _run(cfg, cf, qc, qr, qi, rho).qc_budget
    prc, pra, _ = mg2_oracle(qc, qr, qi, np.full(qc.shape, nc), cf, rho,
                             law=law, relvar=relvar, accre_enhan=1.3)
    assert prc.max() > 0 and pra.max() > 0
    assert pra[1, 8] == 0.0                              # qric < qsmall gate
    assert (prc[1, 3] == 0.0) == (law == "mg2")          # icsmall gate
    np.testing.assert_allclose(-np.asarray(b["autoconversion"]), prc,
                               rtol=1e-12, atol=1e-300)
    np.testing.assert_allclose(-np.asarray(b["accretion"]), pra,
                               rtol=1e-12, atol=1e-300)
    # the oracle is not the grid-mean law in disguise: at cf<1 they differ
    g_prc, g_pra, _ = mg2_oracle(qc, qr, qi, np.full(qc.shape, nc),
                                 np.ones_like(cf), rho, law=law, relvar=relvar,
                                 accre_enhan=1.3)
    assert np.abs(g_prc - prc).max() > 1e-3 * prc.max()
    assert np.abs(g_pra - pra).max() > 1e-3 * pra.max()


def test_precip_fraction_inheritance_cannot_move_a_warm_rain_rate():
    """MG2 'in_cloud' only rewrites precip_frac where qc < qsmall (and
    qi < qsmall), where qcic = 0; so autoconversion and accretion never see
    the inheritance (it matters for evaporation, self-collection and the
    number re-adjustment, which the port now computes with it)."""
    cf, qc, qr, qi, rho = _columns()
    nc = np.full(qc.shape, 7.0e7)
    full = mg2_oracle(qc, qr, qi, nc, cf, rho, law="mg2")
    # every level "cloudy" for the inheritance test = no inheritance at all
    none = mg2_oracle(qc, qr, np.ones_like(qi), nc, cf, rho, law="mg2")
    for a, b in zip(full, none):
        np.testing.assert_array_equal(a, b)
    gaps = (qc < QSMALL) & (qi < QSMALL) & (qr > QSMALL)
    assert gaps[:, 1:].any()


def test_size_bound_transcription_binds_both_ways():
    """The reporting-only size_dist_param_liq transcription: large in-cloud
    water at low number raises ncic (50 um cap), tiny water at high number
    lowers it (2 um floor), a mid state is untouched."""
    assert mg2_size_bounded_ncic(5e-3, 3e7, 1.0) > 3e7
    assert mg2_size_bounded_ncic(1e-9, 3e9, 1.0) < 3e9
    assert mg2_size_bounded_ncic(3e-4, 1e8, 1.0) == 1e8


def test_mg2_accretion_varcoef_is_applied_by_kk2000_cam6():
    """MG2 multiplies pra by var_coef(relvar, 1.15) (~1.007 at relvar 10,
    >1.05 at relvar 1); the kk2000_cam6 branch now applies it."""
    from legoesm.atmosphere.physics.microphysics._warm_rain import mg2_var_coef
    assert abs(_var_coef(10.0, 1.15) - 1.0) < 0.01
    assert _var_coef(1.0, 1.15) > 1.05          # a real factor at small relvar
    for r in (0.5, 1.0, 2.0, 10.0):
        assert abs(float(mg2_var_coef(r, 1.15, jnp.float64)) - _var_coef(r, 1.15)
                   ) <= 1e-13 * _var_coef(r, 1.15)


def test_prognostic_droplet_number_is_rescaled_in_cloud():
    """predict_Nc: ncic = nc/lcldm and the cloud-number sink is MG2
    nprc1 x lcldm (warm column, no ice, so riming adds nothing)."""
    cf, qc, qr, _, rho = _columns()
    qi = np.zeros_like(qc)
    nc = np.full(qc.shape, 9.0e7)
    cfg = _cfg(warm_rain_scheme="kk2000", warm_rain_incloud=True,
               predict_Nc=True)
    out = _run(cfg, cf, qc, qr, qi, rho, N_c=nc)
    prc, _, nprc1 = mg2_oracle(qc, qr, qi, nc, cf, rho, law="sam",
                               predict_nc=True)
    np.testing.assert_allclose(-np.asarray(out.qc_budget["autoconversion"]),
                               prc, rtol=1e-12, atol=1e-300)
    # Pre-existing floor: the sink is safe_divide(., x_c, eps=1e-15), zero
    # below a 1e-15 kg mean droplet (~0.6 um).  lcldm cancels in
    # x_c = qcic rho / ncic unless the 5e-3 cap binds, so the dead cells are
    # the ones with tiny q_c rho / N_c.  MG2 has no floor.
    x_c = np.where(qc >= QSMALL, np.minimum(qc / np.maximum(cf, MINCLD), 5e-3)
                   * rho / (nc / np.maximum(cf, MINCLD)), 0.0)
    live = x_c > 1e-15
    assert live.sum() >= 10 and (~live & (nprc1 > 0)).sum() >= 1
    np.testing.assert_allclose(-np.asarray(out.dN_c_dt)[live], nprc1[live],
                               rtol=1e-10, atol=1e-300)
    assert (np.asarray(out.dN_c_dt)[~live] == 0).all()


@pytest.mark.parametrize("scheme", ["kk2000", "kk2000_cam6", "seifert_beheng",
                                    "seifert_beheng_sb2001"])
@pytest.mark.parametrize("predict_nc", [False, True])
def test_cf_one_is_bitwise_the_grid_mean_path(scheme, predict_nc):
    """cf = 1 everywhere reproduces the switch-off autoconversion and
    accretion bit for bit, on the domain q_c in {0} U [1e-18, 5e-3], q_r in
    {0} U [1e-18, 0.01) (dt = 1e-3 s: no limiter binds).  The rest of the
    output differs by design: the switch is also the CAM6 MG2 rain mode
    (clear-air evaporation, post-source rain sedimentation, MG2 limiters)."""
    _, qc, qr, qi, rho = _columns()
    qr = np.where(qr < QSMALL, 0.0, qr)
    qc = np.where(qc < QSMALL, 0.0, np.minimum(qc, 5e-3))
    nc = np.full(qc.shape, 8.0e7) if predict_nc else None
    kw = dict(warm_rain_scheme=scheme, predict_Nc=predict_nc)
    off = _run(_cfg(**kw), None, qc, qr, qi, rho, N_c=nc)
    on = _run(_cfg(warm_rain_incloud=True, **kw), np.ones_like(qc), qc, qr,
              qi, rho, N_c=nc)
    for k in ("autoconversion", "accretion"):
        a, b = np.asarray(off.qc_budget[k]), np.asarray(on.qc_budget[k])
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)


def test_cf_to_zero_limit():
    """cf -> 0 hits the lcldm floor: rates are those at cf = 1e-4, finite,
    and the applied water is bounded by the donor clamp."""
    _, qc, qr, qi, rho = _columns()
    cfg = _cfg(warm_rain_scheme="kk2000_cam6", warm_rain_incloud=True)
    a = _run(cfg, np.full(qc.shape, 1e-9), qc, qr, qi, rho).qc_budget
    b = _run(cfg, np.full(qc.shape, 1e-4), qc, qr, qi, rho).qc_budget
    for k in ("autoconversion", "accretion"):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))
        assert np.isfinite(np.asarray(a[k])).all()
    prc, _, _ = mg2_oracle(qc, qr, qi, np.full(qc.shape, 1e8),
                           np.full(qc.shape, 1e-9), rho, law="mg2")
    hard = _run(cfg._replace(mg2_drop_early_reset_log_width=0.0),
                np.full(qc.shape, 1e-9), qc, qr, qi, rho).qc_budget
    np.testing.assert_allclose(-np.asarray(hard["autoconversion"]), prc,
                               rtol=1e-12, atol=1e-300)
    out = _run(cfg, np.full(qc.shape, 1e-9), qc, qr, qi, rho, dt=1800.0)
    removed = -(out.qc_budget["autoconversion"] + out.qc_budget["accretion"]) * 1800.0
    assert bool(jnp.all(removed <= jnp.asarray(qc) * (1 + 1e-9)))


def _column_water_residual(out, rho, dz=200.0):
    tend = (out.dq_v_dt + out.dq_c_dt + out.dq_r_dt + out.dq_i_dt
            + out.dq_s_dt + out.dq_g_dt)
    return np.asarray(jnp.sum(tend * rho * dz, axis=1) + out.precipitation)


def test_column_water_is_conserved_like_the_baseline():
    cf, qc, qr, qi, rho = _columns()
    kw = dict(warm_rain_scheme="kk2000_cam6")
    base = _run(_cfg(**kw), None, qc, qr, qi, rho, dt=300.0)
    inc = _run(_cfg(warm_rain_incloud=True, **kw), cf, qc, qr, qi, rho, dt=300.0)
    scale = float(jnp.sum(jnp.abs(inc.dq_c_dt) * rho * 200.0))
    assert scale > 0
    r_base = np.abs(_column_water_residual(base, jnp.asarray(rho))).max()
    r_inc = np.abs(_column_water_residual(inc, jnp.asarray(rho))).max()
    assert r_inc <= max(10.0 * r_base, 1e-13 * scale), (r_inc, r_base, scale)
    # the switch moved the warm-rain transfer (so this is not a no-op check)
    assert not np.allclose(np.asarray(inc.dq_r_dt), np.asarray(base.dq_r_dt))


def test_jit_parity_and_finite_gradients():
    cf, qc, qr, qi, rho = _columns()
    cfg = _cfg(warm_rain_scheme="kk2000_cam6", warm_rain_incloud=True)
    e = _run(cfg, cf, qc, qr, qi, rho, dt=60.0)
    j = _run(cfg, cf, qc, qr, qi, rho, dt=60.0, jit=True)
    np.testing.assert_allclose(np.asarray(j.dq_r_dt), np.asarray(e.dq_r_dt),
                               rtol=1e-12, atol=1e-300)

    def loss(cf_, qc_):
        return jnp.sum(_run(cfg, cf_, qc_, qr, qi, rho, dt=60.0).dq_r_dt)
    g_cf, g_qc = jax.grad(loss, argnums=(0, 1))(jnp.asarray(cf), jnp.asarray(qc))
    assert np.isfinite(np.asarray(g_cf)).all() and np.isfinite(np.asarray(g_qc)).all()
    assert float(jnp.max(jnp.abs(g_cf))) > 0.0      # cf carries a gradient


def test_raises_without_cloud_fraction_or_with_two_sources():
    _, qc, qr, qi, rho = _columns()
    with pytest.raises(ValueError, match="cloud_fraction"):
        _run(_cfg(warm_rain_incloud=True), None, qc, qr, qi, rho)
    with pytest.raises(ValueError, match="subgrid_autoconversion"):
        _run(_cfg(warm_rain_incloud=True, subgrid_autoconversion=True),
             np.ones_like(qc), qc, qr, qi, rho)


# --- the MPAS lane: which cloud fraction reaches the call --------------------

def _mpas_physics(incloud, turb="clubb", n=2):
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="none",
                                  cloud_config=CloudConfig(scheme="cam6_clubb")),
        convection=ConvectionConfig(scheme="none"),
        # kk2000_cam6 needs CLUBB's per-cell relvar: prognostic CLUBB with
        # its liquid partition
        turbulence=(TurbulenceConfig(scheme="clubb", liquid_partition=True,
                                     clubb=CLUBBConfig(prognostic=True))
                    if turb == "clubb" else TurbulenceConfig(scheme=turb)),
        microphysics=MicrophysicsConfig(
            scheme="morrison",
            morrison=MorrisonConfig(warm_rain_scheme="kk2000_cam6",
                                    warm_rain_incloud=incloud)))
    return make_physics(cfg, model_type="mpas", dt=600.0,
                        cld_macmic_num_steps=n), cfg


def _mpas_physics_hydrostatic():
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    return make_physics(PhysicsConfig(
        radiation=RadiationConfig(scheme="none",
                                  cloud_config=CloudConfig(scheme="cam6_clubb")),
        turbulence=TurbulenceConfig(scheme="clubb"),
        microphysics=MicrophysicsConfig(
            # kk2000: the relvar guard runs before the lane factory, and
            # this helper tests the factory's MPAS-only refusal
            scheme="morrison", morrison=_cfg(warm_rain_scheme="kk2000",
                                             warm_rain_incloud=True))),
        model_type="hydrostatic", dt=600.0, cld_macmic_num_steps=2)


def test_lane_guard_needs_clubb_and_the_subcycle():
    with pytest.raises(ValueError, match="cld_macmic_num_steps>=2"):
        _mpas_physics(True, turb="tke", n=2)
    with pytest.raises(ValueError, match="cld_macmic_num_steps>=2"):
        _mpas_physics(True, turb="clubb", n=1)
    # kk2000_cam6 without CLUBB's relvar is refused at construction
    with pytest.raises(ValueError, match="per-cell relvar"):
        _mpas_physics(False, turb="tke", n=1)
    # CAM6 ast needs the run's cam6_clubb cloud config for aist
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.integration import (
        make_microphysics_physics,
    )
    mc = MicrophysicsConfig(scheme="morrison", morrison=_cfg(
        warm_rain_incloud=True, warm_rain_scheme="kk2000"))
    for cc in (None, __import__("legoesm.atmosphere.physics.clouds.config",
                                fromlist=["CloudConfig"]).CloudConfig(scheme="sundqvist")):
        with pytest.raises(ValueError, match="cam6_clubb"):
            make_microphysics_physics(mc, "mpas", 60.0, cloud_config=cc)
    # the MPAS-only lane requirement fails at BUILD time, before any step
    cc6 = __import__("legoesm.atmosphere.physics.clouds.config",
                     fromlist=["CloudConfig"]).CloudConfig(scheme="cam6_clubb")
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    # aist is cut at CLUBB's top: the run's CLUBBConfig is required
    with pytest.raises(ValueError, match="needs the run's CLUBBConfig"):
        make_microphysics_physics(mc, "mpas", 60.0, cloud_config=cc6)
    assert callable(make_microphysics_physics(mc, "mpas", 60.0, cloud_config=cc6,
                                              clubb_config=CLUBBConfig()))
    with pytest.raises(ValueError, match="MPAS lane only"):
        make_microphysics_physics(mc, "hydrostatic", 60.0, cloud_config=cc6,
                                  clubb_config=CLUBBConfig())
    with pytest.raises(ValueError, match="MPAS lane only"):
        _mpas_physics_hydrostatic()


def test_microphysics_reads_clubbs_cloud_fraction_from_the_same_substep(monkeypatch):
    """Spy on both ends: the cloud fraction handed to Morrison in sub-step i
    is the array CLUBB returned in sub-step i (CAM: clubb_tend_cam, then MG2
    on ast), not the previous step's carry."""
    sys.path.insert(0, "tests/unit")
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.turbulence import integration as ti
    from test_physics_macmic import _moist_setup
    written, read = [], []
    real_upd = ti._carry_update_with_cloud_fraction
    real_micro = mi.morrison_microphysics
    real_aist = mi.cam6_ice_stratus_fraction
    aists, aist_kw = [], []

    def aist(*a, **k):
        out = real_aist(*a, **k)
        aists.append(np.asarray(out))
        aist_kw.append(k)
        return out

    def upd(carry_field, carry_val, turb_out):
        written.append(np.asarray(turb_out.cloud_fraction))
        return real_upd(carry_field, carry_val, turb_out)

    def micro(*a, cloud_fraction=None, **k):
        read.append(None if cloud_fraction is None else np.asarray(cloud_fraction))
        return real_micro(*a, cloud_fraction=cloud_fraction, **k)
    monkeypatch.setattr(ti, "_carry_update_with_cloud_fraction", upd)
    monkeypatch.setattr(mi, "morrison_microphysics", micro)
    monkeypatch.setattr(mi, "cam6_ice_stratus_fraction", aist)
    mesh, sigma, state = _moist_setup()
    # ice-supersaturated cloud ice on the top half: aist > CLUBB's alst there
    ncol, nlev = state.T.data.shape
    top = (jnp.arange(nlev) < nlev // 2)[None, :] * jnp.ones((ncol, 1))
    tr = dict(state.tracers)
    tr["q_i"] = state.T.replace(data=1.0e-5 * top, name="q_i", units="kg/kg")
    tr["q_v"] = tr["q_v"].replace(data=jnp.maximum(tr["q_v"].data, 2.0e-3 * top))
    # the MG2 mode carries the snow number (refused without it)
    tr["N_s"] = state.T.replace(data=jnp.zeros_like(state.T.data), name="N_s",
                                units="1/kg")
    state = state._replace(tracers=tr)
    _, cfg = _mpas_physics(True, n=2)
    # the spies read concrete values: no module remat (it traces its body)
    from legoesm.atmosphere.physics.combined import make_physics
    fn = make_physics(cfg._replace(module_checkpoint=False), model_type="mpas",
                      dt=600.0, cld_macmic_num_steps=2)
    ps = init_physics_state(*state.T.data.shape, cfg)
    ps = ps._replace(cloud_fraction=jnp.full(state.T.data.shape, 0.123))
    fn(state, mesh, sigma, phys_state=ps)
    assert len(written) == len(read) == len(aists) == 2
    # the run's CLUBB top reaches aist (clubb_intr.F90:2535 cut)
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    _c = CLUBBConfig()
    assert all(k == dict(trop_cloud_top_press=_c.trop_cloud_top_press,
                         trop_cloud_taper_lnp_width=_c.trop_cloud_taper_lnp_width,
                         troplev=None)
               for k in aist_kw)
    for w, r, ai in zip(written, read, aists):
        np.testing.assert_array_equal(
            np.maximum(np.clip(w.reshape(r.shape), 0.0, 1.0), ai), r)
    # discriminating: the ice fraction wins somewhere, CLUBB's elsewhere
    w0 = written[0].reshape(read[0].shape)
    assert (aists[0] > w0).any() and (aists[0] <= w0).any()
    assert not np.all(read[0] == 0.123)


def test_experiment_config_cli_and_threading():
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.driver.config import ExperimentConfig, GridConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars

    from scripts.run.run_amip import (
        _postprocess_args,
        build_arg_parser,
        build_config_from_args,
    )
    assert ExperimentConfig._field_defaults["morrison_warm_rain_incloud"] is False
    assert MorrisonConfig().warm_rain_incloud is False
    from legoesm.driver.config import DycoreConfig
    good = dict(grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
                dycore=DycoreConfig(discretization="mpas"),
                microphysics="morrison", turbulence="clubb", radiation="rrtmgp",
                cloud_scheme="cam6_clubb", use_clubb_cloud_fraction=True,
                cld_macmic_num_steps=3, morrison_warm_rain_incloud=True)
    cfg = ExperimentConfig(**good)
    cfg.validate_strict()
    base = MorrisonConfig()
    assert thread_morrison_scalars(cfg, "morrison", base).warm_rain_incloud is True
    assert thread_morrison_scalars(
        cfg._replace(morrison_warm_rain_incloud=False), "morrison", base) is base
    for bad in (dict(turbulence="tke"), dict(cld_macmic_num_steps=1),
                dict(subgrid_autoconversion=True), dict(cloud_scheme="sundqvist")):
        with pytest.raises(ValueError, match="morrison_warm_rain_incloud"):
            ExperimentConfig(**{**good, **bad}).validate_strict()
    with pytest.raises((ValueError, TypeError)):
        ExperimentConfig(**{**good, "morrison_warm_rain_incloud": 1}).validate_strict()
    parser = build_arg_parser()
    for flag, want in (("--morrison-warm-rain-incloud", True),
                       ("--no-morrison-warm-rain-incloud", False)):
        c = build_config_from_args(_postprocess_args(parser.parse_args([
            "--dataset", "analytical", "--microphysics", "morrison", flag]),
            parser))
        assert c.morrison_warm_rain_incloud is want
    c = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical"]), parser))
    assert c.morrison_warm_rain_incloud is False


# MG2 hard-resets specified droplet number. The default smooths the size
# limits for gradients. Record [max relative prc gap, max relative pra gap]
# per eligible column in checkpoint order, measured 2026-12-21 at 1a6230e0e4
# (largest: CAM6 autoconversion at 30/cm3, 2.35e-12). Regenerate from
# mg2_incloud_oracle.main([synthetic_checkpoint, "--ncol", "6"]) when the
# smoothing or its default width changes.
_SMOOTH_GAPS = {
    ('real-qv', 'kk2000_cam6', 30.0): [
        [2.3456951405792538e-12, 1.2132268568537422e-15],
        [5.268810440937561e-15, 1.0401760005600585e-15],
        [2.3456951405792538e-12, 1.2132268568537422e-15],
        [5.268810440937561e-15, 1.0401760005600585e-15],
        [5.268810440937561e-15, 1.0401760005600585e-15],
        [2.3456951405792538e-12, 1.2132268568537422e-15],
    ],
    ('real-qv', 'kk2000_cam6', 100.0): [
        [6.689254173704831e-15, 1.2132268568537422e-15],
        [4.68682366525309e-15, 1.0401760005600585e-15],
        [6.689254173704831e-15, 1.2132268568537422e-15],
        [4.68682366525309e-15, 1.0401760005600585e-15],
        [4.68682366525309e-15, 1.0401760005600585e-15],
        [6.689254173704831e-15, 1.2132268568537422e-15],
    ],
    ('real-qv', 'kk2000_cam6', 300.0): [
        [4.796092781469286e-15, 1.2132268568537422e-15],
        [1.8107558672536725e-15, 1.0401760005600585e-15],
        [4.796092781469286e-15, 1.2132268568537422e-15],
        [1.8107558672536725e-15, 1.0401760005600585e-15],
        [1.8107558672536725e-15, 1.0401760005600585e-15],
        [4.796092781469286e-15, 1.2132268568537422e-15],
    ],
    ('real-qv', 'kk2000', 30.0): [
        [1.9605143383051486e-16, 0.0],
        [1.9019543612916113e-16, 0.0],
        [1.9605143383051486e-16, 0.0],
        [1.9019543612916113e-16, 0.0],
        [1.9019543612916113e-16, 0.0],
        [1.9605143383051486e-16, 0.0],
    ],
    ('real-qv', 'kk2000', 100.0): [
        [2.716819200615694e-16, 0.0],
        [1.5232643244130698e-16, 0.0],
        [2.716819200615694e-16, 0.0],
        [1.5232643244130698e-16, 0.0],
        [1.5232643244130698e-16, 0.0],
        [2.716819200615694e-16, 0.0],
    ],
    ('real-qv', 'kk2000', 300.0): [
        [2.426709536465737e-16, 0.0],
        [2.7212116741323956e-16, 0.0],
        [2.426709536465737e-16, 0.0],
        [2.7212116741323956e-16, 0.0],
        [2.7212116741323956e-16, 0.0],
        [2.426709536465737e-16, 0.0],
    ],
    ('supersat', 'kk2000_cam6', 30.0): [
        [2.3456951405792538e-12, 1.2132268568537422e-15],
        [7.696705256201455e-15, 1.165407766516293e-15],
        [2.3456951405792538e-12, 1.2132268568537422e-15],
        [7.696705256201455e-15, 1.165407766516293e-15],
        [7.696705256201455e-15, 1.165407766516293e-15],
        [2.3456951405792538e-12, 1.2132268568537422e-15],
    ],
    ('supersat', 'kk2000_cam6', 100.0): [
        [6.689254173704831e-15, 1.2132268568537422e-15],
        [5.817259637036268e-15, 1.165407766516293e-15],
        [6.689254173704831e-15, 1.2132268568537422e-15],
        [5.817259637036268e-15, 1.165407766516293e-15],
        [5.817259637036268e-15, 1.165407766516293e-15],
        [6.689254173704831e-15, 1.2132268568537422e-15],
    ],
    ('supersat', 'kk2000_cam6', 300.0): [
        [4.796092781469286e-15, 1.2132268568537422e-15],
        [2.3398128292623546e-15, 1.165407766516293e-15],
        [4.796092781469286e-15, 1.2132268568537422e-15],
        [2.3398128292623546e-15, 1.165407766516293e-15],
        [2.3398128292623546e-15, 1.165407766516293e-15],
        [4.796092781469286e-15, 1.2132268568537422e-15],
    ],
    ('supersat', 'kk2000', 30.0): [
        [1.9605143383051486e-16, 0.0],
        [1.9019543612916113e-16, 0.0],
        [1.9605143383051486e-16, 0.0],
        [1.9019543612916113e-16, 0.0],
        [1.9019543612916113e-16, 0.0],
        [1.9605143383051486e-16, 0.0],
    ],
    ('supersat', 'kk2000', 100.0): [
        [3.101466607248841e-16, 0.0],
        [1.946753142765255e-16, 0.0],
        [3.101466607248841e-16, 0.0],
        [1.946753142765255e-16, 0.0],
        [1.946753142765255e-16, 0.0],
        [3.101466607248841e-16, 0.0],
    ],
    ('supersat', 'kk2000', 300.0): [
        [2.426709536465737e-16, 0.0],
        [2.7212116741323956e-16, 0.0],
        [2.426709536465737e-16, 0.0],
        [2.7212116741323956e-16, 0.0],
        [2.7212116741323956e-16, 0.0],
        [2.426709536465737e-16, 0.0],
    ],
}


@pytest.fixture(scope="module")
def checkpoint_probe(tmp_path_factory):
    from contextlib import redirect_stdout
    from io import StringIO

    path = probe.synthetic_checkpoint(tmp_path_factory.mktemp("mg2"))
    with redirect_stdout(StringIO()) as out:
        gaps = probe.main([str(path), "--ncol", "6"])
    return out.getvalue(), gaps


def test_real_state_probe_runs_and_passes_on_a_synthetic_checkpoint(checkpoint_probe):
    import re
    out, _ = checkpoint_probe
    assert "ORACLE PASS" in out and re.search(r"BITWISE on [1-9]\d* of", out)


def test_smooth_checkpoint_gaps(checkpoint_probe):
    _, gaps = checkpoint_probe
    assert gaps.keys() == _SMOOTH_GAPS.keys()
    for case, expected in _SMOOTH_GAPS.items():
        np.testing.assert_allclose(gaps[case], expected, rtol=1e-6, atol=1e-12,
                                   err_msg=str(case))


def test_production_deck_selects_incloud_and_threads_it():
    """RULE 3: the production deck names the switch, satisfies the lane guard,
    and the value reaches the Morrison leaf the MPAS lane builds."""
    import pathlib

    from scripts.run.run_amip import build_arg_parser

    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.driver.config import ExperimentConfig, GridConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    from legoesm.driver.run_config_yaml import load_yaml_config
    deck = (pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"
            / "amip_production.yaml")
    keys = load_yaml_config(deck, build_arg_parser())
    assert keys["morrison_warm_rain_incloud"] is True
    from legoesm.driver.config import DycoreConfig
    sub = {k: keys[k] for k in ("microphysics", "turbulence", "radiation",
                                "cld_macmic_num_steps", "use_clubb_cloud_fraction",
                                "morrison_warm_rain_incloud")}
    assert not keys.get("subgrid_autoconversion", False)
    cfg = ExperimentConfig(grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
                           dycore=DycoreConfig(discretization=keys["discretization"]),
                           cloud_scheme=keys["clouds"], **sub)
    cfg.validate_strict()
    assert thread_morrison_scalars(cfg, "morrison", MorrisonConfig()
                                   ).warm_rain_incloud is True


def _spectral_setup(incloud=True, n=2, turb="clubb"):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        isothermal_rest_state_spectral)
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    nlev = 6
    grid = create_gaussian_grid(8, dealiasing="quadratic")
    sigma = create_sigma_coordinate(nlev)
    shp = (grid.n_lat, grid.n_lon, nlev)
    # ice-supersaturated cloud ice on the top half: aist > CLUBB's alst there
    top = (jnp.arange(nlev) < nlev // 2)[None, None, :] * jnp.ones(shp)
    state = isothermal_rest_state_spectral(
        grid, sigma, T_init=250.0, p_s_init=1.0e5, perturbation_amplitude=0.5,
        tracers={"q_v": jnp.maximum(jnp.full(shp, 6.0e-4), 2.0e-3 * top),
                 "q_c": jnp.full(shp, 2.0e-4), "q_i": 1.0e-5 * top,
                 "q_r": jnp.zeros(shp)})
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="none",
                                  cloud_config=CloudConfig(scheme="cam6_clubb")),
        convection=ConvectionConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme=turb),
        microphysics=MicrophysicsConfig(
            scheme="morrison",
            morrison=MorrisonConfig(warm_rain_scheme="kk2000",
                                    warm_rain_incloud=incloud)))
    build = lambda: make_physics(cfg, model_type="spectral_pe", dt=1800.0,
                                 cld_macmic_num_steps=n)
    return build, cfg, grid, sigma, state


def test_spectral_lane_guard_needs_clubb_and_the_subcycle():
    for kw in (dict(n=1), dict(turb="tke")):
        build = _spectral_setup(**kw)[0]
        with pytest.raises(ValueError, match="cld_macmic_num_steps>=2"):
            build()
    assert callable(_spectral_setup()[0]())


def test_spectral_microphysics_reads_clubbs_cloud_fraction_from_the_same_substep(
        monkeypatch):
    """Spectral lane: Morrison's cloud fraction in sub-step i is
    max(CLUBB's sub-step-i alst, aist), with aist on the Gaussian latitudes
    in the (n_lat, n_lon) column order."""
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.turbulence import integration as ti
    written, read, aists, lats = [], [], [], []
    real_upd = ti._carry_update_with_cloud_fraction
    real_micro = mi.morrison_microphysics
    real_aist = mi.cam6_ice_stratus_fraction

    def aist(q_v, T, p, q_i, lat, *a, **k):
        out = real_aist(q_v, T, p, q_i, lat, *a, **k)
        aists.append(np.asarray(out))
        lats.append(np.asarray(lat))
        return out

    def upd(carry_field, carry_val, turb_out):
        # a distinct, spatially uniform CLUBB fraction per sub-step, so a
        # previous-sub-step read is distinguishable after the aist maximum
        cf = jnp.full_like(turb_out.cloud_fraction, 0.2 + 0.4 * len(written))
        turb_out = turb_out._replace(cloud_fraction=cf)
        written.append(np.asarray(cf))
        return real_upd(carry_field, carry_val, turb_out)

    def micro(*a, cloud_fraction=None, **k):
        read.append(None if cloud_fraction is None else np.asarray(cloud_fraction))
        return real_micro(*a, cloud_fraction=cloud_fraction, **k)
    monkeypatch.setattr(ti, "_carry_update_with_cloud_fraction", upd)
    monkeypatch.setattr(mi, "morrison_microphysics", micro)
    monkeypatch.setattr(mi, "cam6_ice_stratus_fraction", aist)
    # the sub-cycle remats each sub-step, which traces even under
    # disable_jit; the spies need concrete arrays
    monkeypatch.setattr(jax, "checkpoint", lambda f, **k: f)
    build, cfg, grid, sigma, state = _spectral_setup()
    fn = build()
    ncol = int(grid.n_lat) * int(grid.n_lon)
    ps = init_physics_state(ncol, 6, cfg)._replace(
        cloud_fraction=jnp.full((ncol, 6), 0.123))
    with jax.disable_jit():
        fn(state, grid, sigma, phys_state=ps)
    assert len(written) == len(read) == len(aists) == 2
    for w, r, ai in zip(written, read, aists):
        np.testing.assert_array_equal(
            np.maximum(np.clip(w.reshape(r.shape), 0.0, 1.0), ai), r)
    np.testing.assert_array_equal(
        lats[0].reshape(grid.n_lat, grid.n_lon),
        np.broadcast_to(np.asarray(grid.lat)[:, None], (grid.n_lat, grid.n_lon)))
    w0 = written[0].reshape(read[0].shape)
    assert (aists[0] > w0).any() and (aists[0] <= w0).any()
    assert not np.all(read[0] == 0.123)
    # the two sub-steps' CLUBB fractions differ, so the zip above
    # discriminates same-sub-step from previous-sub-step reads
    assert not np.array_equal(written[0], written[1])
    stale = np.maximum(np.clip(written[0].reshape(read[1].shape), 0.0, 1.0),
                       aists[1])
    assert not np.array_equal(stale, read[1])


def test_spectral_incloud_off_requests_no_carry(monkeypatch):
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    read = []
    real_micro = mi.morrison_microphysics

    def micro(*a, **k):
        read.append(k.get("cloud_fraction"))
        return real_micro(*a, **k)
    monkeypatch.setattr(mi, "morrison_microphysics", micro)
    monkeypatch.setattr(jax, "checkpoint", lambda f, **k: f)
    build, cfg, grid, sigma, state = _spectral_setup(incloud=False)
    fn_m = mi.make_microphysics_physics(cfg.microphysics, "spectral_pe", 900.0,
                                        cloud_config=cfg.radiation.cloud_config)
    assert not getattr(fn_m, "_wants_phys_state_ro", False)
    ncol = int(grid.n_lat) * int(grid.n_lon)
    with jax.disable_jit():
        build()(state, grid, sigma,
                phys_state=init_physics_state(ncol, 6, cfg))
    assert read == [None, None]


def test_spectral_incloud_compiled_gradient_is_finite_and_nonzero():
    """Deployment mode: jit(grad) through the checkpointed macmic scan."""
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    build, cfg, grid, sigma, state = _spectral_setup()
    fn = build()
    ncol = int(grid.n_lat) * int(grid.n_lon)
    ps = init_physics_state(ncol, 6, cfg)

    def loss(q_c):
        tr = dict(state.tracers)
        tr["q_c"] = q_c
        tend, _ = fn(state._replace(tracers=tr), grid, sigma, phys_state=ps)
        return jnp.sum(tend.T_hat.data.real ** 2)
    g = jax.jit(jax.grad(loss))(state.tracers["q_c"])
    g = np.asarray(g.data if hasattr(g, "data") else g)
    assert np.all(np.isfinite(g)) and np.any(g != 0.0)


def test_pipeline_lanes_refuse_kk2000_cam6_and_the_column_lane_does_not():
    """The FV/spectral pipeline has no CLUBB relvar hand-off, so kk2000_cam6
    is refused at build; the MPAS column loop builds its microphysics through
    make_physics (guarded above) and must not be refused here."""
    from legoesm.driver.config import ExperimentConfig, GridConfig
    from legoesm.driver.physics_pipeline import _resolve_microphysics
    kw = dict(microphysics="morrison", morrison_warm_rain_scheme="kk2000_cam6")
    with pytest.raises(ValueError, match="per-cell relvar"):
        _resolve_microphysics(ExperimentConfig(**kw))
    cfg = ExperimentConfig(grid=GridConfig(grid_type="mpas"), **kw)
    assert cfg.column_loop_lane
    assert _resolve_microphysics(cfg)[1].warm_rain_scheme == "kk2000_cam6"


@pytest.mark.parametrize("model_type",
                         ["nonhydrostatic", "plane", "mpas_nh", "spectral_pe"])
def test_relvar_flag_is_refused_on_lanes_that_never_forward_it(model_type):
    """Only the hydrostatic/mpas bridge forwards PhysicsState.relvar; elsewhere
    relvar_from_clubb=True must not satisfy the kk2000_cam6 guard."""
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.integration import (
        make_microphysics_physics,
    )
    mc = MicrophysicsConfig(scheme="morrison",
                            morrison=_cfg(warm_rain_scheme="kk2000_cam6"))
    with pytest.raises(ValueError, match="only the hydrostatic/mpas lane"):
        make_microphysics_physics(mc, model_type, 600.0, relvar_from_clubb=True)

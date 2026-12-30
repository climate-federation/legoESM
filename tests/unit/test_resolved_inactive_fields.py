"""``resolved_inactive_fields``: the production trainable set freezes out, by
name, exactly the core knobs the resolved options never read (measured in the
production MPAS physics: AD = FD = 0 for Morrison k_au/k_ac under kk2000 and
McFarlane h_topo with the SSO height wired; Morrison autocon_fact /
accre_enhan_fact are read only by the two kk2000 laws).  Each frozen name's reason is
pinned against the real kernel, with a control that the same fixture moves
when the option that reads it is selected."""
from __future__ import annotations

import pytest
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.combined import PhysicsConfig  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag.config import (  # noqa: E402
    GravityWaveDragConfig,
    McFarlaneConfig,
)
from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    MicrophysicsConfig,
    MorrisonConfig,
)
from legoesm.training.aimip_params import (  # noqa: E402
    aimip_active_scheme_keys,
    resolved_inactive_fields,
)

_MICRO = {"atm.micro.MorrisonConfig." + f for f in ("k_au", "k_ac", "x_star")}
_KK = {"atm.micro.MorrisonConfig." + f
       for f in ("autocon_fact", "accre_enhan_fact")}
_HTOPO = "atm.gwd.McFarlaneConfig.h_topo"
# default turbulence = smagorinsky, default arm WRF km_opt=3: the Lilly knobs are unread
_SMAG = {"atm.turb.SmagorinskyConfig." + f for f in ("C_s", "Pr_t", "l_mix_max")}


def _cfg(warm_rain="kk2000", gwd="mcfarlane"):
    return PhysicsConfig(
        microphysics=MicrophysicsConfig(
            scheme="morrison",
            morrison=MorrisonConfig(warm_rain_scheme=warm_rain)),
        gravity_wave_drag=GravityWaveDragConfig(scheme=gwd))


def _named(cfg, subgrid_orography):
    """The frozen names this file is about; the Morrison rules on resolved
    options are pinned in test_aimip_lane_inactive_fields.py."""
    return (resolved_inactive_fields(cfg, subgrid_orography=subgrid_orography)
            & (_MICRO | _KK | _SMAG | {_HTOPO}))


def test_sets_follow_the_resolved_options():
    assert _named(_cfg(), True) == (
        _MICRO | {_HTOPO} | _SMAG)
    assert _named(_cfg(), False) == _MICRO | _SMAG
    assert _named(_cfg("kk2000_cam6"), False) == _MICRO | _SMAG
    # "seifert_beheng" runs SB2001 as gSAM does since the 2026-10-20 oracle
    # port: k_au/k_ac/x_star are read by no law.
    assert _named(_cfg("seifert_beheng"), False) == _MICRO | _KK | _SMAG
    assert _named(_cfg("seifert_beheng_sb2001"), False) == _MICRO | _KK | _SMAG
    assert _HTOPO not in resolved_inactive_fields(
        _cfg(gwd="lindzen"), subgrid_orography=True)
    assert _HTOPO in resolved_inactive_fields(
        _cfg(gwd="mcfarlane+hines"), subgrid_orography=True)


def test_frozen_names_leave_the_core_trainable_set():
    from legoesm.training.param_collector import build_trainable_params
    cfg = _cfg()
    keys = aimip_active_scheme_keys(cfg)
    frozen = resolved_inactive_fields(cfg, subgrid_orography=True)
    full = build_trainable_params(active_scheme_keys=keys, tier="core")
    cut = build_trainable_params(active_scheme_keys=keys, tier="core",
                                 exclude=tuple(sorted(frozen)))
    core_frozen = {"atm.micro.MorrisonConfig.k_au", "atm.micro.MorrisonConfig.k_ac",
                   _HTOPO, "atm.turb.SmagorinskyConfig.C_s",
                   "atm.turb.SmagorinskyConfig.l_mix_max"}
    assert core_frozen <= set(full.raw_values)        # non-vacuous: they WERE in
    assert not (frozen & set(cut.raw_values))
    assert set(full.raw_values) - set(cut.raw_values) == core_frozen
    # tier 1 (user decision 2026-10-14): the kk2000 knobs are core and stay
    # trainable under kk2000; under seifert_beheng they leave, and k_au/k_ac
    # (read by no law since the 2026-10-20 oracle port) leave too
    assert _KK <= set(cut.raw_values)
    sb = _cfg("seifert_beheng")
    cut_sb = build_trainable_params(
        active_scheme_keys=keys, tier="core", exclude=tuple(sorted(
            resolved_inactive_fields(sb, subgrid_orography=True))))
    assert set(full.raw_values) - set(cut_sb.raw_values) == (
        _KK | core_frozen)


def _morrison_out(cfg):
    from legoesm.atmosphere.physics.microphysics.morrison import (
        morrison_microphysics,
    )
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
    rng = np.random.default_rng(3)
    n = 16
    q_c = jnp.asarray(rng.uniform(1e-4, 8e-4, n))[None]
    q_r = jnp.asarray(rng.uniform(1e-6, 2e-4, n))[None]
    rho = jnp.asarray(rng.uniform(0.8, 1.2, n))[None]
    z = jnp.zeros(q_c.shape)
    fields = dict(q_c=q_c, q_r=q_r, N_r=jnp.full(q_c.shape, 1e5))
    hyd = HydrometeorState(**{f: fields.get(f, z)
                              for f in HydrometeorState._fields})
    out = morrison_microphysics(
        jnp.full(q_c.shape, 288.0), jnp.full(q_c.shape, 1.0e-2), hyd,
        jnp.full(q_c.shape, 9.0e4), jnp.full((1, n + 1), 9.0e4), rho,
        jnp.full(q_c.shape, 200.0), 60.0, cfg)
    return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(out)
                           if hasattr(x, "dtype")])


def test_morrison_sb_knobs_unread_under_kk2000():
    """One knob at a time: bitwise inert under kk2000 and seifert_beheng_sb2001,
    REFUSED under seifert_beheng (which runs SB2001 as gSAM does since the
    2026-10-20 oracle port; the knobs have no gSAM counterpart).  Control that
    the fixture can see a warm-rain change: kk2000 vs SB2001 differ."""
    import pytest
    assert not np.array_equal(
        _morrison_out(MorrisonConfig(warm_rain_scheme="kk2000")),
        _morrison_out(MorrisonConfig(warm_rain_scheme="seifert_beheng_sb2001")))
    for knob in ("k_au", "k_ac", "x_star"):
        for law in ("kk2000", "seifert_beheng_sb2001"):
            base = MorrisonConfig(warm_rain_scheme=law)
            a = _morrison_out(base)
            b = _morrison_out(base._replace(
                **{knob: 2.0 * getattr(base, knob)}))
            assert np.array_equal(a, b), (knob, law)
        base = MorrisonConfig(warm_rain_scheme="seifert_beheng")
        with pytest.raises(ValueError, match="no counterpart"):
            _morrison_out(base._replace(**{knob: 2.0 * getattr(base, knob)}))


def test_morrison_kk2000_knobs_unread_under_seifert_beheng():
    """One knob at a time: bitwise inert under both Seifert-Beheng laws, each
    one moves the output under both kk2000 laws (the control that the fixture
    can see it)."""
    for knob in ("autocon_fact", "accre_enhan_fact"):
        for law, moves in (("seifert_beheng", False),
                           ("seifert_beheng_sb2001", False),
                           ("kk2000", True), ("kk2000_cam6", True)):
            base = MorrisonConfig(warm_rain_scheme=law)
            a = _morrison_out(base)
            b = _morrison_out(base._replace(
                **{knob: 2.0 * getattr(base, knob)}))
            assert (not np.array_equal(a, b)) is moves, (knob, law)


def _mcfarlane_drag(h_topo, h_topo_col):
    from legoesm.atmosphere.physics.gravity_wave_drag.mcfarlane import (
        mcfarlane_gwd,
    )
    ncol, nlev = 1, 30
    p_half = jnp.linspace(100e2, 1000e2, nlev + 1)[None, :]
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    T = jnp.full((ncol, nlev), 280.0)
    z_full = -7500.0 * jnp.log(p_full / 1000e2)
    z_half = -7500.0 * jnp.log(jnp.clip(p_half, 1.0, None) / 1000e2)
    out = mcfarlane_gwd(
        u=jnp.full((ncol, nlev), 25.0), v=jnp.zeros((ncol, nlev)), T=T,
        p_full=p_full, p_half=p_half, z_full=z_full, z_half=z_half,
        rho=p_full / (constants.R_d * T), lat=jnp.zeros((ncol,)), dt=600.0,
        config=McFarlaneConfig(h_topo=h_topo), h_topo_col=h_topo_col,
        p_ref_half=p_half[0], land_frac_col=jnp.ones(ncol))  # all land
    return jnp.sum(out.du_dt ** 2)


def test_mcfarlane_h_topo_unread_with_sso_column():
    h0 = McFarlaneConfig().h_topo
    # 300 m: uncapped launch with the E3SM 2*sgh displacement (50-200 m give
    # zero drag, >= 400 m saturates), so the fixture can see a height change
    col = jnp.full((1,), 300.0)
    assert float(jax.grad(_mcfarlane_drag, argnums=1)(h0, col)[0]) != 0.0
    assert float(jax.grad(_mcfarlane_drag)(h0, col)) == 0.0
    # forward too: the source DEPTH is a discrete level choice AD cannot see
    assert float(_mcfarlane_drag(h0, col)) == float(_mcfarlane_drag(8 * h0, col))
    assert float(jax.grad(_mcfarlane_drag)(h0, None)) != 0.0   # fallback reads it


def test_emanuel_cu_frozen_unless_cmt():
    """CONVECT's CU is read only by the momentum transport (#2266)."""
    from legoesm.atmosphere.physics.convection.config import (
        ConvectionConfig, EmanuelConfig)
    cu = "atm.conv.EmanuelConfig.cu_coefficient"

    def cfg(cmt):
        return _cfg()._replace(convection=ConvectionConfig(
            scheme="emanuel", emanuel=EmanuelConfig(enable_cmt=cmt)))

    assert cu in resolved_inactive_fields(cfg(False), subgrid_orography=False)
    assert cu not in resolved_inactive_fields(cfg(True), subgrid_orography=False)


def test_clubb_mf_entrainment_frozen_unless_clubb_mf():
    """CLUBB-MF's TKE entrainment is read only by the plume (clubb_mf)."""
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    n = "atm.turb.CLUBBConfig.mf_alphturb"

    def cfg(mf):
        return _cfg()._replace(turbulence=TurbulenceConfig(scheme="clubb", clubb_mf=mf))

    assert n in resolved_inactive_fields(cfg(False), subgrid_orography=False)
    assert n not in resolved_inactive_fields(cfg(True), subgrid_orography=False)


@pytest.mark.parametrize("scheme", ["sundqvist", "cam6_clubb"])
def test_constant_droplet_numbers_frozen_with_the_aerosol_number(scheme):
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.microphysics.arg_activation import ActivationConfig
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    cl = "atm.clouds.CloudConfig."
    shape = {"martin_pgam_slope", "martin_pgam_intercept", "pgam_max"}

    def frozen(aerosol, activation="proxy"):
        cfg = _cfg()
        micro = cfg.microphysics._replace(morrison=cfg.microphysics.morrison._replace(
            nc_from_aerosol=aerosol, activation=ActivationConfig(scheme=activation)))
        return resolved_inactive_fields(cfg._replace(
            microphysics=micro, radiation=RadiationConfig(cloud_config=CloudConfig(scheme=scheme))),
            subgrid_orography=False)

    constants = {"atm.micro.MorrisonConfig.Nc_0", cl + "Nc_default"}
    unread = {cl + f for f in shape} if scheme == "cam6_clubb" else set()
    assert frozen(True) - frozen(False) == constants | unread
    # "arg" can give no droplets, and then the constants act.
    assert frozen(True, "arg") - frozen(False) == unread

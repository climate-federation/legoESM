"""Public config and GSAM → cloudice → GSAM integration."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics import microphysics as mp
from legoesm.atmosphere.physics.microphysics import config, icon_cloudice as cloudice
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam
from legoesm.atmosphere.physics.microphysics.integration import get_microphysics_fn, min_tracer_slots
from legoesm.driver.kernel_registry import MICROPHYSICS_REGISTRY, resolve_kernel

ROOT = Path(__file__).resolve().parents[4]
BANK = ROOT / ".physics-validator" / "icon_oracle" / "cloudice_1mom" / "banked" / "fixtures"


def test_public_config_and_dispatch():
    assert mp.IconCloudiceConfig is cloudice.IconCloudiceConfig
    selected = mp.IconCloudiceConfig(tune_zvz0i=0.875)
    name, kernel, got = get_microphysics_fn(mp.MicrophysicsConfig(scheme="icon_cloudice", icon_cloudice=selected))
    assert name == "icon_cloudice"
    assert callable(kernel)
    assert got is selected
    assert min_tracer_slots(name) == 5
    assert resolve_kernel(MICROPHYSICS_REGISTRY, name) is cloudice.icon_cloudice_microphysics
    with pytest.raises(ValueError, match="icon_clouidce"):
        get_microphysics_fn(mp.MicrophysicsConfig(scheme="icon_clouidce"))
    with pytest.raises(ValueError, match="itype_satpres"):
        cloudice.icon_cloudice_coefficients(mp.IconCloudiceConfig(itype_satpres=3))


def test_existing_microphysics_defaults():
    existing = mp.MicrophysicsConfig()._asdict()
    assert existing.pop("icon_cloudice2mom") == mp.IconCloudice2momConfig()
    assert existing == dict(
        scheme="none", kessler=config.KesslerConfig(), sundqvist=config.SundqvistConfig(),
        seifert_beheng=config.SeifertBehengConfig(), morrison=config.MorrisonConfig(),
        thompson=config.ThompsonConfig(), p3=config.P3Config(), sdm=config.SDMConfig(),
        fast_sbm=config.FastSBMConfig(), ml_emulator=config.MicrophysicsMLEmulatorConfig(),
        ifs_cloudsc=config.IFSCloudscConfig(), icon_graupel=config.IconGraupelConfig(),
        icon_aes_graupel=config.IconAesGraupelConfig(), icon_cloudice=cloudice.IconCloudiceConfig(),
        thompson_aerosol=config.ThompsonAerosolConfig(),
    )
    assert get_microphysics_fn(mp.MicrophysicsConfig())[1] is None


def test_adjust_cloudice_adjust():
    with jax.enable_x64():
        with np.load(BANK / "base.npz") as fixture:
            cols = [0, 38, 76, 114, 152, 190, 228, 266]
            f = cloudice.IconCloudiceFields(**{k: jnp.asarray(fixture[f"in_{k}"][cols])
                                               for k in cloudice.IconCloudiceFields._fields})
        hydro = mp.HydrometeorState(q_c=f.qc, q_r=f.qr, q_i=f.qi, q_s=f.qs,
                                   q_g=f.qs, N_c=f.qnc[:, None] + jnp.zeros_like(f.t),
                                   N_r=f.qr, N_i=f.qi)
        cfg = cloudice.IconCloudiceConfig()
        dt = 30.0
        sat = dict(excess_sharpness=cfg.gsam_satadj_excess_sharpness,
                   qc_floor_sharpness=cfg.gsam_satadj_qc_floor_sharpness,
                   p_min_width_pa=cfg.gsam_satadj_p_min_width_pa)
        t1, v1, c1 = saturation_adjustment_gsam(f.t, f.qv, f.qc, f.p, **sat)
        coefs = cloudice.icon_cloudice_coefficients(cfg)
        stage = cloudice.icon_cloudice(
            f._replace(t=t1, qv=v1, qc=c1, qnc=jnp.full_like(f.qnc, coefs["cloud_num"]),
                       zninc=coefs["cooper_a"] * jnp.exp(coefs["cooper_b"] * (coefs["t0"] - t1))),
            coefs, zdt=dt, qi0=cfg.qi0, qc0=cfg.qc0, iv_start=0, iv_end=f.t.shape[0], k_start=0,
            l_cv=cfg.l_cv, ldass_lhn=False, ldiag_ttend=False, ldiag_qtend=False,
            ithermo_water=cfg.ithermo_water, widths=cloudice.icon_cloudice_widths(cfg))
        t2, v2, c2 = saturation_adjustment_gsam(stage.t, stage.qv, stage.qc, f.p, **sat)

        _, kernel, selected = get_microphysics_fn(mp.MicrophysicsConfig(scheme="icon_cloudice"))
        got = kernel(f.t, f.qv, hydro, f.p, None, f.rho, f.dz, dt, selected)
        ref = dict(dT_dt=(t2-f.t)/dt, dq_v_dt=(v2-f.qv)/dt, dq_c_dt=(c2-f.qc)/dt,
                   dq_i_dt=(stage.qi-f.qi)/dt, dq_r_dt=(stage.qr-f.qr)/dt,
                   dq_s_dt=(stage.qs-f.qs)/dt, precip_frozen=stage.prs_gsp + stage.pri_gsp,
                   precipitation=stage.prr_gsp + (stage.prs_gsp + stage.pri_gsp))
        for key, expected in ref.items():
            np.testing.assert_array_equal(getattr(got, key), expected, err_msg=key)
        for key in ("dq_g_dt", "dN_c_dt", "dN_r_dt", "dN_i_dt"):
            np.testing.assert_array_equal(getattr(got, key), 0)
        for before, after in ((f.t, t1), (t1, stage.t), (stage.t, t2)):
            assert np.max(np.abs(after - before)) > 0
        np.testing.assert_allclose(v1 + c1, f.qv + f.qc, rtol=0, atol=1e-12)
        np.testing.assert_allclose(v2 + c2, stage.qv + stage.qc, rtol=0, atol=1e-12)

        def loss(vapor_scale):
            out = kernel(f.t, f.qv * vapor_scale, hydro, f.p, None, f.rho, f.dz, dt, selected)
            return jnp.sum(out.precipitation)

        value, derivative = jax.jit(jax.value_and_grad(loss))(1.0)
        assert np.isfinite(value) and np.isfinite(derivative)
        assert derivative != 0.0

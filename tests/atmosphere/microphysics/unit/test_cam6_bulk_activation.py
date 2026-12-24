"""CAM6 bulk-aerosol droplet activation (microp_aero_run bulk branch, ndrop_bam) as the
prognostic droplet number's activation: the npccn formula, its RULE 5 switches (hard
limit, per-case gap at the default, gradient), the setup type dispatch and the MPAS lane
wiring.  The kernel itself is checked against cesm-jax in test_cam6_ndrop_bam.py.  x64.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants as K  # noqa: E402
from legoesm.atmosphere.physics.microphysics import cam6_ndrop_bam as B  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import MG2_QSMALL  # noqa: E402
from legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice import MINCLD  # noqa: E402

F = np.load(Path(__file__).resolve().parents[1] / "oracle_fixtures" / "cam6_ndrop_bam.npz")
META = json.loads(str(F["meta"]))
PROPS = B.BulkAerosolProps(tuple(META["names"]), tuple(F["density"]), tuple(F["dispersion"]),
                           tuple(F["hygro"]), tuple(F["num_to_mass"]))
NCASE, NLEV, DT = 6, 5, 300.0


def _case():
    """Six columns; each puts q_c and ast at and around the two switches."""
    r = np.random.default_rng(3)
    T = r.uniform(250.0, 300.0, (NCASE, NLEV))
    p = np.linspace(3.0e4, 9.5e4, NLEV)[None, :] * np.ones((NCASE, 1))
    lnq = np.log(MG2_QSMALL) + np.array([-0.02, 0.0, 0.002, 0.005, 0.02, 5.0])
    q_c = np.exp(lnq[:, None] + np.linspace(-0.004, 0.004, NLEV)[None, :])
    q_c[:, -1] = 1.0e-4                                   # one plainly cloudy layer per case
    q_c[1, 2] = MG2_QSMALL                                # CAM activates at equality (qc >= qsmall)
    lna = np.log(MINCLD) + np.array([-1.0, -0.004, 0.0, 0.003, 0.01, 2.0])
    ast = np.exp(lna[:, None] * np.ones((1, NLEV)))
    mmr = 10.0 ** r.uniform(-11, -8, (len(PROPS.names), NCASE, NLEV))
    nc = r.uniform(1e6, 1e8, (NCASE, NLEV))
    wsub = r.uniform(0.2, 2.0, (NCASE, NLEV))
    return [jnp.asarray(x) for x in (nc, T, p, q_c, wsub, ast, mmr)]


def _run(width, top_lev=1):
    nc, T, p, q_c, wsub, ast, mmr = _case()
    return B.cam6_bulk_npccn(nc, T, p, q_c, wsub, ast, mmr, PROPS, top_lev, DT, width, width)


def test_hard_limit_is_cams_formula():
    """microp_aero.F90 bulk branch: npccn = (dum max(ast, mincld) - nc)/dt, dum = ndrop_bam
    where qc >= qsmall (cesm-jax microp_aero.py:40-43); zero above top_lev."""
    nc, T, p, q_c, wsub, ast, mmr = _case()
    rho = p / (K.R_d * T)
    na, ma = B.bulk_number_and_mass(mmr, rho, PROPS, 2.0)
    dum = jnp.where(q_c >= MG2_QSMALL, B.ndrop_bam_run(wsub, T, rho, na, ma, PROPS), 0.0)
    want = np.asarray((dum * jnp.maximum(ast, MINCLD) - nc) / DT)
    got = np.asarray(_run(0.0))
    assert np.all(got[:, 0] == 0.0)
    np.testing.assert_allclose(got[:, 1:], want[:, 1:], rtol=1e-13, atol=0.0)
    assert np.any(np.asarray(dum)[:, 1:] > 0.0) and np.any(np.asarray(dum)[:, 1:-1] == 0.0)
    assert float(dum[1, 2]) > 0.0 and got[1, 2] == want[1, 2]


# max |default - hard| / max |hard| per case at log_width 0.01 (measured on this fixture,
# job 29518806): cases 0, 4, 5 sit outside both smoothing bands (gap exactly 0).
GAP = [0.0, 0.00015568409414438167, 0.00033223237540750636, 0.0006464229870554688, 0.0, 0.0]


def test_smooth_default_gap_per_case():
    hard, soft = np.asarray(_run(0.0)), np.asarray(_run(0.01))
    gap = np.abs(soft - hard).max(1) / np.abs(hard).max(1)
    np.testing.assert_allclose(gap, GAP, rtol=1e-6, atol=1e-12)


def test_gradient_through_both_switches_at_the_default():
    """Each switch on its own, in ln coordinates: finite-difference check, and a
    non-zero derivative INSIDE its smoothing band (where the hard switch has none)."""
    nc, T, p, q_c, wsub, ast, mmr = _case()
    run = lambda q, a: B.cam6_bulk_npccn(nc, T, p, q, wsub, a, mmr, PROPS, 1, DT, 0.01, 0.01)  # noqa: E731
    fq = lambda lq: run(jnp.exp(lq), ast)  # noqa: E731
    fa = lambda la: run(q_c, jnp.exp(la))  # noqa: E731
    check_grads(fq, (jnp.log(q_c),), order=1, modes=("rev",), eps=1e-6)
    check_grads(fa, (jnp.log(ast),), order=1, modes=("rev",), eps=1e-6)
    gq = np.asarray(jax.grad(lambda lq: jnp.sum(fq(lq)))(jnp.log(q_c)))
    ga = np.asarray(jax.grad(lambda la: jnp.sum(fa(la)))(jnp.log(ast)))
    assert np.all(np.isfinite(gq)) and np.all(np.isfinite(ga))
    # q_c ramp: case 2 sits at ln(qsmall) + 0.002 +- 0.004, inside (0, 0.01)
    assert np.all(gq[2, 2:4] > 0.0)
    # mincld floor: case 1 sits at ln(mincld) - 0.004, inside the band |.| < 0.005 where
    # the hard max has zero derivative; its cloudy bottom layer activates
    assert ga[1, -1] > 0.0
    hard = np.asarray(jax.grad(lambda la: jnp.sum(B.cam6_bulk_npccn(
        nc, T, p, q_c, wsub, jnp.exp(la), mmr, PROPS, 1, DT, 0.0, 0.0)))(jnp.log(ast)))
    assert hard[1, -1] == 0.0


def test_each_width_smooths_only_its_own_switch():
    """Separate widths (vote B): the cloud-water width moves only the q_c gate, the
    cloud-fraction width only the mincld floor.  Case 2 sits inside the q_c ramp (its cloud
    fraction moved well above the floor band here); case 1's cloudy bottom layer sits inside
    the floor band with q_c far above the ramp."""
    nc, T, p, q_c, wsub, ast, mmr = _case()
    ast = ast.at[2].set(MINCLD * np.e ** 2)
    run = lambda wq, wc: np.asarray(B.cam6_bulk_npccn(nc, T, p, q_c, wsub, ast, mmr, PROPS, 1, DT, wq, wc))  # noqa: E731
    hard, qonly, conly = run(0.0, 0.0), run(0.01, 0.0), run(0.0, 0.01)
    np.testing.assert_array_equal(qonly[1, -1], hard[1, -1])    # floor band untouched by qc width
    assert qonly[2, 2] != hard[2, 2]                             # q_c ramp moved by qc width
    np.testing.assert_array_equal(conly[2], hard[2])             # q_c ramp untouched by cf width
    assert conly[1, -1] != hard[1, -1]                           # floor moved by cf width


def test_single_precision_stays_single_and_matches():
    """A float32 column is not promoted by the property tables, and agrees with float64."""
    case = _case()
    want = np.asarray(B.cam6_bulk_npccn(*case, PROPS, 1, DT, 0.01, 0.01))
    got = B.cam6_bulk_npccn(*(x.astype(jnp.float32) for x in case), PROPS, 1, DT, 0.01, 0.01)
    assert got.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-3, atol=1e-6 * np.abs(want).max())


def test_builder_refuses_an_unknown_activation_setup():
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    on = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(
        warm_rain_incloud=True, prognostic_droplet_number=True))
    with pytest.raises(TypeError, match="Cam6BulkActivation"):
        make_microphysics_physics(on, "mpas", 60.0, cloud_config=CloudConfig(scheme="cam6_clubb"),
                                  clubb_config=CLUBBConfig(), relvar_from_clubb=True,
                                  cam6_activation=object())


def _bulk_setup(nlevf, ncol):
    from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import Cam6BulkAerosolFile
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics.cam6_bulk_aerosol_optics import (
        BULK_PROPERTY_FILES, Cam6RadiationAerosol)
    names = tuple(n for n, _ in BULK_PROPERTY_FILES)
    f = Cam6BulkAerosolFile(None, None, None, np.zeros(nlevf), np.linspace(0.05, 1.0, nlevf), 1.0e5, ())
    aer = Cam6RadiationAerosol(f, None, names, (), (None,) * len(names), None, None, True)
    props = B.BulkAerosolProps(*(t[:len(names)] for t in PROPS))
    assert props.names[0] == "SULFATE" and len(props.names) == 13
    rec = {n: 1.0e-7 * (i + 1) * jnp.ones((2, nlevf, ncol)) for i, n in enumerate(names)}
    forcing = {"cam6_bulk_aerosol": {"rec": rec, "PS": jnp.full((2, ncol), 1.0e5),
                                     "fact1": jnp.asarray(0.5)}}
    return B.Cam6BulkActivation(aer, props, 0, 0.01, 0.01), forcing


def test_bulk_setup_runs_ndrop_bam_before_microphysics(monkeypatch):
    """The MPAS lane with a Cam6BulkActivation calls the bulk branch (never dropmixnuc)
    once per macmic sub-step and hands its npccn to the microphysics."""
    from legoesm.atmosphere.physics.combined import make_physics
    from legoesm.atmosphere.physics.microphysics import cam6_dropmixnuc as D
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from tests.atmosphere.microphysics.unit.test_cam6_activation_wiring import _lane, _moist_mg2_state
    calls, micro_kw, rhos = [], [], []
    real_bulk, real_micro, real_conv = B.cam6_bulk_npccn, mi.morrison_microphysics, mi.number_per_mass_to_per_volume

    def bulk(*a, **k):
        out = real_bulk(*a, **k)
        calls.append(np.asarray(out))
        return out

    def conv(n, rho):
        if calls and len(rhos) < len(calls) and np.array_equal(np.asarray(n), calls[-1]):
            rhos.append(np.asarray(rho))                              # the npccn conversion
        return real_conv(n, rho)

    def micro(*a, **k):
        micro_kw.append(np.asarray(k["npccn"]))
        return real_micro(*a, **k)

    def modal(*a, **k):
        raise AssertionError("modal activation called under the bulk setup")
    monkeypatch.setattr(B, "cam6_bulk_npccn", bulk)
    monkeypatch.setattr(mi, "morrison_microphysics", micro)
    monkeypatch.setattr(mi, "number_per_mass_to_per_volume", conv)
    monkeypatch.setattr(D, "cam6_microp_aero_npccn", modal)
    _, cfg, _ = _lane(module_checkpoint=False)     # the spies read concrete values
    mesh, sigma, state = _moist_mg2_state()
    tr = dict(state.tracers)
    # liquid everywhere and almost no droplets: activation must raise the number
    tr["N_c"] = tr["N_c"].replace(data=jnp.full_like(tr["N_c"].data, 1.0))
    tr["q_c"] = tr["q_c"].replace(data=jnp.full_like(tr["q_c"].data, 1.0e-4))
    state = state._replace(tracers=tr)
    ncol, nlev = state.T.data.shape
    setup, forcing = _bulk_setup(4, ncol)
    fn = make_physics(cfg, model_type="mpas", dt=600.0, cld_macmic_num_steps=2, cam6_activation=setup)
    ps = init_physics_state(ncol, nlev, cfg)._replace(clubb_wp2_iface=jnp.full((ncol, nlev + 1), 0.5))
    fn(state, mesh, sigma, phys_state=ps, forcing=forcing)
    assert len(calls) == len(micro_kw) == len(rhos) == 2
    assert any(np.any(a > 0.0) for a in calls)       # the first sub-step activates
    for a, m, rho in zip(calls, micro_kw, rhos):
        assert np.all(np.isfinite(a))
        assert np.all((rho > 0.01) & (rho < 2.0))                    # air density [kg/m^3]
        np.testing.assert_allclose(m, a * rho, rtol=1e-14, atol=0.0)   # per kg -> per m^3, once


def test_experiment_config_and_cli():
    from legoesm.driver.config import ExperimentConfig
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    d = ExperimentConfig._field_defaults
    assert d["morrison_droplet_activation"] == "cam6_modal"
    base = dict(microphysics="morrison", morrison_prognostic_droplet_number=True)
    for kw, msg in ((dict(morrison_droplet_activation="bulk"), "choose 'cam6_modal' or 'cam6_bulk'"),
                    (dict(morrison_droplet_activation="cam6_bulk"), "cam6_radiation_aerosol_bulk_file"),
                    (dict(morrison_bulk_activation_qc_log_width=0.02), "qc_log_width is read only with"),
                    (dict(morrison_bulk_activation_cf_log_width=0.02), "cf_log_width is read only with"),
                    (dict(morrison_droplet_activation="cam6_bulk", morrison_bulk_activation_qc_log_width=-1.0),
                     r"qc_log_width must be .*\[0, 2 ln 2\]"),
                    (dict(morrison_droplet_activation="cam6_bulk", morrison_bulk_activation_cf_log_width=-1.0),
                     r"cf_log_width must be .*\[0, 2 ln 2\]")):
        with pytest.raises(ValueError, match=msg):
            ExperimentConfig(**base, **kw).validate_strict()
    parser = build_arg_parser()
    c = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--morrison-droplet-activation", "cam6_bulk",
        "--morrison-bulk-activation-qc-log-width", "0.02",
        "--morrison-bulk-activation-cf-log-width", "0.03"]), parser))
    assert (c.morrison_droplet_activation, c.morrison_bulk_activation_qc_log_width,
            c.morrison_bulk_activation_cf_log_width) == ("cam6_bulk", 0.02, 0.03)


def test_zero_and_negative_cloud_inputs_stay_finite():
    """Advected q_c and the cloud fraction can be 0 or slightly negative: value and
    gradient stay finite at the default and the hard limit (GLM review finding F1)."""
    nc, T, p, q_c, wsub, ast, mmr = _case()
    q_c = q_c.at[0, 1:3].set(jnp.asarray([0.0, -1.0e-30]))
    ast = ast.at[0, 1:3].set(jnp.asarray([0.0, -1.0e-12]))
    for wd in (0.01, 0.0):
        f = lambda q, a: jnp.sum(B.cam6_bulk_npccn(nc, T, p, q, wsub, a, mmr, PROPS, 1, DT, wd, wd))  # noqa: E731
        v, (gq, ga) = jax.value_and_grad(f, argnums=(0, 1))(q_c, ast)
        assert np.isfinite(float(v)) and np.all(np.isfinite(gq)) and np.all(np.isfinite(ga))

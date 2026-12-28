"""Read-only operator ledger of WRF KF-Eta's own column energy residual (#2280)
and of its closure by the wrapper (#3102).

Plume exchange includes unresolved internal moist-cp, latent-heat, lookup and
mixing approximations. Changing constants in the final column norm does not
measure those causes. All numerical execution belongs on compute nodes.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.convection import _kf_eta as kfe

from legoesm import constants
from tests.atmosphere import test_kain_fritsch_oracle as oracle
from tests.atmosphere.test_kf_eta_d5_d6 import _PREVIOUS, _args, _budgets
from tests.atmosphere.test_kf_eta_rule5_local import _DEFAULT, _provenance

# The ledger follows ONE closure solution: the averages over neighbouring
# whole-number counts (#2280) are off, all other default widths on.
_COUNTS_OFF = dict(timec_clip_width_s=0.0, timec_count_width=0.0, substep_count_width=0.0,
                   substep_limit_width=0.0, closure_lcl_width=0.0)
_RUN_PROVENANCE = _provenance()
_PROBE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_CORE_SHA256 = hashlib.sha256(Path(kfe.__file__).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    """One process otherwise runs out of LLVM code memory (test_kf_eta_rule5_local.py)."""
    yield
    jax.clear_caches()


def _subsidence_work(fxm, z, timec, emsd, gravity, inc, kk):
    """Specific mechanical work, positive for downward mass flux (z up)."""
    dz = z - jnp.concatenate([z[:1], z[:-1]])
    return jnp.where(inc & (kk >= 2), gravity * fxm * dz * timec * emsd, 0.0)


@functools.lru_cache(maxsize=1)
def _instrumented():
    """Insert assignments only, retaining every original source line in order.

    Select sources alongside TG/QG, before F can change for another iteration.
    This test-only copy never enters production imports or dispatch.
    """
    path = Path(kfe.__file__)
    original = path.read_text()
    src = original
    anchor = '            TG=T0, QG=Q0, KLCL=KLCL,'
    assert src.count(anchor) == 1
    src = src.replace(anchor, '            audit=jnp.zeros((16, NP), dtype),\n' + anchor)
    anchor = '\n        def advect(X, src, OMG, FXM, nstep, dtime):\n'
    assert src.count(anchor) == 1
    replay = '''
        def energy_transport(X, src, OMG, FXM, nstep, dtime):
            def step(c, s):
                state, total = c
                nxt = _upstream_step(state, OMG, FXM, inc, LTOPD, kk, src, dtime, EMSD, uw)
                pure = _upstream_step(state, OMG, FXM, inc, LTOPD, kk,
                                      lambda fin, fout: fin - fout, dtime, EMSD, uw)
                return (jnp.where(s < nstep, nxt, state),
                        total + jnp.where(s < nstep, pure - state, 0.0)), None
            (_, total), _ = jax.lax.scan(step, (X, zf),
                                       jnp.arange(_MAX_SUBSTEPS, dtype=i32))
            return total
'''
    src = src.replace(anchor, replay + anchor)
    anchor = '            THTAG = THPA\n'
    assert src.count(anchor) == 1
    src = src.replace(anchor, '''
            audit_trth = energy_transport(jnp.where(inc, THTA0, 0.0), th_src,
                                            OMG, FXM, NSTEP, DTIME)
            audit_trq = energy_transport(jnp.where(inc, Q0, 0.0), q_src,
                                           OMG, FXM, NSTEP, DTIME)
''' + anchor)
    for suffix in ('B4s', 'B4'):
        indent = '                ' if suffix == 'B4s' else '            '
        line = indent + 'n["TG"] = _w(a, TG, c["TG"])  # kfsw: ' + suffix + '\n'
        assert src.count(line) == 1
        expressions = [
            'jnp.where(inc, (F["UDR"] * THTAU - F["UER"] * THTA0) * TIMEC * EMSD, 0.0)',
            'jnp.where(inc, (F["UDR"] * QDT - F["UER"] * Q0) * TIMEC * EMSD, 0.0)',
            'jnp.where(inc, (dd_th + F["DER"] * THTA0) * TIMEC * EMSD, 0.0)',
            'jnp.where(inc, (dd_q + F["DER"] * Q0) * TIMEC * EMSD, 0.0)',
            'THPA', 'QPA', 'QG', 'THTA0', 'TG', 'P0', 'Q0', 'T0', 'inc.astype(dtype)',
            'audit_trth', 'audit_trq',
            '_energy_work(FXM, Z0, TIMEC, EMSD, G, inc, kk)',
        ]
        added = indent + 'n["audit"] = _w(a, jnp.stack([\n'
        added += ''.join(indent + '    ' + e + ',\n' for e in expressions)
        added += indent + ']), c["audit"])\n'
        src = src.replace(line, line + added)
    anchor = '            dtdt=fin(DTDT)[sl],'
    assert src.count(anchor) == 1
    src = src.replace(anchor, '''            audit=fin(C["audit"]), audit_ice=fin(QIG + QSG)[sl],
            audit_keep=fin(1.0 - C["R"] if soft_cl else jnp.ones((), dtype)),
            audit_timec=fin(TIMEC),
''' + anchor)
    lines = iter(src.splitlines())
    assert all(any(line == old for line in lines) for old in original.splitlines())
    module = types.ModuleType("kf_eta_energy_audit")
    sys.modules[module.__name__] = module
    exec(compile(src, str(path), "exec"), module.__dict__)
    module._energy_work = _subsidence_work
    return module


def _ledger(o, args, kc):
    """W/m2, z up; positive heating/storage, rain positive out of the column.

    Fixed sources act for NSTEP*DTIME = TIMEC (not necessarily TIMECf).
    Subtracting these from actual advected increments leaves accumulated
    fin-fout, including transport of already injected plume material.
    """
    a = np.asarray(o["audit"])[:, :, 1:-1]
    (uth, uq, dth, dq, thpa, qpa, qg, th0, tg, p, q0, t0, inc,
     replay_th, replay_q, work) = np.moveaxis(a, 1, 0)
    inc = inc.astype(bool)
    mass = np.asarray(args[5] * args[7])
    invex0 = 1.0 / np.asarray(kfe._exner(jnp.asarray(p), jnp.asarray(q0)))
    invexg = 1.0 / np.asarray(kfe._exner(jnp.asarray(p), jnp.asarray(qg)))
    timec = np.asarray(o["timec"])
    rate = np.divide(np.asarray(o["audit_keep"]), timec,
                     out=np.zeros_like(timec), where=timec != 0.0)[:, None]

    def col(x):
        return np.sum(mass * x * rate, axis=-1)

    trth = thpa - th0 - uth - dth
    trq = np.where(inc, qpa - q0 - uq - dq, 0.0)
    # Independent fin-fout accumulation catches source misattribution which a
    # telescoping total alone cannot see. Bounds include rounded stored states.
    eps = np.finfo(np.float64).eps
    for inferred, replay, state in ((trth, replay_th, th0), (trq, replay_q, q0)):
        error = np.abs(inferred - replay)
        allowance = 64 * eps * (np.abs(state) + np.abs(inferred) + np.abs(replay))
        assert np.all(error <= allowance), ("transport replay", error, allowance)
    parts = dict(
        updraft_exchange=col(kc.cp * uth * invex0 + constants.L_v * uq),
        downdraft_exchange=col(kc.cp * dth * invex0 + constants.L_v * dq),
        # A downward interior mass flux does +g*F*dz work. Conservative dry
        # static energy fluxes telescope to zero; theta transport differs by
        # this work plus the measured discrete Exner-weighting discrepancy.
        subsidence_work=col(work),
        theta_minus_dse_work=col(kc.cp * trth * invex0 - work),
        subsidence_vapour=col(constants.L_v * trq),
        humidity_exner=col(np.where(inc, kc.cp * thpa * (invexg - invex0), 0.0)),
        moisture_borrow=col(constants.L_v * (qg - np.where(inc, qpa, q0))),
    )
    # Show the actual shallow reset's effect separately from source physics.
    # A model step merely multiplies these rates; it adds no independent source.
    accumulated = np.asarray(o["audit_timec"])
    fraction = np.divide(timec, accumulated, out=np.ones_like(timec), where=accumulated != 0.0)
    before_reset = sum(parts.values())
    parts = {k: v * fraction for k, v in parts.items()}
    parts["time_normalization"] = before_reset * (1.0 - fraction)
    ice = np.asarray(o["audit_ice"])
    cpm = kc.cp * (1.0 + kfe._CPM_Q * qg)
    parts["feedback_melt_dry_cp"] = col(-kfe._RLF * ice)
    parts["feedback_melt_moist_cp"] = col(kfe._RLF * ice * (1.0 - kc.cp / cpm))
    parts["host_dry_cp"] = np.sum(mass * (constants.c_pd - kc.cp) * np.asarray(o["dtdt"]), axis=-1)
    thermal = col(kc.cp * ((thpa - th0) * invex0
                          + np.where(inc, thpa * (invexg - invex0), 0.0)
                          - kfe._RLF * ice / cpm))
    parts["temperature_roundoff"] = np.sum(mass * kc.cp * np.asarray(o["dtdt"]), axis=-1) - thermal
    state_roundoff = col(64 * eps * kc.cp * (np.abs(t0) + np.abs(tg)))
    assert np.all(np.abs(parts["temperature_roundoff"]) <= state_roundoff)
    _, _, residual, bound = _budgets(o, args)
    parts["roundoff_remainder"] = residual - sum(parts.values())
    assert np.all(np.abs(parts["roundoff_remainder"]) <= bound), (parts, bound)
    np.testing.assert_allclose(sum(parts.values()), residual, rtol=0.0, atol=1e-9)
    return {k: v.tolist() for k, v in parts.items()}


def _ratios(residual, denominator):
    return [float(r / d) if d != 0.0 else None for r, d in zip(residual, denominator)]


@pytest.mark.parametrize("mode", ["hard", "previous", "default"])
@pytest.mark.parametrize("arm", [a for a in oracle._arms()
                                if oracle._meta(dict(np.load(oracle._FIX)), a)["warm_rain"]])
def test_energy_operator_ledger(monkeypatch, mode, arm):
    fx = dict(np.load(oracle._FIX))
    sm = {"hard": kfe.KF_HARD, "previous": _PREVIOUS, "default": _DEFAULT}[mode]._replace(**_COUNTS_OFF)
    plain = oracle._run_core(fx, arm, smoothing=sm)
    monkeypatch.setattr(oracle, "kf_eta_para", _instrumented().kf_eta_para)
    o = oracle._run_core(fx, arm, smoothing=sm)
    for key in oracle._OUT + ("pratec",):
        np.testing.assert_array_equal(o[key], plain[key], err_msg=key)
    args = _args(fx)
    meta = oracle._meta(fx, arm)
    args[7] = jnp.asarray(fx[f"rhoe_{meta['cs']}_bu"])
    kc = oracle._consts(fx, meta["cs"])
    mass = np.asarray(args[5] * args[7])
    _, _, residual, bound = _budgets(o, args)
    heat_terms = mass * constants.c_pd * np.asarray(o["dtdt"])
    vapour_terms = mass * constants.L_v * np.asarray(o["dqdt"])
    heating = heat_terms.sum(axis=-1)
    rain_lv = constants.L_v * np.asarray(o["pratec"])
    gross_heat = np.abs(heat_terms).sum(axis=-1)
    gross_vapour = np.abs(vapour_terms).sum(axis=-1)
    scales = dict(surface_rain_Lv=rain_lv, column_heating=heating,
                  gross_heating=gross_heat, gross_vapour=gross_vapour,
                  gross_total=gross_heat + gross_vapour)
    parts = _ledger(o, args, kc)
    ref = {k: fx[f"{arm}_{k}"] for k in oracle._OUT + ("pratec",)}
    reference_energy = _budgets(ref, args)[2]
    if mode == "hard":
        np.testing.assert_allclose(residual, reference_energy, rtol=oracle._TOL, atol=1e-9)
    provenance = {**_RUN_PROVENANCE, "metric": "signed host column energy residual W/m2",
                  "core_sha256": _CORE_SHA256, "probe_sha256": _PROBE_SHA256,
                  "active_widths": sm._asdict(), "constants": kc._asdict()}
    record = dict(provenance=provenance, arm=arm, mode=mode, meta=meta,
                  window="instantaneous rate over timec_s; applied for model_dt_s",
                  model_dt_s=meta["dt"], timec_s=np.asarray(o["timec"]).tolist(),
                  accumulated_timec_s=np.asarray(o["audit_timec"]).tolist(),
                  residual_Wm2=residual.tolist(), reference_residual_Wm2=reference_energy.tolist(),
                  model_step_residual_Jm2=(residual * meta["dt"]).tolist(),
                  scales_Wm2={k: v.tolist() for k, v in scales.items()},
                  fractions={k: _ratios(residual, v) for k, v in scales.items()},
                  parts_Wm2=parts, roundoff_bound_Wm2=bound.tolist())
    print("ENERGY_LEDGER", json.dumps(record))
    if dest := os.environ.get("KF_R3_RECORD_DIR"):
        Path(dest, f"{mode}_{arm}.json").write_text(json.dumps(record, indent=2) + "\n")


@pytest.mark.parametrize("width", [0.0, _DEFAULT.omg_upwind_width_pas])
def test_prescribed_subsidence_known_energy(width):
    """Dry prescribed downward exchange; no condensation or plume source.

    Equal layer masses; one interior face moves F*dt of upper-layer theta
    downward. Analytic heating is cp*F*theta_upper*(1/exner_low-1/exner_up).
    This isolates the discrete subsidence operator, not full column physics.
    """
    theta = jnp.asarray([0.0, 300.0, 320.0, 0.0])
    p = jnp.asarray([1e5, 9e4, 7e4, 1e4])
    ex = kfe._exner(p, jnp.zeros_like(p))
    flux, dt, mass = 0.2, 10.0, 100.0
    omg = jnp.asarray([0.0, 0.0, flux, 0.0])
    inc = jnp.asarray([False, True, True, False])
    kk = jnp.arange(4)
    uw = (width, 1.0, 1.0) if width else None
    step = kfe._upstream_step(theta, omg, omg, inc, 2, kk,
                              lambda fin, fout: fin - fout, dt,
                              jnp.full((4,), 1.0 / mass), uw)
    np.testing.assert_allclose(np.sum(np.asarray(step - theta)), 0.0, atol=1e-13, rtol=0.0)
    args = [jnp.zeros((1, 2)) for _ in range(8)]
    args[5], args[7] = jnp.ones((1, 2)), jnp.full((1, 2), mass)
    o = {k: jnp.zeros((1, 2)) for k in oracle._OUT}
    o["dtdt"] = ((step - theta) / ex / dt)[None, 1:3]
    o["pratec"] = jnp.zeros((1,))
    z = jnp.zeros_like(theta)
    work = _instrumented()._energy_work(omg, jnp.asarray([0.0, 0.0, 1000.0, 1000.0]),
                                       dt, jnp.full((4,), 1.0 / mass), constants.g, inc, kk)
    o["audit"] = jnp.stack([
        z, z, z, z, step, z, z, theta, step / ex, p, z, theta / ex,
        inc.astype(theta.dtype), step - theta, z, work])[None, ...]
    o["audit_keep"] = jnp.ones((1,))
    o["timec"] = o["audit_timec"] = jnp.asarray([dt])
    o["audit_ice"] = jnp.zeros((1, 2))
    got = _budgets(o, args)[2][0]
    want = constants.c_pd * flux * float(theta[2]) * float(1.0 / ex[1] - 1.0 / ex[2])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-9)
    parts = _ledger(o, args, oracle._consts(dict(np.load(oracle._FIX)), "L"))
    np.testing.assert_allclose(parts["subsidence_work"], [constants.g * flux * 1000.0],
                               rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(np.asarray(parts["subsidence_work"])
                               + parts["theta_minus_dse_work"], [want], rtol=1e-12, atol=1e-9)
    assert abs(got) > 1.0
    # Perturb the actual captured source, not a scalar fed to a comparator.
    # The independent transport replay must expose the misattribution.
    for sign in (-1.0, 1.0):
        bad = {**o, "audit": o["audit"].at[0, 0, 1].set(sign)}
        with pytest.raises(AssertionError):
            _ledger(bad, args, oracle._consts(dict(np.load(oracle._FIX)), "L"))
    print("PRESCRIBED_SUBSIDENCE", width, "energy_Wm2", got, "analytic_Wm2", want)


def test_prescribed_subsidence_control_rejects_reversed_transport(monkeypatch):
    original = kfe._upstream_step

    def reversed_step(x, *args, **kwargs):
        return x - (original(x, *args, **kwargs) - x)

    monkeypatch.setattr(kfe, "_upstream_step", reversed_step)
    for width in (0.0, _DEFAULT.omg_upwind_width_pas):
        with pytest.raises(AssertionError):
            test_prescribed_subsidence_known_energy(width)


def test_prescribed_subsidence_control_rejects_wrong_work(monkeypatch):
    module = _instrumented()
    original = module._energy_work
    # The same helper is called inside the captured real-column path.
    for factor in (0.0, -1.0, 2.0):
        monkeypatch.setattr(module, "_energy_work", lambda *a: factor * original(*a))
        for width in (0.0, _DEFAULT.omg_upwind_width_pas):
            with pytest.raises(AssertionError):
                test_prescribed_subsidence_known_energy(width)


@pytest.mark.parametrize("mode", ["hard", "default"])
@pytest.mark.parametrize("arm", ["L_nat_w0", "L_nat_w05", "L_nat_w05_dt360",
                                "L_nat_w05_t1", "L_u20_w05"])
def test_wrapper_closes_the_core_energy_residual(mode, arm):
    """Host column energy at the wrapper seam (#3102), W/m2.

    "off" passes on the core's residual unchanged, for the core run on the
    wrapper's inputs (mixing ratio, dry layer mass); "exact" removes it and
    reports it.  Prints both per column (the before/after figure's data).
    """
    fx = dict(np.load(oracle._FIX))
    m, x = oracle._wrapper_inputs(fx, arm)
    cfg = (oracle._WRF if mode == "hard" else oracle._WRF_DEFAULT)._replace(
        enable_rh_trigger_perturb=m["trigger"] == 3)
    mass = (fx["p_half"][:, 1:] - fx["p_half"][:, :-1]) / constants.g
    dry = 1.0 - fx["q"]

    def host(dT, dq):
        heat, lat = mass * constants.c_pd * np.asarray(dT), mass * constants.L_v * np.asarray(dq)
        return (heat + lat).sum(axis=-1), (np.abs(heat) + np.abs(lat)).sum(axis=-1)

    out = {c: oracle.kain_fritsch_convection(**x, config=cfg._replace(wrf_enthalpy_correction=c))[0]
           for c in ("off", "exact")}
    off, scale = host(out["off"].dT_dt, out["off"].dq_v_dt)
    exact, _ = host(out["exact"].dT_dt, out["exact"].dq_v_dt)
    core = oracle._run_core({**fx, "q": fx["q"] / dry, "rhoe_L_bu": fx["rhoe_L_bu"] * dry[:, ::-1]},
                            arm, smoothing=kfe.KF_HARD if mode == "hard" else _DEFAULT)
    want, _ = host(np.asarray(core["dtdt"])[:, ::-1], np.asarray(core["dqdt"])[:, ::-1] * dry)
    assert np.all(np.abs(off - want) <= oracle._TOL * scale), (off, want)
    assert np.all(np.abs(exact) <= 64 * np.finfo(np.float64).eps * scale), exact
    np.testing.assert_allclose(np.asarray(out["exact"].energy_correction), -off,
                               rtol=1e-9, atol=1e-9)
    assert np.abs(off).max() > 1.0
    print("WRAPPER_ENERGY", json.dumps(dict(mode=mode, arm=arm, off_Wm2=off.tolist(),
                                            exact_Wm2=exact.tolist())))

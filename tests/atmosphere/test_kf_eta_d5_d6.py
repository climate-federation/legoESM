"""D5/D6 local contracts and column evidence, issue #2280 round 2.

Only CPU fp64 compute-node execution is supported for this validation lane.
Gap records reuse the existing fixture, oracle tolerance and per-case metric.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.convection import _kf_eta as kfe
from legoesm.core.conservation import dycore_column_energy

from legoesm import constants
from tests.atmosphere.test_kain_fritsch_oracle import _FIX, _OUT, _arms, _consts, _meta, _run_core
from tests.atmosphere.test_kf_eta_rule5_local import (
    _DEFAULT,
    _GAPS,
    _provenance,
    measure_case,
)

_NEW = ("shear_sign_width_ms", "cbh_splice_width_kft")
_PREVIOUS = _DEFAULT._replace(**{f: 0.0 for f in _NEW})


def _assert_known_nonconserving_energy(mode, arm, energy):
    """Signed known non-conserving defect: maximum 2441.528904155 W/m2."""
    records = json.loads(_GAPS.read_text())["energy"]
    assert records["provenance"]["fixture_sha256"] == _provenance()["fixture_sha256"]
    assert records["provenance"]["widths"] == _DEFAULT._asdict()
    np.testing.assert_allclose(energy, records["residual_Wm2"][mode][arm],
                               rtol=1e-6, atol=1e-9,
                               err_msg=f"known non-conserving KF-Eta: {mode} {arm}")


def test_known_nonconserving_energy_gate_rejects_both_directions():
    """Each stored column rejects either signed perturbation and sign reversal."""
    records = json.loads(_GAPS.read_text())["energy"]["residual_Wm2"]
    for mode, arms in records.items():
        for arm, values in arms.items():
            want = np.asarray(values)
            _assert_known_nonconserving_energy(mode, arm, want)
            for col in range(len(want)):
                for sign in (-1.0, 1.0):
                    changed = want.copy()
                    changed[col] += sign * max(1e-8, abs(want[col]) * 1e-4)
                    with pytest.raises(AssertionError, match="known non-conserving"):
                        _assert_known_nonconserving_energy(mode, arm, changed)
                if 2.0 * abs(want[col]) > 1e-9 + 1e-6 * abs(want[col]):
                    changed = want.copy()
                    changed[col] *= -1.0
                    with pytest.raises(AssertionError, match="known non-conserving"):
                        _assert_known_nonconserving_energy(mode, arm, changed)


def _poly(x):
    # Independent copy of the oracle expression, including evaluation order.
    return 0.96729352 + x * (-0.70034167 + x * (0.162179896 + x * (
        -1.2569798e-2 + x * (4.2772e-4 - x * 5.44e-6))))


def test_original_jumps_and_hard_limit():
    x = jnp.asarray([-1.0, -0.01, 0.0, 0.01, 1.0])
    np.testing.assert_array_equal(kfe._shear_sign(x, 0.0), jnp.where(x > 0.0, 1.0, -1.0))
    z = jnp.asarray([0.0, 2.99, 3.0, 3.01, 24.99, 25.0, 25.01, 30.0])
    ref = jnp.where(z > 25.0, 2.4, jnp.where(z < 3.0, 0.02, _poly(z)))
    np.testing.assert_array_equal(kfe._rcbh(z, 0.0), ref)
    np.testing.assert_allclose([float(_poly(3.0) - 0.02), float(2.4 - _poly(25.0))],
                               [-0.000173572, 0.02878198], rtol=1e-6, atol=1e-12)
    low_eff = [kfe._cap_c1(1.0 / (1.0 + r), 0.9, _DEFAULT.pefcbh_cap_width)
               for r in (0.02, _poly(3.0))]
    np.testing.assert_array_equal(low_eff, [0.9, 0.9])
    high_jump = 0.5 * (1.0 / (1.0 + 2.4) - 1.0 / (1.0 + _poly(25.0)))
    np.testing.assert_allclose(high_jump, -0.00125552369871559, rtol=1e-6, atol=1e-12)
    print("JUMPS sign=2 RCBH3=-0.000173572 RCBH25=0.02878198")


@pytest.mark.parametrize("switch", ["D5", "D6-low", "D6-high"])
def test_smooth_default_and_order2_gradients(switch):
    if switch == "D5":
        w = _DEFAULT.shear_sign_width_ms
        def raw(x):
            return kfe._shear_sign(x, w)
        # Directional shear remains finite when speed difference crosses zero.
        def f(x):
            v = 5.0 * raw(x)
            pef = kfe._PEF_C0 + v * (kfe._PEF_C1 + v * (kfe._PEF_C2 - v * kfe._PEF_C3))
            return kfe._clip_inside_c1(pef, kfe._PEF_MIN, kfe._PEF_MAX, _DEFAULT.pef_clip_width)
        x = jnp.asarray(0.1 * w, jnp.float64)
        assert -1.0 < float(raw(x)) < 1.0
        assert float(raw(x)) != float(kfe._shear_sign(x, 0.0))
    else:
        w = _DEFAULT.cbh_splice_width_kft
        center = 3.0 if switch == "D6-low" else 25.0
        x = jnp.asarray(center + 0.1 * w, jnp.float64)
        def raw(x):
            return kfe._rcbh(x, w)
        assert float(raw(x)) != float(kfe._rcbh(x, 0.0))
        if switch == "D6-low":
            # Effective PEFCBH is capped: only the raw splice has sensitivity.
            f = raw
            assert float(kfe._cap_c1(1.0 / (1.0 + raw(x)), 0.9,
                                   _DEFAULT.pefcbh_cap_width)) == 0.9
        else:
            def f(x):
                return kfe._cap_c1(1.0 / (1.0 + raw(x)), 0.9,
                                    _DEFAULT.pefcbh_cap_width)
    assert np.isfinite(float(jax.grad(f)(x))) and abs(float(jax.grad(f)(x))) > 0.0
    check_grads(f, (x,), order=2, modes=("fwd", "rev"), eps=1e-5)
    # As in the existing oracle eager/JIT check: fused arithmetic is allowed
    # roundoff, while the width-zero/reference formula above remains bitwise.
    np.testing.assert_allclose(jax.jit(f)(x), f(x), rtol=8 * np.finfo(np.float64).eps, atol=0.0)


def test_splices_are_exact_outside_bands_and_safe_at_largest_width():
    for w in (_DEFAULT.cbh_splice_width_kft, 2.0):
        x = jnp.asarray([0.0, 3.0 - w, 3.0 + w, 10.0, 25.0 - w, 25.0 + w, 40.0])
        np.testing.assert_array_equal(kfe._rcbh(x, w), kfe._rcbh(x, 0.0))
        x = jnp.linspace(0.0, 40.0, 4001)
        assert float(jnp.min(kfe._rcbh(x, w))) > 0.0
    with pytest.raises(ValueError, match="cbh_splice_width_kft"):
        kfe.validate_kf_smoothing(_DEFAULT._replace(cbh_splice_width_kft=2.01))


@pytest.mark.parametrize("case", [*_NEW, "all"])
def test_measurement(case):
    """Export only when explicitly requested by the SLURM measurement job."""
    got = measure_case(dict(np.load(_FIX)), case)
    dest = os.environ.get("KF_R2_RECORD_DIR")
    if dest:
        Path(dest, f"{case}.json").write_text(json.dumps({
            "provenance": _provenance(), "gaps": got}, indent=0) + "\n")
    stored = json.loads(_GAPS.read_text())["gaps"][case]
    for arm, po in stored.items():
        for k, want in po.items():
            np.testing.assert_allclose(got[arm][k], want, rtol=1e-6, atol=1e-12,
                                       err_msg=f"{case} {arm} {k}")


def _run(fx, args, sm):
    return kfe.kf_eta_para(*args, dt=300.0, dx=float(fx["dx"]), constants=_consts(fx, "L"),
                         trigger=3, warm_rain=True, f_qi=False, f_qs=False,
                         cudt=float(fx["cudt"]), smoothing=sm)


def _args(fx):
    return [jnp.asarray(np.asarray(fx[k])[:, ::-1]) for k in
            ("u_nat", "v_nat", "T", "q", "p_full")] + [
                jnp.asarray(fx["dz_bu"]), jnp.full_like(jnp.asarray(fx["T"]), 0.05),
                jnp.asarray(fx["rhoe_L_bu"])]


def _budgets(o, args):
    """Host frozen-MSE and total water; positive rain leaves the column.

    Shared hydrostatic energy includes column geopotential; warm-rain liquid
    export has zero latent reference energy. Winds/surface pressure unchanged.
    """
    mass = np.asarray(args[5] * args[7])
    sources = sum(np.asarray(o[k]) for k in _OUT[1:])
    water = np.sum(mass * sources, axis=-1) + np.asarray(o["pratec"])
    wscale = np.sum(mass * np.abs(np.asarray(o["dqdt"])), axis=-1)
    zeros = jnp.zeros(args[2].shape[0])
    thermal = dycore_column_energy(o["dtdt"], jnp.zeros_like(o["dtdt"]),
                                  args[5] * args[7] * constants.g, zeros, zeros)
    latent = constants.L_v * np.asarray(o["dqdt"])
    frozen = -constants.L_f * (np.asarray(o["dqidt"]) + np.asarray(o["dqsdt"]))
    energy = np.asarray(thermal) + np.sum(mass * (latent + frozen), axis=-1)
    scale = np.sum(mass * (constants.c_pd * np.abs(np.asarray(o["dtdt"]))
                          + np.abs(latent) + np.abs(frozen)), axis=-1)
    return water, wscale, energy, 64 * np.finfo(np.float64).eps * scale


@pytest.mark.parametrize("mode", ["hard", "previous", "default"])
@pytest.mark.parametrize("arm", [a for a in _arms() if _meta(dict(np.load(_FIX)), a)["warm_rain"]])
def test_fixture_water_and_known_nonconserving_energy(mode, arm):
    """Strict water; recorded known non-conserving warm-rain energy path.

    Maximum |residual| = 2441.528904155 W/m2 (default, trigger 1, column 10).

    z is up. Hydrostatic pressure mass coordinates use cp*T (internal energy
    plus column geopotential); winds are unchanged, so kinetic tendency is zero.
    Wrapper L constants have constant Lv. Rain/liquid enthalpy reference is
    zero, vapour Lv, ice -Lf; warm_rain melts all ice before output. There is
    consequently no latent export by surface liquid rain. This is the host's
    frozen-MSE convention in core.conservation (_FLOOR_LATENT_COEF and
    dycore_column_energy), not a claim about full physical moist enthalpy.
    """
    fx = dict(np.load(_FIX))
    args = _args(fx)
    sm = {"hard": kfe.KF_HARD, "previous": _PREVIOUS, "default": _DEFAULT}[mode]
    o = _run_core(fx, arm, smoothing=sm)
    args[7] = jnp.asarray(fx[f"rhoe_{_meta(fx, arm)['cs']}_bu"])
    water, scale, energy, bound = _budgets(o, args)
    assert np.all(np.abs(water) <= 1e-9 * scale)
    assert np.all(np.abs(water) <= 64 * np.finfo(np.float64).eps * scale)
    print("BUDGET", mode, arm, json.dumps(dict(water=water.tolist(), water_scale=scale.tolist(),
                                         energy_Wm2=energy.tolist(),
                                         energy_bound_Wm2=bound.tolist(),
                                         cbh=np.asarray(o["cbh_kft"]).tolist(),
                                         shear=np.asarray(o["shear_speed_difference"]).tolist())))
    _assert_known_nonconserving_energy(mode, arm, energy)


def test_cost_32_columns():
    fx = dict(np.load(_FIX))
    a = _args(fx)
    # Repeat existing fixture columns cyclically; identical arrays in all arms.
    a = [jnp.take(x, jnp.arange(32) % x.shape[0], axis=0) for x in a]
    assert a[2].dtype == jnp.float64
    results = {}
    for name, sm in (("hard", kfe.KF_HARD), ("previous", _PREVIOUS), ("default", _DEFAULT)):
        def loss(temp):
            o = _run(fx, [*a[:2], temp, *a[3:]], sm)
            return jnp.sum(o["dtdt"]) * 1e2 + jnp.sum(o["dqdt"]) * 1e6 + jnp.sum(o["pratec"]) * 1e6
        def forward(temp):
            o = _run(fx, [*a[:2], temp, *a[3:]], sm)
            return jnp.concatenate([o[k].ravel() for k in _OUT + ("pratec",)])
        for label, fn in (("forward", forward), ("gradient", jax.grad(loss))):
            f = jax.jit(fn)
            start = time.perf_counter()
            y = f(a[2]).block_until_ready()
            compile_s = time.perf_counter() - start
            nonfinite = int(jnp.sum(~jnp.isfinite(y)))
            elapsed = []
            for _ in range(5):
                start = time.perf_counter()
                f(a[2]).block_until_ready()
                elapsed.append(time.perf_counter() - start)
            results[f"{name}_{label}"] = dict(
                compile_s=compile_s, median_s=float(np.median(elapsed)),
                samples_s=elapsed, nonfinite=nonfinite)
        jax.clear_caches()
    record = dict(provenance={**_provenance(), "metric": "synchronized median seconds",
                              "ncol": 32, "repeats": 5, "dtype": str(a[2].dtype),
                              "requested_backend": os.environ.get("JAX_PLATFORMS"),
                              "node": os.environ.get("SLURMD_NODENAME")}, timings=results)
    print("COST_CPU_FP64_32", json.dumps(record))
    if dest := os.environ.get("KF_R2_RECORD_DIR"):
        Path(dest, "cost.json").write_text(json.dumps(record, indent=2) + "\n")
    assert all(r["nonfinite"] == 0 for r in results.values()), results


def test_zero_width_is_bitwise_previous_implementation():
    """Compile both revisions on identical finite fixture inputs, no checkout."""
    import subprocess
    import sys
    import types

    path = "packages/atmosphere/legoesm/atmosphere/physics/convection/_kf_eta.py"
    source = subprocess.run(["git", "show", f"8b1dadd0a1:{path}"], check=True,
                            capture_output=True, text=True).stdout
    prior = types.ModuleType("kf_eta_before_r2")
    sys.modules[prior.__name__] = prior
    exec(compile(source, path, "exec"), prior.__dict__)
    fx = dict(np.load(_FIX))
    a = _args(fx)
    for sm in (kfe.KF_HARD, _PREVIOUS):
        old_sm = prior.KFSmoothing(*(getattr(sm, f) for f in prior.KFSmoothing._fields))
        def run(module, widths):
            def f(args):
                o = module.kf_eta_para(*args, dt=300.0, dx=float(fx["dx"]),
                                      constants=_consts(fx, "L"), trigger=3,
                                      warm_rain=True, f_qi=False, f_qs=False,
                                      cudt=float(fx["cudt"]), smoothing=widths)
                return {k: o[k] for k in _OUT + ("pratec", "tder", "dmf")}
            return jax.jit(f)(a)
        old, new = run(prior, old_sm), run(kfe, sm)
        for k in old:
            np.testing.assert_array_equal(new[k], old[k], err_msg=k)
        jax.clear_caches()

def test_planted_hardening_and_tie_controls(monkeypatch):
    """The same new assertions fail when each fix is disabled or corrupted."""
    sign, cbh, validate = kfe._shear_sign, kfe._rcbh, kfe.validate_kf_smoothing
    with monkeypatch.context() as m:
        m.setattr(kfe, "_shear_sign", lambda x, w: sign(x, 0.0))
        with pytest.raises(AssertionError):
            test_smooth_default_and_order2_gradients("D5")
        with pytest.raises(AssertionError):
            test_local_gap_per_case()
    for switch in ("D6-low", "D6-high"):
        with monkeypatch.context() as m:
            m.setattr(kfe, "_rcbh", lambda x, w: cbh(x, 0.0))
            with pytest.raises(AssertionError):
                test_smooth_default_and_order2_gradients(switch)
            with pytest.raises(AssertionError):
                test_local_gap_per_case()
    with monkeypatch.context() as m:
        m.setattr(kfe, "_shear_sign", lambda x, w: jnp.where(x >= 0.0, 1.0, -1.0))
        with pytest.raises(AssertionError):
            test_original_jumps_and_hard_limit()
    with monkeypatch.context() as m:
        m.setattr(kfe, "validate_kf_smoothing", lambda sm: None)
        with pytest.raises(pytest.fail.Exception):
            test_splices_are_exact_outside_bands_and_safe_at_largest_width()
    assert kfe.validate_kf_smoothing is validate


@pytest.mark.parametrize("band", ["D5", "D6-low", "D6-high"])
def test_band_column_search(band):
    """Place columns; strict water and known non-conserving energy regression.

    Low: fixture column 0 with humidity scaled and w=5 m/s. High: stretch
    its geometric layers while inversely scaling rhoe, preserving pressure
    mass. The high column is an algebraic core test, not a hydrostatic
    realistic sounding. D5 uses a directional wind reversal above cloud base.
    """
    fx = dict(np.load(_FIX))
    a = [x[:1] for x in _args(fx)]
    run = jax.jit(lambda args: _run(fx, args, _DEFAULT))
    if band == "D5":
        base = run(a)
        split = int(base["lcl"][0]) + 1
        high = jnp.arange(a[0].shape[-1])[None, :] >= split
        a[1] = jnp.zeros_like(a[1])
        a[0] = jnp.where(high, -5.01, 5.0)
        first = run(a)
        d = float(first["shear_speed_difference"][0])
        assert d > 0.0
        a[0] = jnp.where(high, -(5.0 + 0.01 * 0.01 / d), 5.0)
        field, target, width = "shear_speed_difference", 0.01, _DEFAULT.shear_sign_width_ms
    else:
        field = "cbh_kft"
        target = 3.01 if band == "D6-low" else 25.01
        width = _DEFAULT.cbh_splice_width_kft
        def placed(factor):
            args = list(a)
            if band == "D6-low":
                args[3] = a[3] * factor
                args[6] = jnp.full_like(a[6], 5.0)
            else:
                args[5], args[7] = a[5] * factor, a[7] / factor
            return args
        lo, hi = ((0.75, 0.82) if band == "D6-low" else (8.0, 12.0))
        zl, zh = (float(run(placed(f))[field][0]) for f in (lo, hi))
        assert min(zl, zh) < target < max(zl, zh), (band, zl, zh)
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            z = float(run(placed(mid))[field][0])
            if (z < target) == (zl < zh):
                lo = mid
            else:
                hi = mid
        a = placed(0.5 * (lo + hi))
    o = run(a)
    actual = float(o[field][0])
    assert bool(o["fired"][0])
    center = 0.0 if band == "D5" else (3.0 if band == "D6-low" else 25.0)
    assert abs(actual - center) < width / 2.0, (band, actual)
    assert abs(actual - target) < 1e-6, (band, actual, target)
    previous_run = jax.jit(lambda args: _run(fx, args, _PREVIOUS))
    old = previous_run(a)
    gaps = {k: float(jnp.max(jnp.abs(o[k] - old[k]))) for k in _OUT + ("pratec", "peff")}
    w, ws, e, eb = _budgets(o, a)
    ow, ows, oe, oeb = _budgets(old, a)
    provenance = {**_provenance(), "metric": "max over levels of |default - previous|"}
    result = dict(provenance=provenance, actual=actual, target=target, gaps=gaps,
                  peff=float(o["peff"][0]), previous_peff=float(old["peff"][0]),
                  water=w.tolist(), water_scale=ws.tolist(),
                  energy_Wm2=e.tolist(), energy_bound_Wm2=eb.tolist(),
                  previous_water=ow.tolist(), previous_water_scale=ows.tolist(),
                  previous_energy_Wm2=oe.tolist())
    print("BAND_BUDGET", band, json.dumps(result))
    if dest := os.environ.get("KF_R2_RECORD_DIR"):
        Path(dest, f"band_{band}.json").write_text(json.dumps(result, indent=2) + "\n")
    if band != "D6-low":
        assert gaps["peff"] > 1e-12, "efficiency blend is inactive"
    assert np.all(np.abs(w) <= 1e-9 * ws)
    assert np.all(np.abs(ow) <= 1e-9 * ows)
    assert np.all(np.abs(w) <= 64 * np.finfo(np.float64).eps * ws)
    assert np.all(np.abs(ow) <= 64 * np.finfo(np.float64).eps * ows)
    records = json.loads(_GAPS.read_text())["band_gaps"]
    assert records["provenance"]["fixture_sha256"] == _provenance()["fixture_sha256"]
    assert records["provenance"]["widths"] == _DEFAULT._asdict()
    assert records["provenance"]["metric"] == provenance["metric"]
    for k, want in records["gaps"][band].items():
        np.testing.assert_allclose(gaps[k], want, rtol=1e-6, atol=1e-12)
    _assert_known_nonconserving_energy("default", f"band_{band}", e)
    _assert_known_nonconserving_energy("previous", f"band_{band}", oe)


def test_local_gap_per_case():
    """Signed raw-coefficient gaps at each listed in-band case, RULE 5 tolerance.

    Low-CBH efficiency gaps are exactly zero after the pre-existing 0.9 cap.
    Raw-coefficient expectations use decimal evaluation of the registered C2
    form and the original polynomial, independent of traced helper execution.
    """
    x = jnp.asarray([-0.04, -0.01, 0.0, 0.01, 0.04])
    np.testing.assert_allclose(kfe._shear_sign(x, _DEFAULT.shear_sign_width_ms)
                               - kfe._shear_sign(x, 0.0),
                               [0.01712, 0.63488, 1.0, -0.63488, -0.01712],
                               rtol=1e-6, atol=1e-12)
    z = jnp.asarray([2.96, 2.99, 3.0, 3.01, 3.04, 24.96, 24.99, 25.0, 25.01, 25.04])
    want = [7.244114595230351e-6, 1.9067576301691534e-5, 8.6786e-5,
            0.0001247776467027729, 8.279591148511887e-6,
            0.0002288565708999223, 0.008971633873959444, 0.01439099,
            -0.009303158685361784, -0.0002646197006567717]
    np.testing.assert_allclose(kfe._rcbh(z, _DEFAULT.cbh_splice_width_kft) - kfe._rcbh(z, 0.0),
                               want, rtol=1e-6, atol=1e-12)


def test_budget_instrument_controls():
    """Analytic closed column; planted heat creation and lost rain both fire."""
    a = [jnp.zeros((1, 2)) for _ in range(8)]
    a[5], a[7] = jnp.asarray([[1.0, 2.0]]), jnp.ones((1, 2))
    o = {k: jnp.zeros((1, 2)) for k in _OUT}
    o["dqdt"] = jnp.asarray([[-1e-6, -2e-6]])
    o["dtdt"] = -constants.L_v / constants.c_pd * o["dqdt"]
    o["pratec"] = jnp.asarray([5e-6])
    w, ws, e, eb = _budgets(o, a)
    assert np.all(np.abs(w) <= 1e-9 * ws)
    assert np.all(np.abs(w) <= 64 * np.finfo(np.float64).eps * ws)
    assert np.all(np.abs(e) <= eb)
    hot = {**o, "dtdt": o["dtdt"] + 1e-3}
    _, _, e, eb = _budgets(hot, a)
    assert np.all(np.abs(e) > eb)
    dry = {**o, "pratec": o["pratec"] / 2.0}
    w, ws, _, _ = _budgets(dry, a)
    assert np.all(np.abs(w) > 1e-9 * ws)


@pytest.mark.parametrize("band", ["D5", "D6-high"])
def test_band_gap_controls(monkeypatch, band):
    """Harden the actual column coefficient; its binding/gap gate must fail."""
    name = "_shear_sign" if band == "D5" else "_rcbh"
    original = getattr(kfe, name)
    monkeypatch.setattr(kfe, name, lambda x, w: original(x, 0.0))
    monkeypatch.delenv("KF_R2_RECORD_DIR", raising=False)
    with pytest.raises(AssertionError, match="efficiency blend is inactive|Not equal to tolerance"):
        test_band_column_search(band)

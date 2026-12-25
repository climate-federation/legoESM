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

from legoesm import constants
from legoesm.core.conservation import dycore_column_energy
from legoesm.atmosphere.physics.convection import _kf_eta as K
from tests.atmosphere.test_kain_fritsch_oracle import _FIX, _OUT, _consts, _run_core
from tests.atmosphere.test_kf_eta_rule5_local import (
    _DEFAULT, _GAPS, _provenance, measure_case,
)

_NEW = ("shear_sign_width_ms", "cbh_splice_width_kft")
_PREVIOUS = _DEFAULT._replace(**{f: 0.0 for f in _NEW})


def _poly(x):
    # Independent copy of the oracle expression, including evaluation order.
    return 0.96729352 + x * (-0.70034167 + x * (0.162179896 + x * (
        -1.2569798e-2 + x * (4.2772e-4 - x * 5.44e-6))))


def test_original_jumps_and_hard_limit():
    x = jnp.asarray([-1.0, -0.01, 0.0, 0.01, 1.0])
    np.testing.assert_array_equal(K._shear_sign(x, 0.0), jnp.where(x > 0.0, 1.0, -1.0))
    z = jnp.asarray([0.0, 2.99, 3.0, 3.01, 24.99, 25.0, 25.01, 30.0])
    ref = jnp.where(z > 25.0, 2.4, jnp.where(z < 3.0, 0.02, _poly(z)))
    np.testing.assert_array_equal(K._rcbh(z, 0.0), ref)
    np.testing.assert_allclose([float(_poly(3.0) - 0.02), float(2.4 - _poly(25.0))],
                               [-0.000173572, 0.02878198], rtol=1e-6, atol=1e-12)
    print("JUMPS sign=2 RCBH3=-0.000173572 RCBH25=0.02878198")


@pytest.mark.parametrize("switch", ["D5", "D6-low", "D6-high"])
def test_smooth_default_and_order2_gradients(switch):
    if switch == "D5":
        w = _DEFAULT.shear_sign_width_ms
        raw = lambda x: K._shear_sign(x, w)
        # Directional shear remains finite when speed difference crosses zero.
        def f(x):
            v = 5.0 * raw(x)
            pef = K._PEF_C0 + v * (K._PEF_C1 + v * (K._PEF_C2 - v * K._PEF_C3))
            return K._clip_inside_c1(pef, K._PEF_MIN, K._PEF_MAX, _DEFAULT.pef_clip_width)
        x = jnp.asarray(0.1 * w, jnp.float64)
        assert -1.0 < float(raw(x)) < 1.0
        assert float(raw(x)) != float(K._shear_sign(x, 0.0))
    else:
        w = _DEFAULT.cbh_splice_width_kft
        center = 3.0 if switch == "D6-low" else 25.0
        x = jnp.asarray(center + 0.1 * w, jnp.float64)
        raw = lambda x: K._rcbh(x, w)
        assert float(raw(x)) != float(K._rcbh(x, 0.0))
        if switch == "D6-low":
            # Effective PEFCBH is capped: only the raw splice has sensitivity.
            f = raw
            assert float(K._cap_c1(1.0 / (1.0 + raw(x)), 0.9,
                                   _DEFAULT.pefcbh_cap_width)) == 0.9
        else:
            f = lambda x: K._cap_c1(1.0 / (1.0 + raw(x)), 0.9,
                                    _DEFAULT.pefcbh_cap_width)
    assert np.isfinite(float(jax.grad(f)(x))) and abs(float(jax.grad(f)(x))) > 0.0
    check_grads(f, (x,), order=2, modes=("fwd", "rev"), eps=1e-5)
    # As in the existing oracle eager/JIT check: fused arithmetic is allowed
    # roundoff, while the width-zero/reference formula above remains bitwise.
    np.testing.assert_allclose(jax.jit(f)(x), f(x), rtol=1e-10, atol=0.0)


def test_splices_are_exact_outside_bands_and_safe_at_largest_width():
    for w in (_DEFAULT.cbh_splice_width_kft, 2.0):
        x = jnp.asarray([0.0, 3.0 - w, 3.0 + w, 10.0, 25.0 - w, 25.0 + w, 40.0])
        np.testing.assert_array_equal(K._rcbh(x, w), K._rcbh(x, 0.0))
        x = jnp.linspace(0.0, 40.0, 4001)
        assert float(jnp.min(K._rcbh(x, w))) > 0.0
    with pytest.raises(ValueError, match="cbh_splice_width_kft"):
        K.validate_kf_smoothing(_DEFAULT._replace(cbh_splice_width_kft=2.01))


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
    return K.kf_eta_para(*args, dt=600.0, dx=float(fx["dx"]), constants=_consts(fx, "L"),
                         trigger=3, warm_rain=True, f_qi=False, f_qs=False,
                         cudt=float(fx["cudt"]), smoothing=sm)


def _args(fx):
    return [jnp.asarray(np.asarray(fx[k])[:, ::-1]) for k in
            ("u_nat", "v_nat", "T", "q", "p_full")] + [
                jnp.asarray(fx["dz_bu"]), jnp.full_like(jnp.asarray(fx["T"]), 0.5),
                jnp.asarray(fx["rhoe_L_bu"])]


def _water(o, args):
    mass = np.asarray(args[5] * args[7])
    sources = sum(np.asarray(o[k]) for k in _OUT[1:])
    residual = np.sum(mass * sources, axis=-1) + np.asarray(o["pratec"])
    scale = np.sum(mass * np.abs(np.asarray(o["dqdt"])), axis=-1)
    return residual, scale


@pytest.mark.parametrize("mode", ["hard", "previous", "default"])
def test_fixture_water_and_energy(mode):
    """Strict warm-rain moist-enthalpy closure, with positive outward rain.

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
    sm = {"hard": K.KF_HARD, "previous": _PREVIOUS, "default": _DEFAULT}[mode]
    o = _run(fx, args, sm)
    water, scale = _water(o, args)
    assert np.all(np.abs(water) <= 1e-9 * scale + 1e-30)
    mass = np.asarray(args[5] * args[7])
    sensible = constants.c_pd * np.asarray(o["dtdt"])
    latent = constants.L_v * np.asarray(o["dqdt"])
    terms = mass * (sensible + latent)
    # The shared hydrostatic diagnostic already includes column geopotential.
    thermal = dycore_column_energy(o["dtdt"], jnp.zeros_like(o["dtdt"]),
                                  args[5] * args[7] * constants.g,
                                  jnp.zeros(args[2].shape[0]), jnp.zeros(args[2].shape[0]))
    energy = np.asarray(thermal) + np.sum(mass * latent, axis=-1)
    escale = np.sum(mass * (np.abs(sensible) + np.abs(latent)), axis=-1)
    bound = 64 * np.finfo(np.float64).eps * escale
    print("BUDGET", mode, json.dumps(dict(water=water.tolist(), energy_Wm2=energy.tolist(),
                                         energy_bound_Wm2=bound.tolist(),
                                         cbh=np.asarray(o["cbh_kft"]).tolist(),
                                         shear=np.asarray(o["shear_speed_difference"]).tolist())))
    assert np.all(np.abs(energy) <= bound), (mode, energy, bound)


def test_cost_32_columns():
    fx = dict(np.load(_FIX))
    a = _args(fx)
    # Repeat existing fixture columns cyclically; identical arrays in all arms.
    a = [jnp.take(x, jnp.arange(32) % x.shape[0], axis=0) for x in a]
    results = {}
    for name, sm in (("hard", K.KF_HARD), ("previous", _PREVIOUS), ("default", _DEFAULT)):
        def loss(T):
            o = _run(fx, [*a[:2], T, *a[3:]], sm)
            return jnp.sum(o["dtdt"]) * 1e2 + jnp.sum(o["dqdt"]) * 1e6 + jnp.sum(o["pratec"]) * 1e6
        for label, fn in (("forward", loss), ("gradient", jax.grad(loss))):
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
            results[f"{name}_{label}"] = dict(compile_s=compile_s, median_s=float(np.median(elapsed)),
                                             nonfinite=nonfinite)
        jax.clear_caches()
    print("COST_CPU_FP64_32", json.dumps(results))
    if dest := os.environ.get("KF_R2_RECORD_DIR"):
        Path(dest, "cost.json").write_text(json.dumps(results, indent=2) + "\n")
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
    for sm in (K.KF_HARD, _PREVIOUS):
        old_sm = prior.KFSmoothing(*(getattr(sm, f) for f in prior.KFSmoothing._fields))
        def run(module, widths):
            def f(args):
                o = module.kf_eta_para(*args, dt=600.0, dx=float(fx["dx"]),
                                      constants=_consts(fx, "L"), trigger=3,
                                      warm_rain=True, f_qi=False, f_qs=False,
                                      cudt=float(fx["cudt"]), smoothing=widths)
                return {k: o[k] for k in _OUT + ("pratec", "tder", "dmf")}
            return jax.jit(f)(a)
        old, new = run(prior, old_sm), run(K, sm)
        for k in old:
            np.testing.assert_array_equal(new[k], old[k], err_msg=k)
        jax.clear_caches()


def test_planted_hardening_and_tie_controls(monkeypatch):
    """The same new assertions fail when each fix is disabled or corrupted."""
    sign, cbh, validate = K._shear_sign, K._rcbh, K.validate_kf_smoothing
    with monkeypatch.context() as m:
        m.setattr(K, "_shear_sign", lambda x, w: sign(x, 0.0))
        with pytest.raises(AssertionError):
            test_smooth_default_and_order2_gradients("D5")
    for switch in ("D6-low", "D6-high"):
        with monkeypatch.context() as m:
            m.setattr(K, "_rcbh", lambda x, w: cbh(x, 0.0))
            with pytest.raises(AssertionError):
                test_smooth_default_and_order2_gradients(switch)
    with monkeypatch.context() as m:
        m.setattr(K, "_shear_sign", lambda x, w: jnp.where(x >= 0.0, 1.0, -1.0))
        with pytest.raises(AssertionError):
            test_original_jumps_and_hard_limit()
    with monkeypatch.context() as m:
        m.setattr(K, "validate_kf_smoothing", lambda sm: None)
        with pytest.raises(pytest.fail.Exception):
            test_splices_are_exact_outside_bands_and_safe_at_largest_width()
    assert K.validate_kf_smoothing is validate


def test_band_column_search():
    """Manufactured core columns: humidity/geometry sweeps preserve layer mass.

    This is a placement probe, not a realistic-sounding validation. The
    recorded diagnostics, not the forcing labels, determine band coverage.
    """
    fx = dict(np.load(_FIX))
    base = _args(fx)
    results = {}
    for kind in ("humidity", "geometry"):
        factors = np.geomspace(0.005, 2.0, 65) if kind == "humidity" else np.geomspace(0.1, 100.0, 65)
        n = base[0].shape[0]
        a = [jnp.tile(x, (len(factors), 1)) for x in base]
        f = jnp.repeat(jnp.asarray(factors), n)[:, None]
        if kind == "humidity":
            a[3] = a[3] * f
            a[6] = jnp.full_like(a[6], 5.0)
        else:
            a[5] = a[5] * f
            a[7] = a[7] / f  # exact same pressure mass, no hidden mass source
        def run(args):
            o = _run(fx, args, _DEFAULT)
            return {k: o[k] for k in ("fired", "cbh_kft", "shear_speed_difference", "pratec")}
        o = jax.jit(run)(a)
        for target in (3.01, 25.01):
            z = np.asarray(o["cbh_kft"])
            valid = np.asarray(o["fired"]) & np.isfinite(z)
            i = int(np.argmin(np.where(valid, np.abs(z - target), np.inf)))
            results[f"{kind}_{target}"] = dict(column=i % n, factor=float(factors[i // n]),
                                               cbh=float(z[i]), fired=bool(valid[i]))
        jax.clear_caches()
    if dest := os.environ.get("KF_R2_RECORD_DIR"):
        Path(dest, "band_search.json").write_text(json.dumps(results, indent=2) + "\n")
    assert all(r["fired"] for r in results.values())


def test_local_gap_per_case():
    """Signed raw-coefficient gaps at each listed in-band case, RULE 5 tolerance.

    Low-CBH efficiency gaps are exactly zero after the pre-existing 0.9 cap.
    Raw-coefficient expectations use decimal evaluation of the registered C2
    form and the original polynomial, independent of traced helper execution.
    """
    x = jnp.asarray([-0.04, -0.01, 0.0, 0.01, 0.04])
    np.testing.assert_allclose(K._shear_sign(x, _DEFAULT.shear_sign_width_ms)
                               - K._shear_sign(x, 0.0),
                               [0.01712, 0.63488, 1.0, -0.63488, -0.01712],
                               rtol=1e-6, atol=1e-12)
    z = jnp.asarray([2.96, 2.99, 3.0, 3.01, 3.04, 24.96, 24.99, 25.0, 25.01, 25.04])
    want = [7.244114595230351e-6, 1.9067576301691534e-5, 8.6786e-5,
            0.0001247776467027729, 8.279591148511887e-6,
            0.0002288565708999223, 0.008971633873959444, 0.01439099,
            -0.009303158685361784, -0.0002646197006567717]
    np.testing.assert_allclose(K._rcbh(z, _DEFAULT.cbh_splice_width_kft) - K._rcbh(z, 0.0),
                               want, rtol=1e-6, atol=1e-12)

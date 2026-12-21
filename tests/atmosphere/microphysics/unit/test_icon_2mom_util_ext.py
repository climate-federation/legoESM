"""Banked ICON utility oracles, per-case default gaps, and switch derivatives."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.microphysics import _icon_2mom as kernels
from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables
from legoesm.atmosphere.physics.microphysics import _icon_2mom_util_ext as util
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches

ROOT = Path(__file__).resolve().parents[4]
HARNESS = ROOT / ".physics-validator/icon_oracle/sb2m"
BANK = HARNESS / "rem_b/banked/util"
GAP_FILE = Path(__file__).with_name("icon_2mom_util_ext_smooth_gaps.json")
HARD = kernels.ICON_2MOM_HARD_LIMIT
DEFAULT = kernels.icon_2mom_widths()
PARTICLE_KEYS = ("a_geo", "b_geo", "a_vel", "b_vel")
PRESENCE = "presence_width"
TEMP = "temperature_width_K"
LIMIT = "limiter_rel_width"
POSITIVE = "positive_part_rel_width"
COMPARE = "comparison_rel_width"
STICK_WIDTHS = {0: (), 1: (LIMIT,), 2: (LIMIT,), 3: (LIMIT, TEMP), 4: (TEMP,),
                5: (TEMP,), 6: (TEMP,), 7: (), 8: (TEMP,), 9: (TEMP,), 10: (LIMIT,)}
TRANSPORT = (
    ("visc", util.dyn_visc_sutherland, ("t",)), ("dv", util.Dv_Rasmussen, ("t", "p")),
    ("ka", util.ka_Rasmussen, ("t",)), ("evap", util.lh_evap_RH87, ("t",)),
    ("melt", util.lh_melt_RH87, ("t",)),
)


def _fixtures(directory=BANK):
    for path in sorted(directory.glob("util_*.npz")):
        with np.load(path, allow_pickle=False) as f:
            inputs = {k[3:]: f[k] for k in f.files if k.startswith("in_")}
            outputs = {k: f[k] for k in f.files if not k.startswith("in_")}
        yield path.stem.removeprefix("util_"), inputs, outputs


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64():
        yield


def _calls(name, inputs, sw):
    """Yield output name, pure callable, and the dynamic arguments in fixture order."""
    if name.startswith("parabolic_"):
        tab = tables.GAMMA_TABLES[name.removeprefix("parabolic_")]
        yield "lower", lambda x: util.incgfct_lower_lookup_parabolic(x, tab, sw), (inputs["x"],)
        yield "upper", lambda x: util.incgfct_upper_lookup_parabolic(x, tab, sw), (inputs["x"],)
    elif name.startswith("e_stick_"):
        yield "out", lambda t: util.e_stick(t, int(inputs["istick"]), sw), (inputs["t"],)
    elif name == "dmin_wetgrowth_fun":
        args = tuple(inputs[k] for k in ("p", "t", "qw", "qi"))
        yield "out", lambda *a: util.dmin_wetgrowth_fun(*a, sw), args
    elif name == "dmin_wetgrowth_graupel":
        args = tuple(inputs[k] for k in ("p", "t", "qw", "qi"))
        yield "out", lambda *a: util.dmin_wetgrowth_graupel(*a, tables.DMIN_WG_GRAUPEL, sw), args
    elif name == "transport":
        for key, fn, args in TRANSPORT:
            yield key, fn, tuple(inputs[k] for k in args)
    elif name == "rat2do3":
        yield "out", util.rat2do3, tuple(inputs[k] for k in ("x", "y", "a", "b"))
    elif name == "set_qnh_Dmean":
        yield "out", util.set_qnh_Dmean, tuple(inputs[k] for k in ("qh", "rho", "d"))
    else:
        raise AssertionError(f"No traced fixture binding for {name}")


def _host(name, inputs):
    if name == "gamma":
        a, x, x1 = (inputs[k] for k in ("a", "x", "x1"))
        q, gln = np.array([util.gamma_q(a_i, x_i) for a_i, x_i in zip(a, x)]).T
        upper = np.array([util.incgfct_upper(a_i, x_i) for a_i, x_i in zip(a, x)])
        interval = np.array([util.incgfct(a_i, lo, hi) for a_i, lo, hi in zip(a, x1, x)])
        return dict(q=q, gln=gln, upper=upper, interval=interval)
    return {"out": np.array([util.dmin_wetgrowth_fit_check(dict(zip(PARTICLE_KEYS, c)))
                             for c in inputs["coeff"].T], dtype=np.float64)}


def _assert_bits(actual, expected, name):
    actual = np.asarray(actual)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float64
    assert np.isfinite(actual).all() and np.isfinite(expected).all(), name
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64), err_msg=name)


def _bitwise(directory):
    sys.path.insert(0, str(HARNESS / "port"))
    from compare_port import glibc_hook

    kernels._exp = glibc_hook("exp", 1)
    kernels._log = glibc_hook("log", 1)
    kernels._pow = glibc_hook("pow", 2)
    seen = set()
    for name, inputs, expected in _fixtures(directory):
        seen.add(name)
        if name in ("gamma", "dmin_wetgrowth_fit_check"):
            actual = _host(name, inputs)
        else:
            calls = _calls(name, inputs, Switches(HARD))
            actual = {key: jax.jit(fn)(*args) for key, fn, args in calls}
        assert actual.keys() == expected.keys(), name
        for key, value in actual.items():
            _assert_bits(value, expected[key], f"{name}/{key}")
            print(f"{name}/{key} {expected[key].size} bitwise")
    assert seen == ({"gamma", "dmin_wetgrowth_fit_check", "dmin_wetgrowth_fun",
                     "dmin_wetgrowth_graupel", "rat2do3", "transport", "set_qnh_Dmean"}
                    | {f"parabolic_{key}" for key in tables.GAMMA_TABLES}
                    | {f"e_stick_{i}" for i in range(11)})


def _mutant(directory):
    # Change one coefficient the traced routine reads by relative 2^-50.
    with np.load(directory / "util_transport.npz", allow_pickle=False) as bank:
        t, expect = bank["in_t"], bank["ka"]
    _assert_bits(jax.jit(util.ka_Rasmussen)(t), expect, "control")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(util, "_KA_BASE", util._KA_BASE * (1.0 + 2.0**-50))
        mutated = jax.jit(lambda t: util.ka_Rasmussen(t))(t)
        with pytest.raises(AssertionError, match="mutant"):
            _assert_bits(mutated, expect, "mutant")
        changed = np.count_nonzero(np.asarray(mutated).view(np.uint64) != expect.view(np.uint64))
        print(f"mutant rejected: {changed}/{expect.size} conductivity cells changed")


@pytest.mark.parametrize("lane", ["bitwise", "mutant"])
def test_hard_oracle(lane):
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    subprocess.run([sys.executable, __file__, lane, str(BANK)], check=True, env=env)


def test_gamma_domain():
    for a, x in ((0.0, 1.0), (-1.0, 1.0), (1.0, -1.0)):
        with pytest.raises(ValueError, match="bad arguments"):
            util.gamma_q(a, x)


def test_runner_compare_rejects_signed_zero(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    runner = HARNESS / "rem_b/run_util.py"
    command = [sys.executable, str(runner), "compare", str(first), str(second)]
    with np.load(BANK / "util_set_qnh_Dmean.npz", allow_pickle=False) as fixture:
        values = dict(fixture)
    for directory in (first, second):
        np.savez(directory / "util_set_qnh_Dmean.npz", **values)
    equal = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "arrays bitwise equal" in equal.stdout
    index = np.flatnonzero(values["out"] == 0.0)[0]
    values["out"].view(np.uint64)[index] ^= np.uint64(1 << 63)
    np.savez(second / "util_set_qnh_Dmean.npz", **values)
    different = subprocess.run(command, check=False, capture_output=True, text=True)
    assert different.returncode == 4 and "differs: util_set_qnh_Dmean.npz:out" in different.stdout


def _switch_widths(name):
    if name.startswith("e_stick_"):
        return STICK_WIDTHS[int(name.rsplit("_", 1)[-1])]
    if name.startswith("parabolic_"):
        return POSITIVE, COMPARE
    if name == "dmin_wetgrowth_graupel":
        return POSITIVE, PRESENCE, TEMP
    if name == "dmin_wetgrowth_fun":
        return LIMIT, COMPARE, PRESENCE
    return ()


def _default_gaps(directory):
    for name, inputs, expected in _fixtures(directory):
        if not (_switch_widths(name) or name.startswith("e_stick_")):
            continue
        for key, fn, args in _calls(name, inputs, Switches(DEFAULT)):
            oracle = expected[key]
            # Parent S6 normalization, with a signed gap recorded per cell.
            magnitude = max(float(np.abs(oracle).max()), 1e-12)
            actual = np.asarray(jax.jit(fn)(*args))
            yield f"{name}/{key}", (actual - oracle) / magnitude


def test_default_gap_per_case():
    stored = json.loads(GAP_FILE.read_text())
    observed = dict(_default_gaps(BANK))
    assert observed.keys() == stored.keys()
    for name, gaps in observed.items():
        np.testing.assert_allclose(gaps, stored[name], rtol=1e-6, atol=1e-12, err_msg=name)


def _coordinate_scale(name, coords, field):
    if name.startswith("e_stick_"):
        return (DEFAULT[TEMP],)
    if name.startswith("parabolic_"):
        tab = tables.GAMMA_TABLES[name.removeprefix("parabolic_")]
        return (tab["dxhr"],)
    if name == "dmin_wetgrowth_graupel":
        tab = tables.DMIN_WG_GRAUPEL
        qw_scale = DEFAULT[PRESENCE] if field == PRESENCE else tab["dx3"]
        return tab["dx1"], DEFAULT[TEMP], qw_scale, tab["dx4"]
    p, _, qw, qi = coords
    # Use the size of the ratio band, in the original condensate units.
    q_scale = DEFAULT[COMPARE] * np.hypot(np.hypot(qw, qi), DEFAULT[PRESENCE])
    return p * 0.01, DEFAULT[TEMP], q_scale, q_scale


def _check_band_gradient(fn, u, name):
    try:
        check_grads(fn, (u,), order=1, modes=("fwd", "rev"), eps=1e-7, atol=1e-6, rtol=1e-3)
    except AssertionError:
        # Use the AES per-cell convergence test with the check_grads absolute
        # floor for near-zero slopes and allow convergence before roundoff
        # dominates at the smallest steps.
        tangent = jax.random.normal(jax.random.PRNGKey(1), u.shape)
        jvp = jax.jvp(fn, (u,), (tangent,))[1]
        fds = np.stack([(np.asarray(fn(u + eps * tangent)) - np.asarray(fn(u - eps * tangent)))
                        / (2.0 * eps) for eps in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)])
        err = np.abs(fds - np.asarray(jvp))
        scale = np.maximum(np.abs(jvp), np.abs(fds[-1]))
        drops = (err[:-2] >= 5.0 * err[1:-1]) & (err[1:-1] >= 5.0 * err[2:])
        best = err.min(axis=0)
        good = (best <= 1e-6 + 1e-5 * scale) | (
            drops.any(axis=0) & (best <= 1e-6 + 1e-3 * scale))
        assert np.isfinite(err).all() and good.all(), (name, np.flatnonzero(~good), err[:, ~good])
        value, pullback = jax.vjp(fn, u)
        cotangent = jnp.ones_like(value)
        vjp = pullback(cotangent)[0]
        np.testing.assert_allclose(jnp.vdot(cotangent, jvp), jnp.vdot(tangent, vjp),
                                   rtol=1e-6, atol=1e-12)


_SMOOTH = [name for name, _, _ in _fixtures() if _switch_widths(name)]


@pytest.mark.parametrize("name", _SMOOTH)
def test_gradients_through_default_switches(name):
    _, inputs, expected = next(case for case in _fixtures() if case[0] == name)
    calls = list(_calls(name, inputs, Switches(DEFAULT)))
    for _, fn, args in calls:
        tangents = tuple(jnp.ones_like(a) for a in args)
        value, derivative = jax.jvp(jax.jit(fn), tuple(map(jnp.asarray, args)), tangents)
        assert np.isfinite(value).all() and np.isfinite(derivative).all(), name

    for field in _switch_widths(name):
        disabled = Switches(dict(DEFAULT, **{field: 0.0}))
        disabled_calls = _calls(name, inputs, disabled)
        live = False
        for (key, fn, args), (_, sharp, _) in zip(calls, disabled_calls, strict=True):
            soft, hard = (np.asarray(jax.jit(f)(*args)) for f in (fn, sharp))
            # Exclude round-off when a width is inactive. Keep each cell with
            # a measurable gap, including points just inside switch edges.
            active = np.abs(soft - hard) > 1e-12 * np.maximum(np.abs(soft), np.abs(hard))
            if not active.any():
                continue
            live = True
            coordinates = tuple(a[active] for a in args)
            scales = _coordinate_scale(name, coordinates, field)
            norm = max(np.abs(expected[key][active]).max(), np.abs(soft[active]).max(), 1e-12)

            def relative(f):
                def apply(u):
                    shifted = (a + scale * da for a, scale, da in zip(coordinates, scales, u))
                    return f(*shifted) / norm
                return jax.jit(apply)

            smooth_fn = relative(fn)
            sharp_fn = relative(sharp)
            u = jnp.zeros((len(args), int(active.sum())))
            grad = jax.grad(lambda u: jnp.sum(smooth_fn(u)))(u)
            sharp_grad = jax.grad(lambda u: jnp.sum(sharp_fn(u)))(u)
            assert np.isfinite(grad).all() and np.any(np.abs(grad) > 0.0), (name, field, key)
            assert np.any(np.abs(grad - sharp_grad) > 1e-12), (name, field, key)
            _check_band_gradient(smooth_fn, u, f"{name}/{field}/{key}")
        assert live, (name, field)


@pytest.mark.parametrize("name", ["transport", "rat2do3", "set_qnh_Dmean"])
def test_arithmetic_gradients(name):
    _, inputs, expected = next(case for case in _fixtures() if case[0] == name)
    for key, fn, args in _calls(name, inputs, Switches(DEFAULT)):
        dyn = tuple(jnp.asarray(a) for a in args)
        scale = max(np.abs(expected[key]).max(), 1e-12)

        def relative(*u):
            return fn(*(x + dx * jnp.maximum(jnp.abs(x), 1e-12)
                        for x, dx in zip(dyn, u))) / scale

        u = tuple(jnp.zeros_like(a) for a in dyn)
        check_grads(jax.jit(relative), u, order=1, modes=("fwd", "rev"),
                    eps=1e-7, atol=1e-6, rtol=1e-3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lane", choices=("bitwise", "mutant", "gaps"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        if args.lane == "gaps":
            print(json.dumps({name: gap.tolist() for name, gap in _default_gaps(args.directory)},
                             indent=2, sort_keys=True, allow_nan=False))
        else:
            {"bitwise": _bitwise, "mutant": _mutant}[args.lane](args.directory)

"""Rule 5 process checks for the optional ICON warm-rain and nucleation paths."""
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m
from legoesm.atmosphere.physics.microphysics import _icon_2mom_sedi_explicit as sedi

ROOT = Path(__file__).resolve().parents[4]
ORACLE = ROOT / ".physics-validator" / "icon_oracle" / "sb2m"
FIX = ORACLE / "banked" / "fixtures_rem_a"
GAPS_PATH = Path(__file__).with_name("icon_2mom_rem_a_smooth_gaps.json")
PROCESS_FIXTURES = sorted(p for p in FIX.glob("*.npz") if not p.stem.startswith("whole_"))
SEDI_FIXTURES = tuple(p for p in PROCESS_FIXTURES if p.stem.startswith("sedi_"))
HARD = m.ICON_2MOM_HARD_LIMIT
DEFAULT = m.icon_2mom_widths()
RECORDED = json.loads(GAPS_PATH.read_text())


@pytest.fixture(scope="module")
def harness():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ORACLE / "port"))
        import compare_port_rem_a

        yield compare_port_rem_a


@pytest.fixture(scope="module")
def coefficients():
    return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in m.icon_2mom_constants().items()}


def test_hard_limit_oracle():
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    result = subprocess.run([sys.executable, str(ORACLE / "port" / "compare_port_rem_a.py"),
                             str(FIX), "--process-only"], capture_output=True, text=True, env=env, timeout=3000)
    n = len(PROCESS_FIXTURES)
    assert n > 0
    assert result.returncode == 0 and f"{n}/{n} fixtures BITWISE" in result.stdout, result.stdout + result.stderr


@pytest.mark.parametrize("path", PROCESS_FIXTURES, ids=lambda p: p.stem)
def test_default_gaps_per_column(path, harness, coefficients):
    assert set(RECORDED) == {p.stem for p in PROCESS_FIXTURES}
    actual = harness.column_gaps(path, coefficients)
    recorded = RECORDED[path.stem]
    assert set(actual) == set(recorded)
    assert set(actual["sites"]) == set(recorded["sites"])
    for field in DEFAULT.keys() | {"all_default"}:
        np.testing.assert_allclose(actual[field], recorded[field], rtol=1e-6, atol=1e-12,
                                   err_msg=f"{path.stem}/{field}")
    for site, gap in actual["sites"].items():
        np.testing.assert_allclose(gap, recorded["sites"][site], rtol=1e-6, atol=1e-12,
                                   err_msg=f"{path.stem}/{site}")


@pytest.mark.parametrize("path", [p for p in PROCESS_FIXTURES
                                  if p.stem.startswith("proc_") and not p.stem.startswith("proc_sedi_vel_")],
                         ids=lambda p: p.stem)
@pytest.mark.parametrize("widths", [None, HARD], ids=["default", "hard"])
def test_process_water_closure(path, widths, harness, coefficients):
    a, _, dt, length, opts = harness.read(path)
    r = jax.jit(partial(harness.process, widths=widths, **opts))(coefficients, a, dt, length)
    assert all(np.isfinite(x).all() for x in r.values())
    pid = opts["pid"]
    if pid == 11:
        np.testing.assert_array_equal(a["qr"], r["qr"])
        assert np.any(a["qnr"] != r["qnr"])
        return
    q_from, q_to = {9: ("qv", "qc"), 10: ("qv", "qi"), 12: ("qr", "qv")}.get(pid, ("qc", "qr"))
    old, sent = a[q_from], np.asarray(r[q_from])
    received = np.asarray(r[q_to])
    total = old + a[q_to]
    assert np.any(np.abs(old - sent) > 1e-15)
    assert np.all(np.abs(sent + received - total) <= 64 * np.finfo(float).eps * np.abs(total))


# Select a banked witness independently for each observable switch site.
# The gaps file also keeps sites whose effect the current bank cannot resolve.
def _site_witnesses(*, sedimentation=False):
    witnesses = {}
    for name, result in RECORDED.items():
        if name.startswith("sedi_") != sedimentation:
            continue
        for site, gap in result.get("sites", {}).items():
            size = max(gap)
            if size > 0.0 and size > witnesses.get(site, (0.0, ""))[0]:
                witnesses[site] = (size, name)
    return tuple((site, name) for site, (_, name) in sorted(witnesses.items()))


SITE_WITNESSES = _site_witnesses()
SEDI_WITNESSES = _site_witnesses(sedimentation=True)
PERTURB = ("nu", "dc", "xr", "tke", "w", "tk", "pres", "qv", "qc", "qnc", "qr", "qnr", "ninact")

def _check_grad_or_convergence(fn, origin):
    """Use both AD modes. At compact band edges check the central FD limit."""
    try:
        check_grads(fn, (origin,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-7, rtol=1e-3)
    except AssertionError:
        projection = float(jax.grad(fn)(origin))
        errors = [abs(float((fn(origin + h) - fn(origin - h)) / (2 * h)) - projection)
                  for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)]
        normalized = np.asarray(errors) / max(abs(projection), np.finfo(float).tiny)
        assert normalized.min() <= 1e-3, normalized
        assert normalized[0] <= 1e-3 or normalized[0] >= 5 * normalized.min(), normalized


def test_site_witnesses_exist():
    # Each of the five configured width fields must have a live site.
    assert {site.split("/")[-1].split("@")[0] for site, _ in SITE_WITNESSES} == set(DEFAULT)
    # Three speed floors lie below the support of the configured size laws.
    assert len(SEDI_WITNESSES) == 18
    assert ("_rain_sedi_shape", "presence_width") in {
        (site.split("+")[0], site.split("/")[-1]) for site, _ in SEDI_WITNESSES
    }
    assert {site.split("/")[-1].split("@")[0] for site, _ in SEDI_WITNESSES} == {
        "limiter_rel_width", "positive_part_rel_width", "presence_width",
    }


@pytest.mark.parametrize("site,name", SITE_WITNESSES, ids=[f"{s}/{n}" for s, n in SITE_WITNESSES])
def test_gradients_through_smoothing(site, name, harness, coefficients):
    a, _, dt, length, opts = harness.read(FIX / f"{name}.npz")
    a = {k: jnp.asarray(v) for k, v in a.items()}
    scales = {k: jnp.abs(a[k]) / (i + 1) for i, k in enumerate(k for k in PERTURB if k in a)}

    def vary(u, data, scales, switches=harness.Switches):
        state = data | {k: data[k] + u * v for k, v in scales.items()}
        return harness.process(coefficients, state, dt, length, switches=switches, **opts)

    origin = jnp.asarray(0.0)
    tangent = jnp.ones_like(origin)
    values, smooth = jax.jvp(partial(vary, data=a, scales=scales), (origin,), (tangent,))
    seen = set()
    harden = harness.site_switches(seen, site)
    _, sharp = jax.jvp(partial(vary, data=a, scales=scales, switches=harden), (origin,), (tangent,))
    assert site in seen
    assert all(np.isfinite(x).all() for x in smooth.values())
    # Prefer a local derivative that finite differences can resolve and
    # whose size changes when this one switch is hardened.
    weight = {}
    for k in values:
        y, ds, dh = (np.asarray(x[k]) for x in (values, smooth, sharp))
        resolvable = np.abs(ds) > np.abs(y) * 1024 * np.finfo(float).eps
        scale = np.maximum(np.maximum(np.abs(y), np.abs(ds)), np.finfo(float).tiny)
        weight[k] = np.where(resolvable, np.abs(ds - dh) / scale, 0.0)
    key = max(weight, key=lambda k: np.max(weight[k]))
    idx = np.unravel_index(np.argmax(weight[key]), weight[key].shape)
    assert weight[key][idx] > 0.0, f"{site} carries no distinct tangent in {name}"
    i, j, *extra = idx
    nlev = values[key].shape[1]

    def cell(x):
        return x[i:i + 1, j:j + (2 if x.shape[1] == nlev + 1 else 1)]

    data = {k: cell(v) for k, v in a.items()}
    direction = {k: cell(v) for k, v in scales.items()}
    local_idx = (0, 0, *extra)
    y0 = vary(origin, data, direction)[key][local_idx]
    scale = abs(smooth[key][idx])

    def fn(u):
        return (vary(u, data, direction)[key][local_idx] - y0) / scale

    slope = jax.grad(fn)(origin)
    assert np.isfinite(slope) and abs(float(slope)) > 0.0
    _check_grad_or_convergence(jax.jit(fn), origin)


@pytest.mark.parametrize(("kwargs", "match"), (
    ({"auto_typ": -1}, "auto_typ"), ({"auto_typ": 3.0}, "auto_typ"), ({"nuc_c_typ": 0}, "nuc_c_typ"),
    ({"nuc_typ": 0}, "nuc_typ"), ({"nuc_typ": 7}, "nuc_typ"),
    *(({"nuc_c_typ": x}, "^needs set_ccn_cloud_type from the rem-b setup port$") for x in (6, 8, 9)),
    ({"i2mom_solver": 2}, "i2mom_solver"), ({"i2mom_solver": False}, "i2mom_solver"),
    ({"lprogmelt": 1}, "lprogmelt must be a static boolean"),
    ({"lwf_raw_icon": True}, "lwf_raw_icon requires lprogmelt"),
    ({"luse_mu_Dm_rain": 1}, "luse_mu_Dm_rain must be a static boolean"),
    ({"lturb_enhc": 1}, "lturb_enhc"), ({"lturb_enhc": True}, "tke and turb_len"),
    ({"lturb_enhc": True, "turb_len": 300.0}, "tke and turb_len"),
    ({"lturb_enhc": True, "tke": np.zeros((1, 2))}, "tke and turb_len"),
))
def test_invalid_options_fail_at_entry(kwargs, match):
    with pytest.raises(ValueError, match=match):
        m.icon_2mom({}, {}, 30.0, **kwargs)


@pytest.mark.parametrize("length", [0., -1., np.nan])
def test_turbulence_length_is_positive(length, harness, coefficients):
    a, _, dt, _, _ = harness.read(FIX / "whole_as_turb.npz")
    tke = a.pop("tke")
    with pytest.raises(ValueError, match="turb_len must be finite and positive"):
        m.icon_2mom(a, coefficients, dt, lturb_enhc=True, tke=tke, turb_len=length)


def test_whole_call_water_closure(harness, coefficients):
    a, _, dt, length, _ = harness.read(FIX / "whole_as_turb.npz")
    tke = a.pop("tke")
    f = jax.jit(partial(m.icon_2mom, auto_typ=4, nuc_c_typ=1, nuc_typ=5, lturb_enhc=True))
    out = f(a, coefficients, dt, tke=tke, turb_len=length)
    mass = a["rho"] * a["dz"]
    rain_ice = ("qr", "qi", "qs", "qg", "qh")
    sw = m.Switches(DEFAULT)
    initial = (a["qv"] + a["qc"] + sum(m._entry_clip(sw, a[k]) for k in rain_ice)) * mass
    final = sum(out[k] for k in ("qv", "qc", *rain_ice)) * mass
    species = ("rain", "ice", "snow", "graupel", "hail")
    flux = sum(out[f"{name}_flux_now"] + out[f"prec_{name[0]}"] for name in species)
    residual = (final - initial).sum(axis=1) + 0.5 * dt * flux
    assert np.max(flux) > 0
    assert np.all(np.abs(residual) <= 1e-12 * initial.sum(axis=1))


def test_kk_zero_number_is_continuous(harness, coefficients):
    a, _, dt, length, opts = harness.read(FIX / "proc_autoconversionKK.npz")
    a = {k: jnp.asarray(v[15:16, 0:(2 if k in ("tke", "w", "hhl") else 1)]) for k, v in a.items()}

    def cloud(n):
        return harness.process(coefficients, a | {"qnc": n.reshape(1, 1)}, dt, length, **opts)["qc"][0, 0]

    absent = jnp.asarray(0.0)
    for n in (absent, jnp.asarray(1e-20), jnp.asarray(1e-200)):
        assert cloud(n) == 0.0
        assert jax.grad(cloud)(n) == 0.0


def test_as_inactive_tau_denominator_has_finite_gradient(harness, coefficients):
    a, _, dt, length, opts = harness.read(FIX / "proc_autoconversionAS.npz")
    a = {k: jnp.asarray(v[:1, :2 if k in ("tke", "w", "hhl") else 1]) for k, v in a.items()}

    def cloud(q):
        state = a | {"qc": q.reshape(1, 1), "qr": jnp.zeros((1, 1))}
        return harness.process(coefficients, state, dt, length, **opts)["qc"][0, 0]

    q = -coefficients["au_eps"]
    assert cloud(q) == q
    assert jax.grad(cloud)(q) == 1.0


@pytest.mark.parametrize("site,name", SEDI_WITNESSES, ids=[f"{s}/{n}" for s, n in SEDI_WITNESSES])
def test_sedimentation_switch_gradients(site, name, harness, coefficients):
    a, _, dt, length, opts = harness.read(FIX / f"{name}.npz")
    a = {k: jnp.asarray(v) for k, v in a.items()}
    keys = ("q", "n", "vn", "vq", "adz", "rhocorr") + (("qc",) if "qc" in a else ())
    direction = {k: a[k] / (i + 1) for i, k in enumerate(keys)}

    def run(u, data, scale, switches=harness.Switches):
        state = {k: data[k] + u * scale[k] for k in keys}
        result = harness.sedimentation(coefficients, state, dt, length, switches=switches, **opts)
        return {k: v for k, v in result.items() if k != "cmax"}

    origin = jnp.asarray(0.0)
    seen = set()
    harden = harness.site_switches(seen, site)

    def evaluate(data, scale, switches):
        return jax.jit(lambda u: jax.jvp(partial(run, data=data, scale=scale, switches=switches),
                                        (u,), (jnp.ones_like(u),)))(origin)

    values, soft = evaluate(a, direction, harness.Switches)
    _, sharp = evaluate(a, direction, harden)
    assert site in seen
    weight = {}
    for k in values:
        y, ds, dh = (np.asarray(result[k]) for result in (values, soft, sharp))
        assert np.isfinite(ds).all()
        # Scale by the field, so roundoff in an almost empty cell does not
        # outrank a transport signal with a resolvable finite difference.
        scale = max(np.max(np.abs(y)), np.max(np.abs(ds)), np.finfo(float).tiny)
        resolvable = np.abs(ds) > scale * 1024 * np.finfo(float).eps
        weight[k] = np.where(resolvable, np.abs(ds - dh) / scale, 0.0)
    key = max(weight, key=lambda k: weight[k].max())
    index = np.unravel_index(np.argmax(weight[key]), weight[key].shape)
    assert weight[key][index] > 0., f"{site} carries no distinct tangent in {name}"
    column, *cell = index
    data = {k: v[column:column + 1] for k, v in a.items()}
    scale = {k: v[column:column + 1] for k, v in direction.items()}
    local = (0, *cell)
    output = jax.jit(lambda u: run(u, data, scale)[key][local])
    base = output(origin)
    normalizer = abs(soft[key][index])

    def fn(u):
        return (output(u) - base) / normalizer

    slope = jax.grad(fn)(origin)
    assert np.isfinite(slope) and abs(float(slope)) > 0.
    _check_grad_or_convergence(fn, origin)


@pytest.mark.parametrize("path", SEDI_FIXTURES, ids=lambda p: p.stem)
@pytest.mark.parametrize("widths", [None, HARD], ids=["default", "hard"])
def test_explicit_routine_water_closure(path, widths, harness, coefficients):
    a, _, dt, length, opts = harness.read(path)
    r = jax.jit(partial(harness.sedimentation, widths=widths, **opts))(coefficients, a, dt, length)
    initial = (a["q"] / a["adz"]).sum(axis=1)
    loss = ((a["q"] - r["q"]) / a["adz"]).sum(axis=1)
    assert np.max(r["prec"]) > 0.
    assert np.max(r["amount"]) > 0.
    np.testing.assert_array_equal(r["prec"], r["prec3d"][:, -1])
    assert np.all(np.abs(loss - r["amount"]) <= 1e-12 * initial)
    if opts["ntsedi"] == 1:
        np.testing.assert_allclose(r["amount"], dt * r["prec"], rtol=1e-14, atol=0.)


@pytest.mark.parametrize(("core", "negative"), [(sedi.sedi_icon_core, True), (sedi.sedi_icon_box_core, False)])
def test_zero_courant_preserves_oracle_bits(core, negative):
    q = jnp.full((1, 3), 1e-4)
    n = jnp.ones_like(q)
    v = jnp.zeros_like(q)
    q1, n1, prec, prec3d, cmax = core(q, n, v, v, jnp.full_like(q, 0.05), 30., m.Switches(HARD))
    np.testing.assert_array_equal(q1, q)
    np.testing.assert_array_equal(n1, n)
    for flux in (prec, prec3d):
        np.testing.assert_array_equal(flux, 0.)
        np.testing.assert_array_equal(np.signbit(flux), negative)
    np.testing.assert_array_equal(cmax, 0.)
    np.testing.assert_array_equal(np.signbit(cmax), False)


@pytest.mark.parametrize("phase", ["warm", "ice"])
@pytest.mark.parametrize("widths", [None, HARD], ids=["default", "hard"])
def test_explicit_whole_call_water_closure(phase, widths, harness, coefficients):
    f = jax.jit(partial(m.icon_2mom, widths=widths, i2mom_solver=0))
    for seconds in (30, 60):
        a, _, dt, _, _ = harness.read(FIX / f"whole_explicit_{phase}_dt{seconds}.npz")
        del a["tke"]
        out = f(a, coefficients, dt)
        rain_ice = ("qr", "qi", "qs", "qg", "qh")
        sw = m.Switches(DEFAULT if widths is None else widths)
        mass = a["rho"] * a["dz"]
        initial = (a["qv"] + a["qc"] + sum(m._entry_clip(sw, a[k]) for k in rain_ice)) * mass
        final = sum(out[k] for k in ("qv", "qc", *rain_ice)) * mass
        species = ("rain", "ice", "snow", "graupel", "hail")
        flux = sum(out[f"prec_{sp[0]}"] for sp in species)
        assert np.max(flux) > 0.
        for sp in species:
            np.testing.assert_array_equal(out[f"{sp}_flux_now"], out[f"prec_{sp[0]}"])
        residual = (final - initial).sum(axis=1) + dt * flux
        assert np.all(np.abs(residual) <= 1e-12 * initial.sum(axis=1))


@pytest.mark.parametrize("solver", [0, 1])
@pytest.mark.parametrize("widths", [None, HARD], ids=["default", "hard"])
def test_rain_mu_whole_call_water_closure(solver, widths, harness, coefficients):
    a, _, dt, _, _ = harness.read(FIX / f"whole_rain_mu_solver{solver}.npz")
    del a["tke"]
    out = jax.jit(partial(m.icon_2mom, widths=widths, i2mom_solver=solver, luse_mu_Dm_rain=True))(
        a, coefficients, dt)
    assert np.any(out["prec_r"][13:] > 0.)
    sw = m.Switches(DEFAULT if widths is None else widths)
    rain_ice = ("qr", "qi", "qs", "qg", "qh")
    mass = a["rho"] * a["dz"]
    initial = (a["qv"] + a["qc"] + sum(m._entry_clip(sw, a[k]) for k in rain_ice)) * mass
    final = sum(out[k] for k in ("qv", "qc", *rain_ice)) * mass
    species = ("rain", "ice", "snow", "graupel", "hail")
    flux = sum(out[f"{sp}_flux_now"] + out[f"prec_{sp[0]}"] for sp in species)
    residual = (final - initial).sum(axis=1) + 0.5 * dt * flux
    assert np.all(np.abs(residual) <= 1e-12 * initial.sum(axis=1))

"""RULE 5 tests of ICON's upper-atmosphere drag, diffusion and interface arithmetic (physics/icon_upatmo_drag_diffusion.py): the smooth default.

* HARD LIMIT: ``ICON_UPATMO_DRAG_HARD_LIMIT`` = the compiled ICON, bitwise (test_icon_upatmo_drag_diffusion_oracle.py).
* GAP: per result and column of the banked calls of the three routines with a smooth form, of the composed step and of synthetic
  ``probe`` columns, one or two inside the band of each switch (port/smooth_gaps.py): each smooth field alone, and all of them, against
  the hard form; stored in ``icon_upatmo_drag_diffusion_smooth_gaps.json``.
* VALUES AND DERIVATIVES: against the same formulas redone with 60 digits (``exact_*`` below) at the joins and inside every band
  and around 55 km; ``check_grads`` in every probe column, for every function and for the composed step; finite in every banked call of a
  single routine that has a result (float32: ``iondrag_columns`` and ``iondrag_edges`` on their levels above 23 km only).
"""
import functools
import importlib.util
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics import icon_upatmo_drag_diffusion as up

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "upatmo_drag_diffusion_inputs"
BANK = PV / "banked" / "fixtures"
_spec = importlib.util.spec_from_file_location("upatmo_drag_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp

GAPS = json.loads(Path(__file__).with_name("icon_upatmo_drag_diffusion_smooth_gaps.json").read_text())
CASES = sorted({name for name, *_ in sg.cases(cp.Bank(BANK))})
DEFAULT = up.IconUpatmoDragConfig()


def banked(name, label=""):
    return next(kw for k, kw, _ in cp.Bank(BANK).calls(name) if k == label)


# ------------------------------------------------------------------ configuration and recorded gaps
def test_defaults_and_hard_limit():
    assert sg.DEFAULT == dict(efficiency_ramp_width=0.01, positive_part_rel_width=0.01, limiter_rel_width=0.01, hall_expm1=True)
    assert up.ICON_UPATMO_DRAG_HARD_LIMIT == dict(efficiency_ramp_width=0.0, positive_part_rel_width=0.0, limiter_rel_width=0.0, hall_expm1=False)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), True, "0.01", jnp.asarray(0.01)], ids=str)
@pytest.mark.parametrize("field", up.WIDTH_FIELDS)
def test_illegal_widths_are_refused(field, bad):
    one = jnp.ones((1, 2))
    for call in (functools.partial(up.icon_shortwave_efficiency, one), functools.partial(up.icon_vapour_update, one, one, one, 1.0)):
        call(config=DEFAULT._replace(**{field: 1.0}))
        with pytest.raises(ValueError, match=field):
            call(config=DEFAULT._replace(**{field: bad}))


@pytest.mark.parametrize("field", up.WIDTH_FIELDS)
def test_a_traced_width_is_refused(field):
    """The widths choose a form when the function is traced; a tracer must raise the module's error, not one of JAX"""
    one = jnp.ones((1, 2))
    for call in (functools.partial(up.icon_shortwave_efficiency, one), functools.partial(up.icon_vapour_update, one, one, one, 1.0)):
        with pytest.raises(ValueError, match=field):
            jax.jit(lambda w: call(config=DEFAULT._replace(**{field: w})))(0.01)  # noqa: B023 (called at once)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("field", list(sg.FIELDS))
def test_gap_to_icon_per_column_is_the_recorded_one(icon_gaps, field, case):
    icon_gaps.check(icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)[field][case], GAPS[field][case], floor=sg.FLOOR)


def test_every_switch_has_a_recorded_gap():
    """Each probe column sits in the band of its own switch and of no other."""
    assert {field for field, *_ in sg.PROBES.values()} == set(up.WIDTH_FIELDS)
    for site, (field, *_) in sg.PROBES.items():
        assert [f for f in sg.DEFAULT if any(k.startswith(f"{site}:") for k in GAPS[f]["probe"])] == [field], site


def test_outside_the_bands_the_default_is_icon():
    """Bit for bit; without jit, because XLA may round two programs differently."""
    soft = sg.DEFAULT
    with jax.disable_jit():
        beside = sg.ramp_call(*(c + d for c in (70.0e3, 80.0e3) for d in (-70.0, -50.5, 50.5, 70.0)))        # just outside the two bands
        for label, kw in (("beside", beside), *((x, banked("setup_ramp", x)) for x in ("chemheat_on", "chemheat_off"))):
            z, (a, b) = np.asarray(kw["z_mc"]), (cp.run("setup", kw, smooth=s)["effrsw"] for s in (soft, cp.HARD))
            outside = (np.abs(z - 70.0e3) >= 50.0) & (np.abs(z - 80.0e3) >= 50.0) | (label == "chemheat_off")
            assert outside.any() and np.unique(b[outside]).size > (label != "chemheat_off")
            assert cp.difference(a[outside], b[outside]) is None                     # the bytes, so that -0 is not +0
        floor = sg.FLOOR_KG_M2
        beside = dict(clip=sg.vapour_call([2.0e-6, 3.0e-6], [0.1, -0.975]), below=sg.vapour_call([0.985 * floor, 0.0], [0.2, 0.0]),
                      above=sg.vapour_call([1.015 * floor, 0.0], [0.2, 0.0]))
        for kw in (*beside.values(), banked("qv_update", "all"), banked("qv_update", "levels_3_9")):
            levels = slice(kw["istart"] - 1, kw["iend"])
            m, dm = ((np.asarray(kw[k]) * kw["airmass"])[:, levels] for k in ("qv", "ddt_qv"))
            dm, total = kw["dt_loc"] * dm, m.sum(axis=1)
            t = (m + dm) / np.where(np.abs(m) + np.abs(dm) == 0.0, 1.0, 0.01 * (np.abs(m) + np.abs(dm)))
            columns = ~((t > 0.0) & (t < 1.001)).any(axis=1) & (np.abs(total / floor - 1.0) > 0.0102)
            clipped = (t < 0.0).any(axis=1)
            a, b = (cp.run("qv_update", kw, smooth=s)["qv"] for s in (soft, cp.HARD))
            assert columns.all() if kw["kbdim"] == 1 else (columns & clipped).any() and (columns & ~clipped).any() and (columns & (total < floor)).any()
            assert cp.difference(a[columns], b[columns]) is None


# ------------------------------------------------------------------ the formulas again, with 60 digits
D = Decimal
WIDTH = D("0.01")


def exact_efficiency(x, width=WIDTH):
    s = (x["height"] - 70000) / 10000
    u, v = s + width / 2, 1 - s + width / 2                          # how far into the band of the lower and the upper corner
    ramp = D(0) if u <= 0 else u * u / (2 * width) if u < width else D(1) if v <= 0 else 1 - v * v / (2 * width) if v < width else s
    return [1 - D("0.77") * ramp]


def exact_vapour(x, width=WIDTH):
    m = [q * a for q, a in zip(x["qv"], x["air_mass"], strict=True)]
    change = []
    for mk, rate, a in zip(m, x["dqvdt"], x["air_mass"], strict=True):
        dm = x["dt"] * rate * a
        left, size = mk + dm, abs(mk) + abs(dm)
        t = left / (width * size) if size else D(1)
        change.append(-mk if t <= 0 else dm if t >= 1 else left * t * (2 - t) - mk)
    floor, total = D(1000) / D(2) ** 52, sum(m)
    band = width * (abs(total) + floor)
    u = total - floor + band / 2
    total = floor if u <= 0 else total if u >= band else floor + u * u / (2 * band)
    return [(mk + c + mk * sum(change) / total) / a for mk, c, a in zip(m, change, x["air_mass"], strict=True)]


def exact_ion_drag(x):
    """normal activity; the table is the port's, which the oracle test compares with ICON's; the dip angle of latitude 0.7"""
    (table, hall_log), g = up._ION_DRAG["norm"], x["gravity"]
    tan = D(math.tan(0.7))
    sin_dip, height = -2 * tan / (1 + 4 * tan * tan).sqrt(), x["geopotential"] / g
    drag = D(0)
    for a, b, c, d, e in zip(*(map(D, row) for row in table), strict=True):
        s = (height - c) / (d * height + e)
        drag += D("5e-10") * a * (b * (1 - s - (-s).exp())).exp()
    y = x["geopotential"] - 55000 * g
    cube = D("1.9e-17") * (D("3.5") * y) ** 3 / ((D("3.5e-6") * y).exp() - 1) if y else D(0)
    hall, s2, w = sin_dip * (cube - D(hall_log)).exp(), sin_dip * sin_dip, x["dt"] * D("1.5")
    # (1 + w A) d = -A (u, v) with A = ((drag, hall), (-hall, s2 drag))
    r1, r2 = -(drag * x["u"] + hall * x["v"]), hall * x["u"] - s2 * drag * x["v"]
    p, q, r = 1 + w * drag, w * hall, 1 + w * s2 * drag
    du, dv = (r * r1 - q * r2) / (p * r + q * q), (p * r2 + q * r1) / (p * r + q * q)
    energy = (x["u"] + x["dt"] * du / 2) * du + (x["v"] + x["dt"] * dv / 2) * dv
    humid = 1 + (D(up.constants.c_pv_icon) / D(up.constants.c_pd) - 1) * x["qv"]
    return [du, dv, -energy / (humid * x["cp"])]


def port_ion_drag(x):
    a = {k: v if k == "dt" else v[None] for k, v in x.items()}
    t = up.icon_ion_drag(**a, latitude=jnp.asarray(0.7, x["u"].dtype))
    return jnp.stack([t.dudt[0], t.dvdt[0], t.dtdt[0]])


_ION = dict(u=80.0, v=-35.0, qv=1.0e-4, gravity=9.5, geopotential=522500.0, cp=1005.0, dt=300.0)
_VAP = dict(qv=[2.0e-6, 3.0e-6, 1.0e-6], air_mass=[1.0, 2.0, 0.5], dt=100.0)
_JOIN = -0.99 / 1.01                                                  # change / vapour where the band of the clip ends


def _vap(shares, scale=1.0):
    q = [scale * v for v in _VAP["qv"]]
    return {**_VAP, "qv": q, "dqvdt": [c * v / 100.0 for c, v in zip(shares, q, strict=True)]}


_FLOOR_SCALE = sg.FLOOR_KG_M2 / 8.5e-6                                # the column of _VAP holds 8.5e-6 kg/m2
POINTS = {
    **{f"height {z}": (exact_efficiency, up.icon_shortwave_efficiency, dict(height=z))
       for z in (6.0e4, 69950.0, 69960.0, 7.0e4, 70040.0, 70050.0, 7.5e4, 79950.0, 79990.0, 8.0e4, 80050.0, 9.0e4)},
    **{f"clip {c:.6g}": (exact_vapour, up.icon_vapour_update, _vap([0.1, c, 0.2]))
       for c in (0.5, -0.5, -0.98, _JOIN, -0.985, -0.995, -0.9999, -1.0, -1.0001, -1.5)},
    "clip in two layers": (exact_vapour, up.icon_vapour_update, _vap([-0.99, 0.3, -0.997])),
    "conserving, in the band": (exact_vapour, up.icon_vapour_update, _vap([0.0, -0.995, 0.995 * 12.0])),
    "a negative layer": (exact_vapour, up.icon_vapour_update, {**_vap([0.1, -0.2, 0.2]), "qv": [2.0e-6, -3.0e-7, 1.0e-6]}),
    **{f"column at {f:.6g} floors": (exact_vapour, up.icon_vapour_update, _vap([0.1, -0.3, 0.2], f * _FLOOR_SCALE))
       for f in (0.3, 0.985, 0.995 / 1.005, 0.995, 1.0, 1.005, 1.005 / 0.995, 1.5)},
    "clip and floor": (exact_vapour, up.icon_vapour_update, _vap([0.1, -0.995, 0.2], 1.003 * _FLOOR_SCALE)),
    **{f"55 km {x:+.0e} m2/s2": (exact_ion_drag, port_ion_drag, {**_ION, "geopotential": 522500.0 + x})
       for x in (0.0, 1e-6, -1e-6, 0.5, -0.5, 1.0e2, -1.0e2, 1.0e4, -1.0e4, 1.0e6, -1.5e5)},
    "ion drag at 25 km": (exact_ion_drag, port_ion_drag, {**_ION, "geopotential": 237500.0}),
}


def exact(f, x):
    """Values of ``f`` at the floats ``x`` and the derivative of each with respect to each number in ``x``, by difference quotients
    with a step of 1e-20 of the number, 1e-30 at 0"""
    with localcontext() as ctx:
        ctx.prec = 60
        x = {k: [D(float(e)) for e in np.atleast_1d(v)] if np.ndim(v) else D(float(v)) for k, v in x.items()}

        def moved(k, i, h):
            return {**x, k: x[k] + h if i is None else [e + h * (j == i) for j, e in enumerate(x[k])]}
        slopes = {}
        for k, v in x.items():
            each = []
            for i, e in [(None, v)] if isinstance(v, Decimal) else enumerate(v):
                h = abs(e) * D("1e-20") or D("1e-30")
                each.append([float((a - b) / (2 * h)) for a, b in zip(f(moved(k, i, h)), f(moved(k, i, -h)), strict=True)])
            slopes[k] = np.array(each)
        return np.array([float(y) for y in f(x)]), slopes


def port(f, x, dtype):
    """the same from the port, jitted: values, reverse-mode and forward-mode derivatives (inputs first)"""
    x = {k: jnp.asarray(v, dtype) for k, v in x.items()}

    def g(x):
        return jnp.atleast_1d(f(**x) if f is not port_ion_drag else f(x))
    value = jax.jit(g)(x)
    assert value.dtype == dtype
    return np.asarray(value), *({k: np.moveaxis(np.asarray(v, np.float64), 0, -1).reshape(-1, value.size) for k, v in jax.jit(d(g))(x).items()}
                                for d in (jax.jacrev, jax.jacfwd))


def compare_exactly(f, g, x, dtype, value_tol, slope_tol):
    x = {k: np.asarray(v, dtype) for k, v in x.items()}
    value, slopes = exact(f, x)
    got, reverse, forward = port(g, x, dtype)
    size = np.abs(value).max()
    print(f"EXACT values {np.abs(got - value).max() / size:.1e}")
    np.testing.assert_allclose(got, value, rtol=0.0, atol=value_tol * size)
    relative = {k: np.abs(np.asarray(x[k], np.float64)).max() / size for k in x}                        # slopes for relative changes
    top = max(np.abs(s * relative[k]).max() for k, s in slopes.items())
    for k, s in slopes.items():
        for d in (reverse, forward):
            print(f"EXACT slopes {k} {np.abs((d[k] - s) * relative[k]).max() / max(top, 1.0):.1e}")
            np.testing.assert_allclose(d[k] * relative[k], s * relative[k], rtol=0.0, atol=slope_tol * max(top, 1.0), err_msg=k)


@pytest.mark.parametrize("dtype, value_tol, slope_tol", [(np.float64, 1e-13, 1e-10), (np.float32, 1e-5, 1e-3)], ids=["float64", "float32"])
@pytest.mark.parametrize("point", POINTS)
def test_values_and_derivatives_against_60_digits(point, dtype, value_tol, slope_tol):
    """Relative to the largest value and to the largest derivative for a relative change of an input (at least 1)"""
    compare_exactly(*POINTS[point], dtype, value_tol, slope_tol)


@pytest.mark.parametrize("width", [1.0e-3, 0.2, 1.0])
def test_other_widths_against_60_digits(width):
    cfg, w = DEFAULT._replace(efficiency_ramp_width=width, positive_part_rel_width=width, limiter_rel_width=width), D(width)
    for z in (70.0e3 - 2.0e3 * width, 70.0e3 + 3.0e3 * width, 80.0e3 - 1.0e3 * width):
        compare_exactly(functools.partial(exact_efficiency, width=w), functools.partial(up.icon_shortwave_efficiency, config=cfg),
                        dict(height=z), np.float64, 1e-13, 1e-10)
    for share, scale in ((-1.0 + width, 1.0), (0.3, _FLOOR_SCALE * (1.0 + 0.2 * width)), (-1.0 + 0.5 * width, _FLOOR_SCALE)):
        compare_exactly(functools.partial(exact_vapour, width=w), functools.partial(up.icon_vapour_update, config=cfg),
                        _vap([0.1, share, 0.2], scale), np.float64, 1e-13, 1e-10)


def test_55_km():
    """ICON divides 0 by 0 there; the default gives the value the levels just above and below have"""
    kw = banked("iondrag_55km", "norm")
    soft = cp.run("iondrag", kw, smooth=sg.DEFAULT)
    near = [cp.run("iondrag", {**kw, "pgeom1": kw["pgeom1"] + x}, smooth=cp.HARD) for x in (-1.0, 1.0)]
    base = kw["pgeom1"] == 55.0e3 * kw["grav"]
    assert base.any()
    for k in ("pvom", "pvol", "ptte"):
        assert np.isfinite(soft[k]).all() and soft[k][base].any()
        np.testing.assert_allclose(soft[k][base], 0.5 * (near[0][k] + near[1][k])[base], rtol=1e-6)
    x = {k: jnp.asarray([v]) for k, v in _ION.items() if k != "dt"}
    assert np.isnan(up.icon_ion_drag(**x, latitude=jnp.asarray(0.7), dt=300.0, config=DEFAULT._replace(**cp.HARD)).dudt).all()


# ------------------------------------------------------------------ derivatives
def scaled(entry, kw, smooth, dtype=np.float64, pattern=False):
    """The call as a function of one relative change per input (with ``pattern``: random signs and sizes over its cells); the results
    are divided by the largest value of ICON's form, also at the default"""
    f, a = cp.kernel(entry, kw, dtype, smooth)
    leaves, tree = jax.tree.flatten(a)
    rng = np.random.default_rng(0)
    shape = [jnp.asarray(rng.uniform(-1.0, 1.0, x.shape) if pattern else np.ones(x.shape), dtype) for x in leaves]
    size = {k: np.abs(np.asarray(v)).max() for k, v in cp.kernel(entry, kw, dtype, cp.HARD)[0](a).items()}
    assert min(size.values()) > 0.0

    def g(u):
        out = f(jax.tree.unflatten(tree, [x * (1.0 + u[i] * s) for i, (x, s) in enumerate(zip(leaves, shape, strict=True))]))
        return {k: v / size[k] for k, v in out.items()}
    return g, jnp.zeros(len(leaves), dtype)


@pytest.mark.parametrize("site", sg.PROBES)
def test_gradients_inside_every_switch_band(site):
    """check_grads for relative changes of every input, and a derivative that comes from the switch: it differs from the hard form's"""
    _, entry, kw = sg.PROBES[site]
    result = "effrsw" if entry == "setup" else "qv"

    def jacobian(smooth):
        g, u = scaled(entry, kw, smooth)
        return (lambda u: g(u)[result]), u, np.asarray(jax.jacrev(lambda u: g(u)[result])(u))
    f, u, smooth = jacobian(sg.DEFAULT)
    check_grads(jax.jit(f), (u,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    hard = jacobian(cp.HARD)[2]
    print(f"SLOPE {site}: {np.abs(smooth - hard).max():.2e}")
    assert np.isfinite(smooth).all() and np.isfinite(hard).all() and np.abs(smooth - hard).max() > 1e-3


def _first_calls():
    """The first call of one case per routine that has all its inputs"""
    bank = cp.Bank(BANK)
    for name in ("iondrag_options", "vdfmol_options", "fric_columns", "air_columns", "gas_columns", "setup_ramp", "merge", "exner", "qv_update"):
        for label, kw, _ in bank.calls(name):
            if name == "fric_columns" and not kw["heatdiff"] or name == "qv_update" and label != "dt_10s":
                continue                              # with the longer step some layers are left with exactly nothing: a corner for differences
            yield name, (bank.meta[name]["entry"], kw)
            break


@pytest.mark.parametrize("name, call", _first_calls(), ids=lambda x: x if isinstance(x, str) else "")
def test_check_grads_of_every_function(name, call):
    """At the default, on banked columns, for changes with a random pattern of each input; every input changes a result"""
    g, u = scaled(*call, sg.DEFAULT, pattern=True)
    check_grads(jax.jit(g), (u,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    slope = np.stack([np.abs(np.asarray(v)).reshape(-1, u.size).max(axis=0) for v in jax.jacfwd(g)(u).values()]).max(axis=0)
    print(f"SLOPE {name}: smallest {slope.min():.1e}")
    assert np.isfinite(slope).all() and (slope > 0.0).all()


FINITE = [n for n in cp.Bank(BANK).meta if n not in ("constants", "chain")]
NO_RESULT = dict(iondrag_options=4, exner=1, vdfmol_small_pivot=8)       # calls: invalid activity; no input; ICON's error return (labels t_*, u_*)


def above(kw, height):
    """The ion-drag call on the levels that lie above ``height`` [m] in every column"""
    keep = (kw["pgeom1"] / kw["grav"] >= height).all(axis=0)
    return {**kw, "klev": int(keep.sum()), **{k: kw[k][:, keep] for k in cp.IONDRAG.values() if np.ndim(kw[k]) == 2}}


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("name", FINITE)
def test_values_and_vjp_are_finite_in_every_banked_column(name, dtype):
    """Every call with a result; the composed step: next test.  float32: the two ion-drag cases that reach down to the ground on their levels
    above 23 km only: below, the Hall term overflows, first in the derivatives (F9); ICON's ion drag starts at 80 km by default"""
    bank, ran = cp.Bank(BANK), 0
    for label, kw, _ in bank.calls(name):
        entry = bank.meta[name]["entry"]
        if (entry == "iondrag" and kw["solvar_type"] not in cp.ACTIVITY or entry == "exner" and not (kw["use_temp"] or kw["use_qx"])
                or name == "vdfmol_small_pivot" and label[:2] in ("t_", "u_")):
            continue
        if name in ("iondrag_columns", "iondrag_edges") and dtype == np.float32:
            kw = above(kw, 23.0e3)
            assert kw["klev"] >= 40
        f, a = cp.kernel(entry, kw, dtype, sg.DEFAULT)

        def both(a):
            out, back = jax.vjp(f, a)                                             # noqa: B023 (called at once)
            return out, back(jax.tree.map(jnp.ones_like, out))[0]
        for x in jax.tree.leaves(jax.jit(both)(a)):
            assert x.dtype == dtype and np.isfinite(np.asarray(x)).all(), label
        ran += 1
    assert ran == len(bank.meta[name]["calls"] or [""]) - NO_RESULT.get(name, 0) > 0


def composed_step(kw, config, change):
    """compare_port.py: run_chain as one function that JAX can follow: temperature, wind and humidity times 1 + ``change``"""
    a = {k: jnp.asarray(v) for k, v in kw.items()}
    t, tv, u, v, q = (a[k] * (1.0 + change[i]) for k, i in (("t", 0), ("tv", 0), ("u", 1), ("v", 2), ("tracer", 3)))
    q, k, dt = q[:, :, 0], t.shape[1], 300.0
    g, am, eff = up.icon_upatmo_gravity(a["gradh"]) * jnp.ones_like(t), jnp.full_like(t, up.constants.M_air_ecrad), up.icon_shortwave_efficiency(a["z"], config=config)
    _, cp_air = up.icon_dry_air_mass_and_cp(q, 0.0 * q, 0.0 * q, a["airmass"], kstart_moist=k)
    ion = up.icon_ion_drag(u, v, q, g, a["geopot"], cp_air, a["lat"], dt, end_level=20, config=config)
    air = (a["pf"], a["ph"], g, am)
    dif = up.icon_molecular_diffusion(t, tv, u, v, (q,), *air, dt, end_level=24)
    fri = up.icon_friction_heating(t, tv, u, v, *air, cp_air, end_level=18, config=config)
    total = up.icon_total_temperature_tendency(
        dif.dtdt, fri, ion.dtdt, *(a[f"rad_{x}"] for x in ("srbc", "nlte", "euv", "no", "chemheat", "radsw", "radlw")), eff, a["rad_sclrlw"],
        drag_levels=(1, 24), radiation_levels=(1, k))
    return dict(iondrag_pvom=ion.dudt, iondrag_pvol=ion.dvdt, vdfmol_pvom=dif.dudt, vdfmol_pvol=dif.dvdt, merge_total=total,
                exner_total=up.icon_exner_tendency(a["exner"], t, q, total, dif.tracers[0], config=config),
                qv_update_qv=up.icon_vapour_update(q, dif.tracers[0], a["airmass"], dt, end_level=24, config=config))


def test_gradient_of_the_composed_step():
    """The step is the banked one (at the hard limit, to 1e-9 of the largest value); at the default check_grads for changes of temperature,
    wind and humidity with a random pattern, and every one of the four reaches the Exner tendency"""
    kw, out = next((kw, out) for _, kw, out in cp.Bank(BANK).calls("chain"))
    icon = composed_step(kw, DEFAULT._replace(**cp.HARD), jnp.zeros(4))
    size = {k: np.abs(out[k]).max() for k in icon}
    for k, x in icon.items():
        np.testing.assert_allclose(np.asarray(x), out[k], rtol=0.0, atol=1e-9 * size[k], err_msg=k)
    pattern = jnp.asarray(np.random.default_rng(0).uniform(-1.0, 1.0, (4, *kw["t"].shape)))
    shape = [pattern[0], pattern[1], pattern[2], pattern[3][:, :, None]]

    def f(s):
        return {k: x / size[k] for k, x in composed_step(kw, DEFAULT, [s[i] * p for i, p in enumerate(shape)]).items()}
    check_grads(jax.jit(f), (jnp.zeros(4),), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    slope = np.abs(np.asarray(jax.jacrev(lambda s: f(s)["exner_total"])(jnp.zeros(4)))).max(axis=(0, 1))
    print(f"SLOPE composed step, Exner tendency: {slope}")
    assert np.isfinite(slope).all() and (slope > 0.0).all()


def test_a_dry_layer_can_gain_vapour():
    """No vapour and no change: the layer keeps the derivative of ICON's unclipped branch, dt; the relative band is empty there"""
    q, mass = jnp.array([1.0e-6, 0.0, 2.0e-6]), jnp.ones(3)
    for f in (jax.jacrev, jax.jacfwd):
        slope = np.asarray(f(lambda rate: up.icon_vapour_update(q, rate, mass, 100.0))(jnp.zeros(3)))
        np.testing.assert_allclose(slope[1], [0.0, 100.0, 0.0], rtol=1e-12)
        dry = np.asarray(f(lambda rate: up.icon_vapour_update(0.0 * q, rate, mass, 100.0))(jnp.zeros(3)))
        np.testing.assert_allclose(dry, 100.0 * np.eye(3), rtol=1e-12)


# ------------------------------------------------------------------ the default as a scheme
def test_what_a_layer_keeps():
    """Never negative, never more than ICON leaves, at most 4/27 of the band less.  In a column of one layer ICON's sum adds the change
    once more, so the kept vapour is the mean of the old and the new one."""
    q = np.full(4001, 1.0e-6)
    change = np.linspace(-1.5, 0.5, q.size) * q
    new = np.asarray(up.icon_vapour_update(*(jnp.asarray(x[:, None]) for x in (q, change, np.ones(q.size))), 1.0))[:, 0]
    kept, left = 0.5 * (q + new), np.maximum(q + change, 0.0)
    less, band = left - kept, 0.01 * (q + np.abs(change))
    assert (kept >= -1e-21).all() and (less >= -1e-21).all()
    np.testing.assert_allclose((less / band).max(), 4.0 / 27.0, rtol=1e-3)
    assert (np.abs(less[(change <= -q) | (left >= band)]) <= 1e-21).all()


def test_floor_of_the_default():
    """At a column vapour of exactly the floor it is 0.25 % higher than ICON's.  One layer: new = m + dm + m dm / total"""
    m, one = jnp.array([[sg.FLOOR_KG_M2]]), jnp.ones((1, 1))
    for config, higher in ((DEFAULT, 1.0025), (DEFAULT._replace(limiter_rel_width=0.0), 1.0)):
        new = up.icon_vapour_update(m, 2.0 * m, one, 1.0, config=config)
        np.testing.assert_allclose(2.0 * m * m / (new - 3.0 * m), higher * m, rtol=1e-12)


def test_water_budget_of_the_default():
    """The column changes by twice the sum of the changes after the clip, as in ICON (F6); a conserving change with a layer inside the
    band loses vapour, where ICON conserves."""
    kw = sg.PROBES["clip_conserving"][2]
    q, m = kw["qv"], kw["airmass"]
    soft, hard = (cp.run("qv_update", kw, smooth=s)["qv"] for s in (sg.DEFAULT, cp.HARD))
    left = (q + kw["ddt_qv"])[0, 1]
    t = left / (0.01 * (q + np.abs(kw["ddt_qv"]))[0, 1])
    assert 0.0 < t < 1.0
    np.testing.assert_allclose((hard * m).sum(), (q * m).sum(), rtol=1e-14)
    np.testing.assert_allclose(((soft - q) * m).sum(), -2.0 * left * (1.0 - t * (2.0 - t)), rtol=1e-9)


def test_efficiency_of_the_default():
    """Falls from 1 to its smallest value without leaving that range, within 1e-3 of ICON"""
    z = np.linspace(69.0e3, 81.0e3, 24001)
    soft, hard = (np.asarray(up.icon_shortwave_efficiency(z, config=DEFAULT._replace(**s))) for s in (sg.DEFAULT, cp.HARD))
    assert soft.max() == 1.0 and abs(soft.min() - 0.23) < 1e-15 and (np.diff(soft) <= 0.0).all()
    np.testing.assert_allclose(np.abs(soft - hard).max(), 0.77 * 0.01 / 8.0, rtol=1e-9)


def test_signs_at_the_default():
    """Joule heating and friction warm"""
    bank = cp.Bank(BANK)
    for name, k in (("iondrag_columns", "ptte"), ("iondrag_edges", "ptte"), ("fric_columns", "ptte_fc")):
        for label, kw, _ in bank.calls(name):
            x = cp.run(bank.meta[name]["entry"], kw, smooth=sg.DEFAULT)[k]
            assert (x >= 0.0).all() and x.any(), label


@pytest.mark.parametrize("name", [n for n in FINITE if n.endswith(("_columns", "_ramp", "_update", "_55km")) or n in ("merge", "exner")])
def test_eager_equals_jit(name):
    bank = cp.Bank(BANK)
    kw = next(iter(bank.calls(name)))[1]
    f, a = cp.kernel(bank.meta[name]["entry"], kw, smooth=sg.DEFAULT)
    with jax.disable_jit():
        eager = f(a)
    for k, v in jax.jit(f)(a).items():
        size = np.abs(np.asarray(eager[k])).max()
        assert size > 0.0
        np.testing.assert_allclose(np.asarray(v), np.asarray(eager[k]), rtol=1e-12, atol=1e-12 * size)

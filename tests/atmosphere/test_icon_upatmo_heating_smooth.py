"""RULE 5 tests of ICON's upper-atmosphere heating (radiation/icon_upatmo_heating.py): the smooth default.

* HARD LIMIT: ``ICON_UPATMO_HEATING_HARD_LIMIT`` = the compiled ICON, bitwise (test_icon_upatmo_heating_oracle.py).
* GAP: per column of the banked solar calls (not the option calls and the zero O2 column) and of the synthetic ``probe`` columns, one inside the band of each switch
  (port/smooth_gaps.py): each smooth field alone, and all of them, against the hard form; stored in
  ``icon_upatmo_heating_smooth_gaps.json``.
* GRADIENT: ``check_grads`` in every probe column; values and derivatives against the same formulas redone with 100 digits
  (``exact_*`` below), at the joins of every band, at an O2 column and at a pressure of 0; finite in every banked column.
"""
import functools
import importlib.util
import json
from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import icon_upatmo_heating as iu

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "upatmo_rad_srbc_euv_no"
BANK = PV / "banked" / "fixtures"
_spec = importlib.util.spec_from_file_location("upatmo_rad_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp

GAPS = json.loads(Path(__file__).with_name("icon_upatmo_heating_smooth_gaps.json").read_text())
CALLS = {f"{name}/{label}": rest for name, label, *rest in sg.cases(cp.Bank(BANK))}
CASES = sorted({k.split("/")[0] for k in CALLS})
DEFAULT = iu.IconUpatmoHeatingConfig()
HARD = DEFAULT._replace(**iu.ICON_UPATMO_HEATING_HARD_LIMIT)


# ------------------------------------------------------------------ configuration and recorded gaps
def test_defaults_and_hard_limit():
    assert DEFAULT[-4:] == (0.01, 0.01, 1.0e-3, True) and HARD[-4:] == (0.0, 0.0, 0.0, False)
    assert set(iu.ICON_UPATMO_HEATING_HARD_LIMIT) == set(iu.IconUpatmoHeatingConfig._fields[-4:]) == set(sg.FIELDS) - {"all_default"}
    assert set(GAPS) == set(sg.FIELDS) and all(sorted(per) == CASES for per in GAPS.values())


@pytest.mark.parametrize("field, bad", [(k, w) for k in iu.WIDTH_FIELDS for w in (-0.01, float("nan"), True)]
                         + [("comparison_rel_width", 1.0), ("cos_zenith_width", 1.0), ("limiter_rel_width", 2.0)])
def test_illegal_widths_are_refused(field, bad):
    with pytest.raises(ValueError, match=field):
        iu.icon_euv_flux(0.0, DEFAULT._replace(**{field: bad}))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("field", list(sg.FIELDS))
def test_gap_to_icon_per_column_is_the_recorded_one(icon_gaps, field, case):
    icon_gaps.check(icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)[field][case], GAPS[field][case], floor=sg.FLOOR)


def test_every_switch_has_a_recorded_gap():
    """Each probe column sits in the band of its own switch and of no other."""
    for site, (_, field, _) in sg.PROBES.items():
        assert [f for f in iu.WIDTH_FIELDS if f"{site}:0" in GAPS[f]["probe"]] == [field], site


@pytest.mark.parametrize("call", ["srbc_edges/norm_own_search", "srbc_layer_column/norm", "euv_columns/default", "euv_edges/own_search"])
def test_outside_the_bands_the_default_is_icon(call):
    """With ICON's form of the continuum the smooth default is the hard form, bit for bit, except inside the bands."""
    entry, kw, port = CALLS[call]
    with jax.disable_jit():                                     # jitted, XLA may round the two programs differently
        soft, hard = (cp.run(entry, kw, port, smooth=s) for s in ({**sg.DEFAULT, "continuum_expm1": False}, cp.HARD))
    mu0 = kw["prmu0"][:, None]
    exact = (mu0 <= 0.0) | (mu0 >= 1.0e-3)
    if entry == "srbc":
        for x, x0 in ((kw["ppf"], 1.0), (kw["ppf"], 1.0e-2), (kw["tto2"] / np.maximum(mu0, 1.0e-10), 1.0e18)):
            exact = exact & ((x < x0) | (x > 1.021 * x0))
    exact = np.broadcast_to(exact, hard.shape)
    assert exact.any() and hard[exact].any()
    np.testing.assert_array_equal(soft[exact], hard[exact])


# ------------------------------------------------------------------ the formulas again, with 100 digits
D = Decimal


def _step(x, width):
    t = min(max(x / width, D(0)), D(1))
    return t * t * (3 - 2 * t)


def _above(x, x0):
    """weight of ``x > x0`` at the default width"""
    return _step(x - x0, D("0.01") * (x + x0))


def _continuum(n2):
    """ICON's bracket divided by n2 (normal solar activity); its limit at 0"""
    w, terms = D("0.43883429"), (D("2.9e-19"), D("1.7e-18"), D("1.15e-17"))
    weights = (D(1), w - 1, -w)
    if n2 == 0:
        return -sum(a * s for a, s in zip(weights, terms, strict=True))
    return sum(a * (-s * n2).exp() for a, s in zip(weights, terms, strict=True)) / n2


def exact_srbc(pressure, cos_zenith, column_o2, vmr_o2, molar_mass, cp, sunrise=True):
    a, b = cos_zenith, D("1e-10")
    band = D("0.01") * (abs(a) + b)
    u = a - b + band / 2
    n2 = column_o2 / (b if u <= 0 else a if u >= band else b + u * u / (2 * band))
    low = D("0.8320")
    if pressure > D("0.01"):
        x = pressure.log10() + 1
        cubic = D("0.75349") + x * (D("0.0036") + x * (D("0.059468") - D("0.022795") * x))
        low += _above(pressure, D("0.01")) * (cubic - low)
    efficiency = low + _above(pressure, D(1)) * (D("0.7938") - low)
    src = (D("2.716e6") * (D("-1e-17") * n2).exp() + D("5.902e23") * _continuum(n2)) * efficiency
    srb = D("1.463e5")
    if n2 > D("1e18"):
        srb += _above(n2, D("1e18")) * (1 / (D("1.113e-24") * n2 + D("5.712e-15") * n2.sqrt()) - srb)
    return (_step(cos_zenith, D("1e-3")) if sunrise else 1) * vmr_o2 * (src + srb) / (10000 * molar_mass * cp)


def exact_euv(cos_zenith, vmr_o2, vmr_n2, vmr_o, column_o2, column_n2, column_o, molar_mass, cp, dist_sun):
    """normal activity without the 27-day cycle; the tables are the port's, which the oracle test compares bitwise with ICON's"""
    root, total = (1224 * cos_zenith * cos_zenith + 1).sqrt(), D(0)
    for o2, n2, o, f, slope, nm in zip(*(map(D, map(float, t)) for t in (
            iu._EUV_SIGMA_O2, iu._EUV_SIGMA_N2, iu._EUV_SIGMA_O, iu._EUV_F74113, iu._EUV_ACTIVITY_SLOPE, iu._EUV_WAVELENGTH)), strict=True):
        flux = f * (D("1.98648") + D("1.98648") * 70 * slope) / nm
        total += flux * (o2 * vmr_o2 + n2 * vmr_n2 + o * vmr_o) * (-35 * (o2 * column_o2 + n2 * column_n2 + o * column_o) / root).exp()
    return _step(cos_zenith, D("1e-3")) * D("0.49") * D("6.02214179e23") / (10000 * dist_sun * dist_sun) * total / (molar_mass * cp)


def exact_no(vmr_o, vmr_no, cp, temperature, pressure, molar_mass):
    molar = pressure / (D("8.314472") * temperature)
    number = D("6.02214179e23") * molar
    emission = (D("3.726e-20") * D("6.5e-17") * D("13.3") * number * vmr_no * number * vmr_o
                * (-D("3.726e-20") / (D("1.3806504e-23") * temperature)).exp() / (D("6.5e-17") * number * vmr_o + D("13.3")))
    return -emission / (cp * molar * molar_mass / 1000)


def exact(f, x):
    """``f`` and its derivatives with respect to each argument at the floats ``x``: difference quotients with a step of 1e-20 of the
    argument, one-sided with a step of 1e-12 at 0"""
    with localcontext() as ctx:
        ctx.prec = 100
        x = {k: D(float(v)) for k, v in x.items()}

        def slope(k):
            h = abs(x[k]) * D("1e-20") or D("1e-12")
            back = h if x[k] else D(0)
            return (f(**{**x, k: x[k] + h}) - f(**{**x, k: x[k] - back})) / (h + back)
        return float(f(**x)), {k: float(slope(k)) for k in x}


def port(entry, x, dtype):
    """the same from the port, jitted: value, reverse-mode and forward-mode derivatives; one column of one level"""
    x = {k: jnp.asarray(v, dtype) for k, v in x.items()}

    def f(x):
        a = {k: v if k == "dist_sun" else v[None] if k == "cos_zenith" else v[None, None] for k, v in x.items()}
        if entry in ("srbc", "listed"):
            return iu.icon_srbc_heating(**a, sunlit=None if entry == "srbc" else jnp.array([True]))[0, 0]
        if entry == "euv":
            return iu.icon_euv_heating(**a, seconds=0.0, config=DEFAULT._replace(solar_cycle="std"))[0, 0]
        return iu.icon_no_heating(**a)[0, 0]
    value, reverse = jax.jit(jax.value_and_grad(f))(x)
    forward = jax.jit(jax.jacfwd(f))(x)
    assert value.dtype == dtype
    return float(value), {k: float(v) for k, v in reverse.items()}, {k: float(v) for k, v in forward.items()}


_AIR = dict(vmr_o2=0.21, molar_mass=28.5, cp=1050.0)
_SRBC = dict(pressure=0.1, cos_zenith=0.5, column_o2=5.0e14, **_AIR)
_EUV = dict(cos_zenith=0.5, vmr_n2=0.6, vmr_o=0.19, column_o2=2.0e16, column_n2=7.0e16, column_o=9.0e15, dist_sun=1.01, **_AIR)
_NO = dict(vmr_o=0.02, vmr_no=1.0e-5, cp=1050.0, temperature=400.0, pressure=1.0e-3, molar_mass=28.5)
POINTS = {
    **{f"O2 column {c:.0e}": ("srbc", {**_SRBC, "column_o2": c}) for c in (0.0, 1.0, 1e8, 1e12, 1e14, 1e16, 1e17, 1e19, 1e20, 1e22)},
    "O2 column 2e+24, low sun": ("srbc", {**_SRBC, "cos_zenith": 0.002, "column_o2": 2.0e24}),
    **{f"listed slant column {c / m:.0e}": ("listed", {**_SRBC, "cos_zenith": m, "column_o2": c}) for m, c in ((1e-9, 1e16), (2e-10, 4e18))},
    **{f"phi join {k}": ("srbc", {**_SRBC, "column_o2": 0.5 * 3.0e-3 / 1.15e-17 * f}) for k, f in (("below", 0.999), ("above", 1.001))},
    **{f"pressure {p}": ("srbc", {**_SRBC, "pressure": p})
       for p in (0, 1.0e-5, 0.01, 0.0101, 0.01 * 1.01 / 0.99, 0.0103, 1.0, 1.01, 1.01 / 0.99, 1.03, 50.0)},
    **{f"slant column {n:.4e}": ("srbc", {**_SRBC, "column_o2": 0.5 * n}) for n in (1e18, 1.01e18, 1e18 * 1.01 / 0.99, 1.03e18)},
    **{f"srbc cos_zenith {m:.3g}": ("srbc", {**_SRBC, "cos_zenith": m, "column_o2": 1e12}) for m in (1.0e-5, 4.0e-4, 1.0e-3, 2.0e-3)},
    **{f"listed cos_zenith {m:.3e}": ("listed", {**_SRBC, "cos_zenith": m, "column_o2": 1e9})
       for m in (-0.2, 5e-11, 0.98e-10, 0.995e-10 / 1.005, 0.995e-10, 1e-10, 1.005e-10, 1.005e-10 / 0.995, 1.02e-10, 1e-9)},
    **{f"euv cos_zenith {m:.3g}": ("euv", {**_EUV, "cos_zenith": m, "column_o2": 1e15, "column_n2": 1e15, "column_o": 1e15})
       for m in (1.0e-5, 4.0e-4, 1.0e-3, 2.0e-3)},
    "euv": ("euv", _EUV), "euv without absorbers": ("euv", {**_EUV, "column_o2": 0.0, "column_n2": 0.0, "column_o": 0.0}),
    "no": ("no", _NO), "no, quenched": ("no", {**_NO, "pressure": 10.0}), "no without O": ("no", {**_NO, "vmr_o": 0.0}),
}
EXACT = dict(srbc=exact_srbc, listed=functools.partial(exact_srbc, sunrise=False), euv=exact_euv, no=exact_no)


@pytest.mark.parametrize("dtype, value_tol, slope_tol", [(jnp.float64, 1e-14, 1e-11), (jnp.float32, 1e-6, 1e-3)], ids=["float64", "float32"])
@pytest.mark.parametrize("point", POINTS)
def test_values_and_derivatives_against_100_digits(point, dtype, value_tol, slope_tol):
    """Relative tolerances.  Only the slopes with respect to pressure and cos_zenith may also be off by ``value_tol`` of value /
    argument: they are 0 or nearly 0 outside the efficiency's middle piece, where the continuum is extinct, and where the band of
    the floor 1e-10 begins."""
    entry, x = POINTS[point]
    value, slopes = exact(EXACT[entry], {k: np.asarray(v, dtype) for k, v in x.items()})
    got, reverse, forward = port(entry, x, dtype)
    floor = {k: value_tol * abs(value / x[k]) if k in ("pressure", "cos_zenith") and x[k] else 0.0 for k in x}
    worst = {k: max(max(abs(d[k] - s) - floor[k], 0.0) / abs(s) if s else abs(d[k]) for d in (reverse, forward)) for k, s in slopes.items()}
    k = max(worst, key=worst.get)
    print(f"EXACT {np.dtype(dtype).name} {point}: value {abs(got / value - 1.0) if value else abs(got):.1e} slopes {worst[k]:.1e} ({k})")
    np.testing.assert_allclose(got, value, rtol=value_tol)
    for k, s in slopes.items():
        np.testing.assert_allclose([reverse[k], forward[k]], s, rtol=slope_tol, atol=floor[k], err_msg=k)
    assert any(slopes.values())


def test_icons_form_of_the_continuum_cancels_and_the_default_does_not():
    """Why ``continuum_expm1`` exists: float32 at 1e12 molecules per cm2 (about 1e-6 Pa), and the 0/0 at a column of 0"""
    def heating(column, config, dtype):
        x = {k: jnp.asarray(v, dtype)[None] for k, v in {**_SRBC, "column_o2": column, "cos_zenith": 1.0}.items()}
        return float(iu.icon_srbc_heating(**{k: v if k == "cos_zenith" else v[None] for k, v in x.items()}, config=config)[0, 0])
    true = exact(exact_srbc, {**_SRBC, "column_o2": float(np.float32(1e12)), "cos_zenith": 1.0})[0]
    icon_form, default = (abs(heating(1e12, DEFAULT._replace(continuum_expm1=c), jnp.float32) / true - 1.0) for c in (False, True))
    assert default < 1e-6 < 1e-4 < icon_form
    assert not np.isfinite(heating(0.0, HARD, jnp.float64)) and np.isfinite(heating(0.0, DEFAULT, jnp.float64))
    kw, icon = next((kw, out["heat"]) for label, kw, _, out in cp.Bank(BANK).calls("srbc_edges") if label == "norm")
    smallest = kw["tto2"][0] == 0.1                                     # molecules per cm2, sun in the zenith
    assert smallest.any() and (icon[0, smallest] < 0.0).all()           # the default is >= 0: test_signs_at_the_default


# ------------------------------------------------------------------ derivatives
@pytest.mark.parametrize("site", sg.PROBES)
def test_gradients_inside_every_switch_band(site):
    """check_grads for relative changes of every input, and a derivative that comes from the switch: it differs from the hard form's"""
    entry, kw, sun = sg.probe(site)
    icon = cp.run(entry, kw, sun)[0, 0]

    def relative(smooth):
        f, a = cp.kernel(entry, kw, sun, smooth=smooth)
        a = {k: v for k, v in a.items() if k != "seconds"}
        extra = {"seconds": 0.0} if entry == "euv" else {}
        return lambda u: f({**{k: v * (1.0 + u[i]) for i, (k, v) in enumerate(a.items())}, **extra})[0, 0] / icon, jnp.zeros(len(a))
    f, u = relative(sg.DEFAULT)
    check_grads(jax.jit(f), (u,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    smooth, hard = np.asarray(jax.grad(f)(u)), np.asarray(jax.grad(relative(cp.HARD)[0])(u))
    print(f"SLOPE {site}: {np.abs(smooth - hard).max():.2e}")
    assert np.isfinite(smooth).all() and np.isfinite(hard).all() and np.abs(smooth - hard).max() > 1e-3


NO_CALLS = {f"{n}/{label}": ("no", kw, None) for n in ("no_columns", "no_edges") for label, kw, *_ in cp.Bank(BANK).calls(n)}
VJP = {k: v for k, v in {**CALLS, **NO_CALLS}.items() if not k.startswith("probe")}


@pytest.mark.parametrize("dtype, smooth", [(np.float64, sg.DEFAULT), (np.float32, sg.DEFAULT), (np.float64, cp.HARD)],
                         ids=["float64", "float32", "hard"])
@pytest.mark.parametrize("call", VJP)
def test_vjp_is_finite_in_every_banked_column(call, dtype, smooth):
    """Night, horizon, columns up to 1e30 per cm2, absent gases: no input gets a NaN or infinite derivative."""
    f, a = cp.kernel(*VJP[call], dtype=dtype, smooth=smooth)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, a).shape, dtype)
    g = jax.jit(lambda a: jax.vjp(f, a)[1](ct)[0])(a)
    bad = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in g.items()}
    assert not any(bad.values()), bad
    assert all(np.abs(np.asarray(v)).max() > 0.0 for k, v in g.items()
               if not (k == "seconds" and dict(VJP[call][1]).get("solcyc_type", 2) != 2))


@pytest.mark.parametrize("call", VJP)
def test_float32_values_and_forward_derivatives_are_finite(call):
    """One input at a time, with a tangent of 1000; slant columns up to 1e40 per cm2 in ``srbc_edges``"""
    f, a = cp.kernel(*VJP[call], dtype=np.float32, smooth=sg.DEFAULT)
    directions = {k: jnp.stack([jnp.full_like(v, 1000.0 * (k == j)) for j in a]) for k, v in a.items()}
    for out in jax.jit(jax.vmap(lambda t: jax.jvp(f, (a,), (t,))))(directions):
        assert np.isfinite(np.asarray(out)).all() and np.asarray(out).any()


def test_slope_of_phi_is_finite_at_any_size():
    """float32, also beyond the columns of the bank: there the series, which is not used, overflows"""
    x = jnp.asarray([0.0, 1e-30, 2.9e-3, 3.1e-3, 1.0, 1e10, 1e20, 1e30], jnp.float32)
    g = np.asarray(jax.vmap(jax.grad(iu._phi))(x))
    assert g[0] == -0.5 and np.isfinite(g).all() and (np.diff(g) >= 0.0).all() and (g <= 0.0).all()


@pytest.mark.parametrize("call", [k for k in VJP if not k.startswith("no_")])
def test_float32_keeps_the_slopes_of_float64(call):
    """Reverse mode, each banked value as a column of its own, for the inputs whose slopes are smallest and largest; the Schumann-Runge
    routine up to slant O2 columns of 1e34 per cm2 (the whole atmosphere has 4.5e24), where slopes per molecule per cm2 are far below
    the range of float32"""
    entry, kw, sun = VJP[call]
    mu0, n = np.repeat(kw["prmu0"], kw["klev"]), kw["kbdim"] * kw["klev"]
    kw = {k: v.reshape(-1, 1) if getattr(v, "ndim", 0) == 2 else v for k, v in kw.items()}
    kw.update(kbdim=n, jce=n, klev=1, prmu0=mu0, idx=np.arange(1, n + 1))
    slopes = []
    for dtype in (np.float64, np.float32):
        f, a = cp.kernel(entry, kw, sun, dtype=dtype, smooth=sg.DEFAULT)
        a = {k: v.astype(np.float32).astype(dtype) for k, v in a.items()}
        out, vjp = jax.vjp(jax.jit(f), a)
        slopes.append(vjp(jnp.ones_like(out))[0])
    held = (entry == "euv") | (kw["tto2"][:, 0] / np.maximum(mu0, 1e-10) <= 1e34)
    for k in a:
        if k.startswith("column") or k == "cos_zenith":
            got, want = (np.asarray(s[k]).reshape(-1)[held] for s in reversed(slopes))
            np.testing.assert_allclose(got, want, rtol=1e-3, atol=2e-17 if k == "cos_zenith" else 1e-37, err_msg=k)


@pytest.mark.parametrize("label", ["levels_3_7", "levels_empty", "idx_unordered_with_length", "idx_with_dark_columns", "all_dark"])
@pytest.mark.parametrize("entry", ["srbc", "euv"])
def test_only_computed_cells_have_a_derivative(entry, label):
    """Outside the level range, in the dark and in columns a mask leaves out, tendency and derivatives are exactly 0."""
    kw, sun = next((kw, sun) for name, kw, sun, _ in cp.Bank(BANK).calls(f"{entry}_options") if name == label)
    f, a = cp.kernel(entry, kw, sun, smooth=sg.DEFAULT)
    g, inside = jax.grad(lambda a: jnp.sum(f(a)))(a), cp.fx.expected_mask(entry, kw)
    for k, v in {**g, "tendency": f(a)}.items():
        if v.ndim:
            used = inside if v.ndim == 2 else inside.any(axis=1)
            assert not np.asarray(v)[~used].any(), k
            assert k not in ("tendency", "vmr_o2", "cp", "molar_mass") or np.asarray(v).any() == inside.any(), k


@pytest.mark.parametrize("call", ["srbc_column_above/norm", "euv_columns/default"])
def test_one_column_at_a_time(call):
    """``vmap`` over single columns (arrays of shape (nlev,)) gives the block's values and derivatives."""
    f, a = cp.kernel(*CALLS[call], smooth=sg.DEFAULT)
    axes = {k: 0 if v.ndim else None for k, v in a.items()}

    def total(f):
        return jax.jit(jax.value_and_grad(lambda a: (jnp.sum(f(a)), f(a)), has_aux=True))(a)
    for x, y in zip(*(jax.tree.leaves(total(h)) for h in (f, jax.vmap(f, in_axes=(axes,)))), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-12)


def test_flux_and_efficiency_are_differentiable():
    """The two inputs of the extreme UV that have no column: the phase of the 27-day cycle and the efficiency"""
    check_grads(lambda day: iu.icon_euv_flux(86400.0 * day), (jnp.asarray(9634.5),), order=1, modes=("fwd", "rev"), eps=1e-4, atol=1e-6, rtol=1e-6)
    assert np.abs(np.asarray(jax.jacfwd(iu.icon_euv_flux)(jnp.asarray(8.324e8)))).min() > 0.0
    _, kw, sun = CALLS["euv_columns/default"]
    a = cp.kernel("euv", kw, sun)[1]

    def total(efficiency):
        return jnp.sum(iu.icon_euv_heating(**a, config=DEFAULT._replace(euv_efficiency=efficiency)))
    np.testing.assert_allclose(jax.grad(total)(0.49) * 0.49, total(0.49), rtol=1e-12)


# ------------------------------------------------------------------ the default as a scheme
@pytest.mark.parametrize("entry", ["srbc", "euv"])
def test_sunrise(entry):
    """Exactly 0 up to the horizon, never above ICON, ICON from ``cos_zenith_width`` on; a mask switches the ramp off."""
    mu0 = np.array([-0.3, -1e-300, -0.0, 0.0, 1e-12, 1e-6, 2e-4, 5e-4, 9.99e-4, 1e-3, 0.02, 1.0])
    kw = dict(CALLS["srbc_column_above/norm" if entry == "srbc" else "euv_columns/default"][1])
    kw = {k: np.broadcast_to(v[4:5], (12, v.shape[1])) if getattr(v, "ndim", 0) == 2 else v for k, v in kw.items()}
    kw.update(kbdim=12, jce=12, prmu0=mu0)
    sun = dict(dist_sun=[1.0], seconds=[0.0])
    ramp = {**cp.HARD, "cos_zenith_width": 1.0e-3}
    soft, hard = cp.run(entry, kw, sun, smooth=ramp), cp.run(entry, kw, sun)
    assert not soft[:4].any() and (hard[4:] > 0.0).any(axis=1).all()
    assert (soft >= 0.0).all() and (soft <= hard).all() and (soft[4:9] < hard[4:9]).any(axis=1).all()
    np.testing.assert_array_equal(soft[9:], hard[9:])
    kw.update(has_idx=1, idx=np.arange(1, 13))
    np.testing.assert_array_equal(cp.run(entry, kw, sun, smooth=ramp), cp.run(entry, kw, sun))


def test_signs_at_the_default():
    for call, (entry, kw, sun) in {**CALLS, **NO_CALLS}.items():
        out = cp.run(entry, kw, sun, smooth=sg.DEFAULT)
        assert np.isfinite(out).all() and out.any() == cp.run(entry, kw, sun).any(), call
        assert (out <= 0.0).all() if entry == "no" else (out >= 0.0).all(), call


@pytest.mark.parametrize("call", ["srbc_edges/high_lean", "srbc_column_above/norm", "euv_columns/high_day27", "euv_edges/own_search", "no_edges/"])
def test_eager_equals_jit(call):
    f, a = cp.kernel(*{**CALLS, **NO_CALLS}[call], smooth=sg.DEFAULT)
    with jax.disable_jit():
        eager = np.asarray(f(a))
    jitted = np.asarray(jax.jit(f)(a))
    assert eager.any()
    np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=1e-290)

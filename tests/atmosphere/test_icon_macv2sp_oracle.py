"""ICON MACv2-SP simple plumes (radiation/icon_macv2sp.py) vs the compiled ICON routines.

Bank, rules and the comparison script: ``.physics-validator/icon_oracle/macv2_sp_simple_plumes``.
"""
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm import constants
from legoesm.atmosphere.physics.radiation import icon_macv2sp as sp

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "macv2_sp_simple_plumes"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _load(relpath):
    spec = importlib.util.spec_from_file_location(f"macv2sp_{Path(relpath).stem}", PV / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load("port/compare_port.py")
fx = _load("fixtures.py")


@pytest.fixture(scope="module")
def bank():
    return dict(cp.cases(PV / "banked"))


@pytest.fixture(scope="module")
def table(bank):
    return cp.parameter_table(sp, bank["synthetic"])


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True, timeout=1800)


def test_hard_form_is_bitwise_icon():
    """Every banked oracle array of the four tables, with glibc's exp, log, pow, sin, cos and the two XLA flags
    above; the 24 subnormal values count as zero."""
    r = _compare()
    want = ("RESULT port-vs-oracle (hard, mutant=none): 92/92 arrays, "
            "24 subnormal oracle values as zero, ALL BITWISE")
    assert r.returncode == 0 and want in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


@pytest.mark.parametrize("mutant, arrays", [
    ("f_order", r"DIFF (real|synthetic)/nwp_aod_550"),
    ("eta_zero_tie", r"DIFF synthetic/nwp_aod_550"),       # only the sign of three zeros moves
])
def test_one_changed_operation_is_detected(mutant, arrays):
    r = _compare("--mutant", mutant)
    assert r.returncode == cp.MISMATCH_EXIT and "NOT ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    assert re.search(arrays, r.stdout), r.stdout


def test_the_bank_is_the_one_of_the_oracle_job(tmp_path):
    """compare_port.py takes inputs and outputs from one file, so a wrong file would agree with itself."""
    for f in ("manifest.txt", "real.npz"):
        shutil.copy(PV / "banked" / f, tmp_path)
    assert next(cp.cases(tmp_path))[0] == "real"
    shutil.copy(PV / "banked" / "synthetic.npz", tmp_path / "real.npz")
    with pytest.raises(RuntimeError, match="real.npz is not the file"):
        next(cp.cases(tmp_path))


def _host_inputs(z):
    return [jnp.asarray(z[f"in_{k}"]) for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]


def _optics(z):
    return [jnp.asarray(z[f"in_{k}"]) for k in ("wv1", "wv2", "bg_aod", "bg_ssa", "bg_asy")]


def _interfaces(variant, table, z):
    """The interfaces of a variant as functions of one date: the optics, and for NWP the droplet factor of its
    reference date and of its local date."""
    host, optics = _host_inputs(z), _optics(z)
    if variant == "aes":
        return [lambda date: sp.aes_add_bc_aeropt_splumes_opt(table, date, *host, *optics)]
    return [lambda date: sp.nwp_add_bc_aeropt_splumes(table, date, *host, *optics),
            lambda date: sp.nwp_cloud_num_scaling_factor(table, date, fx.FULL_DATE, *host),
            lambda date: sp.nwp_cloud_num_scaling_factor(table, fx.FULL_DATE, date, *host)]


def _assert_same_result(call, date, other):
    for a, b in zip(jax.tree.leaves(call(date)), jax.tree.leaves(call(other)), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", sorted(fx.ABORTS))
def test_dates_outside_the_table_raise(name, table, bank):
    """The nine cases in which compiled ICON stops the model (banked/abort_cases.txt); the droplet factor also with the
    date as its reference date."""
    entry, arg = fx.ABORTS[name]
    host, optics = _host_inputs(bank["synthetic"]), _optics(bank["synthetic"])
    call = {"nwp_time_weight": lambda: sp.nwp_set_time_weight(table, arg),
            "aes_time_weight": lambda: sp.aes_set_time_weight(table, arg),
            "nwp_add": lambda: sp.nwp_add_bc_aeropt_splumes(table, arg, *host, *optics),
            "aes_add": lambda: sp.aes_add_bc_aeropt_splumes_opt(table, arg, *host, *optics),
            "nwp_cloud_num": lambda: sp.nwp_cloud_num_scaling_factor(table, fx.FULL_DATE, arg, *host)}[entry]
    with pytest.raises(ValueError, match="(?i)time.*out of bounds"):
        call()
    if entry == "nwp_cloud_num":
        with pytest.raises(ValueError, match="(?i)time.*out of bounds"):
            sp.nwp_cloud_num_scaling_factor(table, arg, fx.FULL_DATE, *host)


def test_the_table_sets_the_number_of_years(table):
    """A shorter table ends earlier: JAX would clamp the index and return the last year instead of stopping.  A
    longer one ends later."""
    short = table._replace(year_weight=table.year_weight[:50])                     # 1850-1899
    longer = table._replace(year_weight=jnp.concatenate([table.year_weight, 2.0 * table.year_weight[-1:]]))  # to 2101
    for call in (lambda t, year: sp.nwp_set_time_weight(t, (year, 182, 365, 0)),
                 lambda t, year: sp.aes_set_time_weight(t, year + 0.5)):
        np.testing.assert_array_equal(call(short, 1899)[0], call(table, 1899)[0])
        with pytest.raises(ValueError, match="(?i)time.*out of bounds"):
            call(short, 1900)
        np.testing.assert_array_equal(call(longer, 2101)[0], 2.0 * call(table, 2100)[0])


@pytest.mark.parametrize("date", [fx.NO_PLUME_DATE, fx.date(1850, 12, 31), fx.date(1849, 7, 1), fx.date(1700, 2, 28)])
def test_no_plumes_up_to_1850(date, table, bank):
    """Both interfaces return the background itself, also before the first year of the table (NWP :545, AES
    :586) and on 31 December 1850, whose AES year fraction is 1851; ICON leaves ``x_cdnc`` undefined (None).
    Geometry factors handed in come back, and the background keeps its gradient."""
    host, optics = _host_inputs(bank["synthetic"]), _optics(bank["synthetic"])
    nwp = sp.nwp_add_bc_aeropt_splumes(table, date, *host, *optics)
    *aes, x_cdnc, f = sp.aes_add_bc_aeropt_splumes_opt(table, date, *host, *optics)
    for out in (nwp, aes):
        assert len(out) == 3 and all(a is b for a, b in zip(out, optics[2:]))
    assert x_cdnc is None and f is None
    kept = object()
    assert sp.aes_add_bc_aeropt_splumes_opt(table, date, *host, *optics, f=kept)[-2:] == (None, kept)
    for fn in (sp.nwp_add_bc_aeropt_splumes, sp.aes_add_bc_aeropt_splumes_opt):
        def total(background, fn=fn):
            return sum(jnp.sum(a) for a in fn(table, date, *host, *optics[:2], *background)[:3])
        assert all(bool((g == 1.0).all()) for g in jax.grad(total)(optics[2:]))


def test_cached_geometry_factors_are_used_as_given(table, bank):
    """ICON computes f1..f4 once per block; a second call with the returned ones changes nothing,
    and factors of zero remove the plumes."""
    host, optics = _host_inputs(bank["synthetic"]), _optics(bank["synthetic"])
    *first, f = sp.aes_add_bc_aeropt_splumes_opt(table, fx.FULL_DATE, *host, *optics)
    *again, f_again = sp.aes_add_bc_aeropt_splumes_opt(table, fx.FULL_DATE, *host, *optics, f=f)
    assert f_again is f
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    none = sp.aes_add_bc_aeropt_splumes_opt(table, fx.FULL_DATE, *host, *optics,
                                            f=tuple(jnp.zeros_like(a) for a in f))
    np.testing.assert_array_equal(none[0], optics[2])
    np.testing.assert_array_equal(none[3], 1.0)
    assert float(jnp.max(first[0] - optics[2])) > 1e-3 and float(jnp.max(first[3])) > 1.01


@pytest.mark.parametrize("variant", ["nwp", "aes"])
def test_interfaces_select_the_week_icon_selects(variant, table, bank):
    """The banked optics of the interfaces are of one date in July.  On the other edge dates (leap years, last
    days of the year, 06:00) an interface must give what the kernel gives with the time weights that compiled
    ICON returned for that date."""
    z = bank["synthetic"]
    host, wavenumber = _host_inputs(z), jnp.array([1.0e7 / 550.0])
    z_vr, dz, oro = (jnp.asarray(z[f"in_{k}"]) for k in ("z", "dz", "oro"))
    lon, lat = host[0] * constants.RAD_TO_DEG, host[1] * constants.RAD_TO_DEG
    none = [jnp.zeros((36, 16, 1))] * 3
    f = sp.aes_precalc_sp_aop_profile(table, lon, lat)

    def kernel(k):                                       # 550 nm optical depth per level and dNovrN
        weights = [jnp.asarray(z[f"out_{variant}_time_weight{s}"][k]) for s in ("", "_bg")]
        if variant == "nwp":
            aod, ratio = sp.nwp_sp_plume_profile_550(table, *weights, z_vr, dz, oro, lon, lat)
            return aod.sum(axis=-1), ratio
        return sp.aes_sp_aop_profile(table, 550.0, oro, *weights, *f, z_vr, dz)[1::-1]

    dates = [cp.date(d) for d in z[f"in_dates_{variant}"][:len(fx.EDGE_DATES)]]
    assert tuple(dates) == fx.EDGE_DATES and dates[0] == fx.FULL_DATE
    for k, date in enumerate(dates):
        if date[0] > 1850:
            aod, ratio = kernel(k)
            if variant == "nwp":
                got = sp.nwp_add_bc_aeropt_splumes(table, date, *host, wavenumber, wavenumber, *none)
                got_ratio = sp.nwp_cloud_num_scaling_factor(table, dates[0], date, *host) * kernel(0)[1]
                got_reference = kernel(0)[1] / sp.nwp_cloud_num_scaling_factor(table, date, dates[0], *host)
                np.testing.assert_allclose(got_reference, ratio, rtol=1e-11, err_msg=str(date))
            else:
                *got, got_ratio, _ = sp.aes_add_bc_aeropt_splumes_opt(table, date, *host, wavenumber, wavenumber, *none)
            np.testing.assert_allclose(got[0][..., 0], aod, rtol=1e-11, atol=1e-15, err_msg=str(date))
            np.testing.assert_allclose(got_ratio, ratio, rtol=1e-11, err_msg=str(date))


def test_nwp_week_ignores_the_time_of_day(table, bank):
    """ICON's NWP variant takes the day of the year only (:209-212): one second before its end each day has the
    weights that compiled ICON returned for its start.  (The AES variant counts the seconds.)  The interfaces: with
    the seconds, 06:00 of day 92 would start week 14 (91.25 / 365 * 52 = 13)."""
    z = bank["synthetic"]
    days = [(k, cp.date(d)) for k, d in enumerate(z["in_dates_nwp"]) if d[0] == 2005 and d[3] == 0]
    assert len(days) == 365
    for k, day in days:
        for got, name in zip(sp.nwp_set_time_weight(table, (*day[:3], 86399)), ("", "_bg"), strict=True):
            np.testing.assert_array_equal(got, z[f"out_nwp_time_weight{name}"][k], err_msg=str(day))
    for call in _interfaces("nwp", table, z):
        _assert_same_result(call, (2005, 92, 365, 21600), (2005, 92, 365, 0))


def test_aes_week_starts_exactly_at_its_boundary(table, bank):
    """2005.25 starts week 14 (0.25 * 52 = 13); the number just before it lies in week 13.  Week 2 of 2005 starts
    365 / 52 = 7 days and 1661.5 seconds into ICON's count, on 7 January between 00:27:41 and 00:27:42: there the
    interface goes over from the result of 00:00 to that of 8 January."""
    january = [sp.aes_year_fraction((2005, 7, 365, seconds)) for seconds in (1661, 1662)]
    for year_fr, week in ((np.nextafter(2005.25, 0.0), 13), (2005.25, 14), (january[0], 1), (january[1], 2)):
        np.testing.assert_array_equal(sp.aes_set_time_weight(table, year_fr)[1], table.ann_cycle[:, week - 1])
    interface, = _interfaces("aes", table, bank["synthetic"])
    _assert_same_result(interface, (2005, 7, 365, 1661), (2005, 7, 365, 0))
    _assert_same_result(interface, (2005, 7, 365, 1662), (2005, 8, 365, 0))


@pytest.mark.parametrize("variant, day, ordinary_day", [("nwp", 181, 184), ("aes", 180, 183)])
def test_the_length_of_the_year_is_the_callers(variant, day, ordinary_day, table, bank):
    """A calendar of 360 days.  Week 27 starts where the elapsed part of the year times 52 reaches 26: NWP
    (day - 1) / 360 on day 181, AES day / 360 on day 180.  Days 184 and 183 of an ordinary year lie in week 27 too: the
    weights are those that compiled ICON returned for them, and the interfaces give the same optics and factors."""
    z = bank["synthetic"]
    short, ordinary = (2005, day, 360, 0), (2005, ordinary_day, 365, 0)
    k = [cp.date(d) for d in z[f"in_dates_{variant}"]].index(ordinary)

    def weights(date):
        if variant == "nwp":
            return sp.nwp_set_time_weight(table, date)
        return sp.aes_set_time_weight(table, sp.aes_year_fraction(date))
    for got, name in zip(weights(short), ("", "_bg"), strict=True):
        np.testing.assert_array_equal(got, z[f"out_{variant}_time_weight{name}"][k])
    assert not np.array_equal(weights((2005, day - 1, 360, 0))[1], weights(short)[1])
    for call in _interfaces(variant, table, z):
        _assert_same_result(call, short, ordinary)


def test_years_without_data_hand_on_the_fill_value(bank):
    """ICON's file holds the netCDF fill value for 2017-2100 and ICON multiplies with it; the port does too, also
    in the optics of both interfaces."""
    z, date = bank["real"], (2050, 182, 365, 0)
    table = cp.parameter_table(sp, z)
    row = table.year_weight[2050 - 1850]
    assert float(row.min()) > fx.FILL_LIMIT
    for weight, cycle in (sp.nwp_set_time_weight(table, date), sp.aes_set_time_weight(table, 2050.5)):
        np.testing.assert_array_equal(weight, row * cycle)
        assert float(weight.max()) > fx.FILL_LIMIT
    for variant in ("nwp", "aes"):
        assert float(_interfaces(variant, table, z)[0](date)[0].max()) > fx.FILL_LIMIT


def test_the_wavelength_takes_the_type_of_the_optical_depth(table):
    """A wavelength in double precision does not promote optics in single precision."""
    single = jax.tree.map(lambda a: a.astype(jnp.float32), table)
    for lam in (550.0, jnp.array([440.0, 550.0])):
        out = sp.nwp_sp_aop_profile_wavelength(single, lam, jnp.ones((1, 1, 9), jnp.float32))
        assert [a.dtype for a in out] == [jnp.float32] * 3


WIDTHS = pytest.mark.parametrize("widths", [{}, sp.ICON_MACV2SP_HARD_LIMIT], ids=["default", "hard"])


def _plume_depths(table, widths, z, dz, oro):
    """550 nm optical depth per level, summed over the plumes, of both kernels; columns at the centre of plume 1."""
    config, w = sp.MACv2SPConfig(**widths), jnp.ones((2, 9))
    lon, lat = (jnp.full(len(z), a[0]) for a in (table.plume_lon, table.plume_lat))
    nwp, _ = sp.nwp_sp_plume_profile_550(table, w, w, z, dz, oro, lon, lat, config)
    f = sp.aes_precalc_sp_aop_profile(table, lon, lat)
    return nwp.sum(axis=2), sp.aes_sp_aop_profile(table, 550.0, oro, w, w, *f, z, dz, config)[1]


@WIDTHS
def test_flat_profile_at_the_clips(widths, table):
    """beta_a = beta_b = 1, not in ICON's table: the profile is the layer thickness.  ICON fills the levels at 0 m
    and at 15 km too (0**0 = 1), the default leaves them empty; the column sum is that of ICON's own profile."""
    flat = table._replace(beta_a=jnp.ones(9), beta_b=jnp.ones(9))
    z, dz = jnp.array([[0.0, 5000.0, 10000.0, 15000.0]]), jnp.array([[1.0, 2.0, 3.0, 4.0]])
    want = np.array([[0.1, 0.2, 0.3, 0.4]] if widths else [[0.0, 0.4, 0.6, 0.0]])
    for depth, same_column in zip(*(_plume_depths(t, widths, z, dz, jnp.zeros(1)) for t in (flat, table)), strict=True):
        assert float(same_column.sum()) > 1e-3
        np.testing.assert_allclose(depth, want * float(same_column.sum()), rtol=1e-13)


@WIDTHS
def test_column_without_a_level_below_15_km(widths, table):
    """Outside the scheme (K2 of RULES.md): ICON divides 0 by 0.  The NaN stays in both variants; below the
    orography NWP writes 0 (:323) and AES multiplies the NaN by its mask (:352).  So do the interfaces: there the
    background stays as it is or becomes NaN."""
    z = jnp.array([[16000.0, 20000.0]] * 2)
    nwp, aes = _plume_depths(table, widths, z, jnp.full((2, 2), 1000.0), jnp.array([0.0, 30000.0]))
    np.testing.assert_array_equal(nwp, [[np.nan] * 2, [0.0] * 2])
    np.testing.assert_array_equal(aes, np.full((2, 2), np.nan))
    lon, lat = (jnp.full(2, a[0]) * constants.DEG_TO_RAD for a in (table.plume_lon, table.plume_lat))
    host = (lon, lat, z[:, ::-1], jnp.full((2, 2), 1000.0), jnp.array([0.0, 30000.0]))
    band, one = jnp.array([1.0e7 / 550.0]), jnp.ones((2, 2, 1))
    for add, plumes in ((sp.nwp_add_bc_aeropt_splumes, nwp), (sp.aes_add_bc_aeropt_splumes_opt, aes)):
        aod = add(table, fx.FULL_DATE, *host, band, band, 0.5 * one, one, one, config=sp.MACv2SPConfig(**widths))[0]
        np.testing.assert_array_equal(aod[..., 0], 0.5 + plumes)


@WIDTHS
def test_one_column_one_level_one_band_keep_their_axes(widths, table):
    """The shapes the docstrings promise, for a block of one column, one level and one band: every table of the
    bank has 16 levels and at least 16 columns."""
    config = sp.MACv2SPConfig(**widths)
    c, cl, clb, w = jnp.ones(1), jnp.ones((1, 1)), jnp.ones((1, 1, 1)), jnp.ones((2, 9))
    date, host, optics = (2005, 182, 365, 0), (c, c, cl, cl, c), (c, c, clb, clb, clb)
    plumes, f = jnp.ones((1, 1, 9)), [jnp.ones((1, 9))] * 4
    for call, want in (
            (lambda: sp.nwp_set_time_weight(table, date), [(2, 9)] * 2),
            (lambda: sp.aes_set_time_weight(table, 2005.5), [(2, 9)] * 2),
            (lambda: sp.nwp_sp_plume_profile_550(table, w, w, cl, cl, c, c, c, config), [(1, 1, 9), (1,)]),
            (lambda: sp.nwp_sp_aop_profile_wavelength(table, 550.0, plumes, config), [(1, 1)] * 3),
            (lambda: sp.nwp_sp_aop_profile_wavelength(table, c, plumes, config), [(1, 1, 1)] * 3),
            (lambda: sp.nwp_add_bc_aeropt_splumes(table, date, *host, *optics, config), [(1, 1, 1)] * 3),
            (lambda: sp.nwp_cloud_num_limits(c, c, config), [(1,)]),
            (lambda: sp.nwp_cloud_num_scaling_factor(table, date, date, *host, config), [(1,)]),
            (lambda: sp.aes_precalc_sp_aop_profile(table, c, c), [(1, 9)] * 4),
            (lambda: sp.aes_sp_aop_profile(table, 550.0, c, w, w, *f, cl, cl, config), [(1,)] + [(1, 1)] * 3),
            (lambda: sp.aes_sp_aop_profile(table, c, c, w, w, *f, cl, cl, config), [(1,)] + [(1, 1, 1)] * 3),
            (lambda: sp.aes_add_bc_aeropt_splumes_opt(table, date, *host, *optics, config=config),
             [(1, 1, 1)] * 3 + [(1,)] + [(1, 9)] * 4)):
        assert [a.shape for a in jax.tree.leaves(jax.eval_shape(call))] == want


def test_background_factors_enter_only_the_background(table, bank):
    """f3, f4 are ICON's copies of f1, f2, equal in every ICON call.  With f3 = f4 = 0 the background column is
    0.02 and the ratio is LOG(1000 (plumes + 0.02) + 1) / LOG(21); with f1 = f2 = 0 there are no plumes.  The
    interface hands on the four factors it is given."""
    z, dz, oro, lon, lat = (jnp.asarray(bank["synthetic"][f"in_{k}"]) for k in ("z", "dz", "oro", "lon", "lat"))
    weights = sp.aes_set_time_weight(table, sp.aes_year_fraction(fx.FULL_DATE))
    f1, f2, f3, f4 = sp.aes_precalc_sp_aop_profile(table, lon, lat)
    none = jnp.zeros_like(f1)
    ratio, aod, *_ = sp.aes_sp_aop_profile(table, 550.0, oro, *weights, f1, f2, none, none, z, dz)
    column = aod.sum(axis=1)
    np.testing.assert_allclose(ratio, jnp.log(1000.0 * (column + 0.02) + 1.0) / np.log(21.0), rtol=1e-12)
    assert float(column.max()) > 0.1
    given = sp.aes_add_bc_aeropt_splumes_opt(table, fx.FULL_DATE, *_host_inputs(bank["synthetic"]),
                                             *_optics(bank["synthetic"]), f=(f1, f2, none, none))
    np.testing.assert_allclose(given[3], ratio, rtol=1e-12)
    ratio, aod, *_ = sp.aes_sp_aop_profile(table, 550.0, oro, *weights, none, none, f3, f4, z, dz)
    np.testing.assert_array_equal(aod, 0.0)
    np.testing.assert_array_equal(ratio, 1.0)


def test_hard_form_with_the_shipped_math_functions(bank):
    """The bitwise run swaps glibc into the hooks; with the port's own exp, log, pow, sin and cos the
    oracle is met to rounding."""
    z = bank["switch"]
    for key, got in cp.evaluate(sp, z, sp.ICON_MACV2SP_HARD_LIMIT).items():
        np.testing.assert_allclose(got, z[f"out_{key}"], rtol=1e-11, atol=1e-300, err_msg=key)


def test_column_optical_depth_at_a_plume_centre(bank):
    """Analytic: at its own centre both Gaussians are 1 and the profile sums to 1 over the levels, so the
    column optical depth of plume p is the sum over its features of time weight * feature weight * aod_spmx."""
    z = bank["real"]
    table = cp.parameter_table(sp, z)
    tw, tw_bg = sp.nwp_set_time_weight(table, fx.FULL_DATE)
    aod_550, dnovrn = sp.nwp_sp_plume_profile_550(
        table, tw, tw_bg, *(jnp.asarray(z[f"in_{k}"])[:9] for k in ("z", "dz", "oro", "lon", "lat")))
    want = np.asarray((tw * table.ftr_weight).sum(axis=0) * table.aod_spmx)
    np.testing.assert_allclose(np.diagonal(np.asarray(aod_550.sum(axis=1))), want, rtol=1e-13)
    assert want.min() > 0.0 and float(dnovrn.min()) > 1.0

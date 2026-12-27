"""RULE 5 of the MACv2-SP port: the smooth default of every switch on model state.

Per switch: the hard limit is ICON bitwise under glibc's math functions and fixed XLA flags
(``test_icon_macv2sp_oracle.py``, whose table "switch" has inputs inside every smoothing band), the gap at
the default is recorded per column, and the derivative through the switch at the default passes ``check_grads``.
"""
import ast
import collections
import functools
import importlib.util
import inspect
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import icon_macv2sp as sp

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "macv2_sp_simple_plumes"
GAPS = json.loads(Path(__file__).with_name("icon_macv2sp_smooth_gaps.json").read_text())
_spec = importlib.util.spec_from_file_location("macv2sp_compare_port_smooth", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

HARD = sp.MACv2SPConfig(**sp.ICON_MACV2SP_HARD_LIMIT)
DEFAULT = sp.MACv2SPConfig()
FIELDS = sp.MACv2SPConfig._fields
# field: (table, output arrays of both variants that the switch acts on, columns whose input lies inside the band
# (for the limits the date pairs), the largest gap in these arrays, the largest in any array of any table);
# the largest gaps are the numbers of the port's docstring and of RULES.md
_AOD = ("nwp_aod_550", "nwp_wl_aod", "aes_wl_aod", "nwp_add_aod", "aes_add_aod")
BANDS = {"sea_level_rel_width": ("switch", _AOD, "2 3", 0.027, 0.045),
         "plume_top_rel_width": ("switch", _AOD, "7 8", 0.023, 0.023),
         "orography_rel_width": ("switch", _AOD + ("nwp_dnovrn", "aes_dnovrn"), "11 12", 0.19, 0.98),
         "presence_width": ("real", tuple(f"{v}_{k}_{o}" for v in ("nwp", "aes") for k in ("wl", "add")
                                          for o in ("ssa", "asy")), "0 1", 1.0, 1.0),
         "limiter_rel_width": ("switch", ("cloud_num_fac_per_date",), "1 2 3 6 7 8 11 12 13", 0.00251, 0.00251)}


@pytest.fixture(scope="module")
def bank():
    return dict(cp.cases(PV / "banked"))


@pytest.fixture(scope="module")
def table(bank):
    return cp.parameter_table(sp, bank["switch"])


@pytest.mark.parametrize("field", FIELDS + ("all_default",))
def test_recorded_gap_per_column(field, icon_gaps):
    gaps = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked")[field]
    assert gaps.keys() == GAPS[field].keys()
    for case, recorded in GAPS[field].items():
        icon_gaps.check(gaps[case], recorded)


def test_every_switch_has_a_recorded_gap_in_its_band():
    assert set(BANDS) == set(FIELDS)
    for field, (name, arrays, columns, largest, largest_of_all) in BANDS.items():
        assert max(max(recorded.values()) for recorded in GAPS[field].values()) <= largest_of_all, field
        for array in arrays:
            recorded = GAPS[field][f"{name}/{array}"]
            assert min(recorded.get(c, 0.0) for c in columns.split()) > 1e-5, (field, array)
            assert max(recorded.values()) <= largest, (field, array)
    # the ramp of 1e-9 changes albedo and asymmetry only where they carry no scattering
    moments = [recorded for case, recorded in GAPS["presence_width"].items() if case.endswith("_tau")]
    assert len(moments) == 8 and max(max(recorded.values()) for recorded in moments) <= 3e-10


def _columns(z):
    return [jnp.asarray(z[f"in_{k}"]) for k in ("z", "dz", "oro", "lon", "lat")]


def _aes_inputs(table, bank):
    date = cp.date(bank["switch"]["in_full_date"])
    weights = sp.aes_set_time_weight(table, sp.aes_year_fraction(date))
    z, dz, oro, lon, lat = _columns(bank["switch"])
    return z, dz, oro, weights, sp.aes_precalc_sp_aop_profile(table, lon, lat)


def _plume_aod(table, bank, variant, moved, col, lev, config, height):
    """550 nm optical depth at one level of table "switch" as a function of that level's height (``moved`` = "z")
    or of the orography of its column ("oro"): of plume 4 from the NWP kernel, of all plumes from the AES kernel."""
    z, dz, oro, weights, f = _aes_inputs(table, bank)
    z, oro = (z.at[col, lev].set(height), oro) if moved == "z" else (z, oro.at[col].set(height))
    if variant == "nwp":
        weights = sp.nwp_set_time_weight(table, cp.date(bank["switch"]["in_full_date"]))
        lon, lat = _columns(bank["switch"])[3:]
        return sp.nwp_sp_plume_profile_550(table, *weights, z, dz, oro, lon, lat, config)[0][col, lev, 3]
    return sp.aes_sp_aop_profile(table, 550.0, oro, *weights, *f, z, dz, config)[1][col, lev]


def _present(table, bank, variant, config, x):
    """Albedo and asymmetry of the plumes at 550 nm at a level whose optical depth is x * 1e-9."""
    if variant == "nwp":
        aod_550 = x * 1e-9 * (jnp.linspace(0.05, 0.15, 9) / 0.9)[None, None, :]
        _, ssa, asy = sp.nwp_sp_aop_profile_wavelength(table, 550.0, aod_550, config)
        return jnp.array([ssa[0, 0], asy[0, 0]])
    z, dz, oro, weights, (f1, f2, f3, f4) = _aes_inputs(table, bank)

    def optics(k):                                      # aod, ssa, asy at column 5, level 4 for k times the plumes
        out = sp.aes_sp_aop_profile(table, 550.0, oro, *weights, k * f1, k * f2, f3, f4, z, dz, config)
        return [a[5, 4] for a in out[1:]]
    return jnp.array(optics(x * 1e-9 / optics(1.0)[0])[1:])


def _present_mixed(table, bank, variant, config, x):
    """Mixed optics at the top level (above 15 km, no plume) for a background optical depth x * 1e-9."""
    z = bank["switch"]
    host = [jnp.asarray(z[f"in_{k}"])[:1] for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]
    aod, ssa, asy = (jnp.full((1, 16, 1), v) for v in (1.0e-9, 0.9, 0.6))
    add = {"nwp": sp.nwp_add_bc_aeropt_splumes, "aes": sp.aes_add_bc_aeropt_splumes_opt}[variant]
    out = add(table, (2005, 182, 365, 0), *host, jnp.array([14000.0]), jnp.array([15000.0]), aod * x, ssa, asy,
              config=config)
    return jnp.array([out[1][0, -1, 0], out[2][0, -1, 0]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("variant", ["nwp", "aes"])
def test_optical_depth_threshold_is_exclusive(variant, dtype, table, bank):
    """ICON divides only by a depth ABOVE the smallest normal number of its precision.  At it the albedo stays the
    scattering depth and the asymmetry (here 1) the first moment, hard form and default; one unit in the last place
    above it the hard form divides both.  The plumes alone have the albedo 1 and the asymmetry 0 at it.  Without any
    aerosol the derivatives of the optical depth, albedo and asymmetry to the background optical depth are those of the
    depth, of the scattering depth and of its first moment: 1, 1 and 0.5."""
    tiny = np.finfo(dtype).tiny
    z, table = bank["switch"], jax.tree.map(lambda a: a.astype(dtype), table)
    host = [jnp.asarray(z[f"in_{k}"], dtype)[:1] for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]
    add = {"nwp": sp.nwp_add_bc_aeropt_splumes, "aes": sp.aes_add_bc_aeropt_splumes_opt}[variant]
    one, band = jnp.ones((1, 16, 1), dtype), (jnp.array([14000.0], dtype), jnp.array([15000.0], dtype))

    def optics(depth, config, asy=0.5):      # depth, albedo and asymmetry of the top level, above 15 km: no plume
        out = add(table, (2005, 182, 365, 0), *host, *band, depth * one, one, asy * one, config=config)
        assert out[1].dtype == dtype
        return jnp.array([a[0, -1, 0] for a in out[:3]])
    for depth, config, want in ((tiny, HARD, tiny), (tiny, DEFAULT, tiny), (np.nextafter(tiny, dtype(1.0)), HARD, 1.0)):
        assert optics(depth, config, 1.0).tolist() == [depth, want, want]
    one_plume = jnp.zeros((1, 1, 9), dtype).at[0, 0, 0].set(tiny)
    for config in (DEFAULT, HARD):
        assert [float(a[0, 0]) for a in sp.nwp_sp_aop_profile_wavelength(table, 550.0, one_plume, config)] == [tiny, 1.0, 0.0]
        for jacobian in (jax.jacfwd, jax.jacrev):
            assert jacobian(optics)(dtype(0.0), config).tolist() == [1.0, 1.0, 0.5]


@pytest.mark.parametrize("variant", ["nwp", "aes"])
def test_plume_optical_depth_is_linear_through_zero(variant, table, bank):
    """The optical depth is the sum of the plumes' weights times fixed profiles: its slope where the weights are zero is
    the depth of the whole plumes, and negative weights give the negative depth.  The slope of
    the droplet ratio there is that of its formula with the background column 0.02.  A clip at 0 would halve both."""
    z, dz, oro, weights, (f1, f2, f3, f4) = _aes_inputs(table, bank)
    lon, lat = _columns(bank["switch"])[3:]

    def depth_and_ratio(k):
        if variant == "nwp":
            aod_550, ratio = sp.nwp_sp_plume_profile_550(table, k * weights[0], weights[1], z, dz, oro, lon, lat)
            return sp.nwp_sp_aop_profile_wavelength(table, 550.0, aod_550)[0], ratio
        return sp.aes_sp_aop_profile(table, 550.0, oro, *weights, k * f1, k * f2, f3, f4, z, dz)[1::-1]
    whole = depth_and_ratio(1.0)[0]
    assert float(whole.max()) > 1e-3
    np.testing.assert_array_equal(depth_and_ratio(-1.0)[0], -whole)
    for jacobian in (jax.jacfwd, jax.jacrev):
        depth, ratio = jacobian(depth_and_ratio)(0.0)
        np.testing.assert_allclose(depth, whole, rtol=1e-12)
        np.testing.assert_allclose(ratio, 1000.0 * whole.sum(axis=1) / (21.0 * np.log(21.0)), rtol=1e-12)


@pytest.mark.parametrize("config", [DEFAULT, HARD], ids=["default", "hard"])
@pytest.mark.parametrize("variant", ["nwp", "aes"])
def test_background_passes_a_level_without_plumes(variant, config, bank, table):
    """Optical depth, albedo and asymmetry of the background come out of a level above 15 km as they went in, with
    the unit matrix as derivative, also at the ends of their ranges, where a guard on an input would halve or remove a
    slope.  At albedo 0 the asymmetry is ICON's un-normalised first moment, asymmetry * albedo * depth."""
    host = [jnp.asarray(bank["switch"][f"in_{k}"])[:1] for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]
    add = {"nwp": sp.nwp_add_bc_aeropt_splumes, "aes": sp.aes_add_bc_aeropt_splumes_opt}[variant]

    def mixed(v):
        background = [jnp.full((1, 16, 1), a) for a in v]
        out = add(table, (2005, 182, 365, 0), *host, jnp.array([14000.0]), jnp.array([15000.0]), *background, config=config)
        return jnp.array([a[0, -1, 0] for a in out[:3]])
    unit = np.eye(3)
    for v, want, slope in (((0.2, 0.9, 0.0), (0.2, 0.9, 0.0), unit), ((0.2, 1.0, 1.0), (0.2, 1.0, 1.0), unit),
                           ((0.2, 0.9, -1.0), (0.2, 0.9, -1.0), unit),
                           ((0.2, 0.0, 0.5), (0.2, 0.0, 0.0), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.1, 0.0]])):
        np.testing.assert_allclose(mixed(jnp.array(v)), want, rtol=1e-14)
        for jacobian in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(jacobian(mixed)(jnp.array(v)), slope, rtol=1e-12, atol=1e-12)


def test_inventory_of_hard_operations():
    """Every call of the port that is neither one of its own functions nor in the list of smooth or static ones, and the
    number of comparisons.  RULES.md ("Smooth default") says why each is exact in the default or harmless; a new one
    has to be argued there and counted here."""
    smooth_or_static = {
        "_cos", "_exp", "_log", "_pow", "_sin", "sqrt", "stable_div", "seqsum", "as_weight",                 # arithmetic
        "arange", "asarray", "finfo", "moveaxis", "ones_like", "pad", "reshape",                             # arrays
        "ValueError", "_asdict", "float", "fromkeys", "int", "items", "validate_smoothing_width"}            # static values
    nodes = list(ast.walk(ast.parse(inspect.getsource(sp))))
    own = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    calls = [n.func for n in nodes if isinstance(n, ast.Call)]
    names = collections.Counter(getattr(f, "attr", getattr(f, "id", "")) for f in calls)
    assert {n: c for n, c in names.items() if n not in own | smooth_or_static} == {
        "floor": 3, "abs": 1, "copysign": 1, "where": 7,      # static dates; longitude wrap and widths (four of the where)
        "fmax_gf10": 4, "fmin_gf10": 4,                       # clips under a ramp, hard limits, MIN(1, 700 nm / lambda)
        "if_": 2, "step_rel": 3, "max_rel": 2, "min_rel": 1}  # the switches themselves
    # 7 on dates, the table or `f is None`, 1 on the plume index, 2 on longitude, 4 on a width; 3 on state: x <= 0,
    # z >= oro, den > TINY
    assert sum(isinstance(n, ast.Compare) for n in nodes) == 17


def _probe(name, table, bank, config):
    """x in (0, 1) across the smoothing band of one switch -> the outputs behind it, of order one."""
    name, _, variant = name.partition("-")
    band, oro, low = 5.0e-4 * 15000.0, float(bank["switch"]["in_oro"][11]), float(bank["switch"]["in_z"][11, 0])
    top = int(np.argmin(np.abs(bank["switch"]["in_z"][0] - 15000.0)))
    # what moves, column, level, height at x, the x where the smooth form is ICON's (its value there is the unit)
    heights = {"sea_level": ("z", 2, 0, lambda x: band * x, 1.0),
               "plume_top": ("z", 7, top, lambda x: 15000.0 - band * x, 1.0),
               "orography": ("z", 11, 0, lambda x: oro - band * x, 0.0),
               "surface": ("oro", 11, 0, lambda x: low + band * x, 0.0)}
    if name in heights:
        moved, col, lev, height, end = heights[name]
        aod = functools.partial(_plume_aod, table, bank, variant, moved, col, lev)
        unit = float(aod(HARD, height(end)))
        return lambda x: aod(config, height(x)) / unit

    def near(x):                          # ratio of the operands: |a - b| < 0.005 (|a| + |b|) is 0 < x < 1
        return (1.005 / 0.995) ** (2.0 * x - 1.0)
    return {
        "presence_plume": lambda x: _present(table, bank, variant, config, x),
        "presence_mixed": lambda x: _present_mixed(table, bank, variant, config, x),
        "floor": lambda x: sp.nwp_cloud_num_limits(1.0e-6, 1.0e-6 * near(x), config),
        "lower_limit": lambda x: 10.0 * sp.nwp_cloud_num_limits(0.1 * near(x), 1.0, config),
        "upper_limit": lambda x: sp.nwp_cloud_num_limits(3.0 * near(x), 1.0, config),
    }[name]


HEIGHT_CLIPS = ("sea_level-nwp", "sea_level-aes", "plume_top-nwp", "plume_top-aes")
SWITCHES = HEIGHT_CLIPS + ("orography-nwp", "orography-aes", "surface-nwp", "surface-aes",
                           "presence_plume-nwp", "presence_plume-aes", "presence_mixed-nwp", "presence_mixed-aes",
                           "floor", "lower_limit", "upper_limit")


@pytest.mark.parametrize("name", SWITCHES)
def test_gradient_through_the_switch(name, table, bank):
    """At the default: finite, non-zero, equal to finite differences, and not the hard derivative.  The hard one in
    reverse mode: in forward mode every level above 15 km gives 0 * infinity (plume 4 has beta_b = 1.5), and
    a NaN differs from any number."""
    smooth, hard = (jax.jit(_probe(name, table, bank, c)) for c in (DEFAULT, HARD))
    for x in (0.3, 0.45, 0.6):
        d = np.atleast_1d(jax.jacfwd(smooth)(x))
        assert np.isfinite(d).all() and (np.abs(d) > 1e-3).all(), (x, d)
        check_grads(smooth, (x,), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-6, atol=1e-8)
        d_hard = np.atleast_1d(jax.jacrev(hard)(x))
        assert np.isfinite(d_hard).all() and not np.isclose(d, d_hard, rtol=1e-3, atol=0.0).any(), (x, d, d_hard)


@pytest.mark.parametrize("name", SWITCHES)
def test_switch_is_continuous_and_exact_outside_its_band(name, table, bank):
    """At both ends of the band value and slope meet the hard form's branches (C1), and beyond the
    ends the smooth form is the hard one."""
    smooth, hard = (jax.jit(_probe(name, table, bank, c)) for c in (DEFAULT, HARD))
    for x in (-0.2, 1.4):
        np.testing.assert_allclose(smooth(x), hard(x), rtol=1e-12, atol=1e-15)
    slope, eps, ends = jax.jit(jax.jacfwd(_probe(name, table, bank, DEFAULT))), 1e-6, (0.0, 1.0)
    if name.startswith("presence"):      # the asymmetry is divided by the scattering depth, albedo * x
        albedo = float(hard(1.0)[0])
        ends += (1.0 / albedo,)
        assert 1.05 < ends[-1] < 1.3
        if name.startswith("presence_plume"):                 # inside: ICON's asymmetry times the cubic ramp
            t = 0.4 * albedo
            np.testing.assert_allclose(smooth(0.4)[1], hard(0.4)[1] * t * t * (3.0 - 2.0 * t), rtol=1e-12)
    for x in ends:
        np.testing.assert_allclose(smooth(x + eps), smooth(x - eps), rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(slope(x + eps), slope(x - eps), rtol=0.0, atol=1e-3)


@pytest.mark.parametrize("name", SWITCHES)
def test_the_field_sets_the_width(name, table, bank):
    """In the middle of the default band a band of twice the width gives another value."""
    field = {"sea_level": "sea_level_rel_width", "plume_top": "plume_top_rel_width",
             "orography": "orography_rel_width", "surface": "orography_rel_width", "presence_plume": "presence_width",
             "presence_mixed": "presence_width"}.get(name.partition("-")[0], "limiter_rel_width")
    doubled = DEFAULT._replace(**{field: 2.0 * getattr(DEFAULT, field)})
    default, wide = (np.atleast_1d(_probe(name, table, bank, c)(0.5)) for c in (DEFAULT, doubled))
    assert (np.abs(wide - default) > 1e-3).all()


@pytest.mark.parametrize("name", HEIGHT_CLIPS)
def test_hard_height_clip_has_an_infinite_slope(name, table, bank):
    """Why the height clips need the ramp: ICON's eta**(a-1) at eta = 0 and (1-eta)**(b-1) at eta = 1.  With the
    table's exponent for plume 4 (below 1) and 3 for the others the hard slope is infinite at the clip and finite inside
    the band; with 3 for plume 4 too it is 0 at the clip.  (One plume only: in reverse mode the infinite slope of a
    plume that the output does not see, times 0, is a NaN.)"""
    beta = "beta_a" if name.startswith("sea_level") else "beta_b"
    regular, betas = jnp.full(9, 4.0), getattr(table, beta)
    one = regular.at[3].set(betas[3])

    def slope(betas, config=HARD, x=0.0, jacobian=jax.jacrev):
        return float(jacobian(_probe(name, table._replace(**{beta: betas}), bank, config))(x))
    assert slope(one) == np.inf and np.isfinite(slope(one, x=0.3)) and slope(regular) == 0.0
    assert np.isfinite(slope(betas, DEFAULT)) and np.isfinite(slope(betas, DEFAULT, jacobian=jax.jacfwd))


@pytest.mark.parametrize("variant", ["nwp", "aes", "droplet_factor"])
def test_default_gradient_to_the_state(variant, table, bank):
    """Each interface as a whole against finite differences in the heights, thicknesses, surface heights and
    background optics, one at a time: a gradient stopped anywhere on the way shows.  Columns 2-15 (levels inside
    the height bands; columns 0 and 1 have no background aerosol).  With the background plume depth of the table
    "synthetic" ("switch" has none): the droplet ratio also sees the heights through it, where a level lies below
    the orography and the profile no longer sums to 1."""
    z = bank["switch"]
    table = table._replace(aod_fmbg=cp.parameter_table(sp, bank["synthetic"]).aod_fmbg)
    lon, lat, zf, dz, z_sfc, aod, ssa, asy = (jnp.asarray(z[f"in_{k}"])[2:] for k in (
        "lon_rad", "lat_rad", "zf", "dz_td", "oro", "bg_aod", "bg_ssa", "bg_asy"))
    wv1, wv2, date = jnp.asarray(z["in_wv1"]), jnp.asarray(z["in_wv2"]), cp.date(z["in_full_date"])
    weight = np.random.default_rng(1).uniform(1.0, 2.0, aod.shape)          # no sum that the scheme conserves

    @jax.jit
    def total(v):                         # changes: heights in units of 100 m, the others relative
        host = (lon, lat, zf + 100.0 * v[0], dz * (1.0 + v[1]), z_sfc + 100.0 * v[2])
        if variant == "droplet_factor":
            return jnp.mean(weight[:, 0, 0] * sp.nwp_cloud_num_scaling_factor(table, (1900, 182, 365, 0), date, *host))
        fn = {"nwp": sp.nwp_add_bc_aeropt_splumes, "aes": sp.aes_add_bc_aeropt_splumes_opt}[variant]
        out = fn(table, date, *host, wv1, wv2, aod * (1.0 + v[3]), ssa * (1.0 + v[4]), asy * (1.0 + v[5]))
        ratio = jnp.mean(weight[:, 0, 0] * out[3]) if variant == "aes" else 0.0
        return sum(jnp.mean(weight * a) for a in out[:3]) + ratio

    zero = [jnp.zeros_like(a) for a in (zf, dz, z_sfc, aod, ssa, asy)]
    for i in range(3 if variant == "droplet_factor" else 6):
        def one(v, i=i):
            return total(zero[:i] + [v] + zero[i + 1:])
        assert float(jnp.abs(jax.grad(one)(zero[i])).max()) > 1e-6, i
        check_grads(one, (zero[i],), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("name", ["real", "synthetic", "switch"])
def test_default_gradients_are_finite_on_every_column(name, dtype, bank):
    """Levels at, below and next to 0 m, 15 km and the orography, signed zeros, columns without aerosol."""
    z = bank[name]
    table = jax.tree.map(lambda a: a.astype(dtype), cp.parameter_table(sp, z))
    date = cp.date(z["in_full_date"])
    lon, lat, zf, dz, z_sfc, wv1, wv2, *optics = (
        jnp.asarray(z[f"in_{k}"], dtype) for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro", "wv1", "wv2",
                                                   "bg_aod", "bg_ssa", "bg_asy"))

    def total(zf, dz, z_sfc, *optics):
        nwp = sp.nwp_add_bc_aeropt_splumes(table, date, lon, lat, zf, dz, z_sfc, wv1, wv2, *optics)
        aes = sp.aes_add_bc_aeropt_splumes_opt(table, date, lon, lat, zf, dz, z_sfc, wv1, wv2, *optics)[:4]
        fac = sp.nwp_cloud_num_scaling_factor(table, (1900, 182, 365, 0), date, lon, lat, zf, dz, z_sfc)
        return sum(jnp.sum(a) for a in (*nwp, *aes, fac))

    assert jax.eval_shape(total, zf, dz, z_sfc, *optics).dtype == dtype         # no output is promoted
    grads = jax.jit(jax.grad(total, argnums=tuple(range(6))))(zf, dz, z_sfc, *optics)
    for g, what in zip(grads, ("zf", "dz", "z_sfc", "aod", "ssa", "asy")):
        assert g.dtype == dtype and bool(jnp.all(jnp.isfinite(g))), what
    assert float(jnp.max(jnp.abs(grads[0]))) > 0.0 and float(jnp.max(jnp.abs(grads[1]))) > 0.0


@pytest.mark.parametrize("name", ["real", "synthetic", "switch"])
def test_single_precision_values(name, bank):
    """The interfaces at the default in float32 against float64."""
    z = bank[name]

    def outputs(dtype):
        table = jax.tree.map(lambda a: a.astype(dtype), cp.parameter_table(sp, z))
        date = cp.date(z["in_full_date"])
        host = [jnp.asarray(z[f"in_{k}"], dtype) for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]
        optics = [jnp.asarray(z[f"in_{k}"], dtype) for k in ("wv1", "wv2", "bg_aod", "bg_ssa", "bg_asy")]
        return (*sp.nwp_add_bc_aeropt_splumes(table, date, *host, *optics),
                *sp.aes_add_bc_aeropt_splumes_opt(table, date, *host, *optics)[:4],
                sp.nwp_cloud_num_scaling_factor(table, (1900, 182, 365, 0), date, *host))

    for a, b in zip(outputs(jnp.float32), outputs(jnp.float64), strict=True):
        assert a.dtype == jnp.float32
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-5)


def test_single_precision_gradient_of_a_high_column(bank):
    """Lowest level at 12.5 km: the profile of the plume with beta_b = 35 sums to 1e-23, whose square, formed by
    the derivative of a plain division, underflows.  (No surface on Earth is above 9 km.)"""
    z = bank["real"]
    table = jax.tree.map(lambda a: a.astype(jnp.float32), cp.parameter_table(sp, z))
    date, oro = cp.date(z["in_full_date"]), jnp.zeros(1, jnp.float32)
    lon, lat = table.plume_lon[4:5], table.plume_lat[4:5]
    zh = jnp.linspace(11900.0, 30000.0, 17, dtype=jnp.float32)[None]

    def lowest_level(z, dz):
        nwp, _ = sp.nwp_sp_plume_profile_550(table, *sp.nwp_set_time_weight(table, date), z, dz, oro, lon, lat)
        _, aes, *_ = sp.aes_sp_aop_profile(
            table, 550.0, oro, *sp.aes_set_time_weight(table, sp.aes_year_fraction(date)),
            *sp.aes_precalc_sp_aop_profile(table, lon, lat), z, dz)
        return nwp[0, 0, 4], aes[0, 0]

    for g in jax.jacrev(lowest_level, argnums=(0, 1))(0.5 * (zh[:, 1:] + zh[:, :-1]), jnp.diff(zh)):
        for d in g:
            assert d.dtype == jnp.float32 and bool(jnp.isfinite(d).all()) and float(jnp.abs(d).max()) > 0.0


def test_default_gradient_to_the_plume_table(bank):
    """Time weights, geometry factors and profile carry a gradient to every array of the table, to
    longitude, latitude, heights and to the band limits.  Columns 24-35: away from the longitude thresholds, where
    the (exact) wrap is discontinuous; the 14 bands of the host: none has its centre at 700 nm, the kink of
    MIN(1, 700/lambda)."""
    z = bank["synthetic"]
    date = cp.date(z["in_full_date"])
    host = [jnp.asarray(z[f"in_{k}"])[24:] for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]
    optics = [jnp.asarray(z[f"in_{k}"])[:14] for k in ("wv1", "wv2")]
    optics += [jnp.asarray(z[f"in_{k}"])[24:, :, :14] for k in ("bg_aod", "bg_ssa", "bg_asy")]

    @jax.jit
    def total(table, grid):              # grid: relative changes of longitude, latitude, heights, band limits
        *place, wv1, wv2 = (a * (1.0 + v) for a, v in zip((*host, *optics[:2]), grid))
        nwp = sp.nwp_add_bc_aeropt_splumes(table, date, *place, wv1, wv2, *optics[2:])
        aes = sp.aes_add_bc_aeropt_splumes_opt(table, date, *place, wv1, wv2, *optics[2:])[:4]
        fac = sp.nwp_cloud_num_scaling_factor(table, (1900, 182, 365, 0), date, *place)
        return sum(jnp.mean(a) for a in (*nwp, *aes, fac))

    @functools.partial(jax.jit, static_argnums=1)
    def later(table, reuse):                    # the AES factors of a first call, handed to a second one
        f = sp.aes_add_bc_aeropt_splumes_opt(table, date, *host, *optics)[4] if reuse else None
        aod, *_, ratio, _ = sp.aes_add_bc_aeropt_splumes_opt(table, (2006, 1, 365, 0), *host, *optics, f=f)
        return jnp.mean(aod) + jnp.mean(ratio)                     # f3, f4 enter only the ratio

    table = cp.parameter_table(sp, z)
    for a, b in zip(jax.grad(later)(table, True), jax.grad(later)(table, False), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    grid = [jnp.zeros_like(a) for a in (*host, *optics[:2])]
    in_table, in_grid = jax.grad(total, argnums=(0, 1))(table, grid)
    del in_grid[4]                                # the surface height: no level lies below the orography here
    for name, g in (*in_table._asdict().items(), *zip(("lon", "lat", "zf", "dz", "wv1", "wv2"), in_grid, strict=True)):
        assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.max(jnp.abs(g))) > 0.0, name
    check_grads(total, (table, grid), order=1, modes=("rev",), eps=1e-6, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("name", ["real", "switch"])
def test_default_jit_equals_eager(name, bank):
    z = bank[name]
    table, date = cp.parameter_table(sp, z), cp.date(z["in_full_date"])
    args = [jnp.asarray(z[f"in_{k}"]) for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]
    optics = [jnp.asarray(z[f"in_{k}"]) for k in ("wv1", "wv2", "bg_aod", "bg_ssa", "bg_asy")]
    for fn, a, static in ((sp.nwp_add_bc_aeropt_splumes, (table, date, *args, *optics), 1),
                          (sp.aes_add_bc_aeropt_splumes_opt, (table, date, *args, *optics), 1),
                          (sp.nwp_cloud_num_scaling_factor, (table, (1900, 182, 365, 0), date, *args), (1, 2))):
        for e, j in zip(jax.tree.leaves(fn(*a)), jax.tree.leaves(jax.jit(fn, static_argnums=static)(*a)), strict=True):
            np.testing.assert_allclose(j, e, rtol=1e-11, atol=1e-13)


def test_default_keeps_the_column_optical_depth_and_the_limits(table, bank):
    """The ramps at sea level and 15 km are inside the normalised profile: the column sum is ICON's.
    The droplet factor stays inside [0.1, 3] and the albedo inside [0, 1]."""
    z = bank["switch"]
    weights = sp.nwp_set_time_weight(table, cp.date(z["in_full_date"]))
    column = {c: sp.nwp_sp_plume_profile_550(table, *weights, *_columns(z), c)[0].sum(axis=1) for c in (DEFAULT, HARD)}
    above = np.asarray(z["in_z"][:, 0] >= z["in_oro"])
    assert above.sum() == 12
    np.testing.assert_allclose(column[DEFAULT][above], column[HARD][above], rtol=1e-13, atol=1e-18)
    heights, dz, oro, weights, f = _aes_inputs(table, bank)
    column = {c: sp.aes_sp_aop_profile(table, 550.0, oro, *weights, *f, heights, dz, c)[1].sum(axis=1)
              for c in (DEFAULT, HARD)}
    np.testing.assert_allclose(column[DEFAULT][above], column[HARD][above], rtol=1e-13, atol=1e-18)
    out = cp.evaluate(sp, z, DEFAULT._asdict())
    fac = np.asarray(out["cloud_num_fac"])
    assert fac.min() == 0.1 and fac.max() == 3.0
    for v in ("nwp", "aes"):
        ssa = np.asarray(out[f"{v}_add_ssa"])
        assert ssa.min() >= 0.0 and ssa.max() <= 1.0


@pytest.mark.parametrize("width", [0.01, 0.1, 0.5, 1.0])
def test_droplet_factor_keeps_its_limits(width):
    """Inside [0.1, 3] for any ratio, also at widths far above the default.  (Not at any width that the shared check
    accepts: from 1.88 on the relative bands of max_rel and min_rel reach across the limits, RULES.md.)"""
    ratio = jnp.concatenate([jnp.zeros(1), jnp.logspace(-6.0, 6.0, 2001)])
    factor = sp.nwp_cloud_num_limits(ratio, jnp.ones_like(ratio), DEFAULT._replace(limiter_rel_width=width))
    np.testing.assert_allclose((factor.min(), factor.max()), (0.1, 3.0), rtol=1e-12)


@pytest.mark.parametrize("config", [DEFAULT, HARD], ids=["default", "hard"])
def test_nan_inputs(config, table, bank):
    """One NaN height makes the optical depth and droplet ratio of its column NaN, as in ICON (the sum of the
    profile is NaN); the other columns are untouched.  With a NaN orography ICON's comparison is false at every
    level: no plumes."""
    z, *rest = _columns(bank["switch"])
    weights = sp.nwp_set_time_weight(table, cp.date(bank["switch"]["in_full_date"]))
    dz, _, lon, lat = rest
    aod, _ = sp.nwp_sp_plume_profile_550(table, *weights, z, dz, jnp.full(16, jnp.nan), lon, lat, config)
    np.testing.assert_array_equal(aod, 0.0)
    _, _, _, weights, f = _aes_inputs(table, bank)
    _, aod, *_ = sp.aes_sp_aop_profile(table, 550.0, jnp.full(16, jnp.nan), *weights, *f, z, dz, config)
    np.testing.assert_array_equal(aod, 0.0)
    z = z.at[2, 3].set(jnp.nan)
    weights = sp.nwp_set_time_weight(table, cp.date(bank["switch"]["in_full_date"]))
    _, nwp = sp.nwp_sp_plume_profile_550(table, *weights, z, *rest, config)
    _, dz, oro, weights, f = _aes_inputs(table, bank)
    aes, aod, *_ = sp.aes_sp_aop_profile(table, 550.0, oro, *weights, *f, z, dz, config)
    for a in (nwp, aes, aod[:, 0]):
        np.testing.assert_array_equal(jnp.isnan(a), jnp.arange(16) == 2)
    factor = sp.nwp_cloud_num_limits(jnp.array([jnp.nan, 1.0, jnp.inf]), jnp.array([1.0, jnp.nan, 1.0]), config)
    np.testing.assert_array_equal(factor, [0.1, 3.0, 3.0] if config == HARD else [jnp.nan] * 3)    # hard: ICON's MAX, MIN


def test_omitted_widths_are_the_smooth_default():
    """Every public function that takes the widths has the smooth ones as default (RULE 5)."""
    defaults = {name: inspect.signature(fn).parameters["config"].default for name, fn in vars(sp).items()
                if name.startswith(("nwp_", "aes_")) and "config" in inspect.signature(fn).parameters}
    assert defaults == dict.fromkeys(("nwp_sp_plume_profile_550", "nwp_sp_aop_profile_wavelength",
                                      "nwp_add_bc_aeropt_splumes", "nwp_cloud_num_limits", "nwp_cloud_num_scaling_factor",
                                      "aes_sp_aop_profile", "aes_add_bc_aeropt_splumes_opt"), DEFAULT)
    assert min(DEFAULT) > 0.0


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("bad", [-0.01, float("nan"), float("inf"), True, 1e-30])
def test_illegal_width_raises(field, bad, table):
    """At every public function that takes the widths (the interfaces hand them on)."""
    config, one, w = DEFAULT._replace(**{field: bad}), jnp.ones((1, 1)), jnp.ones((2, 9))
    for call in (lambda: sp.nwp_cloud_num_limits(1.0, 1.0, config),
                 lambda: sp.nwp_sp_plume_profile_550(table, w, w, one, one, one[0], one[0], one[0], config),
                 lambda: sp.nwp_sp_aop_profile_wavelength(table, 550.0, jnp.ones((1, 1, 9)), config),
                 lambda: sp.aes_sp_aop_profile(table, 550.0, one[0], w, w, *4 * [jnp.ones((1, 9))], one, one, config)):
        with pytest.raises(ValueError, match=field):
            call()

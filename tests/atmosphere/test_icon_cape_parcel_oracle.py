"""ICON 2026.10 CAPE/CIN parcel routines against the compiled-ICON fixtures, and against closed-form columns.

Fixtures, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_cape_parcel/RULES.md``.
The bitwise runs are subprocesses with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``, x64
and glibc ``exp`` / ``log`` / ``log10`` / ``pow``.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics import icon_cape_parcel as cp

from legoesm import constants

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_cape_parcel"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
# seven column cases with 22 outputs and 30 traces, two with six arrays of the elemental functions; each eager and under jit
N_CASES, N_ARRAYS = 9, 2 * (7 * 52 + 2 * 6)

_spec = importlib.util.spec_from_file_location("cape_compare_port", PV / "port" / "compare_port.py")
port = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(port)


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


def test_icon_cape_parcel_hard_form_bitwise():
    r = _compare()
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert f"{N_CASES} cases, {N_ARRAYS} arrays, {N_ARRAYS} BITWISE, 0 differ" in r.stdout, r.stdout[-2000:]


# one changed operation -> the outputs of its case that must stop being bitwise; no other output of the case may move.
# newton_count (20 updates instead of 21) moves none: only non-converging levels need more, and they end as NaN either way
MUTANT_WITNESS = {
    "work_order": "asc_cape asc_cape3km asc_cin cape_3km cape_ml cape_mu cape_mu_cosmo cin_ml cin_mu cin_mu_cosmo",
    "saturation_tie": "asc_cape asc_cape3km asc_klcl asc_si",
    "first_guess": "asc_cape asc_cape3km cape_3km cape_ml cape_mu cape_mu_cosmo",
    "lfc_at_start": (
        "asc_cape asc_cape3km asc_cin asc_klfc cape_3km cape_ml cape_mu cape_mu_cosmo cin_ml cin_mu "
        "cin_mu_cosmo lfc_ml"),
    "inversion_factor": (
        "asc_cape asc_cape3km asc_cin asc_klfc cape_3km cape_ml cape_mu cape_mu_cosmo cin_ml cin_mu "
        "cin_mu_cosmo lfc_ml"),
    "cin_at_start": "asc_cin cin_ml cin_mu cin_mu_cosmo",
    "p500_tie": "asc_si si sli swiss00 swiss12",
    "newton_eps": "asc_cape asc_si",
    "newton_count": "tr_free_icount tr_ml_icount tr_mu_icount",
    "newton_last_update": "asc_cape asc_si si sli",
    "nearest_tie": "asc_cape3km cape_3km swiss00 swiss12",
    "nearest_lowest_pair": "swiss00 swiss12",
    "ml_depth_tie": "cape_3km cape_ml cin_ml lcl_ml lfc_ml",
    "ml_start_tie": "cape_3km cape_ml cin_ml lfc_ml",
    "ml_sum_order": "cape_3km cape_ml cin_ml",
    "mu_maximum": "cape_mu cin_mu",
    "mu_limit_tie": "cape_mu cin_mu",
    "mu_above_limit": "cape_mu cin_mu",
    "cosmo_depth_tie": "cape_mu_cosmo cin_mu_cosmo",
    "p850_tie": "si swiss00",
    "swiss_order": "swiss00 swiss12",
    "cloud_tie": "cloudtop",
    "wet_bulb_tie": "snowlmt",
    "wet_bulb_order": "snowlmt",
    "snow_top_tie": "snowlmt",
    "snow_top_none": "snowlmt",
    "integral_order": "vert_integral",
    "esat_coefficients": "esat_water_ifs",
    "fqvs_order": "fqvs",
    "fthetae_order": "fthetae",
    "dewpoint_tie": "dewpoint_water_dwd dewpoint_water_ifs",
}


@pytest.fixture(scope="module")
def mutants():
    r = _compare("--mutants")
    assert r.returncode == port.MISMATCH_EXIT, r.stdout[-4000:] + r.stderr[-4000:]
    rows = [line.split(None, 4) for line in r.stdout.splitlines() if line.startswith("MUTANT ")]
    return {row[1]: set(row[4].removeprefix("not bitwise: ").split()) for row in rows}


def test_every_mutant_has_a_witness():
    assert MUTANT_WITNESS.keys() == port.MUTANTS.keys()


@pytest.mark.parametrize("site", sorted(port.MUTANTS))
def test_icon_cape_parcel_one_site_mutant_fails(site, mutants):
    outputs = {k for k in mutants[site] if not k.startswith("tr_")}
    assert (outputs or mutants[site]) == set(MUTANT_WITNESS[site].split())


# ------------------------------------------------------------------------------------------ closed-form columns
KAPPA = constants.R_d_icon / constants.c_pd
Z_HALF = jnp.array([12000.0, 9000.0, 6500.0, 4500.0, 2500.0, 1000.0, 300.0, 0.0])
P = jnp.array([2.6e4, 3.6e4, 4.8e4, 6.3e4, 7.9e4, 9.2e4, 9.9e4])


HARD = cp.IconCapeParcelConfig(**cp.ICON_CAPE_PARCEL_HARD_LIMIT)
# the closed forms hold for ICON's hard form and for the smooth default: these columns are outside the smoothing bands
both_forms = pytest.mark.parametrize("config", [HARD, cp.IconCapeParcelConfig()], ids=["hard", "default"])


def dry_column(factor):
    """Dry, at potential temperature 300 K times ``factor`` (one number per level)."""
    te = 300.0 * jnp.asarray(factor) * (P / constants.p0ref_icon) ** KAPPA
    return te, jnp.zeros(7), P, Z_HALF


def parcel(column, config):
    """A dry parcel of potential temperature 300 K from the lowest level."""
    return cp.icon_parcel_ascent(*column, 6, 0.0, 300.0 * (P[-1] / constants.p0ref_icon) ** KAPPA, kmoist=0, config=config)


@both_forms
def test_warm_dry_parcel_has_the_analytic_cape(config):
    """A parcel 1/0.98 times as warm as its environment has buoyancy g (1/0.98 - 1) over the whole column, no CIN,
    and is warmer than its environment at 500 hPa: a negative lifted index."""
    a = parcel(dry_column(jnp.full(7, 0.98)), config)
    excess = constants.g_icon * (1.0 / 0.98 - 1.0)
    np.testing.assert_allclose(a.cape, excess * 12000.0, rtol=1e-12)
    np.testing.assert_allclose(a.cape_3km, excess * 4500.0, rtol=1e-12)      # nearest to 3000 m: the layer 2500-4500 m
    assert a.cin == 0.0 and a.k_lfc == 6 and a.k_lcl == -1 and a.z_lfc == 150.0 and a.z_lcl == cp.ICON_MISSING
    np.testing.assert_allclose(a.lifted_index, -0.02 * 300.0 * (P[2] / constants.p0ref_icon) ** KAPPA, rtol=1e-12)


@both_forms
def test_cin_is_the_work_through_the_warm_layer(config):
    """Environment warmer than the parcel between 300 and 2500 m, colder above: CIN is positive, the LFC the layer above."""
    a = parcel(dry_column([0.98, 0.98, 0.98, 0.98, 1.01, 1.01, 1.0]), config)
    np.testing.assert_allclose(a.cin, constants.g_icon * (1.0 - 1.0 / 1.01) * 2200.0, rtol=1e-11)
    np.testing.assert_allclose(a.cape, constants.g_icon * (1.0 / 0.98 - 1.0) * 9500.0, rtol=1e-11)
    assert a.k_lfc == 3
    np.testing.assert_allclose(a.z_lfc, 3500.0, rtol=1e-12)


@both_forms
def test_stable_column_has_no_cape(config):
    a = parcel(dry_column(jnp.full(7, 1.01)), config)
    assert a.cape == 0.0 and a.cin == cp.ICON_MISSING and a.k_lfc == -1 and a.lifted_index > 0.0


def moist_column():
    """Two columns from the banked soundings: a tropical one and a capped one."""
    with np.load(PV / "banked" / "soundings.npz") as z:
        i = [0, 2]
        return {k: jnp.asarray(z[f"in_{k}"][i]) for k in ("te", "qve", "prs", "hhl", "u", "v")}


@both_forms
def test_moist_ascent_keeps_theta_e(config):
    """Above its LCL the parcel is saturated and keeps the equivalent potential temperature it had there: within 0.03 K,
    where ICON stops iterating (one more update follows, so in fact much closer); to round-off at the default."""
    c = moist_column()
    te, qve, prs, hhl = (c[k] for k in ("te", "qve", "prs", "hhl"))
    a, (state, visited, count) = cp._ascent(te, qve, prs, hhl, 39, qve[:, -1], te[:, -1], 5, config)
    p = prs[:, 5:].T
    moist = np.asarray(visited & (state.lcl >= 0))
    assert moist.sum() > 40 and np.all((np.asarray(count) > 0) == moist)
    if config != HARD:                                       # one LCL level is only partly saturated: 98.03 % relative humidity
        partly = moist & (np.asarray(state.moist) < 1.0)
        assert partly.sum() == 1
        moist = moist & ~partly
    np.testing.assert_allclose(state.qvp[moist], cp.icon_fqvs(cp.icon_esat_water(state.tp), p, config)[moist], rtol=1e-14)
    theta_e = cp.icon_fthetae(state.tp, p, state.qvp)
    np.testing.assert_allclose(theta_e[moist], state.thp[moist], rtol=0.0, atol=0.03 if config == HARD else 1e-10)
    # the LCL: the lowest level where the start humidity saturates air on the dry adiabat of the start temperature
    t_dry = te[:, -1:] * (prs / prs[:, -1:]) ** KAPPA
    saturated = qve[:, -1:] >= cp.icon_fqvs(cp.icon_esat_water(t_dry), prs)
    np.testing.assert_array_equal(a.k_lcl, [np.flatnonzero(column).max() for column in np.asarray(saturated)])


@both_forms
def test_dew_point_inverts_the_saturation_pressure(config):
    q, p = jnp.array([1.0e-6, 1.0e-3, 2.0e-2]), jnp.array([3.0e4, 8.0e4, 1.0e5])
    ratio = constants.R_d_icon / constants.R_v
    for itype in (1, 2):
        config = config._replace(itype_satpres=itype)
        e = cp.icon_esat_water(cp.icon_dewpoint_water(q, p, config), config)
        np.testing.assert_allclose(e, p * q / (ratio + (1.0 - ratio) * q), rtol=1e-12)
        np.testing.assert_allclose(cp.icon_fqvs(e, p, config), q, rtol=1e-12)


def test_vertical_integral_of_a_constant():
    """2 over 1000 to 5000 m; from -1000 m with the part below the surface filled; and between two levels."""
    f = jnp.full(7, 2.0)
    np.testing.assert_allclose(cp.icon_vertical_integral(Z_HALF, f, 1000.0, 5000.0, True), 8000.0, rtol=1e-14)
    np.testing.assert_allclose(cp.icon_vertical_integral(Z_HALF, f, 1000.0, 5000.0, True, mean=True), 2.0, rtol=1e-14)
    np.testing.assert_allclose(cp.icon_vertical_integral(Z_HALF, f, -1000.0, 5000.0, True), 10000.0, rtol=1e-14)
    np.testing.assert_allclose(cp.icon_vertical_integral(Z_HALF, f, -1000.0, 5000.0, True, rescale=True), 12000.0, rtol=1e-14)
    up = Z_HALF + 500.0                                   # above sea level the surface at 500 m cuts 500 m off
    np.testing.assert_allclose(cp.icon_vertical_integral(up, f, 0.0, 1000.0, False), 1000.0, rtol=1e-14)
    assert cp.icon_vertical_integral(Z_HALF, f, 20000.0, 30000.0, True, mean=True) == 0.0


@both_forms
def test_cloud_top_and_snowfall_limit(config):
    z = 0.5 * (Z_HALF[:-1] + Z_HALF[1:])
    clc = jnp.array([0.9, 0.2, 0.7, 0.1, 0.8, 0.0, 0.0])
    assert cp.icon_cloud_top(clc, z, 0, config) == z[0] and cp.icon_cloud_top(clc, z, 1, config) == z[2]
    assert cp.icon_cloud_top(0.5 * clc, z, 0, config) == cp.ICON_MISSING
    # saturated air: the wet-bulb temperature is close to the temperature, here 10 C at the surface with 6.5 K/km
    def limit(t_surface):
        t = t_surface - 6.5e-3 * z
        return cp.icon_snowfall_limit(t, P, cp.icon_fqvs(cp.icon_esat_water(t), P), Z_HALF, Z_HALF, config)

    np.testing.assert_allclose(limit(constants.T_freeze + 10.0), (10.0 - 1.3) / 6.5e-3, atol=100.0)
    assert limit(constants.T_freeze - 10.0) == cp.ICON_MISSING_SNOWLMT


def test_nan_pressure_on_the_lowest_level_takes_icons_other_branch():
    """No level is in the 50 hPa layer (:2812): the parcel is the lowest level's air.  Its start temperature is lost with
    the pressure; ICON's saturation pressure of a NaN is 0, so it counts as saturated on the level above."""
    c = moist_column()
    prs = c["prs"].at[:, -1].set(jnp.nan)
    out, (state, _, _) = port.with_profile(cp.icon_cape_cin_ml)(c["te"], c["qve"], prs, c["hhl"], 5, HARD)
    np.testing.assert_array_equal(state.qvp[-1], c["qve"][:, -1])
    cape, cin, cape_3km, lcl, lfc = out
    np.testing.assert_array_equal(lcl, 0.5 * (c["hhl"][:, 38] + c["hhl"][:, 39]) - c["hhl"][:, 40])
    for x, missing in ((cape, 0.0), (cape_3km, 0.0), (cin, cp.ICON_MISSING), (lfc, cp.ICON_MISSING)):
        np.testing.assert_array_equal(x, missing)


@both_forms
def test_any_batch_shape(config):
    """One column without a batch axis, and (1, 2) columns, give the answer of two columns."""
    c = moist_column()
    env = tuple(c[k] for k in ("te", "qve", "prs", "hhl"))
    routines = {
        "ml": (cp.icon_cape_cin_ml, env), "mu": (cp.icon_cape_cin_mu, env), "cosmo": (cp.icon_cape_cin_mu_cosmo, env),
        "swiss": (cp.icon_si_sli_swiss, (*env, c["u"], c["v"])),
    }
    for name, (fn, args) in routines.items():
        two = fn(*args, 20, config)
        one = fn(*(x[1] for x in args), 20, config)
        nested = fn(*(x[None] for x in args), 20, config)
        for a, b, d in zip(two, one, nested, strict=True):
            assert b.shape == () and d.shape == (1, 2), name
            np.testing.assert_allclose(b, a[1], rtol=1e-12, err_msg=name)
            np.testing.assert_allclose(d[0], a, rtol=1e-12, err_msg=name)


@both_forms
def test_single_level_column(config):
    """ICON's loops over neighbours do not run: no level is found, and the parcel works on its own level only.  The lifted
    indices keep the missing value ICON's callers preset (:3166, :3219)."""
    one = jnp.array([300.0]), jnp.array([0.0]), jnp.array([1.0e5]), jnp.array([100.0, 0.0])
    a = cp.icon_parcel_ascent(*one, 0, 0.0, 303.0, 0, config)
    np.testing.assert_allclose(a.cape, constants.g_icon * 0.01 * 100.0, rtol=1e-12)
    assert a.cape_3km == 0.0 and a.cin == 0.0 and a.lifted_index == cp.ICON_MISSING
    for cape, cin in (cp.icon_cape_cin_ml(*one, 0, config)[:2], cp.icon_cape_cin_mu(*one, 0, config),
                      cp.icon_cape_cin_mu_cosmo(*one, 0, config)):
        assert cape == 0.0 and cin == cp.ICON_MISSING
    assert all(x == cp.ICON_MISSING for x in cp.icon_si_sli_swiss(*one, one[0], one[0], 0, config))


def test_unusable_settings_raise():
    column = dry_column(jnp.ones(7))
    wind = jnp.ones(7)
    for kmoist in (-1, 7):
        for call in (lambda k: cp.icon_parcel_ascent(*column, 6, 0.0, 300.0, k), lambda k: cp.icon_cape_cin_ml(*column, k),
                     lambda k: cp.icon_cape_cin_mu(*column, k), lambda k: cp.icon_cape_cin_mu_cosmo(*column, k),
                     lambda k: cp.icon_si_sli_swiss(*column, wind, wind, k), lambda k: cp.icon_cloud_top(wind, wind, k),
                     lambda k: cp.icon_vertical_integral(Z_HALF, wind, 0.0, 1.0, True, kstart=k)):
            with pytest.raises(ValueError, match="level index"):
                call(kmoist)
    with pytest.raises(ValueError, match="hhl_ref"):
        cp.icon_snowfall_limit(*column[:1], P, column[1], Z_HALF, Z_HALF[1:])
    with pytest.raises(ValueError, match="itype_satpres"):
        cp.icon_esat_water(300.0, cp.IconCapeParcelConfig(itype_satpres=3))

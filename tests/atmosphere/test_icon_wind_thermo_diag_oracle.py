"""ICON 2026.10 wind, thermodynamic and convection diagnostics against the compiled-ICON fixtures, and against closed forms.

Fixtures, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_opt_diag_wind_thermo/RULES.md``.
The bitwise runs are subprocesses with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``, x64
and glibc ``exp`` / ``log`` / ``sin`` / ``asin`` / ``pow``.
"""
import functools
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics import icon_wind_thermo_diagnostics as wt

from legoesm import constants

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_opt_diag_wind_thermo"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
N_CASES, N_ARRAYS = 7, 2 * 7 * 22                 # seven cases with 22 outputs each, eager and under jit

_spec = importlib.util.spec_from_file_location("wind_thermo_diag_compare_port", PV / "port" / "compare_port.py")
port = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(port)


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


def test_hard_form_bitwise():
    r = _compare()
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert f"{N_CASES} cases, {N_ARRAYS} arrays, {N_ARRAYS} BITWISE, 0 differ" in r.stdout, r.stdout[-2000:]


# one changed operation -> the outputs of its case that must stop being bitwise; no other output may move.  By the data flow only
# the outputs of the changed function can; which of them its case shows was read from a run
MUTANT_WITNESS = {
    "omega_sign": "omega omega_sub",
    "omega_order": "omega omega_sub",
    "lpi_warm_tie": "lpi",
    "lpi_cold_tie": "lpi",
    "lpi_updraft_tie": "lpi lpi_env",
    "lpi_first_level": "lpi lpi_env",
    "lpi_ice_cut": "lpi lpi_env",
    "lpi_hail": "lpi lpi_env",
    "lpi_liquid_after_cut": "lpi lpi_env",
    "lpi_order": "lpi lpi_env",
    "lpi_sum_order": "lpi lpi_env",
    "lpi_fraction_tie": "lpi_env",
    "ceiling_tie": "ceiling",
    "ceiling_accumulated": "ceiling",
    "ceiling_overlap": "ceiling",
    "ceiling_first_level": "ceiling",
    "ceiling_highest": "ceiling",
    "shallow_type": "hbas_sc htop_sc",
    "uh_lift": "uh_max",
    "uh_top": "uh_max",
    "uh_downdraft": "uh_max",
    "magnitude_tie": "uh_max vorw_ctmax",
    "vorw_depth": "vorw_ctmax",
    "w_ctmax_tie": "w_ctmax",
    "w_ctmax_level": "w_ctmax",
    "updraft_tie": "wdur wup_mask",
    "updraft_whole_seconds": "wdur",
    "updraft_neighbors": "wdur",
    "sun_dark_tie": "dursun",
    "sun_flux_tie": "dursun_m dursun_r",
    "sun_width": "dursun dursun_m dursun_r",
    "sun_upward_flux": "dursun dursun_r",
    "sun_ratio_kept": "dursun_r",
    "shear_lower_tie": "wshear_u wshear_v",
    "shear_order": "wshear_u wshear_v",
    "lapse_tie": "lapserate",
    "lapse_limit": "lapserate",
    "lapse_linear": "lapserate",
    "srh_right_mover": "srh",
    "srh_sign": "srh",
    "srh_shear_order": "srh",
    "vis_rh_low_tie": "vis",
    "vis_rh_high_tie": "vis",
    "vis_power_order": "vis",
    "vis_level_950": "vis",
    "vis_undo_graupel": "vis",
    "vis_double_log": "vis",
    "vis_snow": "vis",
    "vis_levels": "vis",
    "vis_shear": "vis",
    "vis_twilight": "vis",
    "vis_coefficients": "vis",
    "inversion_edge": "inv_height low_ent_zone",
    "inversion_first_level": "inv_height low_ent_zone",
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
def test_one_site_mutant_fails(site, mutants):
    assert mutants[site] == set(MUTANT_WITNESS[site].split())


# ------------------------------------------------------------------------------------------ closed forms
NLEV = 24
Z_HALF = 500.0 * jnp.arange(NLEV, -1, -1.0)               # 12 km, layers of 500 m, ground at sea level
Z = 0.5 * (Z_HALF[:-1] + Z_HALF[1:])
ONE, ONE_HALF = jnp.ones(NLEV), jnp.ones(NLEV + 1)
TEMP = 300.0 - 6.5e-3 * Z                                  # 0 C at 4131 m, -20 C at 7208 m
PRES = 1.0e5 * jnp.exp(-Z / 8000.0)


HARD = wt.IconWindThermoDiagConfig(**wt.ICON_WIND_THERMO_DIAG_HARD_LIMIT)


@pytest.fixture(params=["default", "hard"])
def config(request):
    """The smooth default and ICON's hard form: outside the smoothing bands both are the closed form."""
    return HARD if request.param == "hard" else wt.IconWindThermoDiagConfig()


def close(x, value):
    np.testing.assert_allclose(x, value, rtol=1e-12, atol=0.0)


def test_omega_is_negative_in_an_updraft():
    close(wt.icon_omega(2.0 * ONE_HALF, 0.5 * ONE), -constants.g_icon)


def test_lightning_index_is_w_squared_where_all_water_is_charged(config):
    """Equal cloud ice, snow and graupel and as much liquid water: every factor but w**2 is 1."""
    q = 2.0e-3 * ONE
    lpi, updraft = wt.icon_lpi_column(TEMP, 4.0 * ONE_HALF, 500.0 * ONE, q, 0.0 * q, q, q, q, kstart=0, config=config)
    close(lpi, 16.0)
    assert updraft
    for w, warmer in ((-4.0, 0.0), (0.4, 0.0), (4.0, 80.0)):         # downdraft, weak updraft, no level below 0 C
        lpi, updraft = wt.icon_lpi_column(TEMP + warmer, w * ONE_HALF, 500.0 * ONE, q, 0.0 * q, q, q, q, kstart=0, config=config)
        assert lpi == 0.0 and not updraft
    np.testing.assert_array_equal(wt.icon_lpi_environment(jnp.full(3, 7.0), jnp.array([0.4, 0.5, 1.0]), config), [0.0, 7.0, 7.0])


def test_ceiling(config):
    variants = [config._replace(itune_ceiling_diag=i) for i in (1, 2)]
    cover = jnp.zeros(NLEV).at[jnp.array([3, 10, 20])].set(jnp.array([1.0, 0.8, 0.3]))
    for variant, none in zip(variants, (Z[0], 16000.0), strict=True):
        assert wt.icon_ceiling(cover, Z, 0.0, 0, variant) == Z[10]
        assert wt.icon_ceiling(0.1 * cover, Z, 0.0, 0, variant) == none
        assert wt.icon_ceiling(cover, Z, 0.0, 11, variant) == none
    # two layers of 0.4 with a clear one between them overlap at random: 1 - 0.6**2 = 0.64
    cover = jnp.zeros(NLEV).at[jnp.array([10, 12])].set(0.4)
    assert wt.icon_ceiling(cover, Z, 0.0, 0, variants[0]) == Z[0] and wt.icon_ceiling(cover, Z, 0.0, 0, variants[1]) == Z[10]


def test_shallow_convection_height():
    np.testing.assert_array_equal(
        wt.icon_shallow_convection_height(jnp.stack([Z] * 3), jnp.array([4, 4, 99]), jnp.array([2, 1, 0])), [Z[4], 0.0, 0.0])


def test_cell_tracks(config):
    w, vor = 2.0 * ONE_HALF, -0.01 * ONE
    close(wt.icon_updraft_helicity_max(Z_HALF, w, vor, 2000.0, 5000.0, 58.0, config), -60.0)
    assert wt.icon_updraft_helicity_max(Z_HALF, w, vor, 2000.0, 5000.0, 61.0, config) == 61.0
    assert wt.icon_updraft_helicity_max(Z_HALF, -w, vor, 2000.0, 5000.0, 0.0, config) == 0.0
    # ground at 1800 m: the layer 2000 to 5000 m starts at 2300 m and keeps its depth
    ramp = Z + 1800.0 - 2300.0
    close(wt.icon_updraft_helicity_max(Z_HALF + 1800.0, w, jnp.where(ramp > 0.0, 0.01, 1.0e9), 2000.0, 5000.0, 0.0, config), 60.0)
    close(wt.icon_vorticity_ctmax(Z_HALF, vor, 0.001, config), -0.01)
    assert wt.icon_vorticity_ctmax(Z_HALF, vor, 0.02, config) == 0.02
    rising = jnp.arange(NLEV + 1.0)[::-1]                    # w grows upwards: 0 at the ground, 24 at the top
    assert wt.icon_w_ctmax(Z, rising, 0.0, config) == 20.0 and wt.icon_w_ctmax(Z, rising, 30.0, config) == 30.0


def test_hard_form_close_to_a_threshold():
    """Inputs just beyond a threshold, inside the bands of the smooth default: the hard form gives the closed form, the default lies
    between the two sides."""
    helicity = functools.partial(wt.icon_updraft_helicity_max, Z_HALF, 2.0 * ONE_HALF, -0.01 * ONE, 2000.0, 5000.0, 59.0)
    close(helicity(HARD), -60.0)
    assert -60.0 < helicity() < 59.0
    for nlev, want in ((3, 0.0), (4, -6.5e-3)):                                # 1 Pa below the top level; three levels: no search
        low = slice(-nlev, None)
        rate = functools.partial(wt.icon_lapse_rate, TEMP[low], PRES[low], Z[low], PRES[-4] + 1.0, PRES[-3])
        close(rate(HARD), want)
        assert rate() == 0.0 if nlev == 3 else want < rate() < 0.0


def test_of_two_equal_maxima_icon_keeps_the_lower_one():
    zeros = (-ONE_HALF).at[jnp.array([10, 12])].set(jnp.array([0.0, -0.0]))
    assert jnp.signbit(wt.icon_w_ctmax(Z, zeros, -2.0, HARD)) and not jnp.signbit(wt.icon_w_ctmax(Z, zeros[::-1], -2.0, HARD))


def test_updraft_duration(config):
    none, calm = jnp.zeros((1, 3), bool), jnp.zeros((1, NLEV + 1))
    strong, old, others = calm.at[0, 5].set(10.0), jnp.array([40.0]), jnp.array([[0.0, 90.0, 20.0]])
    for w, was, near, want in ((strong, False, none, 112.0), (calm, True, none, 112.0), (calm, False, ~none, 112.0),
                               (calm, False, none, 0.0)):
        duration, now = wt.icon_updraft_duration(w, old, jnp.array([was]), others, near, 22.5, config)
        assert duration == want and now == (w is strong)


def test_sunshine_duration(config):
    def sun(net, diffuse, mu, config=config):
        return wt.icon_sunshine_duration(100.0, 50.0, 30.0, net, 0.1 * net, diffuse, mu, 1.0e5, 20.0, 60.0, 1361.0, 200.0, 60.0, config)
    close(jnp.stack(sun(400.0, 40.0, 0.5)), [160.0, 110.0, 100.0])             # 800 W/m2 direct, clear sky
    close(sun(400.0, 340.0, 0.5)[0], 130.0)                                    # 200 W/m2: half of the step
    close(sun(400.0, 340.0, 0.5, config._replace(tune_dursun_scaling=1.1))[0],
          100.0 + 30.0 * (1.0 + np.sin(np.pi / 3.0)))                          # 220 W/m2
    night = sun(0.0, 0.0, -0.2)
    close(jnp.stack(night), [100.0, 50.0, 100.0])                              # nothing added; ratio cut at 100 %


def test_profiles_of_constant_gradient(config):
    ground = 300.0
    wind = 3.0 + 2.0e-3 * Z
    shear = wt.icon_wind_shear(Z + ground, ground, wind, (100.0, 1000.0, 6000.0, 11750.0, 20000.0))
    close(shear, [0.0, 1.5, 11.5, 0.0, 0.0])                                   # lowest level at 250 m, top level at 11750 m
    close(wt.icon_lapse_rate(TEMP, PRES, Z, 500.0e2, 850.0e2, config), -6.5e-3)
    assert wt.icon_lapse_rate(TEMP, PRES, Z, 1.0e2, 850.0e2, config) == 0.0            # above the model top
    assert wt.icon_lapse_rate(TEMP, PRES, Z, 990.0e2, 999.0e2, config) == 0.0          # both cut to the third-lowest level
    for nlev, want in ((3, 0.0), (4, -6.5e-3)):                                # one pair of levels is searched from four levels on
        low = slice(-nlev, None)
        close(wt.icon_lapse_rate(TEMP[low], PRES[low], Z[low], 0.5 * (PRES[-4] + PRES[-3]), PRES[-3], config), want)


def test_helicity_of_a_straight_westerly_shear(config):
    """u = a z, v = 0: the storm drifts 7.5 m/s to the south of the mean wind, so the helicity is 7.5 a z_top, positive."""
    a = 4.0e-3
    srh = wt.icon_storm_relative_helicity(Z_HALF, Z, a * Z, 0.0 * Z, (1000.0, 3000.0), 6000.0, 250.0, 5750.0, 500.0, config)
    close(srh, [7.5 * a * 1000.0, 7.5 * a * 3000.0])
    mirrored = wt.icon_storm_relative_helicity(Z_HALF, Z, -a * Z, 0.0 * Z, (1000.0, 3000.0), 6000.0, 250.0, 5750.0, 500.0, config)
    close(mirrored, srh)                                                       # the coordinates turned by 180 degrees


@pytest.mark.parametrize("variant", [1, 2, 3])
def test_visibility(variant, config):
    zero = 0.0 * Z
    config = config._replace(itune_vis_diag=variant)

    def visibility(qc=zero, qi=zero, mu=0.5, qr=zero, qs=zero, **more):
        if variant == 3:
            more = dict(theta_v=300.0 * ONE, k950=NLEV - 11) | more                # layers of 50 m: the level centred at 525 m
        return wt.icon_visibility(TEMP, PRES, zero, qc, qi, qr, qs, None, ONE, 5.0 * ONE, zero, mu, config=config, **more)

    close(visibility(), {1: 88950.37269485, 2: 88950.37269485, 3: 90000.0}[variant])     # dry clear air: the humidity fit
    if variant == 3:                                                           # 10 K warmer from 525 m on: twice the 5 K allowed
        close(visibility(theta_v=300.0 * ONE + 10.0 * (jnp.arange(NLEV) <= NLEV - 11)), 45000.0)
    fog = 3.9120230674743652 / (327.8 * 0.1 + 1.0e-10) * 1000.0                # 0.1 g/m3 of ice; -log(0.02) in single precision
    night = 1.69 * 1609.0 * (fog / 1609.0) ** 0.86 if variant == 1 else fog * 1.25    # (fog / 50 m)**0.25 is less than 1.25
    close(visibility(qi=1.0e-4 * ONE), fog)
    close(visibility(qi=1.0e-4 * ONE, mu=-0.1), night)
    close(visibility(qi=1.0e-4 * ONE, mu=0.05), 0.5 * (fog + night))
    # wet snow (6 C) and rain (2.24 C**0.75); totals that hold them for the radiation: they are taken out again, not below the
    # grid-scale amount
    snow, rain = 2.0e-5 * ONE, 3.0e-5 * ONE
    falling = 6.0 * 0.02 + 2.24 * 0.03 ** 0.75 + 1.0e-10
    for grid, cloud in ((0.0, 144.7 * 0.05 ** 0.88 + 327.8 * 0.1), (3.0e-4, 144.7 * 0.3 ** 0.88 + 327.8 * 0.3)):
        got = visibility(5.0e-5 * ONE + rain, 1.0e-4 * ONE + snow, qr=rain, qs=snow, qc_grid=grid * ONE, qi_grid=grid * ONE)
        close(got, 3912.0230674743652 / (cloud + falling))


def test_inversion_height(config):
    """Potential temperature 300 K up to ``top``, 15 K warmer above, then 3 K/km: the inversion is the upper edge of the mixed
    layer.  The base starts at the lowest level and moves up with every layer searched before the inversion: ICON looks first at
    the third-lowest level."""
    top = jnp.array([[1500.0], [2500.0], [20000.0], [3500.0]])                 # none; above the 3000 m searched
    theta = jnp.where(Z < top, 300.0, 315.0 + 3.0e-3 * (Z - top))
    four = [jnp.stack([x] * 4) for x in (Z, Z_HALF, 0.0 * Z)]
    height, base = wt.icon_inversion_height(*four, theta, jnp.ones((4, NLEV)), 0, config)
    none = wt.NO_INVERSION
    np.testing.assert_array_equal(height, [1500.0, 2500.0, none, none])
    np.testing.assert_array_equal(base, [500.0, 2500.0, none, none])


def test_any_batch_shape():
    """One column without a batch axis, and (1, 2) columns, give the answer of two columns."""
    fx, _ = port.load(PV / "banked", "soundings")
    f = {k: jnp.asarray(v[:2]) for k, v in fx.items() if np.ndim(v) and len(v) == len(fx["label"]) and v.dtype.kind != "U"}
    f.update(mbas_con=f["mbas_con"] - 1, k950=f["k950"] - 1, inc_uh=f["inc_uh_max"][:, 2], inc_wdur_near=jnp.abs(f["inc_uh_max"]))
    routines = {
        "omega": (wt.icon_omega, "w rho"),
        "lpi": (lambda *a: wt.icon_lpi_column(*a, kstart=3), "temp w ddqz_z_full qc qr qi qs qg qh qgl qhl"),
        "ceiling": (lambda clc, z, zi: wt.icon_ceiling(clc, z, zi[..., -1], 3, wt.IconWindThermoDiagConfig(itune_ceiling_diag=2)),
                    "clc z_mc z_ifc"),
        "shallow": (wt.icon_shallow_convection_height, "z_mc mbas_con ktype"),
        "helicity": (lambda z, w, vor, old: wt.icon_updraft_helicity_max(z, w, vor, 2000.0, 8000.0, old), "z_ifc w vor inc_uh"),
        "vorticity": (wt.icon_vorticity_ctmax, "z_ifc vor inc_vorw_ctmax"),
        "w_ctmax": (wt.icon_w_ctmax, "z_mc w inc_w_ctmax"),
        "duration": (lambda w, old, mask, near: wt.icon_updraft_duration(w, old, mask == 1, near, near > 40.0, 20.0),
                     "w inc_wdur inc_wup_mask inc_wdur_near"),
        "sunshine": (lambda *a: wt.icon_sunshine_duration(*a[:7], a[7][..., -1], a[8], 20.0, 1361.0, 200.0, 60.0),
                     "inc_dursun inc_dursun_m inc_dursun_r swflxsfc swflx_up_sfc swflx_dn_sfc_diff cosmu0 pres twater"),
        "shear": (lambda z, zi, u: wt.icon_wind_shear(z, zi[..., -1], u, (1000.0, 6000.0)), "z_mc z_ifc u"),
        "lapse": (lambda *a: wt.icon_lapse_rate(*a, 500.0e2, 850.0e2), "temp pres z_mc"),
        "srh": (lambda *a: wt.icon_storm_relative_helicity(*a, (1000.0, 3000.0), 6000.0, 250.0, 5750.0, 500.0), "z_ifc z_mc u v"),
        "visibility": (lambda *a: wt.icon_visibility(*a[:12], theta_v=a[12], k950=a[13],
                                                     config=wt.IconWindThermoDiagConfig(itune_vis_diag=3)),
                       "temp pres tot_qv tot_qc tot_qi qr qs qg rho u v cosmu0 theta_v k950"),
    }
    for name, (fn, names) in routines.items():
        args = [f[k] for k in names.split()]
        two, one, nested = (jax.tree.leaves(fn(*a)) for a in (args, [x[1] for x in args], [x[None] for x in args]))
        for a, b, c in zip(two, one, nested, strict=True):
            assert b.shape == a.shape[1:] and c.shape == (1, *a.shape), name
            np.testing.assert_allclose(b, a[1], rtol=1e-12, err_msg=name)
            np.testing.assert_allclose(c[0], a, rtol=1e-12, err_msg=name)


def test_unusable_settings_raise():
    config, zero = wt.IconWindThermoDiagConfig, 0.0 * Z
    for kstart in (-1, NLEV):
        with pytest.raises(ValueError, match="kstart"):
            wt.icon_ceiling(ONE, Z, 0.0, kstart)
        with pytest.raises(ValueError, match="kstart"):
            wt.icon_lpi_column(TEMP, ONE_HALF, ONE, zero, zero, zero, zero, zero, kstart=kstart)
    for more in (dict(qgl=zero), dict(qhl=zero)):
        with pytest.raises(ValueError, match="qgl and qhl"):
            wt.icon_lpi_column(TEMP, ONE_HALF, ONE, zero, zero, zero, zero, zero, kstart=0, **more)
    for low, kstart in ((slice(-3, None), 0), (slice(-5, None), 2)):           # the search for an inversion needs four levels
        with pytest.raises(ValueError, match="jktop"):
            wt.icon_inversion_height(Z[None, low], Z_HALF[None, low.start - 1:], zero[None, low], TEMP[None, low], ONE[None, low], kstart)
    with pytest.raises(ValueError, match="itune_ceiling_diag"):
        wt.icon_ceiling(ONE, Z, 0.0, 0, config(itune_ceiling_diag=3))
    args = (TEMP, PRES, zero, zero, zero, zero, zero, None, ONE, zero, zero, 0.5)
    for more, message in ((dict(config=config(itune_vis_diag=0)), "itune_vis_diag"), (dict(config=config(itune_vis_diag=3)), "k950"),
                          (dict(qc_grid=zero), "qi_grid"), (dict(config=config(itype_satpres=3)), "itype_satpres")):
        with pytest.raises(ValueError, match=message):
            wt.icon_visibility(*args, **more)

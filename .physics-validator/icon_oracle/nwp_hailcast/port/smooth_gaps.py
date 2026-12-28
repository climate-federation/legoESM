"""RULE 5 gaps of the smooth default of physics/microphysics/icon_hailcast.py (votes D of RULES.md).

The port at its default widths against its own hard form, which is ICON bitwise (compare_port.py); x64, the fixed XLA flags of
tests/atmosphere/conftest.py.  Three kinds of numbers, every one above 1e-12 is stored:

* the banked driver cases: |smooth - hard| in mm per column and embryo, "column:embryo";
* the banked growth routines: per element and result, relative to the larger of the two values (water fraction, regime and the
  temperature [K] of the stone: absolute); calls of BREAKUP that ICON does not make (no water to shed, more than 100 % of water) are left out, and where ICON
  has NaN the smooth value is stored under "values_where_icon_has_nan";
* SWITCHES, SYNTHETIC points, not ICON output: one function of one number per switch, on a window that holds its whole band, and PARTIAL,
  the same on a part of a band next to the places where ICON has NaN; the largest |smooth - hard| on the window, where ICON has a number.
  tests/atmosphere/test_icon_hailcast_smooth.py takes the same functions for the C1 and gradient tests.

    python smooth_gaps.py BANK/fixtures GAPS_JSON
"""
import argparse
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("nwp_hailcast_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
hc = cp.hc

DEFAULT, HARD = hc.IconHailcastConfig(), cp.HARD
ROUNDING = 1.0e-12
ABSOLUTE = ("TS", "FW", "ITYPE")
N_WINDOW = 401                          # points per window
N_STEPS = 700                           # passes of the time loop: enough for the bank (longest flight 669 steps), half the run time


def bank(fixtures, case):
    with np.load(Path(fixtures) / f"{case}.npz") as z:
        return {k[3:]: z[k] for k in z.files if k.startswith("in_")}


# ------------------------------------------------------------------ one function of one number per switch; all take arrays of it
AIR = dict(tc=258.0, p=5.0e4, densa=0.67)


def fall_speed(best, config):
    """TERMINL as a function of the Best number"""
    per_d3 = 8.0 * 600.0 * hc._GRAV * AIR["densa"] / (6.0 * viscosity(AIR["tc"]) ** 2)
    return hc.terminal_velocity(AIR["densa"], 600.0, (best / per_d3) ** (1.0 / 3.0), AIR["tc"], config)


def viscosity(tc):
    return hc._ANU0 * (hc._T0 + hc._T_SUTH) / (tc + hc._T_SUTH) * (tc / hc._T0) ** hc._P_SUTH


def ventilation(re, config):
    return hc._ventilation(hc._switches(config), re, hc._SC3 * re**0.5)


def impact(config, re=100.0, ns=1.0):
    return hc._impact_velocity(hc._switches(config), re, ns, 1.0)


def rime(config, xw=1.0e-3, ts=263.0, re=0.6, d=0.01, vt=15.0):
    return hc._rime_density(hc._switches(config), xw, vt, 1.65e-4, d, re, ts)


def growth(config, **change):
    """MASSAGR for a stone of 1 cm in a cloud"""
    a = {**dict(d=0.01, ts=263.0, dense=600.0, fw=0.0, vt=15.0, xw=2.0e-3, xi=5.0e-4, dt=5.0, wet=0.0, delrw=5.0e-4), **AIR, **change}
    return hc.mass_growth(**a, config=config)


def heat(config, **change):
    """HEATBUD for the same stone, dry at 263 K or wet with 10 % of water"""
    a = {**dict(ts=263.0, ts1=263.0, ts2=263.0, fw=0.0, tc=258.0, delrw=5.0e-4, d=0.01, gm1=3.0e-4, gm=3.1e-4, dgm=1.0e-5, dgmw=1.0e-5, dgmi=0.0,
                di=3.0e-5, re=0.6, ae=1.0, dt=5.0, wet=0.0), **change}
    return hc.heat_budget(**a, config=config)


WET = dict(wet=1.0, ts=hc._T0, ts1=hc._T0, ts2=hc._T0, fw=0.1)


def shed(fw, config):
    """BREAKUP as the time loop uses it: a stone of 1 g keeps its water up to 0.2 g; diameter in mm"""
    d = 1.0e3 * hc.shed_water(600.0, 1.0e-3, fw, config=config)[0]
    kept = 1.0e3 * (6.0 * 1.0e-3 / (hc._PI * 600.0)) ** hc._THIRD_8
    return jnp.where(fw * 1.0e-3 > hc._WATER_ON_SURFACE, d, kept) if config == HARD else d


def melt(config, d=0.01, tlayer=285.0, player=9.0e4, rlayer=8.0e-3, ldepth=2000.0, vt=15.0):
    return hc.melt_below_cloud(d, tlayer, player, rlayer, ldepth, vt, config)


def column(config, pick, **change):
    """Six levels with a cloud on levels 1 to 3, ``change``: argument to (level, numbers), the swept one first; ``pick`` takes one number per column"""
    z = jnp.array([9000.0, 7500.0, 6000.0, 4500.0, 3000.0, 1500.0, 0.0])
    a = dict(temp=jnp.array([230.0, 238.0, 250.0, 262.0, 275.0, 285.0]), pres=jnp.array([3.4e4, 4.2e4, 5.1e4, 6.2e4, 7.5e4, 9.2e4]),
             qv=jnp.array([1.0e-4, 5.0e-4, 1.5e-3, 5.0e-3, 5.5e-3, 9.0e-3]), qc=jnp.array([0.0, 1.0e-4, 2.0e-4, 3.0e-4, 0.0, 0.0]))
    x = next(iter(change.values()))[1]
    a = {**{k: jnp.broadcast_to(v, (x.size, v.size)) for k, v in a.items()}, "w": jnp.zeros((x.size, 7)), "z_ifc": jnp.broadcast_to(z, (x.size, 7))}
    for k, (level, new) in change.items():
        a[k] = a[k].at[:, level].set(new)
    none = jnp.zeros((x.size, 6))
    return pick(hc._column(**a, qi=none, qs=none, rho=a["pres"] / (hc._RD * a["temp"]), updraught_time=jnp.full((x.size, 1), 1800.0), config=config))


BANK, STORM = HERE.parent / "banked" / "fixtures", 3


def storm_columns(n):
    """Column 3 of the banked case levels65, ``n`` times"""
    return {k: jnp.broadcast_to(v[STORM], (n, *v[STORM].shape)) for k, v in cp.arguments(bank(BANK, "levels65")).items()}


def storm(config, **change):
    """The first embryo of the banked column, in mm, with another updraught time, terrain or stored diameter"""
    (k, x), = change.items()
    a = storm_columns(x.size)
    a[k] = jnp.broadcast_to(x[:, None], a[k].shape) if k == "dhail" else x
    return hc.icon_hailcast(**a, config=config)[:, 0]


def landed(fw, config):
    """_landing for a stone of 3 cm of the banked column that falls the last kilometre, in mm"""
    a = storm_columns(fw.size)
    del a["dhail"]
    topography = a.pop("topography")
    c = hc._column(**{**a, "updraught_time": a["updraught_time"][:, None]}, config=config)
    s, one = hc._start(c, topography[:, None], jnp.array([[True]])), jnp.ones((fw.size, 5))
    s = s._replace(d=0.03 * one, gm=hc._PI / 6.0 * 900.0 * 0.03**3 * one, dense=900.0 * one, fw=fw[:, None] * one, vt=25.0 * one, z=1000.0 * one)
    return 1.0e3 * hc._landing(c, s, config)[:, 0]


def rising(above, config):
    """Weight with which an embryo of the banked column ends in its first step, if it starts ``above`` metres above the cloud base and rises"""
    a = storm_columns(above.size)
    del a["dhail"]
    topography = a.pop("topography")
    c = hc._column(**{**a, "updraught_time": a["updraught_time"][:, None], "w": jnp.full_like(a["w"], 40.0)}, config=config)
    s = hc._start(c, topography[:, None], jnp.array([[True]]), regime=float)
    return hc._step(c, s._replace(z=c.base_height + above[:, None] * jnp.ones((1, 5))), config)[1]["ends"][:, 0] + 0.0


# switch -> (function of (array x, config), left and right end of the window)
SWITCHES = {
    "terminl_best_550": (fall_speed, 530.0, 560.0),
    "terminl_best_1800": (fall_speed, 1740.0, 1830.0),
    "terminl_best_3.45e8": (fall_speed, 3.35e8, 3.5e8),
    "ventilation_6000": (ventilation, 5800.0, 6100.0),
    "ventilation_20000": (ventilation, 1.94e4, 2.02e4),
    "impact_stokes_0.4": (lambda x, c: impact(c, re=10.0, ns=x), 0.38, 0.41),
    "impact_stokes_0.1": (lambda x, c: impact(c, ns=x), 0.095, 0.102),
    "impact_stokes_10": (lambda x, c: impact(c, ns=x), 9.8, 10.4),
    "impact_reynolds_20": (lambda x, c: impact(c, re=x), 19.8, 20.8),
    "impact_reynolds_65": (lambda x, c: impact(c, re=x), 64.0, 67.0),
    "impact_reynolds_200": (lambda x, c: impact(c, re=x), 198.0, 206.0),
    "rime_density_100": (lambda x, c: rime(c, xw=x, ts=243.0), 4.0e-5, 1.0e-4),
    "rime_density_900": (lambda x, c: rime(c, ts=x), 266.5, 268.1),
    "rime_near_melting": (lambda x, c: rime(c, vt=1.0e-6, d=2.7e-9, ts=x), hc._T0 - 1.2e-6, hc._T0 - 0.8e-6),
    "ice_sticks_warm_air": (lambda x, c: 1.0e6 * growth(c, tc=x).dgmi, 273.0, 273.2),
    "ice_sticks_cold_air": (lambda x, c: 1.0e6 * growth(c, tc=x).dgmi, 233.0, 233.2),
    "vapour_gained": (lambda x, c: 1.0e6 * growth(c, delrw=x).dgmv, -1.0e-5, 5.0e-5),
    "soaking": (lambda x, c: growth(c, dense=x, wet=1.0).dense, 840.0, 899.0),
    "water_collected": (lambda x, c: growth(c, xw=x).dense, -5.0e-10, 1.5e-9),
    "ice_collected": (lambda x, c: growth(c, xi=x, xw=0.0).dense, -5.0e-10, 1.5e-9),
    "dry_stone_at_melting_point": (lambda x, c: heat(c, dgmw=x, ts=272.0, ts1=272.0, ts2=272.0)[0], 6.0e-6, 1.0e-5),
    "dry_turns_wet": (lambda x, c: heat(c, dgmw=x, ts=272.0, ts1=272.0, ts2=272.0)[2] + 0.0, 6.0e-6, 1.0e-5),
    "wet_stone_warm_air": (lambda x, c: 1.0e3 * heat(c, tc=x, dgmw=1.0e-5, **WET)[1], 272.9, 273.2),
    "wet_turns_dry": (lambda x, c: heat(c, dgmw=0.0, tc=248.0, **{**WET, "fw": x})[2] + 0.0, 0.015, 0.022),
    "water_fraction_0": (lambda x, c: heat(c, dgmw=0.0, tc=248.0, **{**WET, "fw": x})[1], 0.015, 0.022),
    "water_fraction_1": (lambda x, c: heat(c, tc=300.0, dgmw=0.0, **{**WET, "fw": x})[1], 0.975, 1.0),
    "first_water": (lambda x, c: 1.0e3 * heat(c, tc=x, dgmw=1.1e-6, dgm=0.0, delrw=0.0, **{**WET, "fw": 0.0})[1], 268.515, 268.54),
    "shedding": (shed, 0.195, 0.21),
    "wet_bulb_loop_exit": (lambda x, c: 1.0e3 * melt(c, tlayer=x, rlayer=1.0e-5), 281.4, 281.7),
    "wet_bulb_change_1e-4": (lambda x, c: 1.0e3 * melt(c, rlayer=x), 0.01089819098, 0.01089824098),       # ICON's jump is 1e-8 mm
    "melting_starts": (lambda x, c: 1.0e3 * melt(c, tlayer=x, rlayer=4.0e-3), 272.0, 279.0),
    "melted_away": (lambda x, c: 1.0e3 * melt(c, ldepth=x, tlayer=295.0, rlayer=1.4e-2), 2.0e3, 2.0e4),
    "cloud_base": (lambda x, c: column(c, lambda c: c.base_height[:, 0], qc=(4, x)), -2.0e-10, 1.3e-9),
    "cloudy_above_the_base": (lambda x, c: 1.0e9 * column(c, lambda c: c.water[:, 2], qc=(2, x), temp=(2, 290.0)), -2.0e-10, 1.3e-9),
    "humid_cloud_base": (lambda x, c: 1.0e3 * column(c, lambda c: c.water[:, 2], qv=(3, x)), 1.0e-3, 2.2e-3),
    "water_only": (lambda x, c: 1.0e3 * column(c, lambda c: c.water[:, 1], temp=(1, x)), 242.0, 242.4),
    "ice_only": (lambda x, c: 1.0e3 * column(c, lambda c: c.water[:, 3], temp=(3, x)), 235.1, 235.3),
    "adiabatic_water_left": (lambda x, c: 1.0e3 * column(c, lambda c: c.water[:, 1], temp=(1, x)), 236.0, 245.0),
    "embryo_in_the_updraught": (lambda x, c: storm(c, updraught_time=x), 1803.0, 1807.0),
    "end_at_the_cloud_base": (lambda x, c: storm(c, topography=x), 0.0, 150.0),
    "rising_through_the_cloud_base": (rising, -250.0, 50.0),
    "threshold_900_s": (lambda x, c: storm(c, updraught_time=x), 898.0, 907.0),
    "cap_2000_s": (lambda x, c: storm(c, updraught_time=x), 1970.0, 2030.0),
    "stored_diameter": (lambda x, c: storm(c, dhail=x), 14.8, 15.5),
    "discarded_above_254_mm": (lambda x, c: hc._larger(hc._switches(c), x, 0.0, True), 0.25, 0.27),
    "drop_at_the_ground": (landed, 0.998, 0.9995),
}


def rime_below_zero(ts, config, vt=15.0, d=0.01):
    """Density of new ice where the fit of the impact velocity is negative"""
    return rime(config, xw=jnp.full_like(ts, 9.0e-6), vt=vt, d=d, re=30.0, ts=ts)


# windows on a part of a band, where ICON is 900 kg/m3 or NaN: the default differs from it at the ends too
PARTIAL = {
    "rime_undefined_slow_stone": (rime_below_zero, 272.955 - 2.0e-4, 272.955 + 6.0e-4),
    "rime_undefined_fast_stone": (lambda x, c: rime_below_zero(x, c, vt=600.0, d=0.4), hc._T0 - 5.0 - 1.0e-5, hc._T0 - 5.0 + 2.0e-4),
    "warm_fit_argument": (lambda x, c: rime_below_zero(jnp.full_like(x, hc._T0 - 4.99999), c, vt=x, d=x / 1500.0), 690.0, 715.0),
}
FLIGHTS = ("embryo_in_the_updraught", "end_at_the_cloud_base", "threshold_900_s", "cap_2000_s", "stored_diameter")       # slow


def window(name):
    return np.linspace(*(SWITCHES | PARTIAL)[name][1:], N_WINDOW // 4 + 1 if name in FLIGHTS else N_WINDOW)


def values(name, config):
    return np.asarray(jax.jit((SWITCHES | PARTIAL)[name][0], static_argnums=1)(jnp.asarray(window(name)), config))


def driver_gaps(fixtures, case):
    a = cp.arguments(bank(fixtures, case))
    hard, soft = (np.asarray(jax.jit(lambda a, c=c: hc.icon_hailcast(**a, config=c))(a)) for c in (HARD, DEFAULT))
    assert np.isfinite(soft).all() and np.isfinite(hard).all(), case
    return {f"{c}:{h}": float(abs(soft[c, h] - hard[c, h])) for c, h in np.ndindex(hard.shape)}, hard


def routine_gaps(fixtures, name):
    a, gaps = bank(fixtures, name), {}
    hard, soft = ({k: np.asarray(v, float) for k, v in cp.growth(name, a, c).items()} for c in (HARD, DEFAULT))
    called = (a["FW"] * a["GM"] > a["CRIT"]) & (a["FW"] <= 1.0) if name == "breakup" else np.ones(len(next(iter(a.values()))), bool)
    for k in hard:
        assert np.isfinite(soft[k]).all(), (name, k)
        for i in np.flatnonzero(called & ~np.isnan(hard[k])):
            gap = abs(soft[k][i] - hard[k][i])
            gaps[f"{k}:{i}"] = float(gap if k in ABSOLUTE or gap == 0.0 else gap / max(abs(hard[k][i]), abs(soft[k][i])))
    return gaps, {f"{name}:{k}:{i}": float(soft[k][i]) for k in hard for i in np.flatnonzero(called & np.isnan(hard[k]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixtures", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    hc._N_STEPS = N_STEPS
    out = {}
    for case in cp.DRIVER:
        out[case], hard = driver_gaps(a.fixtures, case)
        g = np.array(list(out[case].values()))
        print(f"RESULT {case}: {int((g > ROUNDING).sum())} of {g.size} embryos with a gap, median {np.median(g):.2e} mm, 90 % {np.percentile(g, 90):.2e}, largest "
              f"{g.max():.2e} at {max(out[case], key=out[case].get)}; ICON mean {hard.mean():.2f} mm")
    out["values_where_icon_has_nan"] = {}
    for name in cp.OR.KERNELS:
        out[name], values_there = routine_gaps(a.fixtures, name)
        out["values_where_icon_has_nan"].update(values_there)
        for k in dict.fromkeys(i.split(":")[0] for i in out[name]):
            g = {i: v for i, v in out[name].items() if i.split(":")[0] == k and v > ROUNDING}
            if g:
                print(f"RESULT {name}/{k}: {len(g)} elements with a gap, largest {max(g.values()):.2e} at {max(g, key=g.get)}")
    out["switches"] = {}
    for name in SWITCHES | PARTIAL:
        hard, soft = (values(name, c) for c in (HARD, DEFAULT))
        known = ~np.isnan(hard)
        assert np.isfinite(soft).all() and known.any() and (known.all() or name in PARTIAL), name
        out["switches"][name] = float(np.abs(soft - hard)[known].max())
        print(f"RESULT switch {name}: largest gap {out['switches'][name]:.3e}, ICON {hard[known].min():.4g} to {hard[known].max():.4g}")
    a.out.write_text(json.dumps({c: {k: v for k, v in g.items() if v > ROUNDING} for c, g in out.items()}, indent=0, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

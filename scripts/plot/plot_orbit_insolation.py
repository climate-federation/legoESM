"""Daily-mean TOA insolation (latitude x day) for idealized and paleo orbits.

Every orbit goes through the run's resolver (``legoesm.driver.orbit``) and the
model's own ``daily_mean_insolation``, so the maps show what a run would see.
PMIP4 calendar: vernal equinox fixed at 21 March, fixed-day months.

usage (compute node): python plot_orbit_insolation.py <out_dir>
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.solar import daily_mean_insolation
from legoesm.core.time_utils import NOLEAP_MONTH_STARTS
from legoesm.diagnostics.monthly_means import MonthlyAccumulator
from legoesm.driver.orbit import experiment_orbit
from legoesm.driver.run_config_yaml import read_yaml_with_includes

jax.config.update("jax_enable_x64", True)

OBLIQUITIES = (0.0, 23.44, 60.0, 90.0)
JJA_DAYS = (152.0, 243.0)  # fixed-day 1 Jun - 31 Aug, noleap

PRESET_DIR = Path(__file__).resolve().parents[2] / "config" / "paleo"
# First day of each fixed-day (modern, noleap) month, and of the next January.
MONTH_START = 1 + np.array(NOLEAP_MONTH_STARTS)

# --- Berger (1978) daily insolation at the solar longitudes 0, 90, 180, 270 deg ---
# (the mid-month March, June, September, December columns of BEIN1.DAT,
# https://www.ncei.noaa.gov/pub/data/paleo/climate_forcing/orbital_variations/insolation/)
# at 90N, 80N ... 90S [cal cm-2 day-1], 0 / 6 / 21 thousand years before 1950,
# for a solar constant of 1.95 cal cm-2 min-1; its readme: W m-2 = 0.4843 x.
B78_LAT = np.arange(90.0, -91.0, -10.0)
B78_S0 = 1.95 * 1440.0
B78_TO_W_M2 = 0.4843
B78_ORBIT_0KA = dict(orbit_eccentricity=0.016724, orbit_obliquity_deg=23.446,
                     orbit_long_perihelion_deg=282.04)
B78_LONGITUDE = {"Mar": 0.0, "Jun": 90.0, "Sep": 180.0, "Dec": 270.0}
B78_TABLE = {
    "Mar": {0: (0, 156, 308, 450, 579, 690, 780, 846, 887, 901,
                887, 846, 780, 690, 579, 450, 308, 156, 0),
            6: (0, 150, 295, 431, 554, 660, 746, 809, 848, 861,
                848, 809, 746, 660, 554, 431, 295, 150, 0),
            21: (0, 158, 311, 454, 584, 696, 787, 854, 895, 909,
                 895, 854, 787, 696, 584, 454, 311, 158, 0)},
    "Jun": {0: (1082, 1065, 1016, 984, 994, 996, 980, 940, 878, 794,
                690, 570, 439, 301, 166, 47, 0, 0, 0),
            6: (1147, 1130, 1078, 1035, 1040, 1038, 1017, 973, 906, 816,
                706, 581, 444, 301, 162, 42, 0, 0, 0),
            21: (1058, 1042, 994, 969, 983, 988, 974, 937, 877, 795,
                 694, 575, 445, 308, 173, 52, 0, 0, 0)},
    "Sep": {0: (0, 154, 304, 444, 571, 680, 769, 835, 875, 888,
                875, 835, 769, 680, 571, 444, 304, 154, 0),
            6: (0, 161, 317, 464, 597, 711, 804, 872, 914, 928,
                914, 872, 804, 711, 597, 464, 317, 161, 0),
            21: (0, 153, 301, 440, 566, 674, 763, 827, 867, 880,
                 867, 827, 763, 674, 566, 440, 301, 153, 0)},
    "Dec": {0: (0, 0, 0, 50, 177, 322, 468, 609, 737, 848,
                937, 1004, 1046, 1064, 1062, 1050, 1085, 1137, 1155),
            6: (0, 0, 0, 42, 162, 301, 444, 581, 707, 817,
                907, 974, 1018, 1039, 1042, 1036, 1079, 1131, 1148),
            21: (0, 0, 0, 56, 185, 330, 477, 617, 743, 852,
                 940, 1004, 1044, 1059, 1054, 1038, 1066, 1117, 1134)},
}


def orbit_of(**kw):
    cfg = dict(orbital_insolation=True, orbit_year=None, orbit_eccentricity=None,
               orbit_obliquity_deg=None, orbit_long_perihelion_deg=None)
    cfg.update(kw)
    return experiment_orbit(SimpleNamespace(**cfg))


def insolation_map(orbit, lat_deg, days, s0=constants.S_0):
    lat = jnp.deg2rad(jnp.asarray(lat_deg))
    return np.asarray(jax.vmap(
        lambda d: daily_mean_insolation(lat, d, s0, orbit=orbit))(jnp.asarray(days)))


def preset(name):
    """``(orbit, solar constant)`` of a config/paleo forcing preset."""
    rows = read_yaml_with_includes(PRESET_DIR / f"{name}.yaml")
    return (orbit_of(**{k: v for k, v in rows.items() if k.startswith("orbit_")}),
            rows["solar_s0"])


def monthly_insolation(orbit, lat_deg, s0):
    """``(12, lat)`` means over the months of the model's own monthly output."""
    days = np.arange(1.5, 366.0)
    month = np.array([MonthlyAccumulator.day_to_month(d) for d in days])
    q = insolation_map(orbit, lat_deg, days, s0)
    return np.stack([q[month == m].mean(axis=0) for m in range(1, 13)])


def day_at_solar_longitude(lon_deg, orbit):
    """Calendar day the sun reaches a longitude (0 = vernal equinox = day 80.5,
    365-day year): Kepler's equation read forwards, so exact, no inversion."""
    e = orbit.eccentricity

    def mean_anomaly(lon):
        half = 0.5 * np.deg2rad(lon - orbit.long_perihelion_deg)
        ecc_anom = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(half),
                                    np.sqrt(1.0 + e) * np.cos(half))
        return ecc_anom - e * np.sin(ecc_anom)

    turn = (mean_anomaly(np.asarray(lon_deg, dtype=float)) - mean_anomaly(0.0)) / (2.0 * np.pi)
    return 80.5 + 365.0 * (turn % 1.0)


def paleo_presets_figure(out: Path, sha: str) -> None:
    """6 ka and 21 ka minus the pre-industrial preset: monthly maps, and the
    solstice/equinox change against Berger's (1978) published table."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    blue_red = LinearSegmentedColormap.from_list("okabe_ito", ["#0072B2", "#F2F2F2", "#D55E00"])
    line = {"Mar": ("#56B4E9", "D"), "Jun": ("#D55E00", "o"),
            "Sep": ("#E69F00", "s"), "Dec": ("#0072B2", "^")}
    lat = np.linspace(-90.0, 90.0, 181)
    month = np.arange(1, 13)
    orbit_pi, s0 = preset("pi_1850")
    q_pi = monthly_insolation(orbit_pi, lat, s0)
    orbit_0 = orbit_of(**B78_ORBIT_0KA)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), constrained_layout=True)
    panels = (("mid_holocene_6ka", 6, np.arange(-45, 46, 5), np.arange(-40, 41, 10)),
              ("lgm_21ka", 21, np.arange(-15, 16, 1), (-12, -9, -6, -4, -2, -1, 0, 1, 2, 3, 4)))
    for col, (name, ka, shades, lines) in enumerate(panels):
        orbit, _ = preset(name)
        dq = monthly_insolation(orbit, lat, s0) - q_pi
        ax = axes[0, col]
        pc = ax.contourf(month, lat, dq.T, levels=shades, cmap=blue_red, extend="both")
        cs = ax.contour(month, lat, dq.T, levels=lines, colors="#444444", linewidths=0.6)
        ax.clabel(cs, fontsize=7, fmt="%g")
        fig.colorbar(pc, ax=ax, label="insolation change [W m$^{-2}$]")
        ax.set(xticks=month, yticks=np.arange(-90, 91, 30), xlabel="month (fixed-day calendar, equinox 21 March noon)",
               ylabel="latitude [deg N]")
        ax.set_title(f"{ka} ka minus 1850, monthly mean ({name})", pad=40)
        if ka == 6:
            band = (lat >= 40) & (lat <= 50)
            stated = (f"Jul-Aug, 40-50N: published \u201cabout 25\u201d, here {dq[6:8, band].mean():.0f} "
                      f"(July {dq[6, band].mean():.0f})")
        else:
            north, south = -dq[5:8, lat >= 60].min(), -dq[[11, 0, 1]][:, lat <= -60].min()
            stated = (f"summer, high latitudes: published \u201cdecrease over 10\u201d, "
                      f"here {north:.0f} north, {south:.0f} south  [W m$^{{-2}}$]\n"
                      f"40N, Oct-Apr: published \u201cincrease reaching 3\u201d, here "
                      f"{dq[[9, 10, 11, 0, 1, 2, 3], np.argmin(abs(lat - 40))].max():.0f}")
        ax.text(0.5, 1.015, stated + "  [W m$^{-2}$]", transform=ax.transAxes, fontsize=9,
                ha="center", va="bottom")

        ax = axes[1, col]
        for season, (colour, marker) in line.items():
            lam = B78_LONGITUDE[season]
            q = [insolation_map(o, lat, [day_at_solar_longitude(lam, o)], B78_S0)[0]
                 for o in (orbit, orbit_0)]
            table = np.subtract(B78_TABLE[season][ka], B78_TABLE[season][0])
            ax.plot(lat, (q[0] - q[1]) * B78_TO_W_M2, color=colour, lw=2, label=f"{season}: model")
            ax.plot(B78_LAT, table * B78_TO_W_M2, marker, color=colour, ms=6, mec="white", mew=0.8,
                    label=f"{season}: Berger (1978)")
        ax.axhline(0.0, color="#888888", lw=0.8)
        ax.set(xticks=np.arange(-90, 91, 30), ylabel="insolation change [W m$^{-2}$]",
               xlabel="latitude [deg N]  (table values are rounded to 0.5 W m$^{-2}$)",
               title=f"{ka} ka minus 1950 at the equinoxes and solstices")
        ax.legend(fontsize=7.5, ncol=2, frameon=False)
    fig.suptitle(f"PMIP4 orbit presets: top-of-atmosphere insolation (legoESM {sha}, S$_0$ = {s0} W m$^{{-2}}$, "
                 "365 daily means)")
    fig.savefig(out / "insolation_paleo_presets.png", dpi=120)
    plt.close(fig)


def main(out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lat = np.linspace(-90.0, 90.0, 181)
    days = np.arange(1.0, 366.0)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    jja = (days >= JJA_DAYS[0]) & (days <= JJA_DAYS[1])
    i65 = int(np.argmin(abs(lat - 65.0)))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True)
    for ax, obl in zip(axes, OBLIQUITIES):
        q = insolation_map(orbit_of(orbit_obliquity_deg=obl), lat, days)
        pc = ax.pcolormesh(days, lat, q.T, vmin=0, vmax=1400, cmap="magma",
                           shading="auto")
        ax.set_title(f"obliquity {obl:g} deg (present e, perihelion)")
        ax.set_xlabel("day of year")
        print(f"obliquity {obl:5.2f}: max {q.max():7.1f} W/m2 at lat "
              f"{lat[np.unravel_index(q.argmax(), q.shape)[1]]:+.0f}, "
              f"global-annual mean {np.mean(q * np.cos(np.deg2rad(lat))) / np.mean(np.cos(np.deg2rad(lat))):.2f}")
    axes[0].set_ylabel("latitude")
    fig.colorbar(pc, ax=axes, label="daily-mean TOA insolation [W/m2]")
    fig.suptitle(f"Insolation vs obliquity (legoESM {sha})")
    fig.savefig(out / "insolation_obliquity.png", dpi=110)

    q6 = insolation_map(orbit_of(orbit_year=-4050), lat, days)
    q0 = insolation_map(orbit_of(orbit_year=1850), lat, days)
    dq = q6 - q0
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lim = float(np.abs(dq).max())
    pc = ax.pcolormesh(days, lat, dq.T, vmin=-lim, vmax=lim, cmap="RdBu_r",
                       shading="auto")
    ax.contour(days, lat, dq.T, levels=np.arange(-60, 61, 10), colors="k",
               linewidths=0.4)
    fig.colorbar(pc, label="6 ka minus 1850 [W/m2]")
    ax.set_xlabel("day of year (fixed-day calendar, equinox 21 Mar)")
    ax.set_ylabel("latitude")
    ax.set_title(f"Mid-Holocene minus pre-industrial insolation (legoESM {sha})")
    fig.savefig(out / "insolation_6ka_minus_1850.png", dpi=110)
    print(f"6ka orbit {orbit_of(orbit_year=-4050)}")
    print(f"1850 orbit {orbit_of(orbit_year=1850)}")
    print(f"6ka-1850 JJA mean at 65N: {dq[jja, i65].mean():+.1f} W/m2; "
          f"max {dq.max():+.1f}, min {dq.min():+.1f}")
    paleo_presets_figure(out, sha)


if __name__ == "__main__":
    main(sys.argv[1])

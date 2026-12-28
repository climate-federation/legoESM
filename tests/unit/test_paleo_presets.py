"""config/paleo: the PMIP4-CMIP6 orbit, trace gases and solar constant.

Published numbers used here:
- PMIP4 protocol tables: Otto-Bliesner et al. (2017), GMD 10, 3979 (6 ka and the
  1850 control); Kageyama et al. (2017), GMD 10, 4035 (21 ka).
- Berger (1978) daily insolation by latitude at the equinoxes and solstices
  (table in scripts/plot/plot_orbit_insolation.py).
- Bartlein & Shafer (2019), GMD 12, 3889, Sect. 2: the calendar effect at 6 ka.
"""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.core.solar import solar_declination
from legoesm.core.time_utils import day_to_calendar, day_to_date
from legoesm.driver.orbit import experiment_orbit, orbit_from_year
from legoesm.driver.run_config_yaml import load_yaml_config, read_yaml_with_includes

REPO = Path(__file__).resolve().parents[2]
PALEO = REPO / "config" / "paleo"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


amip = _load("_run_amip_paleo", "scripts/run/run_amip.py")
coupled = _load("_run_coupled_paleo", "scripts/run/run_coupled.py")
ins = _load("_plot_orbit_paleo", "scripts/plot/plot_orbit_insolation.py")

YEAR_AD = {"pi_1850": 1850, "mid_holocene_6ka": 1950 - 6000, "lgm_21ka": 1950 - 21000}
# As printed in Table 1 of the two protocol papers: eccentricity, obliquity [deg],
# perihelion - 180 [deg], CO2 [ppm], CH4 [ppb], N2O [ppb].
PRINTED = {"pi_1850": (0.016764, 23.459, 100.33, 284.3, 808.2, 273.0),
           "mid_holocene_6ka": (0.018682, 24.105, 0.87, 264.4, 597, 262),
           "lgm_21ka": (0.018994, 22.949, 114.42, 190, 375, 200)}
PALEO_NAMES = ("mid_holocene_6ka", "lgm_21ka")
AMIP_DECKS = ("amip/amip_production.yaml", "amip/amip_production_latlon48.yaml")
COUPLED_DECKS = ("cmip/cmip_ocean_slab.yaml", "cmip/cmip_ocean_3D.yaml")
# Machine paths the launchers pass; nothing here opens them.
PATHS = [f for k in ("ozone", "solar", "ghg", "aerosol", "aerosol-ccn")
         for f in (f"--{k}-file", f"{k}.nc")]


def _atm_config(tmp_path, base, preset=None):
    """The atmosphere's resolved configuration of ``base`` + ``preset``, through
    the run script's own parser and builder."""
    names = [REPO / "config" / base] + ([PALEO / f"{preset}.yaml"] if preset else [])
    deck = tmp_path / f"{preset}.yaml"
    deck.write_text(f"include: [{', '.join(map(str, names))}]\n")
    if base in COUPLED_DECKS:
        woa = ["--woa-t-path", "t.nc", "--woa-s-path", "s.nc"]
        return coupled.main(["--config", str(deck), *PATHS, *woa, "--output", str(tmp_path)],
                            build_only=True).atm_config
    parser = amip.build_arg_parser()
    parser.set_defaults(**load_yaml_config(deck, parser))
    return amip.build_config_from_args(parser.parse_args(PATHS))


def _area_mean(q_lat, lat_deg):
    w = np.cos(np.deg2rad(lat_deg))
    return (q_lat * w).sum(axis=-1) / w.sum()


# --- the presets as configuration ----------------------------------------------

@pytest.mark.parametrize("name", YEAR_AD)
def test_presets_hold_the_printed_numbers(name):
    rows = read_yaml_with_includes(PALEO / f"{name}.yaml")
    assert (rows["orbit_eccentricity"], rows["orbit_obliquity_deg"],
            round(rows["orbit_long_perihelion_deg"] - 180.0, 2),
            rows["co2_ppmv"], rows["ch4_ppbv"], rows["n2o_ppbv"]) == PRINTED[name]
    assert rows["solar_s0"] == 1360.747        # total solar irradiance of piControl
    # 6 ka: "Other GHGs: 0"; 1850 and 21 ka: CFCs 0, CCl4 and CF4 of 1850
    assert [rows[f"{gas}_pptv"] for gas in ("cfc11", "cfc12", "hcfc22", "ccl4", "cf4")] == (
        [0.0] * 5 if name == "mid_holocene_6ka" else [0.0, 0.0, 0.0, 0.02500043, 34.04999924])


@pytest.mark.parametrize("name", YEAR_AD)
def test_published_elements_are_the_berger_1978_orbit(name):
    """Every element is the orbit code's own Berger (1978) solution of that date
    rounded to the digits the protocol prints."""
    orbit, _ = ins.preset(name)
    berger = orbit_from_year(YEAR_AD[name])
    assert orbit.eccentricity == round(berger.eccentricity, 6)
    assert orbit.obliquity_deg == round(berger.obliquity_deg, 3)
    assert orbit.long_perihelion_deg == round(berger.long_perihelion_deg, 2)


def test_presets_change_only_what_the_protocol_changes():
    pi = read_yaml_with_includes(PALEO / "pi_1850.yaml")
    changed = {}
    for name in PALEO_NAMES:
        rows = read_yaml_with_includes(PALEO / f"{name}.yaml")
        assert rows.keys() == pi.keys()
        changed[name] = {k for k in pi if rows[k] != pi[k]}
    orbit_and_gases = {"orbit_eccentricity", "orbit_obliquity_deg",
                       "orbit_long_perihelion_deg", "co2_ppmv", "ch4_ppbv", "n2o_ppbv"}
    assert changed["lgm_21ka"] == orbit_and_gases
    assert changed["mid_holocene_6ka"] == orbit_and_gases | {"ccl4_pptv", "cf4_pptv"}


@pytest.mark.parametrize("base", AMIP_DECKS + COUPLED_DECKS)
@pytest.mark.parametrize("name", YEAR_AD)
def test_preset_on_a_run_deck_sets_its_rows_and_nothing_else(tmp_path, base, name):
    rows = read_yaml_with_includes(PALEO / f"{name}.yaml")
    rows["S_0"] = rows.pop("solar_s0")
    without = _atm_config(tmp_path, base)
    cfg = _atm_config(tmp_path, base, name)
    assert {k: getattr(cfg, k) for k in rows} == rows
    assert {k for k in cfg._fields if getattr(cfg, k) != getattr(without, k)} <= rows.keys()
    # the run decks carry another orbit, sun and gas source: the preset has to win
    assert (without.ghg_forcing, without.solar_source) == ("external", "spectral_file")
    assert experiment_orbit(cfg) == ins.preset(name)[0] != experiment_orbit(without)


def test_unknown_names_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        _atm_config(tmp_path, "amip/amip_production.yaml", "lgm_20ka")
    cfg = _atm_config(tmp_path, "amip/amip_production.yaml")
    with pytest.raises(ValueError, match="experiment must be one of"):
        cfg._replace(experiment="lgm").validate_strict()


# --- gases and sun in the radiation ----------------------------------------------

@pytest.mark.parametrize("name", YEAR_AD)
def test_cmip_deck_history_does_not_replace_the_preset_gases(tmp_path, name):
    """The coupled decks set experiment "historical", whose built-in gas table
    the driver hands to radiation even with constant gases."""
    from legoesm.driver.model_driver import ModelDriver

    def radiation_gases(cfg):
        drv = object.__new__(ModelDriver)
        drv.config, drv._experiment, drv._start_year = cfg, cfg.experiment, cfg.start_year
        drv._ghg_active = cfg.ghg_forcing == "external"
        return drv.radiation_ghg_vmr(0.0)

    cfg = _atm_config(tmp_path, "cmip/cmip_ocean_3D.yaml", name)
    assert radiation_gases(cfg) is None       # radiation keeps the configured gases
    assert radiation_gases(cfg._replace(experiment="historical")) is not None


def _column_fluxes(cfg):
    """Clear-sky (outgoing longwave, incoming shortwave) [W m-2] of one column
    through the radiation the run builds from ``cfg``."""
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment
    nlev = 32
    p_half = jnp.linspace(100.0, 1.0e5, nlev + 1)[None, :]
    p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    # a mid-latitude-like column: isothermal 210 K above a 0.19-power profile
    T = jnp.maximum(288.0 * (p_full / 1.0e5) ** 0.19, 210.0)
    out = RRTMGP.from_legoesm_config(rrtmgp_config_from_experiment(
        cfg._replace(rrtmgp_gas_tables="reduced"), include_clouds=False)).solve_columns(
        T=T, p_full=p_full, p_half=p_half, sfc_temperature=jnp.array([288.0]),
        q_v=8.0e-3 * (p_full / 1.0e5) ** 3 + 3.0e-6, cos_zenith=jnp.array([0.5]))
    return float(out.lw_flux_up[0, 0]), float(out.sw_flux_down[0, 0])


def test_gases_and_solar_constant_reach_the_radiation(tmp_path):
    base = "amip/amip_production.yaml"
    pi, mh, lgm = (_atm_config(tmp_path, base, n) for n in YEAR_AD)
    olr_pi, sun_pi = _column_fluxes(pi)
    olr_mh, _ = _column_fluxes(mh)
    olr_lgm, sun_lgm = _column_fluxes(lgm)
    np.testing.assert_allclose([sun_pi, sun_lgm], 0.5 * 1360.747, rtol=1e-6)
    # Fewer greenhouse gases let more longwave out.  Myhre et al. (1998, GRL 25,
    # 2715) give these three gases -0.55 (6 ka) and -2.7 W m-2 (21 ka) against
    # 1850, adjusted and global; one instantaneous clear-sky column has to lie
    # within a factor of two of that.
    assert 0.5 < (olr_mh - olr_pi) / 0.55 < 2.0
    assert 0.5 < (olr_lgm - olr_pi) / 2.7 < 2.0
    # each gas on its own, so no row can be dropped on the way
    for gas in ("co2_ppmv", "ch4_ppbv", "n2o_ppbv"):
        olr, _ = _column_fluxes(pi._replace(**{gas: getattr(lgm, gas)}))
        assert olr - olr_pi > 0.05, gas
    for gas in ("cf4_pptv", "ccl4_pptv"):
        olr, _ = _column_fluxes(mh._replace(**{gas: getattr(pi, gas)}))
        assert olr < olr_mh, gas


# --- insolation against published values --------------------------------------------

@pytest.mark.parametrize("season", ins.B78_LONGITUDE)
@pytest.mark.parametrize("ka, name", [(0, None), (6, "mid_holocene_6ka"), (21, "lgm_21ka")])
def test_insolation_by_latitude_matches_berger_1978(ka, name, season):
    """Equinoxes and solstices, 90N to 90S: the model's daily insolation equals
    the published table to its last digit (0.5 cal cm-2 day-1 = 0.24 W m-2), plus
    the documented polar-day cap of the sunset angle (at most 0.17 of the same)."""
    orbit = ins.orbit_of(**ins.B78_ORBIT_0KA) if name is None else ins.preset(name)[0]
    day = ins.day_at_solar_longitude(ins.B78_LONGITUDE[season], orbit)
    q = ins.insolation_map(orbit, ins.B78_LAT, [day], ins.B78_S0)[0]
    np.testing.assert_allclose(q, ins.B78_TABLE[season][ka], atol=0.67)


def test_day_of_longitude_is_the_models_own_season_clock():
    """The helper above (exact Kepler) against the model's solar declination."""
    lam = np.arange(0.0, 360.0, 15.0)
    for name in YEAR_AD:
        orbit, _ = ins.preset(name)
        delta = solar_declination(jnp.asarray(ins.day_at_solar_longitude(lam, orbit)), orbit=orbit)
        np.testing.assert_allclose(
            np.sin(delta), np.sin(np.deg2rad(orbit.obliquity_deg)) * np.sin(np.deg2rad(lam)),
            atol=1e-6)


LAT = np.arange(-89.5, 90.0, 1.0)


def _monthly_change(name):
    orbit_pi, s0 = ins.preset("pi_1850")
    orbit, s0_paleo = ins.preset(name)
    assert s0_paleo == s0
    return (ins.monthly_insolation(orbit, LAT, s0),
            ins.monthly_insolation(orbit_pi, LAT, s0))


def test_mid_holocene_pattern():
    """Otto-Bliesner et al. (2017), Sect. 2.1: July-August at 40-50N "about
    25 W m-2"; annual mean slightly up at high latitudes of both hemispheres and
    down in the tropics; global change negligible.  The northern hemisphere gets
    about 5 % more sun in June-August: +5.3 % in the June, July and August columns
    of Berger's (1978) table, which are months of fixed solar longitude."""
    q, q_pi = _monthly_change("mid_holocene_6ka")
    dq = q - q_pi
    north = (LAT > 40) & (LAT < 50)
    assert 20.0 < dq[6:8, north].mean() < 27.0
    summer = _area_mean(q[5:8, LAT > 0], LAT[LAT > 0]).sum()
    summer_pi = _area_mean(q_pi[5:8, LAT > 0], LAT[LAT > 0]).sum()
    assert summer / summer_pi - 1.0 == pytest.approx(0.05, abs=0.01)
    year = np.average(dq, axis=0, weights=np.diff(ins.MONTH_START))
    assert year[LAT > 65].min() > 0.0 and year[LAT < -65].min() > 0.0
    assert year[abs(LAT) < 20].max() < 0.0
    assert abs(_area_mean(year, LAT)) < 0.05


def test_last_glacial_maximum_pattern():
    """Kageyama et al. (2017), Sect. 4.2: decrease at high latitudes of the summer
    hemisphere (June-August, December-February) "over 10 W m-2"; a mild increase (3 W m-2 is the top contour of their
    Fig. 2) in October-April at 40N, December-June at the equator and
    mid-January-August at 40S."""
    q, q_pi = _monthly_change("lgm_21ka")
    dq = q - q_pi
    assert -20.0 < dq[5:8, LAT > 60].min() < -10.0
    assert -20.0 < dq[[11, 0, 1]][:, LAT < -60].min() < -10.0

    def gains(lat):          # calendar months with more sun than in 1850
        return {m + 1 for m in range(12) if np.interp(lat, LAT, dq[m]) > 0.0}

    assert gains(40.0) == {10, 11, 12, 1, 2, 3, 4}
    assert gains(0.0) == {12, 1, 2, 3, 4, 5, 6}
    assert gains(-40.0) == {1, 2, 3, 4, 5, 6, 7, 8}
    assert 3.0 < dq[:, abs(LAT) < 41].max() < 5.0


def test_pure_precession_moves_the_seasons_not_the_year():
    """Turning the perihelion by 180 deg at fixed eccentricity and obliquity
    changes months by tens of W m-2 and no latitude's annual mean."""
    orbit, s0 = ins.preset("mid_holocene_6ka")
    turned = orbit._replace(long_perihelion_deg=(orbit.long_perihelion_deg + 180.0) % 360.0)
    a, b = (ins.insolation_map(o, LAT, np.arange(1.0, 366.0, 0.25), s0) for o in (orbit, turned))
    assert abs(a - b).max() > 25.0
    np.testing.assert_allclose(a.mean(axis=0), b.mean(axis=0), atol=0.02)
    assert abs(_area_mean((a - b).mean(axis=0), LAT)) < 1e-3


# --- calendar -----------------------------------------------------------------------

def _fixed_angular_months(orbit):
    """(start, end) days of the months that span the solar longitudes today's
    (1950) calendar months span (Bartlein & Shafer 2019, celestial months)."""
    today = ins.orbit_of(**ins.B78_ORBIT_0KA)
    lam = np.linspace(0.0, 360.0, 36001)[:-1]
    clock = ins.day_at_solar_longitude(lam, today)
    start_today = ins.MONTH_START[:12].astype(float)
    lam_start = np.interp((start_today - 80.5) % 365.0, clock - 80.5, lam)
    start = ins.day_at_solar_longitude(lam_start, orbit)
    start[:3] -= 365.0          # January to March start before the equinox
    return start, np.append(start[1:], start[0] + 365.0)


def test_model_months_are_fixed_day_and_the_calendar_effect_is_the_published_one():
    """The model's months are the modern, fixed-day ones with the equinox at noon
    on 21 March.  Months of fixed solar longitude ("celestial") differ at 6 ka by
    Bartlein & Shafer's numbers and hardly at all at 21 ka (Kageyama et al. 2017,
    Fig. 2)."""
    assert day_to_date(79.5)[1:] == (3, 21, 12.0)        # 79.5 days after 1 January 00 UTC
    for name in YEAR_AD:
        assert abs(float(solar_declination(day_to_calendar(79.5)[0],
                                           orbit=ins.preset(name)[0]))) < 1e-7
    orbit, s0 = ins.preset("mid_holocene_6ka")
    daily = ins.insolation_map(orbit, [45.0], np.arange(1.5, 366.0), s0)[:, 0]
    np.testing.assert_allclose(                          # the output's months
        ins.monthly_insolation(orbit, [45.0], s0)[:, 0],
        [daily[a - 1:b - 1].mean() for a, b in zip(ins.MONTH_START, ins.MONTH_START[1:])])
    today = ins.MONTH_START.astype(float)
    mid_today = 0.5 * (today[:-1] + today[1:])

    def effect(name):
        orbit, s0 = ins.preset(name)
        start, end = _fixed_angular_months(orbit)
        mid = 0.5 * (start + end)
        q = ins.insolation_map(orbit, [45.0], np.concatenate([mid, mid_today]), s0)[:, 0]
        return (end - start) - np.diff(today), mid - mid_today, q[:12] - q[12:]

    length, shift, dq = effect("mid_holocene_6ka")
    assert length.argmin() == 7 and length[7] == pytest.approx(-1.65, abs=0.05)
    assert (length[4:10] < 0.0).all()                                  # May to October
    assert shift[[0, 10]] == pytest.approx([-3.38, -5.01], abs=0.15)   # January, November
    assert dq[8:11] == pytest.approx([12.67, 15.59, 10.38], abs=0.8)   # Sep, Oct, Nov at 45N
    length, shift, dq = effect("lgm_21ka")
    assert abs(length).max() < 0.3 and abs(dq).max() < 1.5

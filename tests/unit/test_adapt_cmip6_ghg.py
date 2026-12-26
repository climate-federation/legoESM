"""Unit tests for the CMIP6 GHG forcing adapter
(``scripts/data/adapt_cmip6_ghg.py``).

The adapter merges the SEPARATE per-gas input4MIPs concentration files into the
ONE ``CO2/CH4/N2O/CFC_11/CFC_12`` file the AMIP GHG loader wants.  The core
(``merge_ghg`` / ``_extract_gas_series`` / ``_to_fractional_year``) is pure
(xarray in, xarray out), so it is tested with SYNTHETIC per-gas Datasets — no
network, no real files.  Coverage includes the REAL file shape that bit the
first draft: a labelled ``sector=(Global, NH, SH)`` region dim (must select
Global, not average the hemispheres) and the dotted ``"1.e-6"`` units spelling
the UoM files use (must canonicalise to the loader-recognised ``"1e-6"``).  The
headline test round-trips synthetic inputs -> merge -> NetCDF -> the REAL
``_load_ghg_annual_file``; it exercises variable naming, dims, time decoding and
unit normalisation for all five gases, but is NOT a substitute for one live
end-to-end run against actual downloaded UoM files.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
cftime = pytest.importorskip("cftime")

_REPO = pathlib.Path(__file__).resolve().parents[2]
_PY = _REPO / "scripts" / "data" / "adapt_cmip6_ghg.py"


def _mod():
    spec = importlib.util.spec_from_file_location("adapt_cmip6_ghg", _PY)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _gas_ds(cf_var: str, years, values, *, units="1"):
    """A synthetic per-gas input4MIPs-style Dataset: mole_fraction_of_*_in_air
    on a mid-year noleap cftime axis with a singleton sector dim."""
    times = [cftime.DatetimeNoLeap(int(y), 7, 2) for y in years]  # ~mid-year
    da = xr.DataArray(
        np.asarray(values, dtype=np.float64)[:, None],
        dims=("time", "sector"), coords={"time": times},
        attrs={"units": units},
    )
    return xr.Dataset({cf_var: da})


def _synthetic_per_gas(years):
    m = _mod()
    vals = {"CO2": 400.0, "CH4": 1800.0, "N2O": 320.0,
            "CFC_11": 230.0, "CFC_12": 500.0}
    units = {"CO2": "1e-6", "CH4": "1e-9", "N2O": "1e-9",
             "CFC_11": "1e-12", "CFC_12": "1e-12"}
    per = {}
    for gas, cf in m.GAS_TO_CFVAR.items():
        # a distinct linear ramp per gas so a mis-mapping would be caught
        series = vals[gas] + np.arange(len(years), dtype=float)
        per[gas] = _gas_ds(cf, years, series, units=units[gas])
    return per, vals, units


def test_to_fractional_year_cftime_and_numeric():
    m = _mod()
    ds = _gas_ds("x", [1990, 1991], [1.0, 2.0])
    fy = m._to_fractional_year(ds["time"])
    # mid-year (doy 183 of 365, noleap) -> ~1990.5
    assert 1990.4 < fy[0] < 1990.6 and 1991.4 < fy[1] < 1991.6
    # already-numeric axis passes through unchanged
    num = xr.DataArray(np.array([1979.5, 1980.5]), dims=("time",))
    assert np.allclose(m._to_fractional_year(num), [1979.5, 1980.5])


def test_merge_ghg_produces_loader_schema():
    m = _mod()
    per, _, _ = _synthetic_per_gas([1990, 1991, 1992])
    merged = m.merge_ghg(per)
    assert set(m.GAS_TO_CFVAR) <= set(merged.data_vars)
    assert merged["CO2"].dims == ("time", "lat", "lon")
    assert merged.sizes["lat"] == 1 and merged.sizes["lon"] == 1
    assert merged["time"].attrs["units"] == "year as %Y.%f"
    assert np.allclose(merged["time"].values,
                       [1990.5, 1991.5, 1992.5], atol=0.01)
    # each gas keeps its native units attr (loader normalises)
    assert merged["CO2"].attrs["units"] == "1e-6"


def test_merge_ghg_missing_gas_raises():
    m = _mod()
    per, _, _ = _synthetic_per_gas([2000, 2001])
    del per["CFC_12"]
    with pytest.raises(ValueError, match="missing gas"):
        m.merge_ghg(per)


def test_merge_ghg_mismatched_time_axis_raises():
    m = _mod()
    per, _, _ = _synthetic_per_gas([2000, 2001, 2002])
    # give CH4 a different axis -> hard error (no silent reindex)
    per["CH4"] = _gas_ds(m.GAS_TO_CFVAR["CH4"], [2000, 2001, 2003],
                         [1.0, 2.0, 3.0], units="1e-9")
    with pytest.raises(ValueError, match="time axis differs"):
        m.merge_ghg(per)


def test_roundtrip_through_real_loader(tmp_path):
    """merge -> NetCDF -> the REAL _load_ghg_annual_file recovers the series."""
    m = _mod()
    years = [1979, 1980, 1981, 1982]
    per, base, _ = _synthetic_per_gas(years)
    merged = m.merge_ghg(per)
    out = tmp_path / "ghg_cmip6.nc"
    merged.to_netcdf(out)

    from legoesm.forcing.external import _load_ghg_annual_file
    loaded_years, data = _load_ghg_annual_file(str(out))
    assert np.allclose(loaded_years, [1979.5, 1980.5, 1981.5, 1982.5], atol=0.01)
    # loader returns mole fractions (native units normalised); the FIRST-year
    # CO2 synthetic value 400 ppmv -> 400e-6 mol/mol.
    assert np.isclose(float(np.asarray(data["CO2"]).reshape(-1)[0]),
                      base["CO2"] * 1.0e-6, rtol=1e-6)
    assert np.isclose(float(np.asarray(data["CH4"]).reshape(-1)[0]),
                      base["CH4"] * 1.0e-9, rtol=1e-6)


def _gas_ds_gmnhsh(cf_var, years, global_series, *, units="1.e-6"):
    """A REAL-shaped UoM concentration Dataset: an INTEGER ``sector`` coord
    (0,1,2) whose region names live in the ``ids`` attribute (the actual UoM
    encoding, NOT string coordinate labels), with distinct per-region values so
    averaging != selecting Global, and a dotted-exponent units spelling."""
    times = [cftime.DatetimeNoLeap(int(y), 7, 2) for y in years]
    g = np.asarray(global_series, dtype=np.float64)
    data = np.stack([g, g + 50.0, g - 50.0], axis=1)  # Global, NH, SH
    da = xr.DataArray(
        data, dims=("time", "sector"),
        coords={"time": times,
                "sector": ("sector", np.array([0, 1, 2]),
                           {"ids": "0: Global; 1: Northern Hemisphere; "
                                   "2: Southern Hemisphere"})},
        attrs={"units": units})
    return xr.Dataset({cf_var: da})


def test_canonical_units_dotted_exponent_and_nonpower():
    m = _mod()
    assert m._canonical_units("1.e-6") == "1e-6"
    assert m._canonical_units("1.0e-9") == "1e-9"
    assert m._canonical_units("1e-12") == "1e-12"
    assert m._canonical_units("mol mol-1") == "mol mol-1"   # named -> untouched
    assert m._canonical_units("ppmv") == "ppmv"
    # non-powers-of-ten must NOT collapse to 1e-N (atol=0.0 guard).
    assert m._canonical_units("2e-9") == "2e-9"
    assert m._canonical_units("2.0e-12") == "2.0e-12"


def test_selects_global_via_integer_sector_ids_attr():
    """The real UoM shape — integer sector 0/1/2 + names in the ``ids`` attr —
    must select GLOBAL (index of 'Global' in ids), not average or index-0-guess."""
    m = _mod()
    # NH/SH offset so index-0-fallback and the mean both differ from Global only
    # if selection is wrong; here Global is index 0 but we resolve it by NAME.
    ds = _gas_ds_gmnhsh(m.GAS_TO_CFVAR["CO2"], [2000, 2001], [400.0, 401.0])
    assert m._global_index(ds, "sector") == 0
    years, values, units = m._extract_gas_series(ds, m.GAS_TO_CFVAR["CO2"])
    assert np.allclose(values, [400.0, 401.0]) and units == "1e-6"


def test_selects_global_when_not_first_sector():
    """Global resolved by NAME even when it is NOT the first sector index."""
    m = _mod()
    times = [cftime.DatetimeNoLeap(y, 7, 2) for y in (2000, 2001)]
    g = np.array([354.0, 355.0])
    # order: NH, Global, SH -> Global is index 1; a naive index-0 would take NH.
    data = np.stack([g + 50.0, g, g - 50.0], axis=1)
    ds = xr.Dataset({m.GAS_TO_CFVAR["CO2"]: xr.DataArray(
        data, dims=("time", "sector"),
        coords={"time": times, "sector": ("sector", np.array([0, 1, 2]),
                {"ids": "0: Northern Hemisphere; 1: Global; 2: Southern "
                        "Hemisphere"})}, attrs={"units": "1.e-6"})})
    assert m._global_index(ds, "sector") == 1
    _, values, _ = m._extract_gas_series(ds, m.GAS_TO_CFVAR["CO2"])
    assert np.allclose(values, g)   # Global (index 1), not NH (index 0)


def test_coded_sector_value_maps_to_position_not_index():
    """A ``N: Global`` code is mapped to the coord POSITION of value N, never
    treated as a positional index (codes != positions)."""
    m = _mod()
    times = [cftime.DatetimeNoLeap(y, 7, 2) for y in (2000, 2001)]
    g = np.array([354.0, 355.0])
    data = np.stack([g, g + 50.0, g - 50.0], axis=1)
    # coord VALUES 10/20/30 (not 0/1/2); ids says Global is CODE 10 -> position 0
    ds = xr.Dataset({m.GAS_TO_CFVAR["CO2"]: xr.DataArray(
        data, dims=("time", "sector"),
        coords={"time": times, "sector": ("sector", np.array([10, 20, 30]),
                {"ids": "10: Global; 20: Northern Hemisphere; 30: Southern "
                        "Hemisphere"})}, attrs={"units": "1.e-6"})})
    assert m._global_index(ds, "sector") == 0   # position of code 10, not 10
    _, values, _ = m._extract_gas_series(ds, m.GAS_TO_CFVAR["CO2"])
    assert np.allclose(values, g)


def test_roundtrip_real_shape_gmnhsh_units(tmp_path):
    """End-to-end with the REAL file shape: (Global,NH,SH) sector + '1.e-6'
    units -> merge -> real loader recovers the GLOBAL mole fractions for every
    gas (CO2/CH4/N2O/CFC_11/CFC_12)."""
    m = _mod()
    years = [1990, 1991]
    base = {"CO2": 354.0, "CH4": 1700.0, "N2O": 310.0,
            "CFC_11": 260.0, "CFC_12": 480.0}
    uexp = {"CO2": "1.e-6", "CH4": "1.e-9", "N2O": "1.e-9",
            "CFC_11": "1.e-12", "CFC_12": "1.e-12"}
    scale = {"CO2": 1e-6, "CH4": 1e-9, "N2O": 1e-9,
             "CFC_11": 1e-12, "CFC_12": 1e-12}
    per = {g: _gas_ds_gmnhsh(m.GAS_TO_CFVAR[g], years,
                             [base[g], base[g] + 1.0], units=uexp[g])
           for g in m.GAS_TO_CFVAR}
    out = tmp_path / "ghg_real.nc"
    m.merge_ghg(per).to_netcdf(out)

    from legoesm.forcing.external import _load_ghg_annual_file
    _, data = _load_ghg_annual_file(str(out))
    for g in m.GAS_TO_CFVAR:      # every gas normalised from the GLOBAL series
        got = float(np.asarray(data[g]).reshape(-1)[0])
        assert np.isclose(got, base[g] * scale[g], rtol=1e-6), g


def test_main_requires_input(tmp_path):
    m = _mod()
    assert m.main(["--out", str(tmp_path / "x.nc")]) == 2  # no --in-dir/--co2…


def test_optional_halogens_reach_rrtmgp_vmr(tmp_path):
    """CFC-22 / CCl4 / CF4 merged when supplied, read back by the loader and
    mapped to RRTMGP's own species (fixed global means otherwise); a file
    without them still loads (they stay optional)."""
    m = _mod()
    years = [1979, 1980]
    per, _, _ = _synthetic_per_gas(years)
    halo = {"CFC_22": 60.0, "CCl4": 100.0, "CF4": 70.0}
    for gas, ppt in halo.items():
        per[gas] = _gas_ds(m.OPTIONAL_GAS_TO_CFVAR[gas], years,
                           [ppt, ppt + 1.0], units="1e-12")
    out = tmp_path / "ghg_halo.nc"
    m.merge_ghg(per).to_netcdf(out)

    from legoesm.forcing.external import GHGConfig, get_ghg_at_time, ghg_concentrations_to_vmr
    ghg = get_ghg_at_time(GHGConfig(source="annual_file", path=str(out),
                                    start_year=1979), day=182.0)
    vmr = ghg_concentrations_to_vmr(ghg)
    for gas, rr in (("CFC_22", "cfc22"), ("CCl4", "ccl4"), ("CF4", "cf4")):
        assert np.isclose(vmr[rr], halo[gas] * 1e-12, rtol=1e-3), (gas, vmr[rr])

    base = tmp_path / "ghg_base.nc"
    m.merge_ghg(_synthetic_per_gas(years)[0]).to_netcdf(base)
    vmr0 = ghg_concentrations_to_vmr(get_ghg_at_time(
        GHGConfig(source="annual_file", path=str(base), start_year=1979), day=182.0))
    assert not {"cfc22", "ccl4", "cf4"} & set(vmr0)


def test_open_handles_year_zero_axis(tmp_path):
    """UoM-CMIP-1-2-0 files use 'days since 0-1-1' (undecodable by cftime):
    _open falls back to mid-year fractional years from year 0."""
    m = _mod()
    t = np.arange(3) * 365.2425 + 182.0
    ds = xr.Dataset({"x": ("time", np.ones(3))},
                    coords={"time": ("time", t, {"units": "days since 0-1-1",
                                                 "calendar": "gregorian"})})
    p = tmp_path / "y0.nc"
    ds.to_netcdf(p)
    out = m._open(p)
    np.testing.assert_allclose(out["time"].values, [0.5, 1.5, 2.5])


def test_compiled_segments_carry_the_halogens():
    """Compiled cube/lat-lon lanes pack GHGs through GHG_SPECIES_ORDER; a
    species missing there is dropped before the solver (codex 2026-10-08)."""
    from legoesm.driver.compiled_segments import (
        GHG_SPECIES_ORDER, ghg_array_to_dict, ghg_dict_to_array)
    vmr = {"co2": 4e-4, "ch4": 1.8e-6, "n2o": 3.2e-7, "cfc11": 2.3e-10,
           "cfc12": 5e-10, "cfc22": 6e-11, "ccl4": 1e-10, "cf4": 7e-11}
    keys = tuple(k for k in GHG_SPECIES_ORDER if k in vmr)
    back = ghg_array_to_dict(ghg_dict_to_array(vmr), keys)
    assert set(back) == set(vmr)
    for k, v in vmr.items():
        assert np.isclose(float(back[k]), v, rtol=1e-12), k


def _cesm_ghg_ds():
    """Synthetic CESM ``GHG_CMIP-*`` layout: one file, short CAM names, a
    YYYYMMDD ``date`` and a ``days since 0-1-1`` axis that starts at year 0."""
    years = np.arange(0, 5)
    date = years * 10000 + 702                       # July 2 = mid-year
    t = np.arange(years.size) * 365.0 + 183.0
    mk = lambda v, u: (("time",), np.asarray(v, dtype=np.float64), {"units": u})
    return xr.Dataset(
        {"CO2": mk(280.0 + years, "1.e-6"), "CH4": mk(700.0 + years, "1.e-9"),
         "N2O": mk(270.0 + years, "1.e-9"), "f11": mk(1.0 + years, "1.e-12"),
         "f12": mk(2.0 + years, "1.e-12"),
         "date": (("time",), date)},
        coords={"time": ("time", t, {"units": "days since 0-1-1"})})


def test_cesm_single_file_roundtrips_through_real_loader(tmp_path):
    m = _mod()
    out = m.adapt_cesm_ghg(_cesm_ghg_ds())
    assert list(out.data_vars) == ["CO2", "CH4", "N2O", "CFC_11", "CFC_12"]
    # annual means sit at mid-year, not at their July-2 label
    np.testing.assert_allclose(out["time"].values, np.arange(5) + 0.5)
    path = tmp_path / "ghg.nc"
    out.to_netcdf(path)
    from legoesm.forcing.external import _load_ghg_annual_file
    _load_ghg_annual_file.cache_clear() if hasattr(_load_ghg_annual_file, "cache_clear") else None
    years, data = _load_ghg_annual_file(str(path))
    np.testing.assert_allclose(years, np.arange(5) + 0.5)
    assert "EQUIVALENT" in out["CFC_11"].attrs["long_name"]
    np.testing.assert_allclose(data["CO2"], (280.0 + np.arange(5)) * 1e-6)
    np.testing.assert_allclose(data["CFC_11"], (1.0 + np.arange(5)) * 1e-12)
    np.testing.assert_allclose(data["CFC_12"], (2.0 + np.arange(5)) * 1e-12)


def test_cesm_single_file_rejects_other_layouts():
    m = _mod()
    with pytest.raises(ValueError, match="not a CESM GHG file"):
        m.adapt_cesm_ghg(_cesm_ghg_ds().drop_vars("f11"))
    bad = _cesm_ghg_ds()
    bad["date"] = ("time", bad["date"].values[::-1])
    with pytest.raises(ValueError, match="strictly increasing"):
        m.adapt_cesm_ghg(bad)
    monthly = _cesm_ghg_ds()
    monthly["date"] = ("time", np.arange(5) * 10000 + 115)
    with pytest.raises(ValueError, match="annual-mean"):
        m.adapt_cesm_ghg(monthly)
    adj = _cesm_ghg_ds()
    adj["adj"] = ("time", np.full(5, 0.1))
    with pytest.raises(ValueError, match="adj"):
        m.adapt_cesm_ghg(adj)
    zero_adj = _cesm_ghg_ds()
    zero_adj["adj"] = ("time", np.zeros(5))
    m.adapt_cesm_ghg(zero_adj)
    no_units = _cesm_ghg_ds()
    no_units["CO2"].attrs.pop("units")
    with pytest.raises(ValueError, match="units"):
        m.adapt_cesm_ghg(no_units)


def test_cesm_file_refuses_other_inputs(tmp_path):
    m = _mod()
    src = tmp_path / "cesm.nc"
    _cesm_ghg_ds().to_netcdf(src)
    with pytest.raises(SystemExit, match="cannot be combined"):
        m.main(["--cesm-file", str(src), "--co2", str(src),
                "--out", str(tmp_path / "o.nc")])


def _cam6_lbc_ds():
    """Synthetic CAM6 LBC layout: (time, lat) mol/mol, YYYYMMDD ``date``."""
    years = np.arange(1978, 1981)
    lat = np.linspace(-89.5, 89.5, 6)
    mk = lambda v: (("time", "lat"), np.outer(v, np.ones(lat.size)), {"units": "mol/mol"})
    return xr.Dataset(
        {"CO2_LBC": mk(3.36e-4 + 1e-6 * (years - 1978)), "CH4_LBC": mk(1.56e-6 + 0 * years),
         "N2O_LBC": mk(3.0e-7 + 0 * years), "CFC11eq_LBC": mk(3.5e-10 + 1e-11 * (years - 1978)),
         "CF2CL2_LBC": mk(2.8e-10 + 0 * years), "date": (("time",), years * 10000 + 702)},
        coords={"lat": lat})


def test_cam6_lbc_gives_cam6_gas_set_through_real_loader(tmp_path):
    """CFC-11-eq in, the five absent absorbers as explicit zeros, and those
    zeros reach the radiation's gas dictionary instead of the fixed means."""
    m = _mod()
    out = m.adapt_cam6_lbc(_cam6_lbc_ds())
    assert set(out.data_vars) == {"CO2", "CH4", "N2O", "CFC_11", "CFC_12", *m.CAM6_ZERO_GASES}
    np.testing.assert_allclose(out["time"].values, [1978.5, 1979.5, 1980.5])
    path = tmp_path / "ghg.nc"
    out.to_netcdf(path)
    from legoesm.forcing.external import (
        GHGConfig, _load_ghg_annual_file, get_ghg_at_time, ghg_concentrations_to_vmr)
    _load_ghg_annual_file.cache_clear()
    _, data = _load_ghg_annual_file(str(path))
    np.testing.assert_allclose(data["CFC_11"], [3.5e-10, 3.6e-10, 3.7e-10], rtol=1e-12)
    vmr = ghg_concentrations_to_vmr(get_ghg_at_time(
        GHGConfig(source="annual_file", path=str(path), start_year=1979), 182.5))
    np.testing.assert_allclose(vmr["cfc11"], 3.6e-10, rtol=1e-12)   # the EQUIVALENT, not CFC-12
    np.testing.assert_allclose(vmr["cfc12"], 2.8e-10, rtol=1e-12)
    np.testing.assert_allclose(vmr["co2"], 3.37e-4, rtol=1e-12)
    for gas in ("cfc22", "ccl4", "cf4", "co", "no2"):
        assert vmr[gas] == 0.0, gas
    with pytest.raises(ValueError, match="not a CAM6 LBC"):
        m.adapt_cam6_lbc(_cam6_lbc_ds().drop_vars("CFC11eq_LBC"))


def test_five_gas_file_leaves_co_and_no2_to_the_fixed_means(tmp_path):
    """A file without the optional species yields no co/no2 key at all."""
    m = _mod()
    path = tmp_path / "ghg.nc"
    m.adapt_cesm_ghg(_cesm_ghg_ds()).to_netcdf(path)
    from legoesm.forcing.external import (
        GHGConfig, _load_ghg_annual_file, get_ghg_at_time, ghg_concentrations_to_vmr)
    _load_ghg_annual_file.cache_clear()
    vmr = ghg_concentrations_to_vmr(get_ghg_at_time(
        GHGConfig(source="annual_file", path=str(path), start_year=2), 182.5))
    assert not {"co", "no2", "cfc22", "ccl4", "cf4"} & set(vmr)


def test_every_loader_gas_is_packed_by_the_compiled_lanes():
    """A gas the loader can return but GHG_SPECIES_ORDER lacks would reach the
    column lanes and silently fall back to the fixed mean on the compiled ones."""
    from legoesm.driver.compiled_segments import (
        GHG_SPECIES_ORDER, ghg_array_to_dict, ghg_dict_to_array)
    from legoesm.forcing.external import _GHG_OPTIONAL_HALOGENS
    gases = {g for _, g in _GHG_OPTIONAL_HALOGENS.values()} | {"co2", "ch4", "n2o", "cfc11", "cfc12"}
    assert gases == set(GHG_SPECIES_ORDER)
    vmr = {g: float(i) for i, g in enumerate(sorted(gases))}       # includes an exact zero
    keys = tuple(k for k in GHG_SPECIES_ORDER if k in vmr)
    back = ghg_array_to_dict(ghg_dict_to_array(vmr), keys)
    assert {k: float(v) for k, v in back.items()} == vmr

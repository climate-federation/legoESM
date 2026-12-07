#!/usr/bin/env python
"""Adapt raw input4MIPs GHG concentration files into one deck-consumable file.

``download_cmip6_forcing.py --channels ghg`` fetches the CMIP6 well-mixed
greenhouse-gas concentrations as SEPARATE per-gas input4MIPs files, each with a
CF-long variable name (``mole_fraction_of_carbon_dioxide_in_air`` …) on its own
time axis.  The AMIP loader (``forcing/external.py::_load_ghg_annual_file``)
instead wants ONE file with the SHORT variable names ``CO2/CH4/N2O/CFC_11/
CFC_12`` on a shared ``(time, lat=1, lon=1)`` grid whose time is fractional
years (``units = "year as %Y.%f"``) — exactly the schema the synthetic
``generate_amip_forcing.make_ghg_annual`` emits.

This bridges the two: read the per-gas files, extract each global-mean annual
series, put them on a common fractional-year axis, rename to the short names,
and write the single deck file.  Each gas keeps its native ``units`` attribute
(the loader normalises ppm/ppb/ppt/``mol mol-1`` to a mole fraction itself), so
no unit conversion is done here.

Usage::

    # From a directory of per-gas input4MIPs files (auto-matched by CF name):
    python scripts/data/adapt_cmip6_ghg.py --in-dir data/cmip6_forcing/ghg \\
        --out data/cmip6_forcing/ghg_cmip6.nc

    # Or point at each file explicitly:
    python scripts/data/adapt_cmip6_ghg.py --co2 co2.nc --ch4 ch4.nc \\
        --n2o n2o.nc --cfc11 cfc11.nc --cfc12 cfc12.nc --out ghg_cmip6.nc

Consume it with ``run_amip_smoke_deck.py --ghg-forcing external --ghg-file
<out>`` (or ``run_amip.py`` directly).
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

# Deck short name -> its input4MIPs CF variable name.  CFC-11/CFC-12 use the
# input4MIPs ``cfc11``/``cfc12`` spellings.
GAS_TO_CFVAR: dict[str, str] = {
    "CO2": "mole_fraction_of_carbon_dioxide_in_air",
    "CH4": "mole_fraction_of_methane_in_air",
    "N2O": "mole_fraction_of_nitrous_oxide_in_air",
    "CFC_11": "mole_fraction_of_cfc11_in_air",
    "CFC_12": "mole_fraction_of_cfc12_in_air",
}
# Optional halogens: merged when supplied (the loader reads them if present,
# else RRTMGP keeps its fixed global means).  Physical species, not
# equivalents -- RRTMGP carries each one, so equivalents would double count.
OPTIONAL_GAS_TO_CFVAR: dict[str, str] = {
    "CFC_22": "mole_fraction_of_hcfc22_in_air",
    "CCl4": "mole_fraction_of_carbon_tetrachloride_in_air",
    "CF4": "mole_fraction_of_cf4_in_air",
}
_ALL_GAS_TO_CFVAR = {**GAS_TO_CFVAR, **OPTIONAL_GAS_TO_CFVAR}
# CLI flag stem -> deck short name (for the explicit-file form).
FLAG_TO_GAS = {"co2": "CO2", "ch4": "CH4", "n2o": "N2O",
               "cfc11": "CFC_11", "cfc12": "CFC_12",
               "cfc22": "CFC_22", "ccl4": "CCl4", "cf4": "CF4"}


def _open(path):
    """Open one input4MIPs GHG file.  The UoM-CMIP-1-2-0 axis is 'days since
    0-1-1', which cftime refuses (year zero): fall back to the raw axis,
    check it is one value per year from year 0, and store mid-year
    fractional years (``_to_fractional_year`` passes numeric axes through)."""
    import xarray as xr
    try:
        return xr.open_dataset(path, decode_times=True)
    except ValueError:
        ds = xr.open_dataset(path, decode_times=False)
        units = str(ds["time"].attrs.get("units", ""))
        if not units.startswith("days since 0-1-1"):
            ds.close()
            raise
        yi = np.floor(np.asarray(ds["time"].values, np.float64) / 365.2425)
        if yi[0] != 0 or not np.all(np.diff(yi) == 1):
            ds.close()
            raise ValueError(f"{path}: year-0 axis is not annual from year 0")
        return ds.assign_coords(time=("time", yi + 0.5))


def _to_fractional_year(time_da) -> np.ndarray:
    """Convert a decoded time coordinate to fractional years (``YYYY.f``).

    Handles both the CF ``datetime``/``cftime`` axis (input4MIPs concentration
    files) and an already-decimal-year axis.  A year is ``year + (day_of_year -
    1) / days_in_year`` so an annual mid-year value lands near ``YYYY.5``.
    """
    vals = np.asarray(time_da.values)
    if np.issubdtype(vals.dtype, np.floating) or np.issubdtype(vals.dtype, np.integer):
        # Already numeric — assume it is (fractional) years.
        return vals.astype(np.float64)
    out = np.empty(vals.shape, dtype=np.float64)
    for i, t in enumerate(vals.flat):
        # datetime64 -> python datetime; cftime datetimes already have the attrs.
        tt = t.item() if hasattr(t, "item") else t
        year = tt.year
        doy = tt.timetuple().tm_yday
        # days in this year, calendar-aware for cftime (noleap etc.).
        if hasattr(tt, "daysinmonth"):  # cftime datetime
            start = tt.__class__(year, 1, 1)
            nxt = tt.__class__(year + 1, 1, 1)
            days = (nxt - start).days
        else:
            days = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
        out.flat[i] = year + (doy - 1) / days
    return out


def _canonical_units(units: str) -> str:
    """Map a units string to the spelling the GHG loader recognises.

    The CMIP6 UoM files use a dotted-exponent scale like ``"1.e-6"`` which the
    loader's ``_GHG_UNIT_TO_MOLE_FRACTION`` does NOT list (it has ``"1e-6"``),
    so it would fall back to a magnitude heuristic + warning.  Canonicalise a
    power-of-ten numeric scale (``1.e-6`` / ``1.0e-6`` / ``1e-6``) to ``1e{exp}``;
    leave any already-named unit (``mol mol-1`` / ``ppm`` …) untouched.
    """
    s = str(units).strip()
    try:
        val = float(s)
    except ValueError:
        return s
    if not np.isfinite(val) or val <= 0.0:
        return s
    exp = round(np.log10(val))
    # atol=0.0 (pure relative): the default atol=1e-8 would make tiny non-powers
    # like 2e-9 spuriously "close" to 1e-9 and mis-canonicalise them.
    if np.isclose(val, 10.0 ** exp, rtol=1e-9, atol=0.0):
        return "1" if exp == 0 else f"1e{exp}"   # -> "1e-6" / "1e-9" / "1e-12"
    return s


def _select_global(var, ds):
    """Reduce a gas DataArray's NON-time dims to the GLOBAL series.

    Real CMIP6 UoM concentration files carry a ``sector`` dimension
    ``(Global, NH, SH)`` — averaging it (the naive reduction) would give
    ``(Global+NH+SH)/3``, NOT the global-mean the loader wants.  For each
    non-time dim: pick the label containing "global" if the dim is labelled;
    squeeze a singleton; else take index 0 (the GMNHSH files order Global first)
    with a loud note so a silent positional guess never passes unnoticed.
    """
    time_name = "time" if "time" in var.dims else var.dims[0]
    for d in [dd for dd in var.dims if dd != time_name]:
        picked = _global_index(ds, d)
        if picked is not None:
            var = var.isel({d: picked})
        elif var.sizes[d] == 1:
            var = var.isel({d: 0})
        else:
            print(f"[adapt_cmip6_ghg] dim {d!r} size {var.sizes[d]} has no "
                  f"resolvable 'global' region (no string labels, no ids/"
                  f"original_names attr); taking index 0 (assumed Global, GMNHSH "
                  f"order).", file=sys.stderr)
            var = var.isel({d: 0})
    return var


def _global_index(ds, dim: str):
    """Index of the GLOBAL region along ``dim``, or None if unresolvable.

    Handles both encodings seen in input4MIPs GHG files:
    * a coordinate variable of STRING region labels (``["Global","NH","SH"]``);
    * the real UoM form — an INTEGER ``sector`` coord (0,1,2) whose region names
      live in a string attribute (``ids`` / ``original_names`` / ``sector``),
      e.g. ``"0: Global; 1: Northern Hemisphere; 2: Southern Hemisphere"``.
    """
    if dim not in ds.variables:
        return None
    coord = ds[dim]
    # 1) direct string labels on the coordinate.
    vals = np.asarray(coord.values).reshape(-1)
    if vals.dtype.kind in ("U", "S", "O"):
        for i, lab in enumerate(vals):
            if "global" in str(lab).lower():
                return i
    # 2) region names carried in an attribute (integer-coded sector).
    for attr in ("ids", "original_names", "sector", "region", "long_name"):
        raw = coord.attrs.get(attr)
        if not raw:
            continue
        tokens = [t.strip() for t in str(raw).replace(",", ";").split(";")]
        for pos, tok in enumerate(tokens):
            if "global" not in tok.lower():
                continue
            # "N: Global": N is a CODED sector value — map it to its POSITION in
            # the coord.  If the code is absent from the coord (or the token has
            # no "N:" prefix) fall back to the token position (ids order == coord
            # order by convention) — never treat the code as a position (a code
            # like "5" is not index 5).
            head = tok.split(":", 1)[0].strip()
            if head.isdigit() and int(head) in set(vals.tolist()):
                return int(np.where(vals == int(head))[0][0])
            return pos
    return None


def _extract_gas_series(ds, cf_var: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(years, values, units)`` for one gas from its Dataset.

    Selects the GLOBAL series along any region/sector/space dim (never averages
    hemispheres) and canonicalises the units to a loader-recognised spelling.
    """
    if cf_var not in ds.variables:
        raise ValueError(
            f"variable {cf_var!r} not in dataset (has {list(ds.data_vars)})")
    var = _select_global(ds[cf_var], ds)
    time_name = "time" if "time" in var.dims else var.dims[0]
    values = np.asarray(var.values, dtype=np.float64).reshape(-1)
    years = _to_fractional_year(ds[time_name])
    if values.shape[0] != years.shape[0]:
        raise ValueError(
            f"{cf_var}: {values.shape[0]} values vs {years.shape[0]} times")
    units = _canonical_units(str(ds[cf_var].attrs.get("units", "1")))
    return years, values, units


def merge_ghg(per_gas: dict) -> object:
    """Merge per-gas Datasets into ONE deck GHG Dataset (the pure, testable
    core — takes/returns xarray objects, no file I/O).

    ``per_gas`` maps a deck short name (``CO2`` …) to that gas's opened Dataset.
    Every gas must resolve to the SAME fractional-year axis (input4MIPs GHG
    concentrations are annual on a common calendar); a mismatch is a hard error
    rather than a silent reindex, so a wrong/misaligned file is caught.
    """
    import xarray as xr

    missing = [g for g in GAS_TO_CFVAR if g not in per_gas]
    if missing:
        raise ValueError(
            f"missing gas file(s) for {missing}; the loader requires all of "
            f"{list(GAS_TO_CFVAR)}")

    ref_years = None
    data_vars = {}
    for gas, cf_var in _ALL_GAS_TO_CFVAR.items():
        if gas not in per_gas:  # optional halogen not supplied
            continue
        years, values, units = _extract_gas_series(per_gas[gas], cf_var)
        if ref_years is None:
            ref_years = years
        elif not np.allclose(years, ref_years, atol=1e-6):
            raise ValueError(
                f"{gas} time axis differs from the first gas "
                f"({years[:1]}..{years[-1:]} vs {ref_years[:1]}..{ref_years[-1:]}); "
                f"the per-gas files must share one annual axis.")
        # (time, lat=1, lon=1) to match the loader's expected shape.
        data_vars[gas] = (
            ("time", "lat", "lon"),
            values.reshape(-1, 1, 1),
            {"units": units,
             "long_name": f"{gas} mole fraction (CMIP6 input4MIPs)"},
        )

    return xr.Dataset(
        data_vars={k: (d, v, a) for k, (d, v, a) in data_vars.items()},
        coords={
            "time": ("time", ref_years, {"units": "year as %Y.%f"}),
            "lat": ("lat", np.array([0.0], dtype=np.float64)),
            "lon": ("lon", np.array([0.0], dtype=np.float64)),
        },
        attrs={"source": "scripts/data/adapt_cmip6_ghg.py",
               "comment": "per-gas input4MIPs GHG concentrations merged for the "
                          "legoESM AMIP GHG loader"},
    )


# CESM ``atm/cam/ggas/GHG_CMIP-*.nc``: one file, short CAM names, annual means.
CESM_GAS_VARS: dict[str, str] = {
    "CO2": "CO2", "CH4": "CH4", "N2O": "N2O", "CFC_11": "f11", "CFC_12": "f12",
}


def _annual_midyear_from_yyyymmdd(date) -> np.ndarray:
    """``YYYYMMDD`` labels of ANNUAL means -> ``year + 0.5``.

    The CESM GHG records are calendar-year means whose ``time`` sits exactly
    halfway through their year-long ``time_bnds`` (1979: 722999.5 in
    [722817, 723182]); the ``date`` label says July 1/2, which is up to 1.5
    days early.  Only the year is taken from ``date`` (CESM's ``days since
    0-1-1`` axis has a year 0 no Python datetime can decode, and the file's
    two extrapolated trailing years carry copied bounds)."""
    d = np.asarray(date).astype(np.int64).reshape(-1)
    mmdd = d % 10000
    if not np.all((mmdd == 701) | (mmdd == 702)):
        raise ValueError("expected annual-mean records labelled July 1/2")
    return (d // 10000) + 0.5


def adapt_cesm_ghg(ds) -> object:
    """CESM single-file GHG (``CO2/CH4/N2O/f11/f12`` + ``date``) -> the deck
    GHG Dataset, same schema as :func:`merge_ghg`.  The file's ``f11`` is the
    input4MIPs ``mole_fraction_of_cfc11eq_in_air`` (CFC-11-EQUIVALENT: other
    halocarbons except CFC-12 folded in by radiative efficiency, as CAM6 uses
    it), so ``CFC_11`` here is CFC-11-eq, ~2.3x raw CFC-11 in 1979.  The
    file's ``adj`` factor (f11 * (1 + adj)) is refused unless it is zero,
    which it is in GHG_CMIP-1-2-0 for every year."""
    import xarray as xr

    missing = [v for v in (*CESM_GAS_VARS.values(), "date") if v not in ds]
    if missing:
        raise ValueError(f"not a CESM GHG file: missing {missing}")
    if "adj" in ds and np.any(np.asarray(ds["adj"].values) != 0.0):
        raise ValueError("CESM GHG 'adj' (f11 scaling) is non-zero; applying "
                         "it is not implemented")
    years = _annual_midyear_from_yyyymmdd(ds["date"].values)
    if np.any(np.diff(years) <= 0):
        raise ValueError("CESM GHG date axis is not strictly increasing")
    data_vars = {}
    for gas, var in CESM_GAS_VARS.items():
        values = np.asarray(ds[var].values, dtype=np.float64).reshape(-1)
        if "units" not in ds[var].attrs:
            raise ValueError(f"CESM GHG {var!r} has no units attribute; "
                             "refusing to guess its scale")
        units = _canonical_units(str(ds[var].attrs["units"]))
        long_name = (f"{gas} mole fraction (CESM {var})" if var != "f11" else
                     "CFC-11-EQUIVALENT mole fraction (CESM f11: other "
                     "halocarbons except CFC-12 folded in, as CAM6 uses it)")
        data_vars[gas] = (("time", "lat", "lon"), values.reshape(-1, 1, 1),
                          {"units": units, "long_name": long_name})
    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": ("time", years, {"units": "year as %Y.%f"}),
            "lat": ("lat", np.array([0.0], dtype=np.float64)),
            "lon": ("lon", np.array([0.0], dtype=np.float64)),
        },
        attrs={"source": "scripts/data/adapt_cmip6_ghg.py --cesm-file",
               "comment": "CESM GHG_CMIP annual global means for the legoESM "
                          "AMIP GHG loader; CFC_11 = cfc11eq (CAM6), adj not "
                          "applied"},
    )


# CAM6 ``atm/waccm/lb/LBC_1750-2015_CMIP6_GlobAnnAvg_c180926.nc``, the file
# the CMIP6 CESM2 AMIP run reads (scenario_ghg = CHEM_LBC_FILE, species
# CO2,CH4,N2O,CFC11eq,CFC12): annual means on (time, lat), mol/mol.
CAM6_LBC_VARS: dict[str, str] = {
    "CO2": "CO2_LBC", "CH4": "CH4_LBC", "N2O": "N2O_LBC",
    "CFC_11": "CFC11eq_LBC", "CFC_12": "CF2CL2_LBC",
}
# Absorbers our RRTMGP carries and CAM6's RRTMG run does not: CFC-22 and CCl4
# are set to zero in rrtmg_state.F90 (their forcing is inside CFC-11-eq), CO
# is passed as zero (rrtmg_lw_rad.f90; the LW code has a CO band), and RRTMG
# has no CF4 or NO2 absorber.
CAM6_ZERO_GASES = ("CFC_22", "CCl4", "CF4", "CO", "NO2")


def adapt_cam6_lbc(ds) -> object:
    """CAM6 lower-boundary GHG file -> the deck GHG Dataset as CAM6's
    radiation sees it: the five species (``CFC_11`` = CFC-11-EQUIVALENT) and
    explicit zeros for :data:`CAM6_ZERO_GASES`, so the loader does not fall
    back to its fixed present-day means.  Latitude mean is cos-weighted (the
    file is latitude-uniform to round-off)."""
    import xarray as xr

    missing = [v for v in (*CAM6_LBC_VARS.values(), "date", "lat") if v not in ds]
    if missing:
        raise ValueError(f"not a CAM6 LBC GHG file: missing {missing}")
    years = _annual_midyear_from_yyyymmdd(ds["date"].values)
    if np.any(np.diff(years) <= 0):
        raise ValueError("CAM6 LBC date axis is not strictly increasing")
    w = np.cos(np.deg2rad(np.asarray(ds["lat"].values, dtype=np.float64)))
    data_vars = {}
    for gas, var in CAM6_LBC_VARS.items():
        if ds[var].dims != ("time", "lat"):
            raise ValueError(f"CAM6 LBC {var!r} dims {ds[var].dims}, expected (time, lat)")
        if str(ds[var].attrs.get("units", "")).strip() != "mol/mol":
            raise ValueError(f"CAM6 LBC {var!r} units are not mol/mol")
        values = (np.asarray(ds[var].values, dtype=np.float64) * w).sum(1) / w.sum()
        long_name = (f"{gas} mole fraction (CAM6 {var})" if gas != "CFC_11" else
                     "CFC-11-EQUIVALENT mole fraction (CAM6 CFC11eq_LBC: other "
                     "halocarbons except CFC-12 folded in)")
        data_vars[gas] = (("time", "lat", "lon"), values.reshape(-1, 1, 1),
                          {"units": "mol/mol", "long_name": long_name})
    for gas in CAM6_ZERO_GASES:
        data_vars[gas] = (("time", "lat", "lon"), np.zeros((years.size, 1, 1)),
                          {"units": "mol/mol",
                           "long_name": f"{gas}: zero, as CAM6 RRTMG"})
    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": ("time", years, {"units": "year as %Y.%f"}),
            "lat": ("lat", np.array([0.0], dtype=np.float64)),
            "lon": ("lon", np.array([0.0], dtype=np.float64)),
        },
        attrs={"source": "scripts/data/adapt_cmip6_ghg.py --cam6-lbc-file",
               "comment": "CAM6 LBC annual global means as CAM6 RRTMG uses "
                          "them: CFC_11 = cfc11eq; CFC_22, CCl4, CF4, CO, NO2 "
                          "explicit zeros"},
    )


def _match_in_dir(in_dir: Path) -> dict:
    """Map each gas to a file in ``in_dir`` by its CF variable name in the
    filename (input4MIPs names encode the variable), else by a substring."""

    files = sorted(glob.glob(str(in_dir / "*.nc")))
    out: dict = {}
    for gas, cf_var in _ALL_GAS_TO_CFVAR.items():
        # input4MIPs filenames use the hyphenated variable id.
        stem = cf_var.replace("_", "-")
        hit = next((f for f in files if stem in Path(f).name), None)
        if hit is None:
            # fall back: open each and check the variable is present.
            for f in files:
                try:
                    with _open(f) as ds:
                        if cf_var in ds.variables:
                            hit = f
                            break
                except Exception:
                    continue
        if hit is not None:
            out[gas] = _open(hit)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", type=Path, default=None,
                   help="Directory of per-gas input4MIPs files (auto-matched).")
    for flag in FLAG_TO_GAS:
        p.add_argument(f"--{flag}", type=Path, default=None,
                       help=f"Explicit {FLAG_TO_GAS[flag]} input4MIPs file.")
    p.add_argument("--cesm-file", type=Path, default=None,
                   help="CESM single-file GHG (atm/cam/ggas/GHG_CMIP-*.nc).")
    p.add_argument("--cam6-lbc-file", type=Path, default=None,
                   help="CAM6 lower-boundary GHG file (atm/waccm/lb/LBC_*.nc): "
                        "the gas set CAM6's radiation sees.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output merged GHG NetCDF (deck --ghg-file).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import xarray as xr

    args = parse_args(argv)
    _single = [(f, a) for f, a in (("cesm_file", adapt_cesm_ghg),
                                   ("cam6_lbc_file", adapt_cam6_lbc))
               if getattr(args, f) is not None]
    if _single:
        _others = [f for f in ("in_dir", *FLAG_TO_GAS)
                   if getattr(args, f.replace("-", "_"), None) is not None]
        if _others or len(_single) > 1:
            raise SystemExit("--cesm-file / --cam6-lbc-file cannot be combined "
                             f"with each other or with {_others}")
        with xr.open_dataset(getattr(args, _single[0][0]), decode_times=False) as ds:
            merged = _single[0][1](ds)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_netcdf(args.out)
        yrs = np.asarray(merged["time"].values)
        print(f"Wrote {args.out} ({yrs.size} years, {yrs[0]:.1f}->{yrs[-1]:.1f})")
        return 0
    if args.in_dir is not None:
        per_gas = _match_in_dir(args.in_dir)
    else:
        per_gas = {}
        for flag, gas in FLAG_TO_GAS.items():
            path = getattr(args, flag)
            if path is not None:
                per_gas[gas] = _open(path)
    if not per_gas:
        print("No input files (pass --in-dir or the per-gas flags).",
              file=sys.stderr)
        return 2

    try:
        merged = merge_ghg(per_gas)
    finally:
        for ds in per_gas.values():
            ds.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_netcdf(args.out)
    yrs = np.asarray(merged["time"].values)
    print(f"Wrote {args.out} ({yrs.size} years, {yrs[0]:.1f}->{yrs[-1]:.1f}; "
          f"vars {list(merged.data_vars)})")
    print("Consume: run_amip_smoke_deck.py --ghg-forcing external "
          f"--ghg-file {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

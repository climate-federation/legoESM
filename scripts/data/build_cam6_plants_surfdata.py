"""Surface file of the two-leaf land with the plants of an original CAM6/CLM5 run.

Cover, leaf area, stem area and heights of every plant type come from the run's own land
restarts (``*.clm2.r.*``, first of each month); soil, cover classes and every other field stay
those of ``--base`` (the harmonized surface file, on the original's own 0.9 x 1.25 degree grid).

Types 0 (bare ground) to 14 are CLM's natural ones, 15 collects its C3 crops and 16 its C4
crops (``c3psn`` of the parameter file).  A month is the mean of the restarts at its two ends,
weighted with the type's area; January takes the first and the thirteenth month too, so that
the year closes.  The cover is that of 1 July.  A type a cell does not have stays missing, so
that a regridding skips it.  Cells without plants in the original keep the base file's values.

Cover keeps the base file's rule: percent of the grid cell, adding up to its soil-covered part
``f_land``; the cell's lakes and glaciers stay the base file's, unless ``--cover`` names the run's
own surface and domain files: then soil, lakes and glaciers are the percentages of its land part
times the land share it ran with, so that its ice shelves are ice and no land of the run is left
without cover.  The land model reads the shares of the types only.  Irrigated crops bring their leaves, not their water: this land does not
irrigate (the original of 1979 does, with up to 30 W/m2 of evaporation over northwest India in
May and 1 W/m2 over all land).

With ``--deposition`` the file also gets the soot and dust that fell on the land in each month
(``BCDEP``, ``DSTDEP`` of the run's monthly land history), which darken the snow.  With
``--slope`` as well: the share of the soil that is saturated in each month (``FSAT`` of the
same files) and the mean slope of the ground (``SLOPE`` of the run's surface file), which
decide what runs off and what stands on the ground.

    python build_cam6_plants_surfdata.py --base SURF.nc --param clm5_params.nc --out OUT.nc \\
        --restarts r.1979-01-01.nc r.1979-02-01.nc ... r.1980-02-01.nc \\
        --deposition h0.1979-01.nc ... h0.1979-12.nc --slope surfdata.nc \\
        --cover surfdata.nc domain.lnd.nc
"""
from __future__ import annotations

import argparse

import netCDF4 as nc
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from legoesm.grids.surfdata_schema import with_organic_carbon_pct

N_TYPES = 17
C3_CROP, C4_CROP = 15, 16
FIELDS = {"monthly_lai": "tlai", "monthly_sai": "tsai",
          "monthly_height_top": "htop", "monthly_height_bot": "hbot"}
DEPOSITION = {"soot_deposition": "BCDEP", "dust_deposition": "DSTDEP"}
_N_CLM, _SOIL, _CROP = 79, 1, 2          # CLM5's plant types; its land units with plants
_MIN_AREA = 1e-9                         # share of a grid cell below which a type is absent


def _values(ds, name):
    x = np.ma.filled(ds[name][:].astype(float), np.nan)
    return x.reshape(x.shape[0], -1)[:, 0]


def types_of_restart(path, c3psn, shape):
    """``(area, {field: area x value})``, each ``(lat, lon, 17)``; area as a share of the cell."""
    with nc.Dataset(path) as ds:
        clm = _values(ds, "pfts1d_itypveg").astype(int)
        area = _values(ds, "pfts1d_wtxy")
        use = ((_values(ds, "pfts1d_active") == 1) & (area > 0.0) & (clm < _N_CLM)
               & np.isin(_values(ds, "pfts1d_ityplun"), (_SOIL, _CROP)))
        clm, area = clm[use], area[use]
        kind = np.where(clm < C3_CROP, clm, np.where(c3psn[clm] > 0.5, C3_CROP, C4_CROP))
        row = _values(ds, "pfts1d_jxy")[use].astype(int) - 1
        col = _values(ds, "pfts1d_ixy")[use].astype(int) - 1
        at = np.ravel_multi_index((row, col, kind), (*shape, N_TYPES))

        def total(x):
            return np.bincount(at, np.nan_to_num(x), np.prod(shape) * N_TYPES).reshape(*shape, N_TYPES)

        return total(area), {out: total(area * _values(ds, v)[use]) for out, v in FIELDS.items()}


def replace_plants(base, restarts):
    """``base`` (xarray) with the plants of the 14 ``restarts`` (``types_of_restart``)."""
    if len(restarts) != 14:
        raise ValueError(f"need the restarts of 14 months' first days, got {len(restarts)}")
    area = restarts[6][0]                                        # 1 July
    total = area.sum(-1)
    plants = total > 1e-6
    out = base.copy(deep=True)
    share = np.moveaxis(area / np.where(plants, total, 1.0)[..., None], -1, 0)
    out["pft_frac"].values[0] = np.where(
        plants, share * np.nan_to_num(base["f_land"].values[0]), np.nan_to_num(base["pft_frac"].values[0]))
    for name in FIELDS:
        for month in range(12):
            ends = [restarts[k] for k in ((0, 1, 12, 13) if month == 0 else (month, month + 1))]
            weight, value = sum(a for a, _ in ends), sum(f[name] for _, f in ends)
            mean = np.where(weight > _MIN_AREA, value / np.maximum(weight, _MIN_AREA), np.nan)
            out[name].values[month] = np.where(plants, np.moveaxis(mean, -1, 0), base[name].values[month])
    return out


def _nearest_known(surface, values, known):
    """``values`` ``(..., lat, lon)``, where not ``known`` those of the nearest known cell."""
    lat, lon = np.meshgrid(*(np.radians(surface[k].values) for k in ("lat", "lon")), indexing="ij")
    at = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    out = values.copy()
    out[..., ~known] = values[..., known][..., cKDTree(at[known]).query(at[~known])[1]]
    return out


def with_cover(base, surfdata, domain):
    """``base`` with the soil, lakes and glaciers of the run's ``surfdata`` on the land share of
    its ``domain`` file, percent of the grid cell.  The soil is bare until the run's plants come."""
    at = np.meshgrid(base["lat"].values, base["lon"].values, indexing="ij")
    with nc.Dataset(surfdata) as ds, nc.Dataset(domain) as dom:
        for path, own in ((surfdata, (ds["LATIXY"], ds["LONGXY"])), (domain, (dom["yc"], dom["xc"]))):
            if any(x.shape != a.shape or np.abs(x[:] - a).max() > 1e-3 for x, a in zip(own, at)):
                raise ValueError(f"{path}: not on the grid of --base")
        share = np.ma.filled(dom["frac"][:].astype(float), 0.0)
        lake, ice = (np.ma.filled(ds[k][:].astype(float), 0.0) for k in ("PCT_LAKE", "PCT_GLACIER"))
    if (lake + ice).max() > 100.0 + 1e-6:
        raise ValueError(f"{surfdata}: lakes and glaciers cover more than the whole land of a cell")
    out, soil = base.copy(deep=True), np.maximum(100.0 - lake - ice, 0.0)
    out["pft_frac"].values[0] = 0.0
    out["pft_frac"].values[0, 0] = share * soil
    for name, x in (("f_land", soil), ("f_lake", lake), ("f_glacier", ice)):
        out[name].values[0] = share * x
    return out


def with_deposition(surface, history):
    """``surface`` with the soot and dust of 12 monthly ``history`` files, January first; the
    sea takes the nearest land's, for coastal cells of a model with another coast."""
    dims = (surface["monthly_lai"].dims[0], "lat", "lon")
    for m, path in enumerate(history):
        with nc.Dataset(path) as ds:
            if int(ds["mcdate"][0]) // 100 % 100 != (m + 1) % 12 + 1:       # written as the month ends
                raise ValueError(f"{path}: ends on {int(ds['mcdate'][0])}, expected month {m + 1} of the year")
            for k in ("lat", "lon"):
                if ds[k].shape != surface[k].shape or np.abs(ds[k][:] - surface[k].values).max() > 1e-3:
                    raise ValueError(f"{path}: {k} is not that of --base")
    for name, var in DEPOSITION.items():
        months = []
        for path in history:
            with nc.Dataset(path) as ds:
                if ds[var].units.replace(" ", "") not in ("kg/m^2/s", "kg/m2/s"):
                    raise ValueError(f"{path}: {var} in {ds[var].units!r}, expected kg/m^2/s")
                months.append(np.ma.filled(ds[var][0].astype(float), np.nan))
                land = np.ma.filled(ds["landfrac"][:], 0.0) > 0.0
                if not np.isfinite(months[-1][land]).all():
                    raise ValueError(f"{path}: {var} is missing over land")
        surface[name] = (dims, _nearest_known(surface, np.stack(months), land), {"units": "kg m-2 s-1"})
    return surface


def with_wet_ground(surface, history, slope):
    """``surface`` with the saturated share of the soil in each of the 12 months of ``history``
    (files checked by :func:`with_deposition`) and the mean slope of the surface file ``slope``;
    ice, lakes and sea take the nearest soil's."""
    months = []
    for path in history:
        with nc.Dataset(path) as ds:
            months.append(np.ma.filled(ds["FSAT"][0].astype(float), np.nan))
    months = np.stack(months)
    soil = np.isfinite(months).all(0)
    with nc.Dataset(slope) as ds:
        if ds["SLOPE"].units != "degrees":
            raise ValueError(f"{slope}: SLOPE in {ds['SLOPE'].units!r}, expected degrees")
        for k, x in (("lat", ds["LATIXY"][:, 0]), ("lon", ds["LONGXY"][0])):
            if x.shape != surface[k].shape or np.abs(x - surface[k].values).max() > 1e-3:
                raise ValueError(f"{slope}: {k} is not that of --base")
        tilt = np.ma.filled(ds["SLOPE"][:].astype(float), np.nan)
    surface["saturated_area"] = ((surface["monthly_lai"].dims[0], "lat", "lon"),
                                 _nearest_known(surface, months, soil), {"units": "1"})
    surface["topographic_slope"] = (("lat", "lon"), _nearest_known(surface, tilt, soil), {"units": "degree"})
    return surface


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--param", required=True, help="clm5_params file of the run (c3psn)")
    p.add_argument("--restarts", required=True, nargs=14, help="*.clm2.r.* of 14 months' first days, in order")
    p.add_argument("--deposition", nargs=12, help="*.clm2.h0.* of January to December")
    p.add_argument("--slope", help="surface file of the run (SLOPE); needs --deposition")
    p.add_argument("--cover", nargs=2, metavar=("SURFDATA", "DOMAIN"),
                   help="surface and domain file of the run: its soil, lakes, glaciers and land share")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.slope and not a.deposition:
        raise SystemExit("--slope needs the monthly history of --deposition")
    base = with_organic_carbon_pct(xr.load_dataset(a.base, decode_times=False))
    if base["pft_frac"].shape[0] != 1:
        raise SystemExit("--base must hold one year of plant cover")
    with nc.Dataset(a.param) as ds:
        c3psn = np.ma.filled(ds["c3psn"][:].astype(float), 1.0).reshape(-1)[:_N_CLM]
    shape = (base.sizes["lat"], base.sizes["lon"])
    with nc.Dataset(a.restarts[0]) as ds:
        row, col = (_values(ds, f"pfts1d_{k}xy").astype(int) - 1 for k in "ji")
        off = max(np.nanmax(np.abs(_values(ds, "pfts1d_lat") - base["lat"].values[row])),
                  np.nanmax(np.abs(_values(ds, "pfts1d_lon") % 360 - base["lon"].values[col])))
    if off > 1e-3:
        raise SystemExit(f"the restarts are on another grid than --base (up to {off:.3f} degrees apart)")
    if a.cover:
        base = with_cover(base, *a.cover)
    out = replace_plants(base, [types_of_restart(r, c3psn, shape) for r in a.restarts])
    out.attrs["source"] = f"{base.attrs.get('source', a.base)}; plants of {a.restarts[0]} ... {a.restarts[-1]}"
    if a.cover:
        out.attrs["source"] += f"; soil, lakes and glaciers of {a.cover[0]} on the land of {a.cover[1]}"
    if a.deposition:
        out = with_deposition(out, a.deposition)
        out.attrs["source"] += f"; soot and dust of {a.deposition[0]} ... {a.deposition[-1]}"
    if a.slope:
        out = with_wet_ground(out, a.deposition, a.slope)
        out.attrs["source"] += f"; saturated soil of the same files, slope of {a.slope}"
    out.to_netcdf(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

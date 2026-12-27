"""Write a geography file (legoesm.grids.geography) for an idealized or the
present-day Earth.

Idealized shapes (Enderton & Marshall 2009, JAS 66, 1593: ocean flat 5.2 km,
barriers one model cell wide, pole to pole, land not protruding):
  aquaplanet  all ocean
  ridge       one barrier along --barrier-lon
  eqpas       ridge with a gap 20S-20N
  drake       ridge with a gap south of 40S
  box         a flat (elevation 0) land box --box LAT0 LAT1 LON0 LON1
present_day   --elevation-file (ETOPO) + --land-mask-file (sftlf) [+ --clm-surfdata]
              copied unchanged (land fraction on its own lat_lf/lon_lf), so the
              legacy regrid reproduces --topography + --land-mask-file bitwise.
deepmip_eocene  --elevation-file = the DeepMIP-Eocene Phase 2 51 Ma paleogeography
              (Lunt et al. 2026, GMD 19, 6143; Zenodo 10.5281/zenodo.21066096),
              sha256-checked against the MANIFEST.txt beside it; land = elevation > 0,
              no ice sheets, uniform grass (no land map).

    python scripts/data/make_geography.py ridge --barrier-lon 0 -o ridge.nc
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

# --- Enderton & Marshall (2009) benchmark geometry ---
_OCEAN_DEPTH_M = 5200.0
_EQPAS_GAP_LAT = 20.0
_DRAKE_GAP_LAT = -40.0
# --- idealized source grid (VOTED V8) ---
_SRC_DEG = 0.25
_BARRIER_VERTEX_DEG = 1.0
# --- present-day elevation units accepted as metres (VOTED V15) ---
_METRE_UNITS = ("", "m", "meter", "meters", "metre", "metres")
# --- DeepMIP-Eocene Phase 2 source file layout (votes D1-D5 2026-12-15) ---
_DEEPMIP_VAR = "topo"
_DEEPMIP_MANIFEST = "MANIFEST.txt"
# the 51 Ma standard geography (Zenodo 21066096), not the PETM file beside it
_DEEPMIP_SHA256 = "1347f81cae00c8830c22156caf424838af2be71e96e413b5e2a427ddf40634e8"


def _source_grid():
    lat = np.arange(-90.0 + _SRC_DEG / 2, 90.0, _SRC_DEG)
    lon = np.arange(_SRC_DEG / 2, 360.0, _SRC_DEG)
    return lat, lon


def _meridian(lon_deg, lat0, lat1):
    n = int(round(abs(lat1 - lat0) / _BARRIER_VERTEX_DEG)) + 1
    return np.linspace(lat0, lat1, n), np.full(n, float(lon_deg))


def idealized(shape, *, barrier_lon=None, box=None):
    import xarray as xr
    from legoesm.grids.geography import GEOGRAPHY_VERSION
    lat, lon = _source_grid()
    elev = np.full((lat.size, lon.size), -_OCEAN_DEPTH_M)
    data = {}
    lines = {"aquaplanet": [], "box": [],
             "ridge": [(-90.0, 90.0)],
             "eqpas": [(-90.0, -_EQPAS_GAP_LAT), (_EQPAS_GAP_LAT, 90.0)],
             "drake": [(_DRAKE_GAP_LAT, 90.0)]}[shape]
    if lines:
        if barrier_lon is None:
            raise ValueError(f"{shape} needs --barrier-lon")
        segs = [_meridian(barrier_lon, a, b) for a, b in lines]
        nv = max(s[0].size for s in segs)
        bl = np.full((len(segs), nv), np.nan)
        bo = np.full((len(segs), nv), np.nan)
        for k, (la, lo) in enumerate(segs):
            bl[k, :la.size], bo[k, :lo.size] = la, lo
        data["barrier_lat"] = (("barrier", "vertex"), bl, {"units": "degrees_north"})
        data["barrier_lon"] = (("barrier", "vertex"), bo, {"units": "degrees_east"})
    if shape == "box":
        if box is None:
            raise ValueError("box needs --box LAT0 LAT1 LON0 LON1")
        la0, la1, lo0, lo1 = box
        if not (la0 < la1 and lo0 % 360.0 < lo1 % 360.0):
            raise ValueError("box needs LAT0 < LAT1 and LON0 < LON1 (mod 360, no seam wrap)")
        inside = ((lat[:, None] >= la0) & (lat[:, None] <= la1)
                  & (lon[None, :] >= lo0 % 360.0) & (lon[None, :] <= lo1 % 360.0))
        elev = np.where(inside, 0.0, elev)
        data["land_fraction"] = (("lat", "lon"), inside.astype(np.float64))
    data["elevation"] = (("lat", "lon"), elev, {"units": "m"})
    return xr.Dataset(data, coords={"lat": lat, "lon": lon},
                      attrs={"legoesm_geography_version": GEOGRAPHY_VERSION,
                             "shape": shape})


def present_day(elevation_file, land_mask_file, clm_surfdata=""):
    import xarray as xr
    from legoesm.grids.geography import GEOGRAPHY_VERSION
    from legoesm.grids.topography import detect_elevation_variables
    e = xr.open_dataset(elevation_file)
    ev, la, lo = detect_elevation_variables(e)
    elev = e[ev].rename({la: "lat", lo: "lon"}) if (la, lo) != ("lat", "lon") else e[ev]
    elev = elev.reset_coords(drop=True)
    units = str(elev.attrs.get("units", ""))
    if units not in _METRE_UNITS:
        raise ValueError(f"elevation {ev!r} in {elevation_file} has units {units!r}, "
                         f"not metres {_METRE_UNITS}")
    elev.attrs = {"units": "m"}
    m = xr.open_dataset(land_mask_file)
    names = set(m.data_vars) | set(m.coords)
    mv = next((c for c in ("sftlf", "lsm", "land_sea_mask", "land",
                           "land_area_fraction", "LSM") if c in names), list(m.data_vars)[0])
    mla = next(c for c in ("lat", "latitude", "y", "Y") if c in names)
    mlo = next(c for c in ("lon", "longitude", "x", "X") if c in names)
    f = m[mv]
    while f.ndim > 2:
        f = f.isel({f.dims[0]: 0})
    # the land-mask loader's own steps, in its order (NaN -> 0, then % -> fraction)
    x = np.where(np.isnan(f.values.astype(np.float64)), 0.0, f.values.astype(np.float64))
    if np.nanmax(x) > 1.5:
        x = x / 100.0
    lf = xr.DataArray(x, dims=("lat_lf", "lon_lf"),
                      coords={"lat_lf": m[mla].values, "lon_lf": m[mlo].values})
    ds = xr.Dataset({"elevation": elev, "land_fraction": lf},
                    attrs={"legoesm_geography_version": GEOGRAPHY_VERSION,
                           "shape": "present_day", "elevation_source": str(elevation_file),
                           "land_mask_source": str(land_mask_file)})
    if clm_surfdata:
        c = xr.open_dataset(clm_surfdata)
        clash = (set(c.variables) | set(c.dims)) & (set(ds.variables) | set(ds.dims))
        if clash:
            raise ValueError(f"CLM surfdata names clash with the geography: {sorted(clash)}")
        ds = ds.merge(c)
        ds.attrs["clm_surfdata_source"] = str(clm_surfdata)
    return ds


def deepmip_eocene(path, *, expected_sha256=_DEEPMIP_SHA256):
    """The DeepMIP-Eocene Phase 2 paleogeography as a geography dataset:
    sha256 must match the sibling MANIFEST.txt and the pinned 51 Ma file
    (``expected_sha256``); the duplicated +180 column
    (identical to -180, else refused) is dropped and longitudes moved to
    [0, 360)."""
    import hashlib
    from pathlib import Path

    import xarray as xr
    from legoesm.grids.geography import GEOGRAPHY_VERSION
    p = Path(path)
    man = p.parent / _DEEPMIP_MANIFEST
    if not man.is_file():
        raise ValueError(f"{man} not found: the DeepMIP file cannot be checksum-verified")
    want = {w[1]: w[0] for w in (ln.split() for ln in man.read_text().splitlines())
            if len(w) == 2 and len(w[0]) == 64}
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if want.get(p.name) != got:
        raise ValueError(f"{p.name}: sha256 {got} does not match {man} "
                         f"({want.get(p.name, 'not listed')})")
    if got != expected_sha256:
        raise ValueError(f"{p.name}: sha256 {got} is not the DeepMIP-Eocene Phase 2 "
                         f"51 Ma paleogeography ({expected_sha256})")
    with xr.open_dataset(p) as src:
        t = src[_DEEPMIP_VAR].load().transpose("lat", "lon")
    units = str(t.attrs.get("units", ""))
    if units not in _METRE_UNITS:
        raise ValueError(f"{_DEEPMIP_VAR} units {units!r} are not metres")
    lon = t["lon"].values
    if not (lon[0] == -180.0 and lon[-1] == 180.0
            and np.array_equal(t.values[:, 0], t.values[:, -1])):
        raise ValueError("expected a -180..180 longitude axis whose +/-180 columns are identical")
    t = t.isel(lon=slice(0, -1))
    t = t.assign_coords(lon=t["lon"] % 360.0).sortby("lon").sortby("lat")
    elev = xr.DataArray(t.values.astype(np.float64), dims=("lat", "lon"),
                        coords={"lat": t["lat"].values, "lon": t["lon"].values},
                        attrs={"units": "m"})
    return xr.Dataset({"elevation": elev},
                      attrs={"legoesm_geography_version": GEOGRAPHY_VERSION,
                             "shape": "deepmip_eocene", "elevation_source": str(p),
                             "elevation_sha256": got})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shape", choices=("aquaplanet", "ridge", "eqpas", "drake", "box",
                                      "present_day", "deepmip_eocene"))
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--barrier-lon", type=float, default=None)
    ap.add_argument("--box", type=float, nargs=4, default=None,
                    metavar=("LAT0", "LAT1", "LON0", "LON1"))
    ap.add_argument("--elevation-file", default="")
    ap.add_argument("--land-mask-file", default="")
    ap.add_argument("--clm-surfdata", default="")
    a = ap.parse_args(argv)
    if a.shape == "present_day":
        if not (a.elevation_file and a.land_mask_file):
            ap.error("present_day needs --elevation-file and --land-mask-file")
        ds = present_day(a.elevation_file, a.land_mask_file, a.clm_surfdata)
    elif a.shape == "deepmip_eocene":
        if not a.elevation_file:
            ap.error("deepmip_eocene needs --elevation-file")
        ds = deepmip_eocene(a.elevation_file)
    else:
        ds = idealized(a.shape, barrier_lon=a.barrier_lon,
                       box=None if a.box is None else tuple(a.box))
    ds.to_netcdf(a.output)
    from legoesm.grids.geography import open_geography
    open_geography(a.output).close()
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

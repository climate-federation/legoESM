"""Monthly burned area on a model grid: written once per input product, read by the land driver."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from legoesm.grids.regridding import conservative_regrid_latlon

_COORD_ATOL_DEG = 1e-3


def burned_share_of_land(burned, native_land, native_lat, native_lon, lat, lon):
    """Share of the land that burns: a native burned share of whole cells ``(..., nlat, nlon)`` put on
    the ``lat`` x ``lon`` model grid (degrees, cell centres), burned area over native land area.

    ``native_land`` is the land share of the native cells.  Model cells without native land get 0.
    """
    burned, native_land = np.asarray(burned, float), np.asarray(native_land, float)
    if not (np.all(np.isfinite(burned)) and np.all(burned >= 0) and np.all((native_land >= 0) & (native_land <= 1))):
        raise ValueError("burned area must be finite and not negative, land shares between 0 and 1")
    mean = lambda x: np.asarray(conservative_regrid_latlon(x, native_lat, native_lon, lat, lon))    # over whole cells
    land = mean(native_land)
    shares = [np.where(land > 0, mean(b) / np.where(land > 0, land, 1.), 0.) for b in burned.reshape((-1,) + native_land.shape)]
    return np.reshape(shares, burned.shape[:-2] + land.shape)


def check_grid(ds, path, lat_deg, lon_deg):
    """Raises unless the open file ``ds`` with 1-D ``lat``, ``lon`` has its cells where the columns of the run are."""
    lat, lon = (g.ravel() for g in np.meshgrid(ds["lat"][:], ds["lon"][:], indexing="ij"))
    if lat.shape != np.shape(lat_deg) or not (
            np.allclose(lat, lat_deg, atol=_COORD_ATOL_DEG, rtol=0)
            and np.allclose((lon - lon_deg + 180.) % 360. - 180., 0., atol=_COORD_ATOL_DEG)):
        raise ValueError(f"{path} is not on the grid of the run")


def load_dead_trees(path, lat_deg, lon_deg) -> np.ndarray:
    """Share of the trees that die where it burns, ``(column,)``, from the file of :func:`load_burned_area`."""
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        check_grid(ds, path, lat_deg, lon_deg)
        if "dead_trees" not in ds.variables:
            raise ValueError(f"{path}: no dead_trees; write the file again with scripts/data/build_burned_area.py")
        return np.ma.filled(ds["dead_trees"][:].astype(float), np.nan).ravel()


def load_burned_area(path, years: Sequence[int], lat_deg, lon_deg) -> np.ndarray:
    """Share of the land that burns, ``(year, month, column)``, for columns at ``lat_deg``, ``lon_deg``.

    The file holds ``burned_area(year, month, lat, lon)`` on the run's own grid.  Raises on another
    grid, a missing year, and any value outside [0, 1): the fire step has no use for a clipped one.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        check_grid(ds, path, lat_deg, lon_deg)
        have = np.asarray(ds["year"][:]).tolist()
        missing = [y for y in years if y not in have]
        if missing:
            raise ValueError(f"{path}: no burned area for years {missing}")
        table = np.stack([np.ma.filled(ds["burned_area"][have.index(y)], np.nan).astype(float).reshape(12, -1) for y in years])
    if not np.all((table >= 0) & (table < 1)):
        raise ValueError(f"{path}: burned shares must lie in [0, 1)")
    return table

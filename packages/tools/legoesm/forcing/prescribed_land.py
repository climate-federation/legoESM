"""Prescribed land surface boundary (atmosphere-only AMIP on the MPAS lane).

A monthly climatology of the land skin temperature, the land turbulent heat
fluxes and (optionally) the land albedo stands in for the interactive land
model: the atmosphere receives them through the SAME hand-off channels the
multilayer land uses on that lane (``T_sfc`` and ``sfc_albedo`` blended over
the land fraction, ``forcing["shflx_land"]`` / ``["lhflx_land"]`` /
``["evap_land"]``), read from a file instead of solved.  Which of them are
handed over is ``ExperimentConfig.land_prescribed_channels``.

File contract (written by ``scripts/data/build_era5_prescribed_land.py``):
static ``land_fraction`` [1] and regular lat-lon ``ts`` [K], ``hfss`` and ``hfls`` [W m-2, ``positive='up'``:
POSITIVE UPWARD, out of the surface into the atmosphere -- the model's land
flux convention], optional ``albedo`` [1, in [0, 1]], on a ``time`` axis of at
most 12 mid-month days of a 365-day climatological year (0 = 1 January 00:00).
Optional ``z0m`` [m, > 0]: the momentum roughness length (ERA5 ``fsr``), read
only under ``ExperimentConfig.land_prescribed_z0m_from_file``.

State regridding reuses the AMIP SST/SIC owner (``regrid_monthly_latlon_to_grid``,
bilinear); time interpolation reuses its cyclic mid-month bracket
(``climatology_interp_indices``, linear, closing the December-January seam).
Fluxes instead use source-land-area deposition into target land catchments,
preserving signed integrals. This is first-order point-catchment geometry,
not exact polygon overlap; uncovered target land receives zero flux. Global
regridding precedes MPI slicing. Time interpolation and setup run host-side.
"""
from __future__ import annotations

import os
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm.core.time_utils import climatology_interp_indices
from legoesm.grids.regridding import regrid_monthly_latlon_to_grid
from legoesm.core.time_utils import NOLEAP_DAYS_PER_YEAR

REQUIRED_VARS = ("ts", "hfss", "hfls")
OPTIONAL_VARS = ("albedo",)
# Units the file must declare (the builder writes exactly these).
_UNITS = {"ts": "K", "hfss": "W m-2", "hfls": "W m-2", "albedo": "1", "z0m": "m"}
_UPWARD_FLUXES = ("hfss", "hfls")
# climatology_interp_indices wraps on the 365-day year only for <= 12 records.
_MAX_RECORDS = 12
# Coordinate regularity checks (numerical input tolerances, degrees for atol).
_COORD_RTOL = 1e-5
_COORD_ATOL_DEG = 1e-8
# Each source cell is split n x n before flux deposition: with whole cells a
# 1-degree file leaves 5 % of the interior land cells of the 40,962-cell mesh
# without flux (uniform field rms error 39 %; 1.8 % at n = 8; CLM land mask).
_FLUX_SUBCELLS = 8


class PrescribedLand(NamedTuple):
    times_doy: np.ndarray   # (ntime,) mid-month anchors, days of a 365-day year
    ts: np.ndarray          # (ntime, ncol) skin temperature [K]
    hfss: np.ndarray        # (ntime, ncol) sensible heat flux [W m-2], positive up
    hfls: np.ndarray        # (ntime, ncol) latent heat flux [W m-2], positive up
    path: str
    albedo: np.ndarray | None = None   # (ntime, ncol) broadband albedo [1], or None
    z0m: np.ndarray | None = None      # (ntime, ncol) momentum roughness [m], or None


def load_prescribed_land(path: str, grid, *, land_fraction=None,
                         load_z0m: bool = False) -> PrescribedLand:
    """Read the climatology file and regrid every record onto ``grid``'s
    columns. Explicit target land_fraction and grid.areaCell are required.
    Raises on a missing file, a missing variable, a wrong unit or
    flux sign convention, a time axis that is not a <= 12-record climatology
    inside one 365-day year, non-finite values, or an albedo outside [0, 1].
    ``load_z0m`` reads and validates the optional roughness channel, including
    after bilinear regridding (which can extrapolate near the poles). When
    false, the channel is ignored, including its units and values."""
    import xarray as xr

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"land_prescribed_flux_file {path!r} does not exist (build it with "
            "scripts/data/build_era5_prescribed_land.py)")
    ds = xr.open_dataset(path, decode_times=False)
    try:
        missing = [v for v in REQUIRED_VARS if v not in ds]
        if missing:
            raise KeyError(
                f"{path}: missing variables {missing}; expected {REQUIRED_VARS}")
        if "land_fraction" not in ds:
            raise KeyError(f"{path}: missing land_fraction (rebuild coastal-safe forcing)")
        if ds["land_fraction"].attrs.get("units") != "1":
            raise ValueError(f"{path}: land_fraction must carry units='1'")
        source_land = np.asarray(ds["land_fraction"].values, dtype=np.float64)
        present = REQUIRED_VARS + tuple(v for v in OPTIONAL_VARS if v in ds)
        if load_z0m and "z0m" in ds:
            present += ("z0m",)
        for v in present:
            units = str(ds[v].attrs.get("units", ""))
            if units != _UNITS[v]:
                raise ValueError(
                    f"{path}: {v} must carry units={_UNITS[v]!r}; got {units!r}")
        for v in _UPWARD_FLUXES:
            if str(ds[v].attrs.get("positive", "")).lower() != "up":
                raise ValueError(
                    f"{path}: {v} must carry positive='up' (model land-flux "
                    f"convention); got {ds[v].attrs.get('positive')!r}")
        times = np.asarray(ds["time"].values, dtype=np.float64)
        if (times.ndim != 1 or not 2 <= times.size <= _MAX_RECORDS
                or not np.all(np.isfinite(times))
                or np.any(np.diff(times) <= 0)):
            raise ValueError(
                f"{path}: time axis must be 2..{_MAX_RECORDS} strictly "
                f"increasing climatological records, got {times}")
        if times[0] < 0.0 or times[-1] >= NOLEAP_DAYS_PER_YEAR:
            raise ValueError(
                f"{path}: time anchors must lie in [0, {NOLEAP_DAYS_PER_YEAR}) "
                f"days of the climatological year, got [{times[0]}, {times[-1]}]")
        lat = np.asarray(ds["lat"].values, dtype=np.float64)
        lon = np.asarray(ds["lon"].values, dtype=np.float64)
        for axis in (lat, lon):
            if axis.ndim != 1 or axis.size < 2 or not np.all(np.isfinite(axis)):
                raise ValueError(f"{path}: requires finite regular lat/lon axes")
            delta = np.diff(axis)
            if (not (np.all(delta > 0) or np.all(delta < 0))
                    or not np.allclose(delta, delta[0], rtol=_COORD_RTOL, atol=_COORD_ATOL_DEG)):
                raise ValueError(f"{path}: requires regular lat/lon axes")
        if np.any((lat < -90.0) | (lat > 90.0)):
            raise ValueError(f"{path}: latitude must lie within [-90, 90]")
        if np.any(np.diff(lon) <= 0) or lon[0] < 0.0 or lon[-1] >= 360.0:
            # the shared regridder maps targets into [0, 360): a -180..180
            # axis would extrapolate every column east of 180 E silently
            raise ValueError(
                f"{path}: lon must be strictly increasing within [0, 360), got "
                f"[{lon[0]}, {lon[-1]}]")
        if (source_land.shape != (lat.size, lon.size)
                or not np.all(np.isfinite(source_land))
                or np.any((source_land < 0) | (source_land > 1))):
            raise ValueError(f"{path}: invalid land_fraction")
        fields = {}
        for v in present:
            arr = np.asarray(ds[v].values, dtype=np.float64)
            if arr.shape != (times.size, lat.size, lon.size):
                raise ValueError(
                    f"{path}: {v} has shape {arr.shape}, expected "
                    f"(time, lat, lon) = {(times.size, lat.size, lon.size)}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{path}: {v} contains non-finite values")
            if lat[0] > lat[-1]:          # the regridder wants ascending latitude
                arr = arr[:, ::-1, :]
            fields[v] = arr
        if lat[0] > lat[-1]:
            source_land = source_land[::-1]
            lat = lat[::-1]
    finally:
        ds.close()
    alb = fields.get("albedo")
    if alb is not None and (alb.min() < 0.0 or alb.max() > 1.0):
        raise ValueError(
            f"{path}: albedo outside [0, 1]: [{alb.min()}, {alb.max()}]")
    z0 = fields.get("z0m")
    if z0 is not None and np.any(z0[:, source_land > 0] <= 0.0):
        raise ValueError(f"{path}: z0m must be > 0 m over land")
    if land_fraction is None:
        raise ValueError("prescribed land regrid requires target land_fraction")
    from legoesm import constants
    from legoesm.grids.conservative_regrid import (
        cell_edges_1d, source_area_deposition_weights,
    )
    from legoesm.grids.regridding import latlon_to_xyz

    f = np.asarray(land_fraction, dtype=np.float64).reshape(-1)
    area = np.asarray(grid.areaCell, dtype=np.float64).reshape(-1)
    if (f.shape != area.shape or not np.all(np.isfinite(f))
            or np.any((f < 0) | (f > 1))):
        raise ValueError("invalid target land_fraction")
    lat_r, lon_r = np.deg2rad(lat), np.deg2rad(lon)
    le = np.clip(cell_edges_1d(lat_r), -np.pi / 2, np.pi / 2)
    oe = cell_edges_1d(lon_r)
    la, lo = np.meshgrid(lat_r, lon_r, indexing="ij")
    src_xyz = latlon_to_xyz(la.ravel(), lo.ravel())

    def split(x):
        return x.repeat(_FLUX_SUBCELLS, -2).repeat(_FLUX_SUBCELLS, -1)

    def split_edges(e):
        i = np.arange((e.size - 1) * _FLUX_SUBCELLS + 1) / _FLUX_SUBCELLS
        return np.interp(i, np.arange(e.size), e)

    le, oe = split_edges(le), split_edges(oe)
    sub_area = (constants.R_earth ** 2 * np.diff(np.sin(le))[:, None]
                * np.diff(oe)[None, :] * split(source_land))
    sub_la, sub_lo = np.meshgrid(0.5 * (le[1:] + le[:-1]),
                                 0.5 * (oe[1:] + oe[:-1]), indexing="ij")
    sub_xyz = latlon_to_xyz(sub_la.ravel(), sub_lo.ravel())
    dst_xyz = latlon_to_xyz(np.asarray(grid.grid_lat).ravel(),
                           np.asarray(grid.grid_lon).ravel())
    weights = source_area_deposition_weights(sub_xyz, sub_area, dst_xyz, area * f)
    src_idx = np.asarray(weights.src_idx_flat)
    dst_idx = np.asarray(weights.dst_idx_flat)
    # File ingestion is host-side. Accumulate the signed flux contributions
    # in double: millions of sequential float32 additions drift even
    # for a constant flux. This does not alter model/sharded remap arithmetic
    # or recover bits already rounded when the weights were created.
    coefficients = np.asarray(weights.weights, dtype=np.float64)
    cols = {}
    for v, arr in fields.items():
        if v in _UPWARD_FLUXES:
            cols[v] = np.stack([
                np.bincount(dst_idx, weights=split(a).reshape(-1)[src_idx] * coefficients,
                            minlength=weights.n_dst_cells)
                for a in arr])
        else:
            # Normalised masked interpolation: bilinear where land is sampled;
            # nearest LAND source only for target points beyond source coverage.
            from legoesm.grids.regridding import inverse_distance_weights
            mask = source_land > 0
            masked = np.where(mask[None], arr * source_land[None], 0.0)
            den = regrid_monthly_latlon_to_grid(source_land[None], lat, lon, grid).reshape(-1)
            num = regrid_monthly_latlon_to_grid(masked, lat, lon, grid).reshape(times.size, -1)
            idx, _ = inverse_distance_weights(src_xyz[mask.ravel()], dst_xyz, 1)
            near = arr.reshape(times.size, -1)[:, np.flatnonzero(mask)[idx[:, 0]]]
            cols[v] = np.divide(num, den[None], out=near.copy(), where=den[None] > 0)
    z0_cols = cols.get("z0m")
    if z0_cols is not None and (not np.all(np.isfinite(z0_cols))
                                or np.any(z0_cols <= 0.0)):
        raise ValueError(f"{path}: regridded z0m must be finite and > 0 m")
    for v, arr in cols.items():
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{path}: remapped {v} contains non-finite values")
    if "albedo" in cols and np.any((cols["albedo"] < 0) | (cols["albedo"] > 1)):
        raise ValueError(f"{path}: remapped albedo outside [0, 1]")
    return PrescribedLand(times_doy=times, ts=cols["ts"], hfss=cols["hfss"],
                          hfls=cols["hfls"], path=path, albedo=cols.get("albedo"),
                          z0m=cols.get("z0m"))


def prescribed_land_at_day(pl: PrescribedLand, day: float):
    """``(ts, hfss, hfls, albedo)`` at simulated ``day`` (days since 1 January
    of the start year on the 365-day clock): linear between the mid-month
    anchors, periodic over the year.  ``albedo`` is None when the file has
    none."""
    i0, i1, w = climatology_interp_indices(
        jnp.asarray(pl.times_doy), float(day))
    i0, i1, w = int(i0), int(i1), float(w)
    return tuple(None if a is None else (1.0 - w) * a[i0] + w * a[i1]
                 for a in (pl.ts, pl.hfss, pl.hfls, pl.albedo))


def prescribed_land_z0m_at_day(pl: PrescribedLand, day: float):
    """Momentum roughness length [m] at simulated ``day``, the same time
    interpolation as :func:`prescribed_land_at_day` (linear between the
    mid-month anchors of a positive field: stays > 0).  Raises when the file
    has no ``z0m``."""
    if pl.z0m is None:
        raise ValueError(
            f"{pl.path}: no z0m variable (rebuild with "
            "scripts/data/build_era5_prescribed_land.py, ERA5 fsr)")
    i0, i1, w = climatology_interp_indices(
        jnp.asarray(pl.times_doy), float(day))
    i0, i1, w = int(i0), int(i1), float(w)
    return (1.0 - w) * pl.z0m[i0] + w * pl.z0m[i1]


def prescribed_land_external_budget(f_land, evap, precip, shflx, lhflx,
                                    sw_net, lw_net, dt, *, tau_x=0.0, tau_y=0.0):
    """External-reservoir changes per grid area: kg/m2 and J/m2.

    Positive gains by the external land reservoir: P-E and R-SH-LH.
    Fluxes are per LAND area; weight exactly once. Radiation positive down,
    turbulent heat/water positive up. Returning individual entries prevents a
    zero residual from concealing cancelling source/sink channels.
    """
    f = jnp.asarray(f_land)
    return jnp.stack([f * dt * x for x in (
        evap, precip, shflx, lhflx, sw_net + lw_net,
        precip - evap, sw_net + lw_net - shflx - lhflx, -tau_x, -tau_y)], axis=0)

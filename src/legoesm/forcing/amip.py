"""AMIP forcing: prescribed SST and sea-ice from PCMDI reference datasets.

Loads monthly-mean SST and sea-ice concentration from NetCDF files
(COBE-SST2, HadISST, or custom), regrids to the cubed-sphere grid,
and provides linear time interpolation for use during integration.

Data sources:
- COBE-SST2: ftp://ftp.cgd.ucar.edu/archive/SSTICE/MODEL.SST.COBE-SST2.*.nc
  Variables: SST_cpl [K], ice_cov [%]
- HadISST: Met Office Hadley Centre (1x1 deg monthly)
  Variables: sst [C], sic [fraction]

References
----------
- Taylor, K. E., Williamson, D., & Zwiers, F. (2000). The sea surface
  temperature and sea-ice concentration boundary conditions for AMIP II
  simulations. PCMDI Report No. 60.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class AMIPForcingConfig(NamedTuple):
    """Configuration for AMIP boundary conditions.

    Fields
    ------
    dataset : str
        Dataset preset: "cobe", "hadisst", or "custom".
    path : str
        Path to NetCDF file containing SST (and SIC when sic_path is empty).
    sic_path : str
        Path to a separate NetCDF file for SIC.  Leave empty when SST and SIC
        live in the same file (COBE-SST2, HadISST).  Required for ICON-format
        boundary conditions where ``bc_sst_*.nc`` and ``bc_sic_*.nc`` are
        separate files.
    sst_var : str
        SST variable name in NetCDF.
    sic_var : str
        Sea-ice concentration variable name in NetCDF.
    time_var : str
        Time variable name.
    lat_var : str
        Latitude variable name.
    lon_var : str
        Longitude variable name.
    sst_offset : float
        Additive offset for SST (e.g., +273.15 if data in Celsius) [K].
    sic_scale : float
        Multiplicative scale for SIC (e.g., 0.01 if data in percent).
    T_ice : float
        Sea-ice surface temperature [K].
    albedo_ice : float
        Sea-ice albedo.
    albedo_ocean : float
        Open ocean albedo.
    """
    dataset: str = "cobe"
    path: str = ""
    sic_path: str = ""
    sst_var: str = "SST_cpl"
    sic_var: str = "ice_cov"
    time_var: str = "time"
    lat_var: str = "lat"
    lon_var: str = "lon"
    sst_offset: float = 0.0
    sic_scale: float = 1.0
    T_ice: float = 271.35
    albedo_ice: float = 0.65
    albedo_ocean: float = 0.06


class AMIPForcing(NamedTuple):
    """Loaded and regridded AMIP forcing data.

    Fields
    ------
    times : jax.Array
        Time coordinate as days since first record, shape (ntime,).
    sst : jax.Array
        Sea surface temperature [K], shape (ntime, ...) where ``...``
        is ``(6, n, n)`` for cubed-sphere or ``(n_lat, n_lon)`` for Gaussian.
    sic : jax.Array
        Sea-ice concentration [0-1], same shape as sst.
    config : AMIPForcingConfig
        Configuration used to load the data.
    """
    times: jnp.ndarray
    sst: jnp.ndarray
    sic: jnp.ndarray
    config: AMIPForcingConfig


def get_amip_preset(dataset_name: str) -> AMIPForcingConfig:
    """Return an AMIPForcingConfig with preset variable names and offsets.

    Parameters
    ----------
    dataset_name : str
        One of "cobe", "hadisst".

    Returns
    -------
    AMIPForcingConfig
        Config with correct variable names and unit conversions.
    """
    if dataset_name == "cobe":
        return AMIPForcingConfig(
            dataset="cobe",
            sst_var="SST_cpl",
            sic_var="ice_cov",
            sst_offset=0.0,       # already in K
            sic_scale=0.01,       # percent -> fraction
        )
    elif dataset_name == "hadisst":
        return AMIPForcingConfig(
            dataset="hadisst",
            sst_var="sst",
            sic_var="sic",
            sst_offset=273.15,    # Celsius -> Kelvin
            sic_scale=1.0,        # already fraction
        )
    else:
        raise ValueError(
            f"Unknown dataset preset: {dataset_name!r}. "
            f"Use 'cobe', 'hadisst', or create a custom AMIPForcingConfig."
        )


def _is_icon_unstructured(ds) -> bool:
    """Return True if *ds* is on an ICON unstructured grid.

    Detected by the presence of a ``cell`` dimension together with
    ``clon`` / ``clat`` coordinate variables (cell-centre lon/lat in
    radians, as written by CDO remapping to ICON grids).
    """
    return "cell" in ds.dims and "clon" in ds.coords and "clat" in ds.coords


def _load_icon_unstructured(
    ds_sst,
    ds_sic,
    config: AMIPForcingConfig,
    grid,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regrid ICON unstructured SST/SIC to *grid* via nearest-neighbour KD-tree.

    Parameters
    ----------
    ds_sst, ds_sic : xarray.Dataset
        Open datasets for SST and SIC respectively (may be the same object).
    config : AMIPForcingConfig
        Supplies variable names, time_var, sst_offset, and sic_scale.
    grid
        legoESM grid object.  ``grid.grid_lat`` and ``grid.grid_lon`` must
        give cell-centre latitudes/longitudes in radians.

    Returns
    -------
    times_days : np.ndarray, shape (ntime,)
        Days since the first record.
    sst_regridded : np.ndarray, shape (ntime, *target_shape)
        SST in Kelvin.
    sic_regridded : np.ndarray, shape (ntime, *target_shape)
        SIC in [0, 1].
    """
    from scipy.spatial import cKDTree

    # --- Source cell centroids (radians) → 3-D Cartesian unit vectors ---
    clon = np.asarray(ds_sst.clon.values, dtype=np.float64)  # (ncell,)
    clat = np.asarray(ds_sst.clat.values, dtype=np.float64)  # (ncell,)
    src_x = np.cos(clat) * np.cos(clon)
    src_y = np.cos(clat) * np.sin(clon)
    src_z = np.sin(clat)
    tree = cKDTree(np.stack([src_x, src_y, src_z], axis=-1))

    # --- Target grid points ---
    grid_lat = np.asarray(grid.grid_lat, dtype=np.float64)  # radians
    grid_lon = np.asarray(grid.grid_lon, dtype=np.float64)  # radians
    target_shape = grid_lat.shape
    lat_flat = grid_lat.ravel()
    lon_flat = grid_lon.ravel()
    tgt_x = np.cos(lat_flat) * np.cos(lon_flat)
    tgt_y = np.cos(lat_flat) * np.sin(lon_flat)
    tgt_z = np.sin(lat_flat)
    _, nn_idx = tree.query(
        np.stack([tgt_x, tgt_y, tgt_z], axis=-1), k=1
    )  # (n_target,)

    # --- Load all time steps and apply nearest-neighbour mapping ---
    sst_all = ds_sst[config.sst_var].values.astype(np.float64)  # (ntime, ncell)
    sic_all = ds_sic[config.sic_var].values.astype(np.float64)

    sst_all = sst_all + config.sst_offset
    sic_all = sic_all * config.sic_scale

    # Vectorised gather over the cell dimension
    ntime = sst_all.shape[0]
    sst_regridded = sst_all[:, nn_idx].reshape(ntime, *target_shape)
    sic_regridded = sic_all[:, nn_idx].reshape(ntime, *target_shape)

    # Physical bounds
    sst_regridded = np.maximum(sst_regridded, 200.0)
    sic_regridded = np.clip(sic_regridded, 0.0, 1.0)

    # --- Time coordinate ---
    time_coord = ds_sst[config.time_var].values
    if np.issubdtype(time_coord.dtype, np.datetime64):
        t0 = time_coord[0]
        times_days = (time_coord - t0) / np.timedelta64(1, "D")
        times_days = times_days.astype(np.float64)
    else:
        times_days = time_coord.astype(np.float64)
        times_days = times_days - times_days[0]

    return times_days, sst_regridded, sic_regridded


def load_amip_forcing(config: AMIPForcingConfig, grid) -> AMIPForcing:
    """Load AMIP forcing from NetCDF and regrid to the target grid.

    Supports two source grid types:

    * **Regular lat-lon** (COBE-SST2, HadISST, and most custom files):
      ``lat`` / ``lon`` coordinate variables with data shaped
      ``(ntime, nlat, nlon)``.
    * **ICON unstructured** (CDO-remapped PCMDI-AMIP boundary conditions on
      ICON grids): ``cell`` dimension with ``clon`` / ``clat`` cell-centre
      coordinates in radians and data shaped ``(ntime, ncell)``.  SST and SIC
      may be stored in separate files; set ``config.sic_path`` accordingly.

    Parameters
    ----------
    config : AMIPForcingConfig
        Forcing configuration with file path and variable names.
    grid : CubedSphereGrid or GaussianGrid
        Target grid.  Detected via ``hasattr(grid, 'n_lat')``.

    Returns
    -------
    AMIPForcing
        Regridded forcing data as JAX arrays.
        Shape is (ntime, 6, n, n) for cubed-sphere or
        (ntime, n_lat, n_lon) for Gaussian.
    """
    import xarray as xr
    from scipy.interpolate import RegularGridInterpolator

    path = config.path
    if not path:
        raise ValueError("AMIPForcingConfig.path is empty — provide a NetCDF file path")

    try:
        ds_sst = xr.open_dataset(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"AMIP forcing file not found: {path}"
        )
    except Exception as exc:
        raise OSError(
            f"Failed to open AMIP forcing file: {path}\n  {exc}"
        ) from exc

    # Open SIC file — separate file for ICON-format boundary conditions,
    # otherwise SST and SIC live in the same dataset.
    sic_path = config.sic_path or path
    if sic_path != path:
        try:
            ds_sic = xr.open_dataset(sic_path)
        except FileNotFoundError:
            ds_sst.close()
            raise FileNotFoundError(f"AMIP SIC forcing file not found: {sic_path}")
        except Exception as exc:
            ds_sst.close()
            raise OSError(
                f"Failed to open AMIP SIC forcing file: {sic_path}\n  {exc}"
            ) from exc
    else:
        ds_sic = ds_sst

    try:
        # ------------------------------------------------------------------ #
        # ICON unstructured grid path                                         #
        # ------------------------------------------------------------------ #
        if _is_icon_unstructured(ds_sst):
            # Validate SST variable
            if config.sst_var not in ds_sst.data_vars:
                available = ", ".join(sorted(ds_sst.data_vars.keys() | ds_sst.coords.keys()))
                raise KeyError(
                    f"SST variable '{config.sst_var}' not found in {path}.\n"
                    f"Available: {available}"
                )
            # Validate SIC variable
            if config.sic_var not in ds_sic.data_vars:
                available = ", ".join(sorted(ds_sic.data_vars.keys() | ds_sic.coords.keys()))
                raise KeyError(
                    f"SIC variable '{config.sic_var}' not found in {sic_path}.\n"
                    f"Available: {available}"
                )
            times_days, sst_regridded, sic_regridded = _load_icon_unstructured(
                ds_sst, ds_sic, config, grid
            )

        # ------------------------------------------------------------------ #
        # Regular lat-lon path                                                #
        # ------------------------------------------------------------------ #
        else:
            # --- Validate required variables ---
            missing = []
            for vname, label in [
                (config.sst_var, "SST"),
                (config.sic_var, "SIC"),
                (config.lat_var, "latitude"),
                (config.lon_var, "longitude"),
                (config.time_var, "time"),
            ]:
                src_ds = ds_sic if label == "SIC" else ds_sst
                if vname not in src_ds:
                    missing.append(f"  {label}: expected variable '{vname}'")
            if missing:
                available = ", ".join(sorted(ds_sst.data_vars.keys() | ds_sst.coords.keys()))
                raise KeyError(
                    f"Missing variables in {path}:\n"
                    + "\n".join(missing)
                    + f"\nAvailable: {available}"
                )

            # Extract source grid
            lat_src = ds_sst[config.lat_var].values.astype(np.float64)
            lon_src = ds_sst[config.lon_var].values.astype(np.float64)

            # Ensure longitude is in [0, 360) for wrapping
            lon_src = lon_src % 360.0

            # Sort by longitude if needed
            lon_order = np.argsort(lon_src)
            lon_src = lon_src[lon_order]

            # Extract SST and SIC
            sst_data = ds_sst[config.sst_var].values  # (ntime, nlat, nlon)
            sic_data = ds_sic[config.sic_var].values

            # Handle dimension ordering: ensure (ntime, nlat, nlon)
            if sst_data.ndim == 3:
                sst_data = sst_data[:, :, lon_order]
                sic_data = sic_data[:, :, lon_order]
            elif sst_data.ndim == 2:
                # Single time step
                sst_data = sst_data[None, :, lon_order]
                sic_data = sic_data[None, :, lon_order]

            # Apply unit conversions
            sst_data = sst_data.astype(np.float64) + config.sst_offset
            sic_data = sic_data.astype(np.float64) * config.sic_scale

            # Fill NaN (land points) with nearest neighbor
            sst_data = _fill_nan_nearest(sst_data, lat_src, lon_src)
            sic_data = _fill_nan_nearest(sic_data, lat_src, lon_src)

            # Clamp SIC to [0, 1]
            sic_data = np.clip(sic_data, 0.0, 1.0)

            # Ensure SST is physically reasonable (at least freezing)
            sst_data = np.maximum(sst_data, 200.0)

            # Wrap longitude for interpolation continuity
            lon_wrapped = np.concatenate([lon_src[-1:] - 360.0, lon_src, lon_src[:1] + 360.0])
            sst_wrapped = np.concatenate([sst_data[:, :, -1:], sst_data, sst_data[:, :, :1]], axis=2)
            sic_wrapped = np.concatenate([sic_data[:, :, -1:], sic_data, sic_data[:, :, :1]], axis=2)

            # Use protocol: grid_lat gives 2D (or 3D for CS) lat in radians
            grid_lat = np.asarray(grid.grid_lat)
            grid_lon = np.asarray(grid.grid_lon)
            is_gaussian = grid_lat.ndim == 2 and not hasattr(grid, 'n')

            if is_gaussian:
                target_lat_1d = np.asarray(grid.lat) * 180.0 / np.pi
                target_lon_1d = np.asarray(grid.lon) * 180.0 / np.pi
                target_lon_1d = target_lon_1d % 360.0
                target_lon_2d, target_lat_2d = np.meshgrid(target_lon_1d, target_lat_1d)
                target_shape = grid_lat.shape
            else:
                target_lat_2d = grid_lat * 180.0 / np.pi
                target_lon_2d = grid_lon * 180.0 / np.pi
                target_lon_2d = target_lon_2d % 360.0
                target_shape = grid_lat.shape

            ntime = sst_data.shape[0]
            sst_regridded = np.zeros((ntime, *target_shape), dtype=np.float64)
            sic_regridded = np.zeros((ntime, *target_shape), dtype=np.float64)

            target_points = np.stack([target_lat_2d.ravel(), target_lon_2d.ravel()], axis=-1)

            for t in range(ntime):
                interp_sst = RegularGridInterpolator(
                    (lat_src, lon_wrapped), sst_wrapped[t],
                    method="linear", bounds_error=False, fill_value=None,
                )
                interp_sic = RegularGridInterpolator(
                    (lat_src, lon_wrapped), sic_wrapped[t],
                    method="linear", bounds_error=False, fill_value=None,
                )
                sst_regridded[t] = interp_sst(target_points).reshape(target_shape)
                sic_regridded[t] = interp_sic(target_points).reshape(target_shape)

            # Time axis: days since first record
            time_coord = ds_sst[config.time_var].values
            if np.issubdtype(time_coord.dtype, np.datetime64):
                t0 = time_coord[0]
                times_days = (time_coord - t0) / np.timedelta64(1, "D")
                times_days = times_days.astype(np.float64)
            else:
                times_days = time_coord.astype(np.float64)
                times_days = times_days - times_days[0]

            # Clamp SIC again after interpolation
            sic_regridded = np.clip(sic_regridded, 0.0, 1.0)

    finally:
        ds_sst.close()
        if ds_sic is not ds_sst:
            ds_sic.close()

    from legoesm.core.precision import get_policy
    _dtype = get_policy().storage
    return AMIPForcing(
        times=jnp.array(times_days),
        sst=jnp.array(sst_regridded, dtype=_dtype),
        sic=jnp.array(sic_regridded, dtype=_dtype),
        config=config,
    )


def get_forcing_at_time(
    forcing: AMIPForcing,
    day: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Linearly interpolate SST and SIC to a given day.

    Parameters
    ----------
    forcing : AMIPForcing
        Loaded forcing data.
    day : float
        Day since start of forcing record.

    Returns
    -------
    sst : jax.Array
        Interpolated SST [K], same spatial shape as forcing.sst[0].
    sic : jax.Array
        Interpolated SIC [0-1], same spatial shape as forcing.sic[0].
    """
    times = forcing.times
    ntime = times.shape[0]

    # Wrap day cyclically so multi-year runs repeat the annual cycle
    # instead of clamping at the last record.
    period = times[-1] - times[0]
    day = jnp.where(period > 0, times[0] + (day - times[0]) % period, day)

    # Find bracketing indices
    idx = jnp.searchsorted(times, day, side="right") - 1
    idx = jnp.clip(idx, 0, ntime - 2)
    idx_next = idx + 1

    # Interpolation weight
    dt = times[idx_next] - times[idx]
    dt = jnp.maximum(dt, 1e-10)  # avoid division by zero
    weight = (day - times[idx]) / dt

    # Linear interpolation
    sst = (1.0 - weight) * forcing.sst[idx] + weight * forcing.sst[idx_next]
    sic = (1.0 - weight) * forcing.sic[idx] + weight * forcing.sic[idx_next]

    # Clamp SIC
    sic = jnp.clip(sic, 0.0, 1.0)

    return sst, sic


def _fill_nan_nearest(
    data: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> np.ndarray:
    """Fill NaN values with nearest valid neighbor on lat-lon grid.

    Parameters
    ----------
    data : np.ndarray
        Data array, shape (ntime, nlat, nlon). NaN marks missing values.
    lat : np.ndarray
        Latitude array [degrees], shape (nlat,).
    lon : np.ndarray
        Longitude array [degrees], shape (nlon,).

    Returns
    -------
    np.ndarray
        Data with NaNs filled.
    """
    if not np.any(np.isnan(data)):
        return data

    from scipy.interpolate import NearestNDInterpolator

    # Build coordinate meshgrid
    lon_2d, lat_2d = np.meshgrid(lon, lat)

    # Convert to Cartesian for distance (handles wrap-around)
    lat_rad = np.deg2rad(lat_2d)
    lon_rad = np.deg2rad(lon_2d)
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)
    coords = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=-1)

    filled = data.copy()
    for t in range(data.shape[0]):
        frame = data[t]
        mask_valid = ~np.isnan(frame.ravel())
        if mask_valid.all() or not mask_valid.any():
            continue

        interp = NearestNDInterpolator(
            coords[mask_valid], frame.ravel()[mask_valid]
        )
        frame_filled = interp(coords).reshape(frame.shape)
        filled[t] = frame_filled

    return filled

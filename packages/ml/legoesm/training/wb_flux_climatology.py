"""ERA5 surface-flux climatology for the WeatherBench CAM6 arm.

Owner decisions 2026-11-03: the CAM6 arm's seven prescribed surface fluxes
(sensible / latent heat, wind stresses, upward and downward shortwave, upward
longwave) are a 2015-2019 ERA5 climatology instead of the sample's
initial-time values.  ERA5 hourly means (the training loader's own signs,
``era5_turbulent_flux_planes`` / ``era5_radiation_flux_planes``; upward
fluxes are down minus net before averaging) are regridded to the model grid with
the loader's regridder, averaged per (day of year, UTC hour) over the five
years with 29 February dropped, then smoothed by a centred 61-day running
mean that wraps at the year end.  A forecast reads the climatology at each
step's valid time: linear between the middles of the hours (:func:`frames_at`),
the slot's own day; a 29 February valid time reads 28 February.  The same
climatology serves training, the 2014 validation and the 2020 evaluation.

Store: ``<state_cache_dir>/era5_flux_clim_<tag>.zarr``, array ``clim`` of
shape (365, 24, 7, n_columns) float32, one chunk per day.  Slot ``(d, h)``
holds the ERA5 means timestamped hour ``h`` (each the mean over the hour
ENDING at ``h``) of noleap day ``d``.

SEA-ICE climatology for the learned arms (user 2026-11-06; details VOTED 3-0,
Claude / codex / GLM): the WB2 6-hourly ERA5 ``sea_ice_cover`` of the TRAINING
years only (same ``YEARS``; no 2014 validation or 2020 test data), regridded
as the AIMIP sea-ice forcing is (land NaN filled from the nearest ocean value,
then clipped to [0, 1]; vote 2026-11-06), averaged per noleap day (the four
6-hourly snapshots of each of the five years, 29 February excluded and read
as 28 February), then a centred 31-day running mean that wraps at the year
end.  A sample reads ONE plane, at its initial time's day.  Store:
``<state_cache_dir>/era5_sic_clim_<tag>.zarr``, array ``clim`` of shape
(365, n_columns) float32.

DRAG MAP of the CAM6 arm (user 2026-12-27, deck key ``era5_drag_map``).  A
prescribed stress vector does not react to the wind: it takes a third of the
energy real friction takes from ERA5's winds, and the forecast's weather
systems grow 31 % too strong by day 5.  With the map the stress follows the
model's own lowest-level wind, ``tau = -rho Cd |U| U`` (the scheme's constant
bulk law), with ERA5's own coefficient per column,

    Cd = -sum(tau . U) / sum(rho |U|^3),

over ``DRAG_DAYS`` (6-hourly, one training year; no validation or test data),
limited to ``DRAG_CD_LIMITS``.  Heat and radiation fluxes stay the climatology.
Store: ``<state_cache_dir>/era5_drag_map_<tag>.npz``.  Only for the 32-level
arm: the coefficient belongs to the height of the wind it was fitted to.

SEA FLUXES of the CAM6 arm (deck key ``interactive_sea_fluxes``).  A prescribed
heat flux does not react to the air either: a cold outbreak over warm water
gets no extra heat, a warm air mass loses none, and the 850 hPa temperature
waves over the mid-latitude sea grow 48 % too strong by day 5.  With the key,
sensible heat, latent heat and water over open sea come at every physics step
from the full model's air-sea law (:func:`open_sea_fluxes`), with the
model's own lowest-level air and the sea temperature of the forecast start,
which the forecast reads already.  Land and ice-covered sea keep the
climatology, and so do the radiation fluxes; the stress is not touched.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FLUX_KEYS = ("sfc_shf", "sfc_lhf", "sfc_tau_x", "sfc_tau_y",
             "sfc_sw_up", "sfc_sw_down", "sfc_lw_up")
N_TURBULENT = 4      # the first four are the physics-state flux anchors
OPEN_SEA_T_MIN = 272.0   # [K]; the sea under ice is near 271.4 K
YEARS = (2015, 2019)
WINDOW_DAYS = 61
N_DAYS, N_HOURS = 365, 24
STORE_FORMAT = 1
_FEB28 = 58          # 0-based noleap day of 28 February


def _leap(y) -> bool:
    return (y % 4 == 0 and y % 100 != 0) or y % 400 == 0


def noleap_day(t) -> int:
    """0-based day of a 365-day year; 29 February maps to 28 February."""
    t = np.datetime64(t, "D")
    y = int(str(np.datetime64(t, "Y")))
    d = int((t - np.datetime64(f"{y}-01-01", "D")) / np.timedelta64(1, "D"))
    if _leap(y) and d > _FEB28:     # 29 Feb (d = 59) -> 58, later days shift
        d -= 1
    return d


def climatology_hours(day, years=YEARS):
    """Hourly timestamps averaged into noleap ``day`` (29 Feb never included),
    one list per UTC hour."""
    out = [[] for _ in range(N_HOURS)]
    for y in range(years[0], years[1] + 1):
        date = (np.datetime64(f"{y}-01-01", "D")
                + np.timedelta64(day + (1 if _leap(y) and day > _FEB28 else 0), "D"))
        for h in range(N_HOURS):
            out[h].append(np.datetime64(date, "h") + np.timedelta64(h, "h"))
    return out


def smooth_days(raw, window=WINDOW_DAYS):
    """Centred running mean of odd ``window`` days along axis 0, wrapping."""
    if window % 2 != 1 or window > raw.shape[0]:
        raise ValueError(f"window {window} must be odd and <= {raw.shape[0]}")
    h = window // 2
    ext = np.concatenate([raw[-h:], raw, raw[:h]], axis=0).astype(np.float64)
    c = np.cumsum(ext, axis=0)
    c = np.concatenate([np.zeros_like(c[:1]), c], axis=0)
    return (c[window:] - c[:-window]) / window


SIC_WINDOW_DAYS = 31
SIC_CADENCE_HOURS = 6
SIC_VAR = "sea_ice_cover"
# How a snapshot reaches the model grid; part of the store tag, so a store
# regridded any other way is never read as this one.
SIC_REGRID = "aimip_amip_forcing.regrid_era5_field_2d+clip01"


def sic_day_times(day, years=YEARS, cadence_h=SIC_CADENCE_HOURS):
    """The 6-hourly timestamps averaged into noleap ``day`` (29 Feb never)."""
    return [t for hs in climatology_hours(day, years) for t in hs
            if int(str(t)[11:13]) % cadence_h == 0]


def sic_store_tag(grid, source) -> str:
    if hasattr(grid, "n_lat"):
        # structured grids (Gaussian / lat-lon): the original tag, unchanged
        geom = [int(grid.n_lat), int(grid.n_lon),
                np.asarray(grid.lat).tolist(), np.asarray(grid.lon).tolist()]
    else:
        # any other grid: its column coordinates
        geom = ["grid_lat_lon", np.asarray(grid.grid_lat).tolist(),
                np.asarray(grid.grid_lon).tolist()]
    return hashlib.sha256(json.dumps([
        STORE_FORMAT, SIC_VAR, SIC_REGRID, str(source), list(YEARS), SIC_WINDOW_DAYS,
        SIC_CADENCE_HOURS, *geom]).encode()
    ).hexdigest()[:16]


def sic_store_path(root, grid, source) -> Path:
    return Path(root) / f"era5_sic_clim_{sic_store_tag(grid, source)}.zarr"


DRAG_DAYS = tuple(f"2017-{m:02d}-{d:02d}" for m in range(1, 13) for d in (5, 20))
DRAG_HOURS = (0, 6, 12, 18)
DRAG_CD_LIMITS = (5.0e-4, 5.0e-2)
# The coefficient belongs to one height of the wind: ERA5 model level 132 (about
# 137 m), the one nearest the 32-level arm's lowest level (about 130 m).
DRAG_SIGMA_LOW = 0.9845


def drag_coefficient(u, v, rho, tau_x, tau_y):
    """ERA5's drag coefficient [-] per column from ``(n_times, ...)`` winds
    [m/s], density [kg/m3] and stress ON THE ATMOSPHERE [Pa]: the constant
    that takes the same energy from the wind, ``sum(tau.U) = -Cd sum(rho
    |U|^3)``, limited to ``DRAG_CD_LIMITS`` (terrain drag against the wind
    gives a few columns a negative or a huge ratio)."""
    speed = np.hypot(u, v)
    cd = -np.sum(tau_x * u + tau_y * v, axis=0) / np.sum(rho * speed ** 3, axis=0)
    return np.clip(cd, *DRAG_CD_LIMITS)


def drag_map_path(root, grid, sigma_low) -> Path:
    if abs(float(sigma_low) - DRAG_SIGMA_LOW) > 1e-3:
        raise ValueError(
            "the drag map is fitted to ERA5 winds at the lowest level of the "
            f"32-level arm (sigma {DRAG_SIGMA_LOW}); this deck's lowest level is "
            f"sigma {float(sigma_low):.4f}.")
    tag = hashlib.sha256(json.dumps([
        STORE_FORMAT, "drag_map", list(DRAG_DAYS), list(DRAG_HOURS),
        list(DRAG_CD_LIMITS), round(float(sigma_low), 6),
        int(grid.n_lat), int(grid.n_lon),
        np.asarray(grid.lat).tolist(), np.asarray(grid.lon).tolist()]).encode()
    ).hexdigest()[:16]
    return Path(root) / f"era5_drag_map_{tag}.npz"


def read_drag_map(path, n_columns):
    """``(n_columns,)`` float32 drag coefficient of the store ``path``."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"drag map {path} does not exist; build it with "
            "scripts/data/build_wb_drag_map.py (SLURM).")
    with np.load(path) as f:
        cd = np.asarray(f["cd"], np.float32).reshape(-1)
    lo, hi = np.float32(DRAG_CD_LIMITS)
    if cd.shape != (n_columns,) or not np.all((cd >= lo) & (cd <= hi)):
        raise ValueError(f"drag map {path}: {cd.shape} values in "
                         f"[{cd.min()}, {cd.max()}], expected ({n_columns},) in "
                         f"{DRAG_CD_LIMITS}")
    return cd


class SeaIceClimatology:
    """Read side; ``plane(t0)`` = the (n_columns,) sea-ice fraction of the
    noleap day of ``t0``."""

    def __init__(self, path):
        import zarr

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"sea-ice climatology {self.path} does not exist; build it with "
                "scripts/data/build_wb_flux_climatology.py --field sic (SLURM).")
        g = zarr.open_group(str(self.path), mode="r")
        if not bool(g.attrs.get("complete", False)):
            raise RuntimeError(f"sea-ice climatology {self.path} is not finalised.")
        self._clim = g["clim"]

    def plane(self, t0):
        return np.asarray(self._clim[noleap_day(t0)])


def store_tag(grid) -> str:
    return hashlib.sha256(json.dumps([
        STORE_FORMAT, list(FLUX_KEYS), list(YEARS), WINDOW_DAYS,
        int(grid.n_lat), int(grid.n_lon),
        np.asarray(grid.lat).tolist(), np.asarray(grid.lon).tolist()]).encode()
    ).hexdigest()[:16]


def store_path(root, grid) -> Path:
    return Path(root) / f"era5_flux_clim_{store_tag(grid)}.zarr"


def window_frames(clim, t0, n_hours):
    """``(n_hours + 1, 7, n_columns)`` hourly climatology from ``t0`` (a whole
    UTC hour): frame k is slot (noleap day, hour) of ``t0 + k`` hours."""
    if np.datetime64(t0, "ns") != np.datetime64(np.datetime64(t0, "h"), "ns"):
        raise ValueError(f"climatology frames start on a whole hour, got {t0}")
    t0 = np.datetime64(t0, "h")
    days, rows = {}, []
    for k in range(int(n_hours) + 1):
        t = t0 + np.timedelta64(k, "h")
        d = noleap_day(t)
        if d not in days:
            days[d] = np.asarray(clim[d])
        rows.append(days[d][int(str(t)[11:13])])
    return np.stack(rows)


def frames_at(frames, elapsed_s):
    """The fluxes ``elapsed_s`` seconds (traced) after ``t0``, linear in time
    between the hourly ``frames`` of :func:`window_frames` and clamped to them.
    Frame ``k`` is the mean over the hour ENDING at ``t0 + k`` hours, so its value
    belongs to the middle of that hour, ``t0 + k - 1/2`` hours."""
    import jax.numpy as jnp

    x = jnp.asarray(elapsed_s, jnp.float64) / 3600.0 + 0.5
    n = frames.shape[0]
    i0 = jnp.clip(jnp.floor(x), 0, n - 2).astype(jnp.int32)
    w = jnp.clip(x - i0, 0.0, 1.0).astype(frames.dtype)
    return frames[i0] * (1 - w) + frames[i0 + 1] * w


def open_sea_mask(T_sfc, land_frac):
    """``(n_columns,)`` float32: 1 where the column is open sea at the forecast
    start (finite sea temperature [K] above ``OPEN_SEA_T_MIN``, less than half
    land)."""
    import jax.numpy as jnp

    t = jnp.reshape(jnp.asarray(T_sfc), (-1,))
    sea = jnp.reshape(jnp.asarray(land_frac), (-1,)) < 0.5
    return (jnp.isfinite(t) & (t > OPEN_SEA_T_MIN) & sea).astype(jnp.float32)


def open_sea_fluxes(u, v, T, q_v, p_full, p_half, T_sfc):
    """Sensible heat [W/m2], latent heat [W/m2] and water [kg/m2/s], positive
    UP, of CESM's air-sea law (``large_yeager_cesm``, the AMIP model's) for the
    lowest full level: wind [m/s], temperature [K], vapour [kg/kg], pressure
    [Pa], ``p_half`` = the (ncol, 2) pressures of its interfaces, the lower one
    being the surface; ``T_sfc`` = sea temperature [K].  The water is the one the
    law charged its latent heat for, so ``latent = L(T_sfc) water`` exactly."""
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho
    from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
    from legoesm.atmosphere.physics.turbulence.surface_layer import surface_fluxes_at_lowest_level
    from legoesm.thermo import charged_latent_heat, saturation_specific_humidity

    from legoesm import constants

    law = SurfaceLayerConfig(bulk_scheme="large_yeager_cesm", z_ref_model_level=True)
    z_full, _ = compute_heights_from_sigma(T[:, None], p_half, q_v[:, None])
    q_sfc = constants.q_sat_saline_fraction * saturation_specific_humidity(
        T_sfc, p_half[:, -1])
    _, _, sensible, latent, _ = surface_fluxes_at_lowest_level(
        u, v, T, q_v, T_sfc, q_sfc, compute_rho(T, p_full, q_v), law, z_full[:, -1])
    return sensible, latent, latent / charged_latent_heat(law.bulk_scheme, T_sfc)


def fluxes_following_air(open_sea, shf, lhf, T_sfc, u, v, T, q_v, p_full, p_half):
    """Sensible heat [W/m2], latent heat [W/m2] and water [kg/m2/s], positive UP, of
    every column: :func:`open_sea_fluxes` where ``open_sea`` is above 0.5, elsewhere
    the given heat fluxes with the water the turbulence scheme itself derives from
    them.  ``T_sfc``: the surface temperature override of the physics state; a column
    without one (the sentinel) takes the lowest air's, as the scheme does, so the
    law's unused branch there keeps a finite gradient."""
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.physics_state import SFC_T_OVERRIDE_VALID_MIN
    from legoesm.thermo import charged_latent_heat

    T_srf = jnp.where(T_sfc > SFC_T_OVERRIDE_VALID_MIN, T_sfc, T)
    sea = open_sea_fluxes(u, v, T, q_v, p_full, p_half, T_srf)
    rest = (shf, lhf, lhf / charged_latent_heat("constant", T_srf))
    return tuple(jnp.where(open_sea > 0.5, a, b) for a, b in zip(sea, rest, strict=True))


class FluxClimatology:
    """Read side; ``frames(t0, n_hours)`` for one sample.  ``drag_cd`` is the
    drag map's (n_columns,) coefficient, or None: the climatology's own stress
    vector is applied.  ``interactive_sea``: over open sea the heat and water
    fluxes follow the model's air instead."""

    def __init__(self, path, flux_zarr, drag_cd=None, interactive_sea=False):
        import zarr

        self.drag_cd = drag_cd
        self.interactive_sea = interactive_sea
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"flux climatology {self.path} does not exist; build it with "
                "scripts/data/build_wb_flux_climatology.py (SLURM).")
        g = zarr.open_group(str(self.path), mode="r")
        if not bool(g.attrs.get("complete", False)):
            raise RuntimeError(f"flux climatology {self.path} is not finalised.")
        # The store's name does not encode the ERA5 flux source; its build
        # records it, and a deck naming another source must not reuse it.
        if g.attrs.get("flux_zarr") != flux_zarr:
            raise RuntimeError(
                f"flux climatology {self.path} was built from "
                f"{g.attrs.get('flux_zarr')!r}, this deck reads {flux_zarr!r}")
        self._clim = g["clim"]

    def frames(self, t0, n_hours):
        return window_frames(self._clim, t0, n_hours)

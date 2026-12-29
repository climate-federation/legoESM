"""LUH2 / LUH3 land-use source: transient cover -> CLM5 17-PFT (producer side).

The Land-Use Harmonization 2 dataset (LUH2, Hurtt et al. 2020, *Geosci. Model
Dev.*, doi:10.5194/gmd-13-5425-2020; the LUH3 successor has the same variables)
distributes each grid cell's ice/water-free land over **12 land-use states**:

    primf secdf primn secdn   -- natural: primary/secondary forest & non-forest
    pastr range               -- managed grass: pasture & rangeland
    c3ann c4ann c3per c4per c3nfx  -- croplands (annual / perennial / N-fixing)
    urban                     -- built-up

Each state is a **fraction of the grid cell** in [0, 1]; the states plus the
static ice+water fraction sum to 1.  A run's *transient cover* is the annual
time series of these 12 fields.

Yearly plant cover, anchored at a known map
-------------------------------------------
LUH2 tells how much of a cell is cropland, pasture or natural land in every year, but not which
plants grow there. The base surfdata holds the plants of one known year (CLM5's map of the year
2000, made from satellite data). :func:`anchored_cover` returns the base map in that year and moves
away from it with the land use. It sorts the land into four kinds (:func:`luh2_land_kinds`):

  - crops: all crop states;
  - managed grass: pasture, and rangeland on potential forest land. Both were cleared;
  - forest land: primary and secondary forest;
  - open land: primary and secondary non-forest, and rangeland there, which keeps its trees and
    shrubs (the rule recommended for LUH2: Ma et al. 2020, *Geosci. Model Dev.*,
    doi:10.5194/gmd-13-3203-2020).

Every kind keeps the plants it has in the base map; land that a kind gains takes the plants the
base map shows on such land nearby. Among the crops the C4 share follows LUH2. Where the base map
and LUH2 disagree in the anchor year, the base map counts, and a small change of land use never
moves more land than itself, except for cropland that LUH2 lacks (it goes in the same proportion
as LUH2's). The land area of a cell never changes. Not represented: urban
land (0.6 % of the land; it counts like the rest of its cell), and the difference between primary
and secondary vegetation. Lake and glacier fractions are the static ones of the base surfdata.

Host-side only (NumPy / xarray); NOT traced.  Ocean / non-land cells stay NaN so
the downstream NaN-aware regrid drops them cleanly.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from legoesm.land.surface_params import CLM5_PFT_NAMES
from legoesm.land.surface_data.sources.anthropogenic import PFT_IDX_CROP_C3, PFT_IDX_CROP_C4

_IDX_TREES = [i for i, name in enumerate(CLM5_PFT_NAMES) if name.startswith(("needleleaf", "broadleaf")) and "shrub" not in name]
_IDX_GRASS = [i for i, name in enumerate(CLM5_PFT_NAMES) if name.endswith("grass")]
_IDX_CROPS = [PFT_IDX_CROP_C3, PFT_IDX_CROP_C4]

# LUH2 state variable names, grouped by how they map to the 17-PFT axis.
LUH2_NATURAL_STATES = ("primf", "secdf", "primn", "secdn")
LUH2_C3_CROP_STATES = ("c3ann", "c3per", "c3nfx")
LUH2_C4_CROP_STATES = ("c4ann", "c4per")
LUH2_GRASS_STATES = ("pastr", "range")
LUH2_URBAN_STATE = "urban"
LUH2_STATE_NAMES = (
    LUH2_NATURAL_STATES
    + LUH2_GRASS_STATES
    + LUH2_C3_CROP_STATES
    + LUH2_C4_CROP_STATES
    + (LUH2_URBAN_STATE,)
)


class LUH2Config(NamedTuple):
    """Variable / coordinate names for a LUH2 (or LUH3) states NetCDF."""

    lat_var: str = "lat"
    lon_var: str = "lon"
    time_var: str = "time"
    # LUH2 encodes the calendar year as an offset from this base (states files
    # use ``years since 0850-01-01``); the reader adds it to the time axis.
    year_base: int = 850


def calendar_years(ds, config: LUH2Config = LUH2Config()) -> np.ndarray:
    """Calendar year of every time of an open LUH2 or LUH3 file."""
    time = np.asarray(ds[config.time_var].values)
    units = str(ds[config.time_var].attrs.get("units", ""))
    if units.startswith("days"):                     # LUH3 (CMIP7) counts days, LUH2 years
        import cftime
        calendar = ds[config.time_var].attrs.get("calendar", "standard")
        return np.array([t.year for t in cftime.num2date(time, units, calendar)])
    return np.rint(time + config.year_base).astype(int)


def cleared_where_as_much_regrows(transitions: dict, young, old):
    """Carbon of the forest that is cleared while as much land of the same cell goes back to forest.

    The yearly plant cover shows only the net change of a cell's forest; this is the rest of what is
    cleared, mostly shifting cultivation.  Secondary forest goes first, as in LUH2, then old growth.

    transitions : ``{"primf_to_c3ann": area, ...}`` of one year, shares of the cell; others than those from
        or to forest do not count.
    young, old : carbon of secondary land and of old growth, any unit per area; the result has that unit per area of the cell.
    """
    forest = ("primf", "secdf")
    cleared, regrown = dict.fromkeys(forest, 0.0), 0.0
    for name, area in transitions.items():
        before, after = name.split("_to_")
        if before in forest and after not in forest:
            cleared[before] = cleared[before] + area
        elif after in forest and before not in forest:
            regrown = regrown + area
    both = np.minimum(cleared["primf"] + cleared["secdf"], regrown)
    secondary = np.minimum(both, cleared["secdf"])
    return secondary * young + (both - secondary) * old


def read_luh2_states(
    path: str | None = None,
    config: LUH2Config = LUH2Config(),
    *,
    years: tuple[int, int] | None = None,
    dataset=None,
) -> dict:
    """Read the 12 LUH2 land-use state time series from a states NetCDF.

    Parameters
    ----------
    path : file to open (ignored if ``dataset`` is given).
    config : variable / coordinate names.
    years : optional inclusive ``(start, end)`` calendar-year window to subset.
    dataset : an already-open ``xarray.Dataset`` (for testing without a file).

    Returns
    -------
    dict with ``lat`` / ``lon`` (1-D, deg), ``years`` (``(nyear,)`` int), and
    ``states`` -- a dict ``{state_name: (nyear, lat, lon) float64}`` for every
    name in :data:`LUH2_STATE_NAMES`.  Fractions are left in native [0, 1];
    non-land cells stay NaN.
    """
    import xarray as xr  # noqa: F401

    ds = dataset if dataset is not None else xr.open_dataset(path, decode_times=False)
    try:
        lat = np.asarray(ds[config.lat_var].values, dtype=np.float64)
        lon = np.asarray(ds[config.lon_var].values, dtype=np.float64)
        yr = calendar_years(ds, config)

        sel = np.arange(yr.size)
        if years is not None:
            lo, hi = years
            # Integer indexer, NOT a first..last slice: robust to a non-monotonic
            # time axis (a contiguous slice between two matches could span
            # out-of-window years).
            sel = np.nonzero((yr >= lo) & (yr <= hi))[0]
            if sel.size == 0:
                raise ValueError(
                    f"no LUH2 years in requested window {years}; "
                    f"file covers {int(yr.min())}-{int(yr.max())}.")
        # Emit years in increasing order — the runtime interp_annual (jnp.interp)
        # assumes a monotonic year axis; a non-monotonic source would misblend.
        sel = sel[np.argsort(yr[sel], kind="stable")]

        missing = [s for s in LUH2_STATE_NAMES if s not in ds]
        if missing:
            raise ValueError(
                f"LUH2 states file is missing required state variables: {missing}. "
                f"Expected all of {LUH2_STATE_NAMES}.")

        def _state(name):
            # Transpose by NAME to the documented (time, lat, lon): a file stored
            # (time, lon, lat) would otherwise be mislabelled — a silent
            # geographic transpose that passes unnoticed on square grids.
            da = ds[name].isel({config.time_var: sel}).transpose(
                config.time_var, config.lat_var, config.lon_var)
            return np.asarray(da.values, dtype=np.float64)

        states = {s: _state(s) for s in LUH2_STATE_NAMES}
        return {"lat": lat, "lon": lon, "years": yr[sel], "states": states}
    finally:
        if dataset is None:
            ds.close()


def luh2_land_kinds(states: dict, forest_land: np.ndarray) -> dict:
    """The LUH2 states as four kinds of land (see the module text), on LUH2's own grid.

    ``forest_land``: LUH2's static flag ``fstnf``, 1 where the potential vegetation is forest.
    """
    def total(names):
        return sum(np.asarray(states[n], dtype=np.float64) for n in names)
    return {
        "crops": total(LUH2_C3_CROP_STATES + LUH2_C4_CROP_STATES),
        "c4_crops": total(LUH2_C4_CROP_STATES),                      # part of the crops
        "managed_grass": total(("pastr",)) + total(("range",)) * forest_land,
        "forest": total(("primf", "secdf")),
        "open": total(("primn", "secdn")) + total(("range",)) * (1.0 - forest_land),
    }


def _ratio(a, b, otherwise=0.0):
    """``a / b``, ``otherwise`` where b is 0."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), b)
    return np.divide(a, b, out=np.broadcast_to(otherwise, a.shape).astype(np.float64), where=b > 0)


def _moved(x, x0, base):
    """The base map's share after LUH2's went from ``x0`` to ``x``: a loss in proportion, a gain as area."""
    return np.where(x < x0, base * _ratio(x, x0), np.minimum(base + x - x0, 1.0))


def _forest_area(natural, kinds):
    """Forest land within ``natural`` land: LUH2's share of it, and never more than LUH2's area."""
    return natural * _ratio(kinds["forest"], np.maximum(kinds["forest"] + kinds["open"], natural))


def split_base_map(base: np.ndarray, kinds: dict) -> dict:
    """The base map's plants ``(17, lat, lon)`` by kind of land; the four parts add up to it.

    Managed grass takes the cell's grass up to its LUH2 area.  What is neither that nor crops is
    natural: forest land gets its part (:func:`_forest_area`), trees first.
    """
    def rows(index, x):
        out = np.zeros_like(x)
        out[index] = x[index]
        return out
    crops, grass = rows(_IDX_CROPS, base), rows(_IDX_GRASS, base)
    managed = grass * _ratio(np.minimum(kinds["managed_grass"], grass.sum(0)), grass.sum(0))
    natural = base - crops - managed
    trees = rows(_IDX_TREES, natural)
    other = natural - trees
    area = _forest_area(natural.sum(0), kinds)
    with_trees = np.minimum(trees.sum(0), area)
    forest = trees * _ratio(with_trees, trees.sum(0)) + other * _ratio(area - with_trees, other.sum(0))
    return {"crops": crops, "managed_grass": managed, "forest": forest, "open": natural - forest}


def _plants_nearby(plants, radius=2.0):
    """Mean plants ``(17, lat, lon)`` of one kind of land around every cell, adding up to 1.

    Gaussian weights of ``radius`` cells, and beyond their reach the nearest cell with such land.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    mean = np.stack([gaussian_filter(p, radius, mode=("nearest", "wrap")) for p in plants])
    area = mean.sum(axis=0)
    if not (area > 0).any():
        raise ValueError("the base map has nowhere the plants of one of the four kinds of land")
    nx = area.shape[1]
    j, i = distance_transform_edt(np.tile(area <= 0, (1, 3)), return_distances=False,
                                  return_indices=True)[:, :, nx:2 * nx]
    return mean[:, j, i % nx] / area[j, i % nx]


def anchored_cover(kinds: dict, base_pft_frac: np.ndarray, anchor: int) -> np.ndarray:
    """Yearly plant cover ``(nyear, 17, lat, lon)`` that equals the base map in one year.

    ``kinds``: areas from :func:`luh2_land_kinds`, each ``(nyear, lat, lon)``, on the grid of
    ``base_pft_frac`` ``(17, lat, lon)`` (shares of the cell).  ``anchor``: index of the year the
    base map belongs to.  Cells without LUH2 land keep the base map in all years.
    """
    kinds = {k: np.nan_to_num(v) for k, v in kinds.items()}
    c4_crops = kinds.pop("c4_crops")
    base_pft_frac = np.nan_to_num(np.asarray(base_pft_frac, dtype=np.float64))
    land = base_pft_frac.sum(axis=0)
    base = _ratio(base_pft_frac, land)
    total = sum(kinds.values())
    at_anchor = {k: _ratio(v[anchor], total[anchor]) for k, v in kinds.items()}
    known = (total > 0) & (total[anchor] > 0)
    share = {k: np.where(known, _ratio(v, total), at_anchor[k]) for k, v in kinds.items()}

    plants = split_base_map(base, at_anchor)
    size = {k: p.sum(axis=0) for k, p in plants.items()}
    area = {k: _moved(share[k], at_anchor[k], size[k]) for k in ("crops", "managed_grass")}
    too_much = np.maximum(area["crops"] + area["managed_grass"], 1.0)
    area = {k: v / too_much for k, v in area.items()}
    natural = 1.0 - area["crops"] - area["managed_grass"]
    area["forest"] = _forest_area(natural, share)
    area["open"] = natural - area["forest"]

    cover = np.zeros((len(total), *base.shape))
    for k, p in plants.items():
        cover += np.minimum(_ratio(area[k], size[k]), 1.0)[:, None] * p
        gained = np.maximum(area[k] - size[k], 0.0) * (land > 0)
        if gained.any():
            cover += gained[:, None] * _plants_nearby(p * land)

    crops = cover[:, _IDX_CROPS].sum(axis=1)
    now = _ratio(cover[:, PFT_IDX_CROP_C4], crops)
    in_luh2 = _ratio(np.broadcast_to(c4_crops[anchor], crops.shape), kinds["crops"][anchor], otherwise=now)
    c4 = _moved(_ratio(c4_crops, kinds["crops"], otherwise=in_luh2), in_luh2, now)
    cover[:, PFT_IDX_CROP_C4], cover[:, PFT_IDX_CROP_C3] = crops * c4, crops * (1.0 - c4)
    return np.maximum(cover, 0.0) * land                    # differences leave -1e-16 here and there

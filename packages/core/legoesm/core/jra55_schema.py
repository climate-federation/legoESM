"""Shared JRA55-do cache configuration and record cadence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from legoesm.core.time_utils import NOLEAP_DAYS_PER_YEAR

RECORDS_PER_DAY: int = 8



@dataclass(frozen=True)
class JRA55DoConfig:
    """Configuration for building / consuming a JRA55-do cache.

    Attributes
    ----------
    source_path : str
        Local path or remote URL to the source JRA55-do Zarr / NetCDF
        store.  Must contain all variables in :data:`legoesm.forcing.jra55_do.JRA55_VARIABLES`
        on a regular lat-lon grid.
    years : tuple[int, int]
        Inclusive ``(year_start, year_end)`` window. OMIP-2 is
        ``(1958, 2018)``.
    target_lat_edges : np.ndarray
        Model-grid latitude cell edges, radians, ascending.
    target_lon_edges : np.ndarray
        Model-grid longitude cell edges, radians, ascending.
    cache_dir : Path
        Directory in which to write the consolidated Zarr cache.
    ref_year : int
        Reference year for noleap day numbering. Default 1958.
    cache_filename : str
        Output filename inside ``cache_dir``. Default
        ``"jra55_do_v14_omip2_1deg_noleap.zarr"``.
    """
    source_path: str
    years: tuple[int, int]
    target_lat_edges: np.ndarray
    target_lon_edges: np.ndarray
    cache_dir: Path
    ref_year: int = 1958
    cache_filename: str = "jra55_do_v14_omip2_1deg_noleap.zarr"

    @property
    def cache_path(self) -> Path:
        return Path(self.cache_dir) / self.cache_filename

    @property
    def n_years(self) -> int:
        return self.years[1] - self.years[0] + 1

    @property
    def n_records(self) -> int:
        """Total number of 3-hourly records on the cache time axis."""
        return self.n_years * NOLEAP_DAYS_PER_YEAR * RECORDS_PER_DAY


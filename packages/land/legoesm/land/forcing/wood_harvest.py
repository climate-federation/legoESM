"""Wood that people take from the land in every year: written by ``scripts/data/build_land_use_harvest.py``, read by the land driver."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from legoesm.land.forcing.burned_area import check_grid

NAMES = ("fuelwood", "timber", "regrown")


def load_wood_harvest(path, years: Sequence[int], lat_deg, lon_deg, land_fraction) -> dict[str, np.ndarray]:
    """``{name: (year, column)}`` for ``NAMES``: carbon of the wood above the ground [gC/m2 of land a year].

    The file holds it per area of the whole cell on the run's own grid; ``land_fraction`` is that of the
    run's columns, and what the file has on columns without land is left out.  Raises on another grid, a
    missing year, and values that are negative or missing.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        check_grid(ds, path, lat_deg, lon_deg)
        have = np.asarray(ds["year"][:]).tolist()
        missing = [y for y in years if y not in have]
        if missing:
            raise ValueError(f"{path}: no harvest for years {missing}")
        rows = [have.index(y) for y in years]
        table = {n: np.stack([np.ma.filled(ds[n][k].astype(float), np.nan).ravel() for k in rows]) for n in NAMES}
    if not all(np.all(v >= 0) for v in table.values()):
        raise ValueError(f"{path}: the harvest must be known and not negative")
    land = np.asarray(land_fraction, dtype=float)
    return {n: np.where(land > 0, v / np.where(land > 0, land, 1.0), 0.0) for n, v in table.items()}

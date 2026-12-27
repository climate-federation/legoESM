import pathlib
import sys

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import land_fraction as lf  # noqa: E402


def test_fraction_on_the_land_cells(tmp_path):
    lsm = np.zeros((721, 1440), "f4")
    lsm[100, 5], lsm[3, 1439], lsm[200, 0] = 0.25, 1, 1e-3
    cell = np.array([3 * 1440 + 1439, 100 * 1440 + 5, 200 * 1440])
    lf.build(lsm, cell, tmp_path / "f.zarr", source="x")
    d = xr.open_zarr(tmp_path / "f.zarr", consolidated=False)
    assert np.allclose(d.land_fraction, [1, 0.25, 1e-3]) and d.cell_index.values.tolist() == cell.tolist() and d.attrs["source"] == "x"
    for bad_lsm, bad_cell in ((lsm, cell[::-1]), (lsm, cell[:2]), (lsm[::-1], cell), (lsm * 2, cell)):
        with pytest.raises(ValueError, match="does not give the land cells"):
            lf.build(bad_lsm, bad_cell, tmp_path / "g.zarr")

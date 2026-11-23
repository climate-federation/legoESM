"""Direct test of ``scripts/data/build_ocean_wb_climatologies.py``'s day-of-year binning."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.data.build_ocean_wb_climatologies import noleap_doy  # noqa: E402


def test_noleap_doy_pools_feb29_and_keeps_365_bins():
    assert noleap_doy(np.datetime64("1993-01-01")) == 0
    assert noleap_doy(np.datetime64("1993-12-31")) == 364
    assert noleap_doy(np.datetime64("1996-02-28")) == 58
    assert noleap_doy(np.datetime64("1996-02-29")) == 58     # pooled with Feb 28
    assert noleap_doy(np.datetime64("1996-03-01")) == noleap_doy(np.datetime64("1993-03-01")) == 59
    assert noleap_doy(np.datetime64("1996-12-31")) == 364
    assert noleap_doy(np.datetime64("2000-02-29")) == 58     # 400-year leap
    assert noleap_doy(np.datetime64("1900-03-01")) == 59     # century, not leap


def test_climatologies_refuse_the_offset_store_and_record_its_remap(tmp_path):
    import json

    import pytest
    from legoesm.training import oras5_ocean as O
    from scripts.data.build_ocean_wb_climatologies import main
    store, clim = tmp_path / "store", tmp_path / "clim"
    store.mkdir()
    meta = {"depths_m": [1.0], "lat_centres": list(np.arange(-89.5, 90.0)),
            "lon_centres": list(np.arange(360.0)),
            "remap": "S2S_model s2s.cmems._block_index/_remap, lat0=-89.5 lon0=0.0"}
    (store / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rebuild it"):          # builder refuses the old store
        main(["--oras5", str(store), "--jra55", str(tmp_path / "none.zarr"), "--out", str(clim)])
    clim.mkdir()
    (clim / "meta.json").write_text(json.dumps({"siconc": "old", "grid": "x"}))
    meta["remap"] = O.REMAP
    (store / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rebuild them"):        # trainer refuses old climatology
        O.check_climatology(clim, store)
    (clim / "meta.json").write_text(json.dumps({"oras5_remap": O.REMAP}))
    O.check_climatology(clim, store)
    meta["remap"] = "S2S_model s2s.cmems._block_index/_remap, lat0=-89.5 lon0=0.0"
    (store / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rebuild them"):        # ... or a new one beside an old store
        O.check_climatology(clim, store)


def test_trainer_checks_the_climatology_where_it_loads_it():
    import inspect

    from scripts.run import train_ocean_wb_physics as T
    src = inspect.getsource(T.forcing_arrays)
    assert src.index("check_climatology(a.clim_dir, a.store)") < src.index("siconc_oras5_1993_2017_daily")

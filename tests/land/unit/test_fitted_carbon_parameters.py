"""Carbon parameters fitted at single places, read onto the columns of a run."""
import numpy as np
import pytest

from legoesm.land.carbon.config import CarbonConfig
from legoesm.land.carbon.global_init import with_fitted_parameters
from legoesm.land.restart import file_md5

LAT, LON = (v.ravel() for v in np.meshgrid([-45.0, 45.0], [0.0, 90.0, 180.0, 270.0], indexing="ij"))
PLACE = np.array([1, 6, 3])
FIT = {"place": PLACE, "lat": LAT[PLACE], "lon": LON[PLACE], "LCMA": np.array([30.0, 60.0, 90.0]),
       "leaf_lifespan": np.array([1.2, 2.0, 4.0]), "by_type_place": np.arange(8), "by_type_LCMA": np.full((8, 17), 40.0), "initial_C_fol": np.zeros(3), "update": 40, "identity": np.zeros(4, np.uint8)}


def read(tmp_path, **changes):
    np.savez(tmp_path / "fit.npz", **{k: v for k, v in {**FIT, **changes}.items() if v is not None})
    config, md5 = with_fitted_parameters(CarbonConfig(scheme="differland"), tmp_path / "fit.npz", LAT, LON)
    assert md5 == file_md5(tmp_path / "fit.npz")
    return config


def test_each_value_lands_on_its_column_and_the_rest_keep_the_default(tmp_path):
    default = CarbonConfig(scheme="differland")
    fitted = read(tmp_path, lon=np.array([90.0, -180.0, -90.0]))            # the same meridians, written -180..180
    assert np.asarray(fitted.LCMA).tolist() == [default.LCMA, 30.0, default.LCMA, 90.0, default.LCMA, default.LCMA, 60.0, default.LCMA]
    assert np.asarray(fitted.leaf_lifespan)[PLACE].tolist() == [1.2, 2.0, 4.0]
    assert fitted._replace(LCMA=default.LCMA, leaf_lifespan=default.leaf_lifespan) == default


@pytest.mark.parametrize("changes, message", [
    ({"lat": LAT[PLACE] + 1.0}, "grid"), ({"lon": LON[PLACE] + 1.0}, "grid"), ({"place": np.array([1, 6, 8])}, "grid"),
    ({"lat": np.array([-45.0, np.nan, -45.0])}, "grid"), ({"lon": np.array([90.0, np.nan, 270.0])}, "grid"),
    ({"place": np.array([1, 1, 3]), "lat": LAT[[1, 1, 3]], "lon": LON[[1, 1, 3]]}, "grid"),
    ({"LCMA": np.array([30.0, 60.0, 151.0])}, "LCMA"), ({"LCMA": np.array([30.0, np.nan, 90.0])}, "LCMA"), ({"LCMA": np.array([30.0])}, "LCMA"), ({"LCMA": np.array([30, 60, 90])}, "LCMA"),
    ({"K_CO2": np.full(3, 400.0)}, "K_CO2"), ({"LCMA": None, "leaf_lifespan": None}, "expected fields")])
def test_a_file_that_does_not_fit_the_run_is_refused(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        read(tmp_path, **changes)

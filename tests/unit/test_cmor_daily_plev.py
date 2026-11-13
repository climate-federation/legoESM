"""Daily (CMIP6 ``day`` table) ua / va / zg on a selectable set of
pressure levels (``OutputConfig.daily_plev_hpa``).

The default (850 hPa only) keeps the single-level file; more levels are
stacked onto one pressure axis per variable, highest pressure first.
"""

import numpy as np
import pytest

from legoesm.io.cmor_output import (
    CFWriter, CMIP6_PLEV19, DEFAULT_DAILY_PLEV_HPA, daily_plev_field_name,
    validate_daily_plev_hpa,
)

xr = pytest.importorskip("xarray")

NLAT, NLON = 4, 8
LAT = np.linspace(-67.5, 67.5, NLAT)
LON = np.linspace(22.5, 337.5, NLON)
DAYS = [(0, 1), (0, 2), (0, 3)]


def _writer(tmp_path):
    return CFWriter(output_dir=tmp_path, experiment_id="amip",
                    model_id="legoESM-1-0", freq="day", ref_date="1979-01-01")


def _level_field(hpa, offset=0.0):
    """(n_days, nlat, nlon): value = level [hPa] + day index + offset."""
    day = np.arange(len(DAYS), dtype=np.float64)[:, None, None]
    return np.full((len(DAYS), NLAT, NLON), float(hpa) + offset) + day


def _daily_data(levels_by_var):
    data = {"days": list(DAYS)}
    for var, (levels, offset) in levels_by_var.items():
        for hpa in levels:
            data["field_2d_" + daily_plev_field_name(var, hpa)] = (
                _level_field(hpa, offset))
    return data


def test_default_is_850_and_names_are_unchanged():
    assert DEFAULT_DAILY_PLEV_HPA == (850.0,)
    assert daily_plev_field_name("ua", 850.0) == "ua850"
    assert daily_plev_field_name("zg", 1000.0) == "zg1000"
    assert daily_plev_field_name("va", 10.0) == "va10"


def test_single_level_file_keeps_length_one_axis(tmp_path):
    """Default: one file per variable on a length-1 85000 Pa axis."""
    paths = _writer(tmp_path).write_daily(
        _daily_data({"ua": ([850.0], 0.0), "zg": ([850.0], 5000.0)}),
        lat=LAT, lon=LON)
    assert sorted(p.name.split("_")[0] for p in paths) == ["ua", "zg"]
    [zg_path] = [p for p in paths if p.name.startswith("zg_day_")]
    with xr.open_dataset(zg_path, decode_times=False) as ds:
        assert ds["zg"].dims == ("time", "plev", "lat", "lon")
        assert ds["zg"].shape == (len(DAYS), 1, NLAT, NLON)
        np.testing.assert_array_equal(ds["plev"].values, [85000.0])
        np.testing.assert_allclose(
            ds["zg"].values[:, 0], _level_field(850.0, 5000.0))


def test_multi_level_is_one_file_with_exactly_the_requested_levels(tmp_path):
    """Requested levels share ONE file per variable; the axis holds exactly
    those levels, highest pressure first, each with its own data."""
    levels = [500.0, 1000.0, 10.0, 850.0]          # deliberately unsorted
    paths = _writer(tmp_path).write_daily(
        _daily_data({"ua": (levels, 0.0), "va": (levels, 0.25),
                     "zg": (levels, 5000.0)}),
        lat=LAT, lon=LON)
    assert sorted(p.name.split("_")[0] for p in paths) == ["ua", "va", "zg"]
    assert len(list(tmp_path.rglob("*_day_*.nc"))) == 3
    expect_hpa = [1000.0, 850.0, 500.0, 10.0]
    for var, offset in (("ua", 0.0), ("va", 0.25), ("zg", 5000.0)):
        [path] = [p for p in paths if p.name.startswith(f"{var}_day_")]
        with xr.open_dataset(path, decode_times=False) as ds:
            np.testing.assert_array_equal(
                ds["plev"].values, [100.0 * h for h in expect_hpa])
            assert ds[var].shape == (len(DAYS), 4, NLAT, NLON)
            for k, hpa in enumerate(expect_hpa):
                np.testing.assert_allclose(
                    ds[var].values[:, k], _level_field(hpa, offset))


def test_appending_other_levels_to_an_existing_file_is_an_error(tmp_path):
    """A series written on one set of levels cannot be extended with
    another (the option changed mid-run): hard error, not a broadcast."""
    writer = _writer(tmp_path)
    writer.write_daily(_daily_data({"zg": ([850.0], 0.0)}), lat=LAT, lon=LON)
    later = _daily_data({"zg": ([850.0, 500.0], 0.0)})
    later["days"] = [(0, 4), (0, 5), (0, 6)]
    with pytest.raises(ValueError, match="pressure axis on disk"):
        writer.write_daily(later, lat=LAT, lon=LON)


def test_validate_accepts_plev8_and_returns_floats():
    plev8 = [1000, 850, 700, 500, 250, 100, 50, 10]
    out = validate_daily_plev_hpa(plev8)
    assert out == tuple(float(p) for p in plev8)
    assert all(100.0 * p in CMIP6_PLEV19 for p in out)


@pytest.mark.parametrize("bad, match", [
    ([850.0, 860.0], "not on the plev19 axis"),
    ([850.0, 500.0, 850.0], "duplicate"),
    ([], "at least one level"),
    (850.0, "sequence"),
])
def test_validate_rejects(bad, match):
    with pytest.raises(ValueError, match=match):
        validate_daily_plev_hpa(bad)


def test_unknown_level_error_names_the_legal_set():
    with pytest.raises(ValueError) as exc:
        validate_daily_plev_hpa([860.0])
    for hpa in (1000.0, 850.0, 500.0, 10.0, 1.0):
        assert str(hpa) in str(exc.value)


def test_collector_slices_requested_levels_for_the_named_variables():
    """``DiagnosticCollector._daily_plev_slices`` (shared by both collection
    sites): one 2-D field per requested level and present variable."""
    from legoesm.driver.diagnostics import DiagnosticCollector

    def _dc(**kw):
        return DiagnosticCollector(
            nlev=4, sigma_full=np.linspace(0.1, 0.9, 4),
            dsigma=np.full(4, 0.25), output_dir=None, **kw)

    plev_sorted = np.sort(CMIP6_PLEV19)
    cube = np.broadcast_to(plev_sorted, (NLAT, NLON, 19)).copy()
    fields_3d = {"ua": cube, "va": cube + 1.0, "zg": cube + 2.0}

    got = _dc()._daily_plev_slices(fields_3d, ("ua", "va", "zg"))
    assert sorted(got) == ["ua850", "va850", "zg850"]
    np.testing.assert_array_equal(got["zg850"], 85002.0)

    dc = _dc(daily_plev_hpa=(500.0, 10.0))
    got = dc._daily_plev_slices(fields_3d, ("ua", "va", "zg"))
    assert sorted(got) == ["ua10", "ua500", "va10", "va500", "zg10", "zg500"]
    np.testing.assert_array_equal(got["ua500"], 50000.0)
    np.testing.assert_array_equal(got["va10"], 1001.0)
    # The state-collect site asks for winds only: no zg key appears.
    assert sorted(dc._daily_plev_slices(fields_3d, ("ua", "va"))) == [
        "ua10", "ua500", "va10", "va500"]
    # A variable that was not produced is simply absent.
    assert sorted(dc._daily_plev_slices({"ua": cube}, ("ua", "va"))) == [
        "ua10", "ua500"]

    with pytest.raises(ValueError, match="plev19"):
        _dc(daily_plev_hpa=(860.0,))

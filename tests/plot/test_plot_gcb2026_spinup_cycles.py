"""Direct tests of TRENDY cycle totals, land NaNs, plotted gaps, and CSV output.

Run via SLURM; no login-node execution is intended.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from legoesm import constants

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "plot_gcb2026_spinup_cycles", _ROOT / "scripts/plot/plot_gcb2026_spinup_cycles.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

FIELD_VALUES = {
    "c_gpp": 2.0, "c_r_auto": 0.5, "c_r_het": 0.25, "NBP": 1.25,
    "C_total": 200.0, "C_wood": 20.0,
    "C_som_active": 30.0, "C_som_slow": 40.0, "C_som_passive": 50.0,
}


@pytest.fixture
def tapes(tmp_path):
    import xarray as xr

    # Latitude bands cover 1/4, 1/2, 1/4 of the sphere. The land fractions
    # give land area (1/4 * 3/4 + 1/2 * 1/4 + 1/4 * 1/2) = 7/16 sphere.
    fraction = np.array([[0.0, 1.0, 1.0, 1.0], [0.25] * 4, [0.5] * 4])
    for cycle, years in (("cycle2", (1901, 1903)), ("cycle10", (1901,))):
        for year in years:
            factor = 1.0 if year == 1901 else 2.0
            data = {}
            for variable, value in FIELD_VALUES.items():
                field = np.full((1, 3, 4), value * factor)
                field[0, 0, 0] = np.nan  # ocean NaN must not contaminate the integral
                data[variable] = (("time", "lat", "lon"), field)
            ds = xr.Dataset(
                data | {"land_fraction": (("lat", "lon"), fraction)},
                coords={"time": [0.0], "lat": [-60.0, 0.0, 60.0],
                        "lon": [-135.0, -45.0, 45.0, 135.0]},
            )
            path = tmp_path / "trendy_spinup" / cycle / f"seg{year}"
            path.mkdir(parents=True)
            ds.to_netcdf(path / f"lmip_biophys.annual.{year}.nc")
    return tmp_path


def test_uniform_fields_equal_analytic_global_totals_and_missing_years_are_gaps(tapes):
    cycles = mod.load_cycles(tapes)
    assert list(cycles) == ["cycle2", "cycle10"]
    land_area = 4 * np.pi * constants.R_earth**2 * (7 / 16)
    for index, factor in ((0, 1.0), (2, 2.0)):
        for variable in mod.VARIABLES:
            value = (sum(FIELD_VALUES[p] for p in mod.SOM_POOLS)
                     if variable == mod.SOM_LABEL else FIELD_VALUES[variable])
            expected = value * factor * land_area / 1e15
            if variable in mod.FLUXES:
                expected *= 365.0  # independent analytic noleap-year expectation
            np.testing.assert_allclose(cycles["cycle2"][variable][index], expected, rtol=1e-12)
    for series in cycles.values():
        assert all(np.isnan(values[1]) for values in series.values())
        assert all(np.isnan(values[-1]) for values in series.values())


@pytest.mark.parametrize("variable", tuple(FIELD_VALUES))
def test_nan_on_land_is_fatal_with_year_variable_and_count(tapes, variable):
    import xarray as xr

    path = tapes / "trendy_spinup/cycle2/seg1903/lmip_biophys.annual.1903.nc"
    with xr.open_dataset(path, decode_times=False) as source:
        ds = source.load()
    ds[variable].values[0, 1, :2] = np.nan  # two nonzero-fraction land cells
    ds.to_netcdf(path)
    with pytest.raises(ValueError, match=rf"year 1903: {variable}: 2 land cell\(s\).*NaN"):
        mod.load_cycles(tapes)


def test_cli_writes_matching_csv_and_two_panels_with_gaps(tapes, monkeypatch):
    from matplotlib.figure import Figure

    saved = {}
    original = Figure.savefig

    def capture(figure, *args, **kwargs):
        saved["figure"] = figure
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    output = tapes / "plots/cycles.png"
    assert mod.main(["--runs-dir", str(tapes), "--output", str(output),
                     "--run-name", "synthetic run"]) == 0
    assert output.is_file()
    figure = saved["figure"]
    assert len(figure.axes) == 2
    assert "PgC/yr" in figure.axes[0].get_ylabel()
    assert "PgC" in figure.axes[1].get_ylabel()
    assert "Forcing year" == figure.axes[1].get_xlabel()
    title = figure._suptitle.get_text()
    assert "synthetic run" in title and "1901-1920" in title
    assert "cycle2: n=2 years" in title and "cycle10: n=1 years" in title
    for axis, n_variables in zip(figure.axes, (4, 3)):
        assert len(axis.lines) == n_variables * 2
        for line in axis.lines:
            np.testing.assert_array_equal(line.get_xdata(), np.arange(1901, 1921))
            assert np.isnan(line.get_ydata()[1])
    with output.with_suffix(".csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 40
    assert rows[1]["forcing_year"] == "1902"
    assert all(rows[1][key] == "" for key in rows[1] if key not in ("cycle", "forcing_year"))
    cycles = mod.load_cycles(tapes)
    for row in rows:
        index = int(row["forcing_year"]) - 1901
        for variable in mod.VARIABLES:
            units = "PgC/yr" if variable in mod.FLUXES else "PgC"
            value = cycles[row["cycle"]][variable][index]
            cell = row[f"{variable} ({units})"]
            if np.isnan(value):
                assert cell == ""
            else:
                assert float(cell) == value


def test_duplicate_annual_tapes_are_rejected(tapes):
    source = tapes / "trendy_spinup/cycle2/seg1901/lmip_biophys.annual.1901.nc"
    duplicate = source.parent.parent / "seg_duplicate" / source.name
    duplicate.parent.mkdir()
    duplicate.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="cycle2: two annual tapes for 1901"):
        mod.load_cycles(tapes)

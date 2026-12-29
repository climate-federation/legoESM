"""Direct tests for the GCB2026 reference figure's area integrals."""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np

from legoesm import constants

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "plot_gcb2026_reference", _ROOT / "scripts" / "plot" / "plot_gcb2026_reference.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

LAT = np.arange(-89.75, 90, 0.5)
LON = np.arange(-179.75, 180, 0.5)


def test_area_integral_of_uniform_flux_is_sphere_area():
    area = mod.cell_area_m2(LAT, LON)
    np.testing.assert_allclose(area.sum(), 4 * np.pi * constants.R_earth**2, rtol=1e-12)
    # 1 gC/m2/yr everywhere, half the cells NaN (ocean) -> half the sphere.
    f = np.ones_like(area)
    f[:, : LON.size // 2] = np.nan
    np.testing.assert_allclose(mod.map_total_pgc(f, area), 2 * np.pi * constants.R_earth**2 / 1e15, rtol=1e-12)


def test_bands_partition_the_globe_with_exact_cap_areas():
    area = mod.cell_area_m2(LAT, LON)
    f = np.ones_like(area)
    b = mod.band_totals_pgc(f, area, LAT)
    np.testing.assert_allclose(sum(b.values()), mod.map_total_pgc(f, area), rtol=1e-12)
    cap = 2 * np.pi * constants.R_earth**2 * (1 - np.sin(np.deg2rad(30.0))) / 1e15
    np.testing.assert_allclose(b["North (>30N)"], cap, rtol=1e-12)
    np.testing.assert_allclose(b["South (<30S)"], cap, rtol=1e-12)


def test_unit_conversions():
    # 1 kg C/m2/s = 1000 g x 365.25 d x 86400 s per year (vote 2026-12-02).
    np.testing.assert_allclose(mod.KG_M2_S_TO_G_M2_YR, 3.15576e10, rtol=1e-15)
    assert mod.KG_TO_G == 1e3


def test_partial_latitude_grid_area_is_its_zone():
    # GCB driver maps start at 60.25S: area must be the zone above 60.5S, not rescaled to a sphere.
    lat = np.arange(-60.25, 90, 0.5)
    area = mod.cell_area_m2(lat, LON)
    zone = 2 * np.pi * constants.R_earth**2 * (1 - np.sin(np.deg2rad(-60.5)))
    np.testing.assert_allclose(area.sum(), zone, rtol=1e-12)


def test_band_membership_is_not_mirrored():
    area = mod.cell_area_m2(LAT, LON)
    f = np.where(LAT[:, None] >= 30.0, 1.0, 0.0) * np.ones_like(area)
    b = mod.band_totals_pgc(f, area, LAT)
    assert b["North (>30N)"] > 0 and b["South (<30S)"] == 0 and b["Tropics"] == 0

"""The ICON-NH matrix lane is selected only by ``--grid icon``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_MATRIX = Path(__file__).resolve().parents[2] / "scripts" / "matrix" / "run_atmosphere_test_matrix.py"
ICON_CASES = {"icon_rest_topo", "icon_gravity_wave", "icon_jw_steady", "icon_jw_baroclinic",
              "icon_mountain_rossby"}


@pytest.fixture(scope="module")
def mm():
    spec = importlib.util.spec_from_file_location("_atm_matrix_icon_lane", _MATRIX)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_atm_matrix_icon_lane"] = mod
    spec.loader.exec_module(mod)
    return mod


def _cases(mm, grid):
    args = SimpleNamespace(only="all", family="all", grid=grid, test=None)
    return {tc.case for tc in mm.filter_tests(mm.TEST_MATRIX, args)}


def test_icon_lane_only_under_grid_icon(mm):
    assert _cases(mm, "icon") == ICON_CASES
    assert not (_cases(mm, "all") & ICON_CASES)
    assert mm.ICON_GRID_TYPE not in mm.GRID_TYPES
    for case in ICON_CASES:
        assert mm.RUNNERS[case] is mm.run_icon_nh
        assert case in mm._ICON_CASES

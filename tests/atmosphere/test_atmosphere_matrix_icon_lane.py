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


def test_case_checks_reject_a_frozen_step(mm):
    """Every ICON case gate fails when the state did not move."""
    import numpy as np
    from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
    from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (ICONVerticalConfig,
                                                                build_icon_metrics)
    from legoesm.grids.icon_grid import create_icon_grid
    g = create_icon_grid(2)
    m = build_icon_metrics(g, ICONVerticalConfig(num_levels=12, model_top_height=20000.0,
                                                 rayleigh_damping_height=15000.0))
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    for case in ICON_CASES:
        ok, _ = mm._icon_case_check(case, st, st, g, m, 9.0, 9.0, background=st)
        assert not ok, case
    np.testing.assert_equal(mm._ICON_MASS_DRIFT_TOL, 1e-12)


def test_gw_gate_rejects_disturbance_confined_to_launch_site(mm):
    """A decaying disturbance confined to the launch region (no propagation)
    must fail the gravity-wave gate (codex round 7)."""
    import jax.numpy as jnp
    import numpy as np
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
    from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (ICONVerticalConfig,
                                                                build_icon_metrics)
    from legoesm.grids.icon_grid import create_icon_grid
    g = create_icon_grid(3, radius=constants.R_earth / 125.0, omega=0.0)
    m = build_icon_metrics(g, ICONVerticalConfig(num_levels=20, model_top_height=10000.0,
                                                 lowest_layer_thickness=0.0,
                                                 flat_height=10000.0,
                                                 rayleigh_damping_height=2e4))
    st0 = ic.dcmip31_gravity_wave(g, m)
    bg = ic.dcmip31_gravity_wave(g, m, dtheta=0.0)
    lat, lon = np.asarray(g.cell_lat), np.asarray(g.cell_lon)
    r = np.arccos(np.clip(np.cos(lat) * np.cos(lon - 2.0 * np.pi / 3.0), -1, 1))
    near = jnp.asarray((r < 0.5)[:, None] * 1.0)
    # bubble decays to 7 %, leaves 0.3 K residual near the launch site, w moves there
    th = bg.theta_v + 0.07 * (st0.theta_v - bg.theta_v) + 0.3 * near
    end = st0._replace(theta_v=th, w=st0.w + 0.05 * jnp.asarray((r < 0.5)[:, None] * 1.0),
                       vn=st0.vn + 1e-3)
    ok, note = mm._icon_case_check("icon_gravity_wave", end, st0, g, m, 1 / 24, 1 / 24,
                                   background=bg)
    assert not ok, note

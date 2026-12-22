"""Direct test of the A_h momentum/work summary used by the OceanBench prereg."""
import numpy as np
import pytest

from scripts.validate.ocean_fidelity.oceanbench_viscosity_momentum import momentum_summary


def test_summary_of_a_known_force_field():
    lat = np.deg2rad(np.array([-60.0, 0.0, 60.0]))
    fu = np.zeros((3, 4, 2)); fu[1] = 2.0; fu[2] = -1.0     # eastward at equator, westward at 60N
    fv = np.zeros((4, 4, 2))
    U = np.zeros_like(fu); U[1] = -0.5                        # force opposes flow at equator
    s = momentum_summary(fu, fv, U, np.zeros_like(fv), lat, np.full(3, 10.0))
    assert s["net_zonal_force_N"] == pytest.approx(16.0 - 8.0)
    assert s["torque_share_of_gross"] == pytest.approx((16.0 - 4.0) / (16.0 + 4.0))
    assert s["force_per_ocean_area_Pa"] == pytest.approx(8.0 / 30.0)
    assert s["ke_work_TW"] == pytest.approx(-8.0e-12)
    assert s["positive_work_lat_rows"] == 0 and s["finite"]


def test_summary_flags_non_finite():
    lat = np.zeros(1); fu = np.full((1, 1, 1), np.nan)
    assert not momentum_summary(fu, np.zeros((2, 1, 1)), fu * 0, np.zeros((2, 1, 1)), lat, np.ones(1))["finite"]

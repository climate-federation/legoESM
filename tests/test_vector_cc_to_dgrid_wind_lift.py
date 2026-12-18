"""Check the vector lift against solid-body relative vorticity at cell centres.

Scalar interpolation blends face-local wind components across panel seams
without rotating them. Its error should exceed the vector lift's by a wide
margin. Area RMS includes the persistent polar corner errors in #2976.
Convergence here applies to the global RMS, not the corner peaks.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.grids.cubed_sphere import create_cubed_sphere  # noqa: E402
from legoesm.grids.cubed_sphere_cdgrid import (  # noqa: E402
    create_cubed_sphere_cdgrid,
)
from legoesm.core.operators_cdgrid import (  # noqa: E402
    interp_center_to_corner,
    center_to_dgrid_vector,
    dgrid_vorticity,
)


_EQUATORIAL_SPEED = 30.0  # m/s
_C36_RMS_LIMIT = 15e-9  # s^-1; main 11.45e-9, pre-#2483 48.94e-9 (vote 2026-12-18, 3-0)


def _balanced_jet_cc_winds(n: int, nlev: int):
    """Smooth zonal jet (u_geo ∝ cos lat, v_geo = 0) in the cube cell-centre
    face-local basis — the field whose face-local components are discontinuous
    across panel seams and so expose the scalar-vs-vector lift difference.
    """
    grid = create_cubed_sphere(n)
    cd = create_cubed_sphere_cdgrid(grid)
    lat = jnp.asarray(grid.lat)  # (6, n, n)
    u_geo = (_EQUATORIAL_SPEED * jnp.cos(lat))[..., None] * jnp.ones((1, 1, 1, nlev))
    v_geo = jnp.zeros_like(u_geo)
    # pad_halo_vector_4d rotates the inputs back with the base grid's
    # cell-centre angles. The four-edge mean is a D-grid output diagnostic
    # and would put a second rotation error into this input fixture.
    ca = grid.cos_angle[..., None]
    sa = grid.sin_angle[..., None]
    u_fl = ca * u_geo + sa * v_geo
    v_fl = -sa * u_geo + ca * v_geo
    return cd, u_fl, v_fl


def _vorticity_error(cd, u_d, v_d):
    """Area-weighted RMS error (s^-1) on the first of four identical levels."""
    grid = cd.base
    lat = np.asarray(grid.lat, dtype=float)
    exact = 2 * _EQUATORIAL_SPEED * np.sin(lat) / grid.radius
    actual = np.asarray(dgrid_vorticity(u_d, v_d, cd))[..., 0]
    return np.sqrt(np.average((actual - exact) ** 2, weights=np.asarray(grid.area)))


def test_vector_lift_solid_body_vorticity():
    n, nlev = 36, 4
    cd, u_fl, v_fl = _balanced_jet_cc_winds(n, nlev)
    vector = _vorticity_error(cd, *center_to_dgrid_vector(u_fl, v_fl, cd))

    # Negative control using the same face-local winds without halo rotation.
    uv = jnp.stack([u_fl, v_fl], axis=-1).reshape(6, n, n, nlev * 2)
    uvd = interp_center_to_corner(uv, cd).reshape(6, n + 1, n + 1, nlev, 2)
    scalar = _vorticity_error(cd, uvd[..., 0], uvd[..., 1])

    print(f"C36 RMS (s^-1) vector={vector:.6e} scalar={scalar:.6e}")
    assert vector < _C36_RMS_LIMIT
    assert scalar > _C36_RMS_LIMIT
    assert vector < scalar / 5.0


def test_vector_lift_vorticity_converges():
    def error(n):
        cd, u_fl, v_fl = _balanced_jet_cc_winds(n, 4)
        return _vorticity_error(cd, *center_to_dgrid_vector(u_fl, v_fl, cd))

    coarse, fine = error(24), error(48)
    print(f"RMS (s^-1) C24={coarse:.6e} C48={fine:.6e} C48/C24={fine/coarse:.6f}")
    assert fine < coarse

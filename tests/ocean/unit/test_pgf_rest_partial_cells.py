"""A resting ocean over a partial-cell ridge must stay at rest.

Horizontally uniform T(z), S(z), no forcing, Wright in-situ EOS.  Neighbouring
partial bottom cells have centres at different depths; the default
pgf_scheme="adcroft" shifts their pressures to a common depth with the two-cell
mean density, exact for a density linear in depth.  What curvature leaves is
3.1 cm/s after two days in this ridge box (4.0 m/s before the pressure was
integrated between the actual cell centres), the same as the density Jacobian
of Shchepetkin and McWilliams (2003), pgf_scheme="smc03": 3.2 cm/s.
"""
import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.core.precision import PrecisionPolicy, set_policy  # noqa: E402
from legoesm.grids.factory import create_regional_grid  # noqa: E402
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel  # noqa: E402
from legoesm.ocean.init_latlon_cgrid import (  # noqa: E402
    make_partial_cell_latlon, rest_state_latlon_cgrid_ocean)
from legoesm.ocean.physics.combined import OceanPhysicsConfig  # noqa: E402
from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig  # noqa: E402
from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig  # noqa: E402
from legoesm.ocean.state import LatLonCGridOceanConfig, OceanSurfaceForcing  # noqa: E402
from legoesm.ocean.vertical import compute_layer_thickness, create_z_star_from_thicknesses  # noqa: E402

set_policy(PrecisionPolicy.fp64())
DT = 1800.0
N_STEPS = 96          # 2 days


def _rest_max_speed(pgf_scheme):
    grid, wall = create_regional_grid("latlon", n_lat=12, n_lon=16, lat_south=-6.0,
                                      lat_north=6.0, lon_west=190.0, lon_east=206.0)
    lon = np.broadcast_to(np.linspace(189.5, 206.5, 18)[None, :], (14, 18))
    ocean = np.asarray(wall) > 0.5
    H = np.where(ocean, 4000.0 - 2500.0 * np.exp(-((lon - 198.0) / 2.0) ** 2), 0.0)   # a steep ridge
    dz = np.geomspace(10.0, 700.0, 10)
    dz *= 4000.0 / dz.sum()
    zc = create_z_star_from_thicknesses(dz)
    zc_pc, H2, lm = make_partial_cell_latlon(zc, H, ocean.astype(float))
    st = rest_state_latlon_cgrid_ocean(grid, zc_pc, land_mask_override=jnp.asarray(lm),
                                       H_bathy_override=jnp.asarray(H2), H_max=float(zc.H_max))
    h0 = np.asarray(compute_layer_thickness(st.eta.data, st.H_bathy.data, zc_pc))
    mask3 = (h0 > 0) & ocean[..., None] & (np.asarray(lm) > 0.5)[..., None]
    zmid = np.cumsum(dz) - dz / 2
    T0 = (4.0 + 24.0 * np.exp(-zmid / 200.0))[None, None, :] * mask3
    S0 = (34.6 + 0.6 * np.exp(-zmid / 300.0))[None, None, :] * mask3
    st = st._replace(T=st.T.replace(data=jnp.asarray(T0)), S=st.S.replace(data=jnp.asarray(S0)))
    z = jnp.zeros_like(st.eta.data)
    sf = OceanSurfaceForcing(tau_x=z, tau_y=z, q_net=z, sw_down=None)
    cfg = LatLonCGridOceanConfig.from_flat(pgf_scheme=pgf_scheme, eos="wright", physics=OceanPhysicsConfig(
        vertical_mixing=VerticalMixingConfig(scheme="kpp"), lateral_mixing=LateralMixingConfig(scheme="none"),
        shortwave_penetration=None))
    model = LatLonCGridOceanModel(grid, zc_pc, cfg)
    for _ in range(N_STEPS):
        st = model.step(st, DT, surface_forcing=sf)
    return float(max(jnp.abs(st.u.data).max(), jnp.abs(st.v.data).max()))


@pytest.mark.parametrize("pgf_scheme", ["adcroft", "smc03"])
def test_a_resting_ocean_stays_at_rest(pgf_scheme):
    assert _rest_max_speed(pgf_scheme) < 0.05


def test_a_column_without_water_has_no_pressure_anomaly():
    """Zero thickness: 0/0 in the extrapolation to the surface, once."""
    from legoesm.ocean.dynamics.ocean_tendency_common import iterate_eos_and_pressure_anomaly
    from legoesm.ocean.eos import make_eos_fn
    h = jnp.array([[0.0, 0.0, 0.0], [10.0, 20.0, 30.0]])
    T = jnp.array([[0.0, 0.0, 0.0], [10.0, 8.0, 5.0]])
    f = lambda t: iterate_eos_and_pressure_anomaly(  # noqa: E731
        t, 35.0 * (h > 0.0), jnp.ones(2), lambda q: q, make_eos_fn("wright"),
        h[1], constants.rho_ocean, constants.g, is_active_3d=h > 0.0, h_actual=h,
        quadrature="trapezoid")[2]
    assert np.all(np.isfinite(f(T))) and np.any(np.asarray(f(T))[1] != 0.0)
    assert np.all(np.isfinite(jax.grad(lambda t: jnp.sum(f(t)[1]))(T)))

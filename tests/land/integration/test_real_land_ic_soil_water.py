"""The spun-up mpas6 land state keeps its deep soil water on the AMIP soil.

Its suction belongs to the spin-up's Clapp-Hornberger soil: read on the AMIP
(van Genuchten) soil it means 0.22 of water in the lowest layer, not 0.289.  Until
3ca6d56ce1 (5 October 2026) the Richards step started from it lost half the water
of the soil (861 -> 435 mm) in its first five minutes; since 18 October it keeps the
water whatever the suction (#3498).  Needs the gitignored IC and the CLM
surfdata; skipped where they are absent.
"""
from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[3]
_IC = pathlib.Path(os.environ.get(
    "LEGOESM_LAND_IC_MPAS6", _REPO / "data/lmip_soil_ic/soil_ic_mpas6.npz"))
_CLM = pathlib.Path(os.environ.get(
    "LEGOESM_CLM_SURFDATA",
    "/work/bb1596/b309178/diffESM/legoesm_ap/data/clm/"
    "surfdata_1.9x2.5_16pfts_CMIP6_simyr2000.nc"))
# Coast of Peru (4.8 S, 81.0 W): all its layers together hold 6.5 mm less than the
# solver's driest soil, so the conversion refuses it.  Production's start file (_v3)
# has no such column.
_TOO_DRY = 19808

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (_IC.is_file() and _CLM.is_file()),
                       reason="needs the mpas6 land IC and the CLM surfdata"),
]


def test_one_day_of_soil_water_keeps_the_ic_deep_root_zone(float64):
    import jax
    import jax.numpy as jnp
    from legoesm.grids.factory import create_grid
    from legoesm.land.clm_surface_map import (
        clm_hydraulics_config, load_clm_surface)
    from legoesm.land.restart import (
        HYDRAULICS_SOURCE_CLM_MAP, convert_ic_soil_water, load_land_restart,
        soil_hydraulics_stamp)
    from legoesm.land.richards import RichardsConfig, solve_richards
    from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
    from legoesm.land.soil_hydraulics import theta_from_psi

    g = create_grid("mpas", resolution=6)
    lat = np.rad2deg(np.asarray(g.latCell))
    lon = np.rad2deg(np.asarray(g.lonCell))
    h = clm_hydraulics_config(load_clm_surface(str(_CLM), lat, lon, vg_air_entry_m=-0.02))
    grid = make_soil_grid(SoilGridConfig(n_layers=10, total_depth=3.0,
                                         growth_factor=2.0))
    dz_mm = 1e3 * np.asarray(grid.dz, np.float64)
    st, meta = load_land_restart(_IC, expected_land_mode="multilayer",
                                 expected_ncol=lat.size)
    st = st._replace(surface_water=jnp.zeros(lat.size))
    stamp = soil_hydraulics_stamp(h.retention_curve, HYDRAULICS_SOURCE_CLM_MAP, _CLM)
    with pytest.raises(ValueError, match="^1 land column"):
        convert_ic_soil_water(st, meta, h, stamp, grid.dz)
    keep = np.arange(lat.size) != _TOO_DRY
    conv, rep = convert_ic_soil_water(st, meta, h, stamp, grid.dz, land_mask=keep)
    assert rep is not None

    def water(theta, pond):                                            # [mm]
        return np.asarray(theta, np.float64) @ dz_mm + 1e3 * np.asarray(pond, np.float64)

    # The conversion moves water inside a column (and onto it); on this file it makes and loses none,
    np.testing.assert_allclose(water(conv.theta_soil, conv.surface_water),
                               water(st.theta_soil, st.surface_water), rtol=0, atol=1e-9)
    # and gives every layer the suction of its water on this soil; the file's own means far less.
    deep = lambda theta: float(np.asarray(theta)[keep, -1].mean())
    deep0 = deep(st.theta_soil)
    np.testing.assert_allclose(np.asarray(theta_from_psi(conv.psi_soil, h))[keep],
                               np.asarray(conv.theta_soil)[keep], rtol=0, atol=1e-6)
    assert deep0 - deep(theta_from_psi(st.psi_soil, h)) > 0.05

    # The solver, on every tenth column.
    idx = np.flatnonzero(keep)[::10]
    pick = lambda a: jnp.asarray(a)[idx]
    h = h._replace(**{k: pick(v) for k, v in h._asdict().items()
                      if np.ndim(v) and np.shape(v)[0] == lat.size})
    z = jnp.zeros(idx.size)
    start = lambda s: (pick(s.psi_soil), pick(s.theta_soil), pick(s.surface_water), z)

    def step(c, _):
        o = solve_richards(c[0], c[1], grid, h, RichardsConfig(), z, jnp.zeros_like(c[1]),
                           300.0, surface_water=c[2])
        return (o.psi_new, o.theta_new, o.surface_water,
                c[3] + 300.0 * (o.runoff_surface + o.runoff_subsurface)), None   # [mm] gone

    # A step from the file's own suction keeps the water of the soil all the same.
    first = jax.jit(lambda c: step(c, None)[0])(start(st))
    before = water(pick(st.theta_soil), z)
    np.testing.assert_allclose(water(*first[1:3]) + np.asarray(first[3]), before, rtol=0, atol=1e-6)
    assert abs((np.asarray(first[1]) @ dz_mm - before).mean()) < 1.0
    # A day from the converted state: the soil drains (measured 13 mm), the budget closes and
    # the lowest layer keeps the water it has in the file.
    day = jax.jit(lambda c: jax.lax.scan(step, c, None, length=288)[0])(start(conv))
    np.testing.assert_allclose(water(*day[1:3]) + np.asarray(day[3]),
                               water(pick(conv.theta_soil), pick(conv.surface_water)), rtol=0, atol=1e-6)
    gone = float((water(pick(conv.theta_soil), z) - water(day[1], z)).mean())   # out of the soil alone
    assert 1.0 < gone < 50.0, gone
    change = float((day[1] - pick(st.theta_soil))[:, -1].mean())
    assert abs(change) < 0.005, change

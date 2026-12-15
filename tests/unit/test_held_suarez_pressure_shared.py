"""The four Held-Suarez wrappers (cube, lat-lon, MPAS, spectral) share one
full-level pressure / sigma_eff helper (audit item 11)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.forcing.idealized import held_suarez as HS
from legoesm.atmosphere.idealized import held_suarez_topo as T
from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels

_X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")


def _bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


@_X64
@pytest.mark.parametrize("hybrid", [False, True])
def test_all_four_wrappers_call_the_shared_helper(monkeypatch, hybrid):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.voronoi import create_voronoi_mesh
    c = standard_hybrid_levels(6) if hybrid else create_sigma_coordinate(6)
    seen = []
    real = HS._hs_full_level_pressure
    monkeypatch.setattr(HS, "_hs_full_level_pressure", lambda *a: seen.append(1) or real(*a))
    for init, forc, g in ((T.held_suarez_topo_init, HS.held_suarez_forcing, create_cubed_sphere(4)),
                          (T.held_suarez_topo_init_latlon, HS.held_suarez_forcing_latlon,
                           create_latlon_grid(6, 12)),
                          (T.held_suarez_topo_init_mpas, HS.held_suarez_forcing_mpas, create_voronoi_mesh(2)),
                          (T.held_suarez_topo_init_spectral, HS.held_suarez_forcing_spectral,
                           create_gaussian_grid(n_max=10))):
        forc(init(g, c, h_0=1000.0), g, c)
    assert seen == [1, 1, 1, 1]


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_helper_matches_former_blocks_bitwise(dt):
    if dt == "float64" and not jax.config.jax_enable_x64:
        pytest.skip("float64 needs x64")
    r = np.random.default_rng(0)
    Tf = jnp.asarray(250 + r.random((5, 7, 6)), dt)
    ps = jnp.asarray(9.6e4 + 1e3 * r.random((5, 7)), dt)
    sc = create_sigma_coordinate(6, dtype=dt)
    p, se = HS._hs_full_level_pressure(Tf, ps, sc)
    assert _bits(p, ps[..., None] * sc.sigma_full)
    assert _bits(se, jnp.broadcast_to(sc.sigma_full[None, None, :], Tf.shape))
    hc = standard_hybrid_levels(6)
    p, se = HS._hs_full_level_pressure(Tf, ps, hc)
    pf = HS.pressure_from_hybrid(hc, ps)
    assert _bits(p, pf) and _bits(se, pf / jnp.maximum(ps[..., None], 1.0))

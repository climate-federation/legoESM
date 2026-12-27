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


def _frozen_former_block(lead):
    """The wrapper's former inline block (before the shared helper), verbatim;
    ``lead`` = rank of p_s, ``spectral`` = the spectral sigma form."""
    def block(T, p_s, sigma_coord, spectral=False):
        if isinstance(sigma_coord, HS.HybridSigmaPressureCoordinate):
            p_full = HS.pressure_from_hybrid(sigma_coord, p_s)
            return p_full, p_full / jnp.maximum(p_s[..., None], 1.0)
        sigma_full = sigma_coord.sigma_full
        p_full = (p_s[..., None] * sigma_full if spectral
                  else HS.pressure_from_sigma(sigma_full, p_s))
        return p_full, jnp.broadcast_to(sigma_full[(None,) * lead + (slice(None),)], T.shape)
    return block


@_X64
@pytest.mark.parametrize("hybrid", [False, True])
def test_each_wrapper_output_matches_its_former_block_bitwise(monkeypatch, hybrid):
    """#2900: every output leaf of the four wrappers, shared helper vs a
    frozen copy of that wrapper's former inline block (cube rank-3 p_s,
    lat-lon / spectral rank-2, MPAS rank-1)."""
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.voronoi import create_voronoi_mesh
    c = standard_hybrid_levels(6) if hybrid else create_sigma_coordinate(6)
    real = HS._hs_full_level_pressure
    for init, forc, g, lead, spec in (
            (T.held_suarez_topo_init, HS.held_suarez_forcing, create_cubed_sphere(4), 3, False),
            (T.held_suarez_topo_init_latlon, HS.held_suarez_forcing_latlon,
             create_latlon_grid(6, 12), 2, False),
            (T.held_suarez_topo_init_mpas, HS.held_suarez_forcing_mpas,
             create_voronoi_mesh(2), 1, False),
            (T.held_suarez_topo_init_spectral, HS.held_suarez_forcing_spectral,
             create_gaussian_grid(n_max=10), 2, True)):
        st = init(g, c, h_0=1000.0)
        new = jax.tree_util.tree_leaves(forc(st, g, c))
        old_block = _frozen_former_block(lead)
        monkeypatch.setattr(HS, "_hs_full_level_pressure",
                            lambda Tf, ps, sc, _b=old_block, _s=spec: _b(Tf, ps, sc, _s))
        old = jax.tree_util.tree_leaves(forc(st, g, c))
        monkeypatch.setattr(HS, "_hs_full_level_pressure", real)
        assert len(new) == len(old) > 0, forc.__name__
        for a, b in zip(new, old):
            assert _bits(a, b), forc.__name__


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_hybrid_guard_floors_surface_pressure_at_1pa(dt):
    """The hybrid sigma_eff divides by max(p_s, 1 Pa): a cell with p_s = 0.5 Pa
    gets p / 1.0, not p / 0.5 (fails if the guard is removed)."""
    if dt == "float64" and not jax.config.jax_enable_x64:
        pytest.skip("float64 needs x64")
    hc = standard_hybrid_levels(6)
    ps = jnp.asarray([[1.0e5, 0.5]], dt)
    Tf = jnp.full((1, 2, 6), 250.0, dt)
    p, se = HS._hs_full_level_pressure(Tf, ps, hc)
    assert _bits(se[0, 1], p[0, 1] / jnp.asarray(1.0, dt))
    assert not np.allclose(np.asarray(se[0, 1]), np.asarray(p[0, 1] / ps[0, 1]))
    assert _bits(se[0, 0], p[0, 0] / ps[0, 0])

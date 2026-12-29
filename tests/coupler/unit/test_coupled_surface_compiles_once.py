"""The hourly surface step of the coupled driver compiles once.

The mixed-layer ocean, the ice, lake and open-water tiles and the coupling
window run eagerly.  Their flux iteration (``fori_loop``) and the closing of
the window (``lax.cond``) took a fresh closure, so every coupling step compiled
them anew and kept the executables mapped; a coupled run of the 5-degree gray
job died before day 60 with LLVM "Cannot allocate memory".
"""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import monitoring

from legoesm.core.coupling_fields import AtmToSurface
from legoesm.coupler.config import CouplerConfig, TileConfig
from legoesm.coupler.coupler import (
    ATM_OWNS_LAND_OCEAN, OwnedTileForcing, init_surface_state, make_coupler)
from legoesm.coupler.lake.config import LakeConfig
from legoesm.ice.config import SeaIceConfig
from legoesm.land.config import LandConfig
from legoesm.ocean.simple_ocean import (
    SimpleOceanConfig, init_slab_state, make_ocean)

SHAPE = (6, 4, 4)
DT = 3600.0


@contextlib.contextmanager
def _count_compiles():
    """List that grows by one entry per backend compile (disk cache off: a hit
    would hide the repeated compile)."""
    seen = []

    def listen(event, duration, **kw):
        if event == "/jax/core/compile/backend_compile_duration":
            seen.append(duration)

    was_on = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    monitoring.register_event_duration_secs_listener(listen)
    try:
        jax.block_until_ready(jax.jit(lambda x: x * 3.0 + 1.0)(jnp.ones(3)))
        assert seen, "control: the listener saw no compile of a fresh function"
        yield seen
    finally:
        monitoring.unregister_event_duration_listener(listen)
        jax.config.update("jax_enable_compilation_cache", was_on)


def _forcing(seed):
    r = np.random.default_rng(seed)
    f = lambda lo, hi: jnp.asarray(lo + (hi - lo) * r.random(SHAPE))
    one = jnp.ones(SHAPE)
    return AtmToSurface(
        sw_down=f(0.0, 400.0), lw_down=f(200.0, 400.0), precip_total=f(0.0, 1e-4),
        precip_snow=0.0 * one, T_lowest=f(265.0, 300.0), q_lowest=f(0.002, 0.012),
        u_lowest=f(-8.0, 8.0), v_lowest=f(-8.0, 8.0), p_lowest=95000.0 * one,
        p_surface=1.0e5 * one, rho_lowest=1.2 * one, cos_zenith=0.5 * one,
        co2_ppmv=400.0 * one, has_radiation=one, has_precipitation=one)


@pytest.mark.parametrize("mode", ["slab", "two_layer"])
@pytest.mark.parametrize("scheme", ["coare3", "most"])
def test_mixed_layer_ocean_compiles_once_and_matches_the_traced_step(mode, scheme):
    step = make_ocean(SimpleOceanConfig(mode=mode, bulk_scheme=scheme))
    traced = jax.jit(step)
    state = ref = init_slab_state(SHAPE, T_sfc_init=290.0)
    water = jnp.full(SHAPE, 0.7)
    forcings = [_forcing(i) for i in range(6)]
    for f in forcings:
        ref = traced(ref, f, DT, open_water_frac=water)[0]
    # the start state's constants are weakly typed; both layers are strong after two steps
    for f in forcings[:3]:
        state = step(state, f, DT, open_water_frac=water)[0]
    with _count_compiles() as seen:
        seen.clear()
        for f in forcings[3:]:
            state = step(state, f, DT, open_water_frac=water)[0]
        jax.block_until_ready(state)
        assert seen == [], f"{len(seen)} compiles in 3 repeated ocean steps"
    tol = 1e-13 if state.T_sfc.data.dtype == jnp.float64 else 1e-6
    for name in ("T_sfc", "T_deep"):
        np.testing.assert_allclose(np.asarray(getattr(state, name).data),
                                   np.asarray(getattr(ref, name).data), rtol=tol, atol=0)


@pytest.mark.parametrize("owned, categories", [(False, 1), (True, 1), (False, 5)])
def test_surface_tiles_compile_once(owned, categories):
    land, ice = LandConfig(), SeaIceConfig(bulk_scheme="most", n_categories=categories)
    step = make_coupler(CouplerConfig(bulk_scheme="coare3"), land, ice, LakeConfig(bulk_scheme="most"),
                        atm_owns=ATM_OWNS_LAND_OCEAN if owned else ())
    state = init_surface_state(SHAPE, land_config=land, ice_config=ice)
    tiles = TileConfig(f_land=jnp.full(SHAPE, 0.3), f_lake=jnp.full(SHAPE, 0.1))
    sst, still = jnp.full(SHAPE, 272.0), jnp.zeros(SHAPE)

    def advance(state, seed):
        f, kw = _forcing(seed), {}
        if owned:
            kw["owned_forcing"] = OwnedTileForcing(f.sw_down, f.lw_down, f.sw_down, f.lw_down)
        return step(state, f, tiles, sst, still, still, DT, **kw)

    for seed in (0, 1, 5):
        state = advance(state, seed)[0]
    with _count_compiles() as seen:
        _forcing(9)
        seen.clear()
        for seed in (2, 3, 4):
            state, out = advance(state, seed)[:2]
        jax.block_until_ready(out)
        assert seen == [], f"{len(seen)} compiles in 3 repeated surface steps"
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(out))
    # Traced, ``lax.cond`` compares the two ways to leave the coupling window;
    # the eager step must hand on the same leaves, shapes and types.
    spec = lambda tree: [(x.shape, x.dtype) for x in jax.tree.leaves(tree)]
    assert spec(jax.eval_shape(lambda s: advance(s, 6)[:2], state)) == spec((state, out))


def test_traced_calls_take_the_plain_loop():
    """Also with an untraced state and a mapped iteration count."""
    from legoesm.core.bulk_flux import compute_most_fluxes
    f = _forcing(0)
    args = (f.u_lowest, f.v_lowest, f.T_lowest, f.q_lowest, f.T_lowest + 1.0, f.q_lowest, f.rho_lowest)
    many = jax.vmap(lambda n: compute_most_fluxes(*args, scheme="coare3", n_iter=n)[2])(jnp.array([2, 5]))
    tol = 1e-11 if many.dtype == jnp.float64 else 1e-4
    for row, n in zip(many, (2, 5)):
        np.testing.assert_allclose(np.asarray(row), np.asarray(
            compute_most_fluxes(*args, scheme="coare3", n_iter=n)[2]), rtol=tol, atol=0)
    # A traced state keeps the plain loop in the caller's own graph.
    for scheme in ("coare3", "most"):
        graph = str(jax.make_jaxpr(lambda *x: compute_most_fluxes(*x, scheme=scheme))(*args))
        assert "_iterate" not in graph, "nested jit in a traced flux solve"

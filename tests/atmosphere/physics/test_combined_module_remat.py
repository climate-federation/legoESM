"""The per-module remat of the combined physics passes only array keyword
leaves through ``jax.checkpoint``; Python flags, callables and strings in a
module's keyword arguments stay static, so a module may branch on them."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.combined import _remat_module

jax.config.update("jax_enable_x64", True)


def _module(state, grid, sigma_coord, phys_state=None, forcing=None):
    # a Python branch on a forcing flag and a callable in the forcing dict:
    # both would fail as jax.checkpoint arguments
    scale = forcing["scale"]() if forcing["use_scale"] else 1.0
    return jnp.sum(jnp.sin(state) * forcing["x"]) * scale * sigma_coord


def _kw():
    return dict(phys_state={"metadata": "held", "carry": jnp.arange(3.0)},
                forcing={"use_scale": True, "scale": lambda: 2.0,
                         "x": jnp.linspace(1.0, 2.0, 4)})


def test_remat_module_keeps_non_array_kwargs_static():
    state = jnp.linspace(0.1, 0.4, 4)
    plain = _module(state, None, 0.5, **_kw())
    wrapped = _remat_module(_module)
    assert float(wrapped(state, None, 0.5, **_kw())) == float(plain)
    g_plain = jax.grad(lambda s: _module(s, None, 0.5, **_kw()))(state)
    g_wrapped = jax.grad(lambda s: wrapped(s, None, 0.5, **_kw()))(state)
    np.testing.assert_array_equal(np.asarray(g_wrapped), np.asarray(g_plain))
    jaxpr = jax.make_jaxpr(lambda s: wrapped(s, None, 0.5, **_kw()))(state)
    assert any(e.primitive.name in ("checkpoint", "remat", "remat2")
               for e in jaxpr.jaxpr.eqns)


def test_every_kwarg_through_checkpoint_would_fail():
    """Non-vacuity: the previous form, every keyword leaf as a checkpoint
    argument, cannot run this module."""
    state = jnp.linspace(0.1, 0.4, 4)

    def old(s, kw):
        return jax.checkpoint(lambda s_, k: _module(s_, None, 0.5, **k))(s, kw)
    with pytest.raises((TypeError, jax.errors.TracerBoolConversionError)):
        jax.grad(lambda s: old(s, _kw()))(state)


@pytest.mark.parametrize("module", ["turbulence", "convection", "gravity_wave_drag", "tofd"])
@pytest.mark.parametrize("radiation", [False, True])
@pytest.mark.parametrize("binding", ["global", "step"])
def test_projection_exchange_reverse_mode_keeps_only_safe_checkpoints(
        monkeypatch, module, radiation, binding):
    """An ordered, AD-safe exchange must never enter a module checkpoint.

    Use the real factories' attributes with a small analytic projection body;
    isolate checkpoint routing from the individual parameterization kernels.
    Radiation before the projecting module exercises the second remat site.
    """
    import contextlib
    import functools
    from types import SimpleNamespace

    from jax.experimental import io_callback
    from jax.test_util import check_grads
    from legoesm.atmosphere.physics import combined as cp
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.gravity_wave_drag import GravityWaveDragConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticTendencies, MPASHydrostaticState
    from legoesm.grids.voronoi import cell_vector_to_edge_normal
    from legoesm.parallel import voronoi_mpi as vm

    calls = []

    def exchange(x):
        def host(a):
            calls.append(a.shape)
            return a
        return io_callback(host, jax.ShapeDtypeStruct(x.shape, x.dtype), x, ordered=True)

    # Like MPI sendrecv, the ordered effect has an explicit transpose. This
    # identity exchange isolates remat's effect restriction, not halo numerics.
    ordered_exchange = jax.custom_vjp(exchange)
    ordered_exchange.defvjp(
        lambda x: (ordered_exchange(x), None), lambda _, g: (ordered_exchange(g),))
    check_grads(ordered_exchange, (jnp.array([2., 3.]),), order=2, modes=("rev",))
    calls.clear()
    mesh = SimpleNamespace(nCells=2, nEdges=1, areaCell=jnp.ones(2),
                           cellsOnEdge=jnp.array([[0], [1]]), angleEdge=jnp.zeros(1),
                           edgesOnVertex=jnp.zeros((3, 2), int))
    state = MPASHydrostaticState(
        u=Field(jnp.ones((1, 2))), T=Field(jnp.array([[2., 3.], [4., 5.]])),
        p_s=Field(jnp.ones(2)), phis=Field(jnp.zeros(2)))
    cfg = cp.PhysicsConfig(
        radiation=RadiationConfig(scheme="gray" if radiation else "none"),
        convection=ConvectionConfig(scheme="bechtold" if module == "convection" else "none",
                                    mpas_cmt=module == "convection"),
        microphysics=MicrophysicsConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="tke" if module == "turbulence" else "none"),
        gravity_wave_drag=GravityWaveDragConfig(
            scheme="rayleigh" if module == "gravity_wave_drag" else "none"),
        tofd_beljaars=module == "tofd")
    assert cfg.module_checkpoint
    factory_name = "make_tofd_physics" if module == "tofd" else {
        "turbulence": "make_turbulence_physics", "convection": "make_convection_physics",
        "gravity_wave_drag": "make_gwd_physics"}[module]
    factory = getattr(cp, factory_name)
    modules = []

    def replacement(*args, **kw):
        real = factory(*args, **kw)
        modules.append(real)

        @functools.wraps(real)
        def project(s, grid, sigma_coord, **kwargs):
            du = cell_vector_to_edge_normal(s.T.data, jnp.zeros_like(s.T.data), grid)
            out = HydrostaticTendencies(
                du_dt=s.u.replace(data=du), dT_dt=s.T.replace(data=jnp.zeros_like(s.T.data)),
                dp_s_dt=s.p_s.replace(data=jnp.zeros_like(s.p_s.data)),
                dphis_dt=s.phis.replace(data=jnp.zeros_like(s.phis.data)))
            return out if module == "tofd" else (out, None)
        return project

    monkeypatch.setattr(cp, factory_name, replacement)

    def rad_factory(*args, **kw):
        def rad(s, grid, sigma_coord, **kwargs):
            return HydrostaticTendencies(
                du_dt=s.u.replace(data=jnp.zeros_like(s.u.data)),
                dT_dt=s.T.replace(data=2 * s.T.data),
                dp_s_dt=s.p_s.replace(data=jnp.zeros_like(s.p_s.data)),
                dphis_dt=s.phis.replace(data=jnp.zeros_like(s.phis.data)))
        return rad
    monkeypatch.setattr(cp, "make_radiation_physics", rad_factory)
    # Construct once before any layout exists: the choice must be call-time.
    monkeypatch.setattr(vm, "_active_voronoi_layout", None)
    fn = cp.make_physics(cfg, model_type="mpas", dt=60., surface_bulk_coeffs=None)
    plain = cp.make_physics(cfg._replace(module_checkpoint=False), model_type="mpas",
                            dt=60., surface_bulk_coeffs=None)

    def loss(x, physics=fn):
        out, _ = physics(state._replace(T=state.T.replace(data=x)), mesh, None)
        return jnp.sum(out.du_dt.data**2) + jnp.sum(out.dT_dt.data**2)

    ref = jax.grad(lambda x: loss(x, plain))(state.T.data)
    assert np.all(np.asarray(ref) != 0)
    # Same closure: serial and one rank must retain the old remat graph.
    for ranks in (0, 1, 2, 0):
        lay = SimpleNamespace(n_ranks=ranks, local_mesh=mesh,
                              halo_exchange=SimpleNamespace(exchange_cell_field=ordered_exchange))
        monkeypatch.setattr(vm, "_active_voronoi_layout", lay if ranks else None)
        scope = (vm._ProjectionLayout(lay).scope() if binding == "step" and ranks
                 else contextlib.nullcontext())
        with scope:
            np.testing.assert_array_equal(jax.jit(jax.grad(loss))(state.T.data), ref)
            # The legacy global is not a JIT cache key; trace a fresh callable
            # when auditing its graph (production registers it before tracing).
            graph = jax.make_jaxpr(lambda x: loss(x))(state.T.data)
            remats = [e for e in graph.jaxpr.eqns if e.primitive.name == "remat2"]
            assert len(remats) == int(radiation) + int(ranks < 2)
    assert calls, "the fake exchange must execute, including in reverse mode"
    # functools.wraps and the shared attribute copier must preserve the marker
    # across remat, cadence/write, and held variants as they preserve hooks.
    for real in modules:
        rematted = cp._remat_module(real)
        cached = cp._with_physics_cache(rematted)
        held = cp.held_physics_variant(cached)
        assert all(getattr(f, "_projects_cell_winds", False)
                   for f in (real, rematted, cached, held))

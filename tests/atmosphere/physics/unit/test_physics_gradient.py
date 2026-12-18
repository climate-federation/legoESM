"""PhysicsConfig.gradient (legoesm.atmosphere.physics.gradient).

Contract under test: the derivative treatment never changes a forward value
(bit for bit), the default is the exact derivative (the builders are left
unwrapped), and each listed option removes exactly the derivative it names:
  * frozen modules: no derivative through the module, the rest summed as before;
  * stops: no adjoint on condensate/number tracers and listed carries at entry
    and exit, nor through the cloud_properties / zm_detrain_phase sites, while
    q_v and gas tracers keep theirs;
  * kernel ``frozen`` override: zero state derivative, the exact kernel's
    partials w.r.t. its scalar parameters (kept outputs only), also under
    jax.checkpoint + lax.scan with a traced parameter;
  * unknown or inert names are refused at build time.
fp64 (self-enabled, CPU).
"""
from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics import gradient as G  # noqa: E402, N812
from legoesm.atmosphere.physics.clouds.config import CloudConfig  # noqa: E402
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics  # noqa: E402
from legoesm.atmosphere.physics.convection import ConvectionConfig  # noqa: E402
from legoesm.atmosphere.physics.convection.config import ZhangMcFarlaneConfig  # noqa: E402
from legoesm.atmosphere.physics.gradient import PhysicsGradientConfig  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag import GravityWaveDragConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from legoesm.atmosphere.physics.physics_state import PhysicsState, init_physics_state  # noqa: E402
from legoesm.atmosphere.physics.radiation import RadiationConfig  # noqa: E402
from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig  # noqa: E402
from legoesm.atmosphere.physics.turbulence import TurbulenceConfig  # noqa: E402
from legoesm.atmosphere.physics.turbulence import clubb as C  # noqa: E402, N812
from legoesm.thermo import saturation_specific_humidity  # noqa: E402

DEFAULT = PhysicsGradientConfig()
ALL_MODULES = ("radiation", "convection", "turbulence", "microphysics", "gravity_wave_drag")


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(
        np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True) for x, y in zip(la, lb))


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


# ----------------------------------------------------------------------------- harnesses
def _mpas_state():
    """42-cell MPAS mesh, 8 levels: a moist, conditionally unstable column with
    every condensate and number tracer the CAM6 set reads."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    sigma = create_sigma_coordinate(8, sigma_top=0.05)
    state = held_suarez_init_mpas(mesh, sigma, T_init=290.0, perturbation_amplitude=0.0)
    ncell, nlev = state.T.data.shape
    sig = jnp.asarray(sigma.sigma_full, jnp.float64)[None, :] * jnp.ones((ncell, 1))
    cell = jnp.linspace(0.0, 1.0, ncell)[:, None]
    # warm bottom, relative humidity 0.3 aloft to 0.9 at the surface: conditionally
    # unstable, so the convection schemes are active
    T = 210.0 + 92.0 * sig + 3.0 * cell + 8.0 * sig ** 8
    p_full = sigma.pressure_at_full(jnp.asarray(state.p_s.data, jnp.float64)).reshape(T.shape)
    u_edge = (jnp.cos(jnp.asarray(mesh.angleEdge))[:, None]
              * jnp.linspace(20.0, 2.0, nlev)[None, :])
    tr = {"q_v": (0.3 + 0.6 * sig ** 2) * saturation_specific_humidity(T, p_full),
          "q_c": 2.0e-5 * sig ** 2,
          "q_i": 5.0e-6 * (1.0 - sig), "q_r": 1.0e-6 * sig, "q_s": 1.0e-6 * (1.0 - sig),
          "N_c": 1.0e7 * jnp.ones_like(sig), "N_i": 1.0e4 * jnp.ones_like(sig),
          "N_r": 1.0e3 * jnp.ones_like(sig)}
    state = state._replace(
        T=state.T.replace(data=T), u=state.u.replace(data=u_edge),
        tracers={k: state.T.replace(data=v, name=k, units="kg/kg") for k, v in tr.items()})
    state = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), state)
    return mesh, sigma, state


_ZM = ZhangMcFarlaneConfig(land_fraction="none")     # aquaplanet columns


def _cam6_cfg(gradient=DEFAULT):
    """The CAM6 set on the column harness: ZM deferring its detrainment to
    prognostic CLUBB (macmic 2), MG2, gray radiation, Rayleigh GWD."""
    return PhysicsConfig(
        radiation=RadiationConfig(scheme="gray"),
        convection=ConvectionConfig(scheme="zhang_mcfarlane", zhang_mcfarlane=_ZM),
        turbulence=TurbulenceConfig(scheme="clubb", clubb=C.CLUBBConfig(prognostic=True)),
        microphysics=MicrophysicsConfig(
            scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000")),
        gravity_wave_drag=GravityWaveDragConfig(scheme="rayleigh"),
        gradient=gradient)


def _cheap_cfg(gradient=DEFAULT):
    """Every module on, N=1 parallel split (the modules see the same state)."""
    return PhysicsConfig(
        radiation=RadiationConfig(scheme="gray"),
        convection=ConvectionConfig(scheme="sbm"),
        turbulence=TurbulenceConfig(scheme="tke"),
        microphysics=MicrophysicsConfig(scheme="kessler"),
        gravity_wave_drag=GravityWaveDragConfig(scheme="rayleigh"),
        gradient=gradient)


@pytest.fixture(scope="module")
def mpas():
    return _mpas_state()


def _build(cfg, n_macmic=2):
    return make_physics(cfg, model_type="mpas", dt=600.0, cld_macmic_num_steps=n_macmic)


def _ps(state, cfg):
    return init_physics_state(*state.T.data.shape, cfg, dtype=jnp.float64)


def _weights(shape, seed):
    return jnp.asarray(np.random.default_rng(seed).standard_normal(shape))


def _loss(fn, mesh, sigma, state, ps, outputs=("dT_dt", "q_v")):
    """``L(T, tracers, moments)``: a fixed random projection of the named outputs
    (tendency fields, tracer tendencies, or ``carry:<field>``)."""
    def L(T, tracers, moments):
        st = state._replace(T=state.T.replace(data=T),
                            tracers={k: state.tracers[k].replace(data=v)
                                     for k, v in tracers.items()})
        tend, ps_out = fn(st, mesh, sigma, phys_state=ps._replace(clubb_moments=moments))
        total = 0.0
        for i, name in enumerate(outputs):
            if name.startswith("carry:"):
                x = getattr(ps_out, name[6:])
            elif name in tend.tracer_tendencies:
                x = tend.tracer_tendencies[name].data * 1e3
            else:
                x = getattr(tend, name).data
            total = total + jnp.sum(_weights(x.shape, 100 + i) * x)
        return total
    return L


def _args(state, ps):
    return (state.T.data, {k: v.data for k, v in state.tracers.items()}, ps.clubb_moments)


# ----------------------------------------------------------------------------- 1. validation
def test_registries_and_kernel_slots():
    assert G.PHYSICS_MODULES == frozenset(ALL_MODULES)
    assert G.GRADIENT_STOP_SITES == frozenset({"cloud_properties", "zm_detrain_phase"})
    assert G.BACKWARD_KERNELS == frozenset({"morrison", "clubb"})
    assert G.BACKWARD_TREATMENTS == frozenset({"exact", "frozen"})
    # the pinned config positions are the real kernels' (a signature change fails here)
    for name, kernel in (("morrison", morrison_microphysics),
                         ("clubb", C.clubb_turbulence_prognostic)):
        pos, key = G._KERNELS[name].config_slot
        assert list(inspect.signature(kernel).parameters).index(key) == pos
    assert PhysicsConfig().gradient == DEFAULT


@pytest.mark.parametrize("bad, match", [
    (dict(freeze_modules=("radiaton",)), "unknown"),
    (dict(stop_sites=("cloud_props",)), "unknown"),
    (dict(stop_carries=("clubb_moment",)), "unknown"),
    (dict(kernel_backward=(("mg2", "frozen"),)), "unknown kernel"),
    (dict(kernel_backward=(("morrison", "lp"),)), "unknown treatment"),
    (dict(kernel_backward=(("morrison", "frozen"), ("morrison", "exact"))), "twice"),
    (dict(kernel_backward=("morrison", "frozen")), "pairs"),
    (dict(freeze_modules=["radiation"]), "tuple"),
    (dict(freeze_modules=("radiation", "radiation")), "twice"),
    (dict(stop_condensate=1), "bool"),
    (dict(param_partials=None), "bool"),
])
def test_unknown_or_malformed_names_raise(bad, match):
    cfg = PhysicsGradientConfig(**bad)
    with pytest.raises(ValueError, match=match):
        G.validate_physics_gradient(cfg)
    with pytest.raises(ValueError, match=match):
        _build(_cheap_cfg(cfg), n_macmic=1)


def test_validation_accepts_every_registered_name():
    G.validate_physics_gradient(PhysicsGradientConfig(
        freeze_modules=tuple(sorted(G.PHYSICS_MODULES)), stop_condensate=True,
        stop_carries=PhysicsState._fields, stop_sites=tuple(sorted(G.GRADIENT_STOP_SITES)),
        kernel_backward=tuple((k, "frozen") for k in sorted(G.BACKWARD_KERNELS)),
        param_partials=False))


def test_non_hydrostatic_builders_refuse_a_non_default_config():
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    from legoesm.atmosphere.physics.radiation.integration import make_radiation_physics
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
    nd = PhysicsGradientConfig(stop_condensate=True)
    cfg = PhysicsConfig(radiation=RadiationConfig(scheme="gray"),
                        turbulence=TurbulenceConfig(scheme="louis"),
                        microphysics=MicrophysicsConfig(scheme="kessler"), gradient=nd)
    for model_type in ("nonhydrostatic", "spectral_pe"):
        with pytest.raises(ValueError, match="hydrostatic/MPAS"):
            make_physics(cfg, model_type=model_type, dt=600.0)
    # the factories refuse it too, and take the default everywhere
    with pytest.raises(ValueError, match="hydrostatic/MPAS"):
        make_microphysics_physics(cfg.microphysics, "nonhydrostatic", 600.0, gradient=nd)
    with pytest.raises(ValueError, match="hydrostatic/MPAS"):
        make_turbulence_physics(cfg.turbulence, "nonhydrostatic", 600.0, gradient=nd)
    with pytest.raises(ValueError, match="hydrostatic/MPAS"):
        make_radiation_physics(cfg.radiation, "nonhydrostatic", gradient=nd)
    make_microphysics_physics(cfg.microphysics, "nonhydrostatic", 600.0, gradient=DEFAULT)
    make_physics(cfg._replace(gradient=DEFAULT), model_type="nonhydrostatic", dt=600.0)


@pytest.mark.parametrize("cfg, n_macmic", [
    # gwd 'none': a frozen gwd would be silently inert
    (_cheap_cfg(PhysicsGradientConfig(freeze_modules=("gravity_wave_drag",)))._replace(
        gravity_wave_drag=GravityWaveDragConfig(scheme="none")), 1),
    (_cheap_cfg(PhysicsGradientConfig(kernel_backward=(("morrison", "frozen"),))), 1),
    (_cheap_cfg(PhysicsGradientConfig(kernel_backward=(("clubb", "frozen"),))), 1),
    (_cheap_cfg(PhysicsGradientConfig(stop_sites=("cloud_properties",))), 1),   # gray
    (_cam6_cfg(PhysicsGradientConfig(stop_sites=("zm_detrain_phase",))), 1),    # N=1
])
def test_inert_targets_are_refused(cfg, n_macmic):
    with pytest.raises(ValueError, match="silently inert"):
        _build(cfg, n_macmic=n_macmic)


def test_exact_listed_on_an_absent_kernel_is_not_inert():
    # "exact" is the no-op: listing it changes nothing, so it is not refused
    _build(_cheap_cfg(PhysicsGradientConfig(kernel_backward=(("clubb", "exact"),))), n_macmic=1)


# ------------------------------------------------------------------------------ 2. default no-op
def test_default_leaves_every_builder_unwrapped():
    f = lambda *a, **k: a  # noqa: E731
    x = jnp.ones(3)
    for cfg in (DEFAULT, None):
        assert G.wrap_physics_fn(f, DEFAULT) is f
        for m in ALL_MODULES:
            assert G.apply_freeze(m, f, cfg) is f
        for s in G.GRADIENT_STOP_SITES:
            assert G.apply_stop_site(s, x, cfg) is x
        for k in G.BACKWARD_KERNELS:
            assert G.apply_kernel_backward(k, f, cfg) is f
    exact = PhysicsGradientConfig(kernel_backward=(("morrison", "exact"), ("clubb", "exact")))
    assert G.apply_kernel_backward("morrison", f, exact) is f
    for bad in (lambda: G.apply_freeze("rad", f, DEFAULT),
                lambda: G.apply_stop_site("x", x, DEFAULT),
                lambda: G.apply_kernel_backward("mg2", f, DEFAULT)):
        with pytest.raises(ValueError, match="unknown"):
            bad()


def test_default_forward_and_gradient_bitwise(mpas):
    """Listing the kernels as ``exact`` (the no-op) is bitwise the default,
    forward and jax.grad.  Both builds take the identity path, so this pins
    the ``exact`` listing, not the default itself: the default reverse path is
    pinned by ``test_default_gradient_is_the_sum_of_the_modules_gradients``
    (and default vs origin/main was checked across worktrees on the CAM6
    set, outside the PR)."""
    mesh, sigma, state = mpas
    ps = _ps(state, _cheap_cfg())
    exact = PhysicsGradientConfig(kernel_backward=(("morrison", "exact"), ("clubb", "exact")))
    out, grads = [], []
    for gcfg in (DEFAULT, exact):
        fn = _build(_cheap_cfg(gcfg), n_macmic=1)
        out.append(jax.jit(lambda s, p, fn=fn: fn(s, mesh, sigma, phys_state=p))(state, ps))
        grads.append(jax.jit(jax.grad(_loss(fn, mesh, sigma, state, ps), argnums=(0, 1)))(
            *_args(state, ps)))
    assert _leaves_equal(*out)
    assert _leaves_equal(*grads)
    assert float(jnp.max(jnp.abs(grads[0][0]))) > 0.0


# ----------------------------------------------------------------------------- 3. forward bitwise
_FORWARD_CASES = {
    "freeze_modules": PhysicsGradientConfig(freeze_modules=ALL_MODULES),
    "stop_condensate": PhysicsGradientConfig(stop_condensate=True),
    "stop_carries": PhysicsGradientConfig(stop_carries=("clubb_moments", "cloud_fraction", "pblh")),
    "stop_sites": PhysicsGradientConfig(stop_sites=("zm_detrain_phase",)),
    "kernel_backward": PhysicsGradientConfig(
        kernel_backward=(("morrison", "frozen"), ("clubb", "frozen"))),
    "exact": PhysicsGradientConfig(kernel_backward=(("morrison", "exact"), ("clubb", "exact"))),
    "all": PhysicsGradientConfig(
        freeze_modules=("radiation", "gravity_wave_drag"), stop_condensate=True,
        stop_carries=("clubb_moments", "cloud_fraction", "pblh"),
        stop_sites=("zm_detrain_phase",),
        kernel_backward=(("morrison", "frozen"), ("clubb", "frozen"))),
}


@pytest.fixture(scope="module")
def cam6_default_forward(mpas):
    mesh, sigma, state = mpas
    cfg = _cam6_cfg()
    ps = _ps(state, cfg)
    fn = _build(cfg)
    return ps, jax.jit(lambda s, p: fn(s, mesh, sigma, phys_state=p))(state, ps)


@pytest.mark.parametrize("case", sorted(_FORWARD_CASES))
def test_forward_bitwise_for_every_option(mpas, cam6_default_forward, case):
    mesh, sigma, state = mpas
    ps, ref = cam6_default_forward
    fn = _build(_cam6_cfg(_FORWARD_CASES[case]))
    got = jax.jit(lambda s, p: fn(s, mesh, sigma, phys_state=p))(state, ps)
    assert _leaves_equal(got, ref)
    # non-vacuous: every module is active on this column
    assert float(jnp.max(jnp.abs(ref[0].dT_dt.data))) > 0.0


# ----------------------------------------------------------------------------- 4. frozen modules
def test_all_modules_frozen_give_zero_state_derivative(mpas):
    mesh, sigma, state = mpas
    cfg = _cam6_cfg(PhysicsGradientConfig(freeze_modules=ALL_MODULES))
    ps = _ps(state, cfg)
    outs = ("dT_dt", "du_dt", "q_v", "q_c", "q_i", "N_c", "carry:clubb_moments")
    g = jax.jit(jax.grad(_loss(_build(cfg), mesh, sigma, state, ps, outs), argnums=(0, 1, 2)))(
        *_args(state, ps))
    assert all(float(jnp.max(jnp.abs(x))) == 0.0 for x in jax.tree_util.tree_leaves(g))
    # (the unfrozen derivative of the same set is nonzero: test_stops_through_the_combined_physics)


def _module_fns(cfg, dt):
    """The N=1 modules as _make_hydrostatic_combined builds them (gray, sbm,
    tke, kessler, rayleigh): (name, fn, accepts_ps)."""
    from legoesm.atmosphere.physics.convection.integration import make_convection_physics
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import make_gwd_physics
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    from legoesm.atmosphere.physics.radiation.integration import make_radiation_physics
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
    return (("radiation", make_radiation_physics(cfg.radiation, "mpas"), False),
            ("convection", make_convection_physics(cfg.convection, "mpas", dt), True),
            ("turbulence", make_turbulence_physics(cfg.turbulence, "mpas", dt), True),
            ("microphysics", make_microphysics_physics(cfg.microphysics, "mpas", dt), False),
            ("gravity_wave_drag", make_gwd_physics(cfg.gravity_wave_drag, "mpas", dt), True))


def _call_module(fn, accepts_ps, state, mesh, sigma, ps):
    kw = {"forcing": None} if getattr(fn, "_wants_forcing", False) else {}
    if accepts_ps:
        return fn(state, mesh, sigma, phys_state=ps, **kw)[0]
    if getattr(fn, "_wants_phys_state_ro", False):
        kw["phys_state"] = ps
    return fn(state, mesh, sigma, **kw)


def _linear_functional(state):
    """A fixed linear functional of the tendencies (T, u and q_v, random
    weights), the state rebuilt from (T, q_v, u), and the point."""
    w_T, w_q = _weights(state.T.data.shape, 1), _weights(state.T.data.shape, 2)
    w_u = _weights(state.u.data.shape, 3)

    def lin(tend):
        tot = jnp.sum(w_T * tend.dT_dt.data) + jnp.sum(w_u * tend.du_dt.data)
        if tend.tracer_tendencies and "q_v" in tend.tracer_tendencies:
            tot = tot + 1e3 * jnp.sum(w_q * tend.tracer_tendencies["q_v"].data)
        return tot

    def st(T, q, u):
        return state._replace(T=state.T.replace(data=T), u=state.u.replace(data=u), tracers={
            **state.tracers, "q_v": state.tracers["q_v"].replace(data=q)})

    return lin, st, (state.T.data, state.tracers["q_v"].data, state.u.data)


def test_default_gradient_is_the_sum_of_the_modules_gradients(mpas):
    """The default REVERSE path carries no stop: at N=1 the combined
    tendency is the sum of the five modules on the same state, so the default
    build's gradient equals the sum of the gradients of the modules built by
    their own factories, without any ``gradient=`` argument.  A stop_gradient
    or frozen wrapper left on the default path drops a term here."""
    mesh, sigma, state = mpas
    dt = 600.0
    cfg = _cheap_cfg()
    ps = _ps(state, cfg)
    lin, st, x0 = _linear_functional(state)
    fn = _build(cfg, n_macmic=1)
    got = jax.jit(jax.grad(lambda *x: lin(fn(st(*x), mesh, sigma, phys_state=ps)[0]),
                           argnums=(0, 1, 2)))(*x0)
    mods = _module_fns(cfg, dt)
    ref = jax.jit(jax.grad(lambda *x: sum(lin(_call_module(f, acc, st(*x), mesh, sigma, ps))
                                          for _, f, acc in mods), argnums=(0, 1, 2)))(*x0)
    for a, b in zip(got, ref):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10,
                                   atol=1e-12 * float(jnp.max(jnp.abs(b))))
    assert all(float(jnp.max(jnp.abs(b))) > 0.0 for b in ref)


@pytest.mark.parametrize("frozen", ALL_MODULES)
def test_one_module_frozen_equals_the_sum_of_the_others(mpas, frozen):
    """N=1 parallel split: the combined tendency is the sum of the modules on
    the same state, so with one module frozen the gradient of a linear
    functional is the sum of the other modules' gradients."""
    mesh, sigma, state = mpas
    dt = 600.0
    cfg = _cheap_cfg(PhysicsGradientConfig(freeze_modules=(frozen,)))
    ps = _ps(state, cfg)
    lin, st, x0 = _linear_functional(state)
    grads = {}
    for name, c in (("frozen", cfg), ("exact", cfg._replace(gradient=DEFAULT))):
        fn = _build(c, n_macmic=1)
        grads[name] = jax.jit(jax.grad(
            lambda *x, fn=fn: lin(fn(st(*x), mesh, sigma, phys_state=ps)[0]),
            argnums=(0, 1, 2)))(*x0)
    mods = [m for m in _module_fns(cfg, dt) if m[0] != frozen]
    ref = jax.jit(jax.grad(lambda *x: sum(lin(_call_module(f, acc, st(*x), mesh, sigma, ps))
                                          for _, f, acc in mods), argnums=(0, 1, 2)))(*x0)
    for a, b in zip(grads["frozen"], ref):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10,
                                   atol=1e-12 * float(jnp.max(jnp.abs(b))))
    # non-vacuous: the frozen module has a derivative of its own, which the
    # freeze removed
    own = [m for m in _module_fns(cfg, dt) if m[0] == frozen]
    g_own = jax.jit(jax.grad(lambda *x: lin(_call_module(own[0][1], own[0][2], st(*x), mesh,
                                                           sigma, ps)), argnums=(0, 1, 2)))(*x0)
    assert any(float(jnp.max(jnp.abs(g))) > 0.0 for g in g_own), f"{frozen} is inactive"
    assert any(not np.allclose(np.asarray(a), np.asarray(b), rtol=1e-8, atol=0.0)
               for a, b in zip(grads["frozen"], grads["exact"]))


def _borrowing_state(state):
    """The harness state with a negative q_c on the top level of every column
    (q_c below is positive), so the post-ZM positivity borrow acts."""
    qc = state.tracers["q_c"].data.at[:, 0].set(-1.0e-7)
    return state._replace(tracers={**state.tracers, "q_c": state.tracers["q_c"].replace(data=qc)})


def test_positivity_borrow_is_frozen_with_convection(mpas, monkeypatch):
    """The post-ZM positivity borrow is a combined-level correction outside the
    convection wrapper; frozen with convection, all five frozen still give a
    zero state derivative.  Controls: the borrow acts on this state (forward
    differs from the run without it), and without the freeze of the borrow the
    derivative is non-zero (the leak this pins)."""
    from legoesm.atmosphere.physics import combined as CB
    mesh, sigma, state = mpas
    state = _borrowing_state(state)
    zm_pos = _ZM._replace(positivity_after_zm=True)

    def cfg(grad, pos=True):
        c = _cam6_cfg(grad)
        return c._replace(convection=c.convection._replace(
            zhang_mcfarlane=zm_pos if pos else _ZM))
    ps = _ps(state, cfg(DEFAULT))
    run = lambda c: jax.jit(lambda s, p, fn=_build(c): fn(s, mesh, sigma, phys_state=p))  # noqa: E731
    on = run(cfg(DEFAULT))(state, ps)[0]
    off = run(cfg(DEFAULT, pos=False))(state, ps)[0]
    assert not np.array_equal(np.asarray(on.dT_dt.data), np.asarray(off.dT_dt.data)), \
        "control: the borrow must act on this state"
    frozen = PhysicsGradientConfig(freeze_modules=ALL_MODULES)
    outs = ("dT_dt", "du_dt", "q_v", "q_c", "q_i", "N_c", "carry:clubb_moments")
    g = jax.jit(jax.grad(_loss(_build(cfg(frozen)), mesh, sigma, state, ps, outs),
                         argnums=(0, 1, 2)))(*_args(state, ps))
    assert all(float(jnp.max(jnp.abs(x))) == 0.0 for x in jax.tree_util.tree_leaves(g))
    # forward with the freeze is the run's own, bit for bit
    assert _leaves_equal(run(cfg(frozen))(state, ps), run(cfg(DEFAULT))(state, ps))
    monkeypatch.setattr(CB, "apply_freeze_update", lambda module, new, old, c: new)
    g_leak = jax.jit(jax.grad(_loss(_build(cfg(frozen)), mesh, sigma, state, ps, outs),
                              argnums=(0, 1, 2)))(*_args(state, ps))
    assert any(float(jnp.max(jnp.abs(x))) > 0.0 for x in jax.tree_util.tree_leaves(g_leak)), \
        "control: without freezing the borrow, a derivative leaks through it"


def test_apply_freeze_update_is_forward_exact_and_identity_derivative():
    old = jnp.array([1.0, -2.0, 3.0])
    new_fn = lambda x: jnp.maximum(x, 0.0) * 1.5  # noqa: E731
    frozen = PhysicsGradientConfig(freeze_modules=("convection",))
    y = G.apply_freeze_update("convection", new_fn(old), old, frozen)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(new_fn(old)))
    f = lambda x: G.apply_freeze_update("convection", new_fn(x), x, frozen)  # noqa: E731
    np.testing.assert_array_equal(np.asarray(jax.jacfwd(f)(old)), np.eye(3))   # forward mode
    np.testing.assert_array_equal(np.asarray(jax.jacrev(f)(old)), np.eye(3))   # reverse mode
    np.testing.assert_array_equal(np.asarray(jax.jit(f)(old)), np.asarray(new_fn(old)))
    # second order: frozen at every order (the correction's own curvature never
    # enters), so the Hessian of sum(f^2) is 2 I in both nesting orders
    x0 = jnp.array([1.0, 0.5, 3.0])
    new_sq = lambda x: 2.0 * jnp.sqrt(x)  # noqa: E731
    h = lambda x: jnp.sum(G.apply_freeze_update("convection", new_sq(x), x, frozen) ** 2)  # noqa: E731
    for H in (jax.jacfwd(jax.jacrev(h))(x0), jax.jacrev(jax.jacrev(h))(x0)):
        np.testing.assert_allclose(np.asarray(H), 2.0 * np.eye(3), rtol=0, atol=1e-12)
    assert G.apply_freeze_update("convection", old, old * 2, DEFAULT) is old
    with pytest.raises(ValueError, match="unknown physics module"):
        G.apply_freeze_update("conv", old, old, frozen)
    with pytest.raises(ValueError, match="complete=True"):
        G.require_gradient_targets(DEFAULT, modules={}, kernels={}, sites={}, complete=True)


def test_single_module_factories_refuse_their_inert_targets():
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    from legoesm.atmosphere.physics.radiation.integration import make_radiation_physics
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
    mg2_frozen = PhysicsGradientConfig(kernel_backward=(("morrison", "frozen"),))
    clubb_frozen = PhysicsGradientConfig(kernel_backward=(("clubb", "frozen"),))
    with pytest.raises(ValueError, match="silently inert"):
        make_microphysics_physics(MicrophysicsConfig(scheme="kessler"), "mpas", 600.0,
                                  gradient=mg2_frozen)
    with pytest.raises(ValueError, match="silently inert"):
        make_turbulence_physics(TurbulenceConfig(scheme="tke"), "mpas", 600.0,
                                gradient=clubb_frozen)
    with pytest.raises(ValueError, match="silently inert"):         # no ZM dlf handed over
        make_turbulence_physics(
            TurbulenceConfig(scheme="clubb", clubb=C.CLUBBConfig(prognostic=True)), "mpas", 600.0,
            gradient=PhysicsGradientConfig(stop_sites=("zm_detrain_phase",)))
    with pytest.raises(ValueError, match="silently inert"):
        make_radiation_physics(RadiationConfig(scheme="gray"), "mpas",
                               gradient=PhysicsGradientConfig(stop_sites=("cloud_properties",)))
    # another module's target, or a combined-level option, would be inert in a
    # standalone factory: refused; an "exact" listing (the no-op) is accepted
    with pytest.raises(ValueError, match="acts only on"):
        make_microphysics_physics(MicrophysicsConfig(scheme="kessler"), "mpas", 600.0,
                                  gradient=clubb_frozen)
    for foreign in (PhysicsGradientConfig(freeze_modules=("radiation",)),
                    PhysicsGradientConfig(stop_condensate=True),
                    PhysicsGradientConfig(stop_carries=("clubb_moments",)),
                    PhysicsGradientConfig(stop_sites=("cloud_properties",))):
        with pytest.raises(ValueError, match="acts only on"):
            make_turbulence_physics(TurbulenceConfig(scheme="tke"), "mpas", 600.0, gradient=foreign)
    make_microphysics_physics(MicrophysicsConfig(scheme="kessler"), "mpas", 600.0,
                              gradient=PhysicsGradientConfig(kernel_backward=(("clubb", "exact"),)))
    with pytest.raises(ValueError, match="acts only on"):
        make_microphysics_physics(MicrophysicsConfig(scheme="kessler"), "mpas", 600.0,
                                  gradient=PhysicsGradientConfig(stop_condensate=True))
    for foreign in (clubb_frozen, PhysicsGradientConfig(stop_sites=("zm_detrain_phase",)),
                    PhysicsGradientConfig(freeze_modules=("convection",))):
        with pytest.raises(ValueError, match="acts only on"):
            make_radiation_physics(RadiationConfig(scheme="gray"), "mpas", gradient=foreign)
    with pytest.raises(ValueError, match="unknown"):          # a typo is reported as a typo
        make_radiation_physics(RadiationConfig(scheme="gray"), "mpas",
                               gradient=PhysicsGradientConfig(stop_sites=("cloud_propertis",)))
    make_microphysics_physics(MicrophysicsConfig(
        scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000")), "mpas", 600.0,
        gradient=mg2_frozen)
    # the combined builder hands each factory its own slice
    full = PhysicsGradientConfig(freeze_modules=("radiation",), stop_condensate=True,
                                 stop_sites=("cloud_properties", "zm_detrain_phase"),
                                 kernel_backward=(("morrison", "frozen"), ("clubb", "frozen")),
                                 param_partials=False)
    assert G.gradient_slice(full, "microphysics") == PhysicsGradientConfig(
        kernel_backward=(("morrison", "frozen"),), param_partials=False)
    assert G.gradient_slice(full, "turbulence") == PhysicsGradientConfig(
        kernel_backward=(("clubb", "frozen"),), stop_sites=("zm_detrain_phase",),
        param_partials=False)
    assert G.gradient_slice(full, "radiation") == PhysicsGradientConfig(
        stop_sites=("cloud_properties",), param_partials=False)
    assert G.gradient_slice(None, "radiation") is None


def test_factory_scopes_cover_the_registries_and_the_call_sites():
    """FACTORY_SCOPE is what the combined builder slices by: every registered
    kernel and site belongs to exactly one factory, and every
    apply_kernel_backward / apply_stop_site call inside a factory module names
    a target of that factory (else the slice would drop it: silently inert)."""
    import ast
    import pathlib
    scopes = G.FACTORY_SCOPE
    kernels = [k for sc in scopes.values() for k in sc["kernels"]]
    sites = [s for sc in scopes.values() for s in sc["sites"]]
    assert sorted(kernels) == sorted(G.BACKWARD_KERNELS) and len(set(kernels)) == len(kernels)
    assert sorted(sites) == sorted(G.GRADIENT_STOP_SITES) and len(set(sites)) == len(sites)
    root = pathlib.Path(G.__file__).parent
    for factory, rel in (("microphysics", "microphysics/integration.py"),
                         ("turbulence", "turbulence/integration.py"),
                         ("radiation", "radiation/integration.py")):
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ("apply_kernel_backward", "apply_stop_site")):
                name = node.args[0].value
                key = "kernels" if node.func.id == "apply_kernel_backward" else "sites"
                assert name in scopes[factory][key], (factory, node.func.id, name)


def test_five_refuses_a_non_default_gradient():
    """FIVE wraps the combined physics from outside, around the gradient stops,
    so its fine-grid carry and condensate would bypass them: refused."""
    from legoesm.atmosphere.physics import five as F
    with pytest.raises(ValueError, match="outside the gradient stops"):
        make_physics(_cam6_cfg(PhysicsGradientConfig(stop_condensate=True)), model_type="mpas",
                     dt=600.0, cld_macmic_num_steps=2, five=F.FiveConfig(enabled=True))


def test_frozen_module_keeps_the_dispatch_markers():
    def mod(state, grid, sigma, phys_state=None, forcing=None):
        return state
    mod._wants_forcing = True
    mod.reset_state = lambda: None
    fz = G.apply_freeze("turbulence", mod, PhysicsGradientConfig(freeze_modules=("turbulence",)))
    assert fz is not mod and fz._wants_forcing and fz.reset_state is mod.reset_state
    assert list(inspect.signature(fz).parameters) == list(inspect.signature(mod).parameters)


# ----------------------------------------------------------------------------- 5. stops
def _toy_physics(state, grid, sigma, phys_state=None, forcing=None):
    """Every output depends on every input: q_v, q_c, N_c, o3 and the carries."""
    from legoesm.core.state import HydrostaticTendencies
    tr = {k: v.data for k, v in state.tracers.items()}
    mix = tr["q_v"] + tr["q_c"] + 1e-9 * tr["N_c"] + tr["o3"] + jnp.sum(phys_state.clubb_moments)
    mix = mix + jnp.sum(phys_state.rad_heating)
    tt = {k: state.tracers[k].replace(data=mix * (i + 1)) for i, k in enumerate(tr)}
    tend = HydrostaticTendencies(du_dt=state.u, dT_dt=state.T.replace(data=state.T.data * mix),
                                 dp_s_dt=state.p_s, dphis_dt=state.p_s, tracer_tendencies=tt)
    ps = phys_state._replace(clubb_moments=phys_state.clubb_moments * jnp.sum(mix),
                             rad_heating=phys_state.rad_heating * jnp.sum(mix))
    return tend, ps


def test_condensate_and_carry_stops_at_entry_and_exit(mpas):
    mesh, sigma, state = mpas
    ncell, nlev = state.T.data.shape
    # a gas tracer (ozone) besides the water species
    state = state._replace(tracers={**state.tracers, "o3": state.tracers["q_v"].replace(
        data=1.0e-6 * jnp.ones((ncell, nlev)), name="o3")})
    ps = PhysicsState(**{f: None for f in PhysicsState._fields})._replace(
        clubb_moments=jnp.ones((2, 3)), rad_heating=jnp.ones((ncell, nlev)))
    _toy_physics.marker = "kept"
    cfg = PhysicsGradientConfig(stop_condensate=True, stop_carries=("clubb_moments",))
    fn = G.wrap_physics_fn(_toy_physics, cfg)
    assert fn.marker == "kept"

    def L(tr, mom, rad, out):
        st = state._replace(tracers={k: state.tracers[k].replace(data=v) for k, v in tr.items()})
        tend, ps_out = fn(st, mesh, sigma, phys_state=ps._replace(clubb_moments=mom,
                                                                  rad_heating=rad))
        if out == "dT":
            return jnp.sum(tend.dT_dt.data)
        if out.startswith("carry:"):
            return jnp.sum(getattr(ps_out, out[6:]))
        return jnp.sum(tend.tracer_tendencies[out].data)

    tr0 = {k: v.data for k, v in state.tracers.items()}
    nz = lambda x: float(jnp.max(jnp.abs(x))) > 0.0  # noqa: E731
    g_tr, g_mom, g_rad = jax.grad(L, argnums=(0, 1, 2))(tr0, ps.clubb_moments,
                                                        ps.rad_heating, "dT")
    # entry: condensate / number and the listed carry stopped; q_v, the gas and rad_heating kept
    assert not nz(g_tr["q_c"]) and not nz(g_tr["N_c"]) and not nz(g_tr["q_i"])
    assert nz(g_tr["q_v"]) and nz(g_tr["o3"]) and nz(g_rad) and not nz(g_mom)
    # exit: the condensate tendency and the listed carry are constants
    for out in ("q_c", "N_c", "carry:clubb_moments"):
        g = jax.grad(L, argnums=(0, 2))(tr0, ps.clubb_moments, ps.rad_heating, out)
        assert not any(nz(x) for x in jax.tree_util.tree_leaves(g)), out
    for out in ("q_v", "o3", "carry:rad_heating"):
        g = jax.grad(L, argnums=0)(tr0, ps.clubb_moments, ps.rad_heating, out)
        assert nz(g["q_v"]), out
    # forward unchanged
    assert _leaves_equal(fn(state, mesh, sigma, phys_state=ps),
                         _toy_physics(state, mesh, sigma, phys_state=ps))


def test_stops_through_the_combined_physics(mpas):
    """The CAM6 set (N=1): with the condensate and carry stops, no derivative
    reaches the condensate/number tracers or the CLUBB moments at entry, and
    the condensate tendency has none at exit; T and q_v keep theirs."""
    mesh, sigma, state = mpas
    cfg0 = _cam6_cfg()
    ps = _ps(state, cfg0)
    nz = lambda x: float(jnp.max(jnp.abs(x))) > 0.0  # noqa: E731
    cfg = _cam6_cfg(PhysicsGradientConfig(stop_condensate=True, stop_carries=("clubb_moments",)))
    L_in = _loss(_build(cfg, n_macmic=1), mesh, sigma, state, ps)
    L_out = _loss(_build(cfg, n_macmic=1), mesh, sigma, state, ps, ("q_c", "N_c"))
    # one compile for both functionals (entry and exit)
    jac = jax.jit(jax.jacrev(lambda *x: jnp.stack([L_in(*x), L_out(*x)]), argnums=(0, 1, 2)))(
        *_args(state, ps))
    g_T, g_tr, g_mom = (jax.tree_util.tree_map(lambda a: a[0], j) for j in jac)
    assert nz(g_T) and nz(g_tr["q_v"])
    assert not nz(g_tr["q_c"]) and not nz(g_tr["q_i"]) and not nz(g_tr["N_c"]) and not nz(g_mom)
    assert not any(nz(a[1]) for a in jax.tree_util.tree_leaves(jac))
    # without the stops the same functional reaches the condensate and the moments
    g0_T, g0_tr, g0_mom = jax.jit(jax.grad(_loss(_build(cfg0, n_macmic=1), mesh, sigma, state,
                                                 ps), argnums=(0, 1, 2)))(*_args(state, ps))
    assert nz(g0_T) and nz(g0_tr["q_c"]) and nz(g0_mom)


def test_zm_detrain_phase_site():
    """The liquid/ice ramp of the ZM detrainment booked in the MPAS CLUBB bridge:
    with the stop, the q_i booking has no T derivative (the ramp is the only T
    path into it); without it, it has one."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.atmosphere.physics.convection.zhang_mcfarlane import ZhangMcFarlaneConfig
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    sigma = create_sigma_coordinate(8, sigma_top=0.05)
    state = held_suarez_init_mpas(mesh, sigma, T_init=290.0, perturbation_amplitude=0.0)
    ncell, nlev = state.T.data.shape
    T0 = jnp.broadcast_to(jnp.linspace(215.0, 300.0, nlev), (ncell, nlev))   # both ramp sides
    tr = {k: state.T.replace(data=jnp.full((ncell, nlev), v), name=k)
          for k, v in (("q_v", 0.008), ("q_c", 1e-5), ("q_i", 1e-6), ("N_c", 1e7), ("N_i", 1e4))}
    state = state._replace(tracers=tr)
    frc = {"T_sfc": jnp.full((ncell,), 300.0), "shflx_land": jnp.full((ncell,), 150.0),
           "lhflx_land": jnp.full((ncell,), 80.0),
           "evap_land": jnp.full((ncell,), 80.0 / constants.L_v),
           "conv_dlf": jnp.broadcast_to(jnp.linspace(1e-8, 8e-8, nlev), (ncell, nlev))}
    w = _weights((ncell, nlev), 7)
    grads = {}
    for gcfg in (DEFAULT, PhysicsGradientConfig(stop_sites=("zm_detrain_phase",))):
        fn = make_turbulence_physics(
            TurbulenceConfig(scheme="clubb", clubb=C.CLUBBConfig(prognostic=True)), "mpas",
            600.0, f_land=jnp.ones((ncell,)), zm_config=ZhangMcFarlaneConfig(), gradient=gcfg)

        def L(T, fn=fn):
            t, _ = fn(state._replace(T=state.T.replace(data=T)), mesh, sigma, forcing=frc)
            return jnp.sum(w * t.tracer_tendencies["q_i"].data)
        grads[gcfg.stop_sites] = jax.jit(jax.grad(L))(T0)
    assert float(jnp.max(jnp.abs(grads[()]))) > 0.0
    assert float(jnp.max(jnp.abs(grads[("zm_detrain_phase",)]))) == 0.0


def _rrtmgp_available():
    try:
        from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import _NC_DIR
        return all((_NC_DIR / f).exists() for f in (
            "rrtmgp-gas-lw-g256.nc", "rrtmgp-gas-sw-g224.nc",
            "rrtmgp-clouds-lw-bnd.nc", "rrtmgp-clouds-sw-bnd.nc"))
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _rrtmgp_available(), reason="RRTMGP lookup tables not available")
def test_cloud_properties_site(mpas):
    """RRTMGP with Xu-Randall clouds: the cloud water reaches the heating only
    through the cloud properties, so the stop removes its derivative exactly;
    T keeps its clear-sky derivative."""
    mesh, sigma, state = mpas
    rad = RadiationConfig(scheme="rrtmgp", cloud_scheme="xu_randall",
                          cloud_config=CloudConfig(scheme="xu_randall"),
                          rrtmgp=RRTMGPConfig(include_clouds=True))
    w = _weights(state.T.data.shape, 3)
    grads = {}
    for gcfg in (DEFAULT, PhysicsGradientConfig(stop_sites=("cloud_properties",))):
        cfg = PhysicsConfig(radiation=rad, convection=ConvectionConfig(scheme="none"),
                            turbulence=TurbulenceConfig(scheme="none"),
                            microphysics=MicrophysicsConfig(scheme="none"), gradient=gcfg)
        fn = make_physics(cfg, model_type="mpas", dt=600.0, surface_bulk_coeffs=None)

        def L(T, qc, fn=fn):
            st = state._replace(T=state.T.replace(data=T), tracers={
                **state.tracers, "q_c": state.tracers["q_c"].replace(data=qc)})
            out = fn(st, mesh, sigma)
            return jnp.sum(w * (out[0] if type(out) is tuple else out).dT_dt.data)
        grads[gcfg.stop_sites] = jax.jit(jax.grad(L, argnums=(0, 1)))(
            state.T.data, state.tracers["q_c"].data)
    g_T0, g_qc0 = grads[()]
    g_T1, g_qc1 = grads[("cloud_properties",)]
    assert float(jnp.max(jnp.abs(g_qc0))) > 0.0
    assert float(jnp.max(jnp.abs(g_qc1))) == 0.0
    assert float(jnp.max(jnp.abs(g_T1))) > 0.0
    assert not np.array_equal(np.asarray(g_T0), np.asarray(g_T1))


# ----------------------------------------------------------------------------- 6./7. kernels
_NC, _NL = 6, 20
_PH = jnp.tile(jnp.linspace(0.1 * constants.p_ref, constants.p_ref, _NL + 1), (_NC, 1))
_PF = 0.5 * (_PH[:, :-1] + _PH[:, 1:])
_MG2_T = 300.0 - 85.0 * (1.0 - _PF / constants.p_ref) ** 0.8 - jnp.arange(_NC)[:, None] * 6.0
# relative humidity 0.5 (top) .. 1.03 (bottom): sub- to super-saturated
_MG2_QV = (jnp.tile(jnp.linspace(0.5, 1.03, _NL), (_NC, 1))
           * saturation_specific_humidity(_MG2_T, _PF))
_MG2_HYD = HydrometeorState(
    q_c=jnp.where((_PF > 5e4) & (_PF < 8.5e4), 2e-4, 0.0) * jnp.ones((_NC, 1)),
    q_r=jnp.where(_PF > 7e4, 1e-5, 0.0) * jnp.ones((_NC, 1)),
    q_i=jnp.where(_PF < 4e4, 3e-5, 0.0) * jnp.ones((_NC, 1)),
    q_s=jnp.where(_PF < 5e4, 1e-5, 0.0) * jnp.ones((_NC, 1)), q_g=jnp.zeros((_NC, _NL)),
    N_c=jnp.full((_NC, _NL), 1e8), N_r=jnp.full((_NC, _NL), 1e3), N_i=jnp.full((_NC, _NL), 1e5))
_MG2_RHO = _PF / (constants.R_d * _MG2_T)
_MG2_DZ = (_PH[:, 1:] - _PH[:, :-1]) / (_MG2_RHO * constants.g)
_DT = 600.0
_FROZEN = PhysicsGradientConfig(kernel_backward=(("morrison", "frozen"), ("clubb", "frozen")))
# MG2 tunables (MorrisonConfig __param_spec__ tiers 1-2): the leaves training traces
_MG2_PARAMS = ("k_au", "k_ac", "x_star", "Nc_0", "k_sc", "rain_selfcoll_k", "evap_coeff",
               "N_i0", "cooper_a", "dep_coeff", "bergeron_rate", "rime_coeff", "agg_coeff",
               "melt_rate", "a_v_r", "a_v_i", "a_v_s", "autocon_fact", "accre_enhan_fact")
_MCFG = MorrisonConfig(warm_rain_scheme="kk2000")


def _mg2(fn, T, q_v, hyd, params):
    return fn(T, q_v, hyd, _PF, _PH, _MG2_RHO, _MG2_DZ, _DT, _MCFG._replace(**params))


def _mg2_loss(fn, kept_only):
    w = [_weights((_NC, _NL), 10 + i) for i in range(3)]

    def L(T, q_v, hyd, params):
        o = _mg2(fn, T, q_v, hyd, params)
        tot = jnp.sum(w[0] * o.dT_dt) + 1e3 * jnp.sum(w[1] * o.dq_v_dt)
        return tot if kept_only else tot + 1e3 * jnp.sum(w[2] * o.dq_c_dt)
    return L


def _p0(names, cfg):
    return {k: float(getattr(cfg, k)) for k in names}


def test_mg2_frozen_keeps_exact_parameter_partials():
    wrapped = G.apply_kernel_backward("morrison", morrison_microphysics, _FROZEN)
    assert wrapped._gradient_backward == ("morrison", "frozen")
    p0 = _p0(_MG2_PARAMS, _MCFG)
    args = (_MG2_T, _MG2_QV, _MG2_HYD, p0)
    a = jax.jit(lambda *x: _mg2(morrison_microphysics, *x))(*args)
    b = jax.jit(lambda *x: _mg2(wrapped, *x))(*args)
    assert _leaves_equal(a, b)
    g = jax.jit(jax.grad(_mg2_loss(wrapped, kept_only=False), argnums=(0, 1, 2, 3)))(*args)
    # the state VJP is zero (every hydrometeor and number too)
    assert all(float(jnp.max(jnp.abs(x))) == 0.0 for x in jax.tree_util.tree_leaves(g[:3]))
    # each parameter: the exact kernel's VJP restricted to the kept outputs (T, q_v)
    ref = jax.jit(jax.grad(_mg2_loss(morrison_microphysics, kept_only=True), argnums=3))(*args)
    for k in _MG2_PARAMS:
        np.testing.assert_allclose(float(g[3][k]), float(ref[k]), rtol=1e-12, atol=0.0,
                                   err_msg=k)
    assert sum(float(ref[k]) != 0.0 for k in _MG2_PARAMS) >= 3
    # param_partials off: everything zero
    off = G.apply_kernel_backward("morrison", morrison_microphysics,
                                  _FROZEN._replace(param_partials=False))
    g_off = jax.jit(jax.grad(_mg2_loss(off, kept_only=False), argnums=3))(*args)
    assert all(float(v) == 0.0 for v in g_off.values())


def test_mg2_frozen_through_the_microphysics_dispatch(mpas):
    """The hydrostatic/MPAS microphysics factory picks the override up: its
    temperature tendency has no state derivative."""
    from legoesm.atmosphere.physics.microphysics.integration import make_microphysics_physics
    mesh, sigma, state = mpas
    w = _weights(state.T.data.shape, 5)
    g = {}
    for gcfg in (DEFAULT, PhysicsGradientConfig(kernel_backward=(("morrison", "frozen"),))):
        fn = make_microphysics_physics(MicrophysicsConfig(scheme="morrison", morrison=_MCFG),
                                       "mpas", 600.0, gradient=gcfg)
        g[gcfg] = jax.jit(jax.grad(lambda T, fn=fn: jnp.sum(w * fn(
            state._replace(T=state.T.replace(data=T)), mesh, sigma).dT_dt.data)))(state.T.data)
    assert float(jnp.max(jnp.abs(g[DEFAULT]))) > 0.0
    assert float(jnp.max(jnp.abs(g[PhysicsGradientConfig(
        kernel_backward=(("morrison", "frozen"),))]))) == 0.0


# CLUBB: a few columns (the research harness of section 21)
_ZH = jnp.tile(jnp.linspace(5000.0, 0.0, _NL + 1), (_NC, 1))
_ZF = 0.5 * (_ZH[:, :-1] + _ZH[:, 1:])
_CL_T = 290.0 - 0.0065 * _ZF + jnp.arange(_NC)[:, None] * 0.4
_CL_PH, _CL_PF = (constants.p_ref * jnp.exp(-_ZH / 8000.0),
                  constants.p_ref * jnp.exp(-_ZF / 8000.0))
_CL_QV = 0.012 * jnp.exp(-_ZF / 2500.0)
_CL_U = 6.0 + _ZF / 800.0
_CL_RHO = _CL_PF / (constants.R_d * _CL_T)
_CL_QC = jnp.where((_ZF > 800.0) & (_ZF < 1500.0), 2e-4, 0.0)
_CL_CFG = C.CLUBBConfig(prognostic=True)._replace(trop_cloud_top_press=0.0)
_CL_MOM = C.pack_clubb_moments(C.init_clubb_moments(_NC, _NL, _CL_CFG))
_CL_SFC = (-0.05 * jnp.ones(_NC), 0.01 * jnp.ones(_NC), 15.0 * jnp.ones(_NC),
           80.0 * jnp.ones(_NC), 0.2 * jnp.ones(_NC))
_CL_TS, _CL_QS = _CL_T[:, -1] + 1.0, _CL_QV[:, -1] * 1.1
# the CLUBB tier-1 closure coefficients (CLUBBParams __param_spec__)
_CL_PARAMS = ("C1", "C11", "C14", "C8", "beta", "c_K", "gamma_coef", "mu")


def _clubb(fn, u, T, q_v, mom, params, evap=None, t_sfc=_CL_TS, q_sfc=_CL_QS, flux=True):
    c = _CL_CFG._replace(params=_CL_CFG.params._replace(**params))
    if evap is not None:
        c = c._replace(surface=c.surface._replace(prescribed_evap_kg_m2_s=evap))
    kw = dict(surface_flux=_CL_SFC) if flux else {}
    return fn(u, 0.3 * u, T, q_v, mom, _CL_PF, _CL_PH, _ZF, _ZH, t_sfc, q_sfc, _CL_RHO, _DT, c,
              q_c=_CL_QC, **kw)


def _clubb_loss(fn, kept_only, **kw):
    w = [_weights((_NC, _NL), 20 + i) for i in range(5)]

    def L(u, T, q_v, mom, params, evap=None):
        o, _ = _clubb(fn, u, T, q_v, mom, params, evap=evap, **kw)
        tot = sum(jnp.sum(wi * x) for wi, x in zip(w, (o.du_dt, o.dv_dt, o.dT_dt, o.dq_v_dt)))
        return tot if kept_only else tot + 1e3 * jnp.sum(w[4] * o.dq_c_dt)
    return L


def test_clubb_frozen_keeps_exact_parameter_partials_and_no_forcing_leak():
    exact = C.clubb_turbulence_prognostic
    wrapped = G.apply_kernel_backward("clubb", exact, _FROZEN)
    p0 = _p0(_CL_PARAMS, _CL_CFG.params)
    evap = jnp.full((_NC,), 1e-5)
    args = (_CL_U, _CL_T, _CL_QV, _CL_MOM, p0, evap)
    a = jax.jit(lambda *x: _clubb(exact, *x[:5], evap=x[5]))(*args)
    b = jax.jit(lambda *x: _clubb(wrapped, *x[:5], evap=x[5]))(*args)
    assert _leaves_equal(a, b)
    g = jax.jit(jax.grad(_clubb_loss(wrapped, kept_only=False), argnums=(0, 1, 2, 3, 4, 5)))(
        *args)
    # zero state VJP; the array-valued surface water flux in the config: zero (the 21.1 leak)
    for x in (g[0], g[1], g[2], g[3], g[5]):
        assert float(jnp.max(jnp.abs(x))) == 0.0
    ref = jax.jit(jax.grad(_clubb_loss(exact, kept_only=True), argnums=(4, 5)))(*args)
    assert float(jnp.max(jnp.abs(ref[1]))) > 0.0          # the leak the regression guards
    for k in _CL_PARAMS:
        np.testing.assert_allclose(float(g[4][k]), float(ref[0][k]), rtol=1e-10, atol=0.0,
                                   err_msg=k)
    assert sum(float(ref[0][k]) != 0.0 for k in _CL_PARAMS) >= 4


def test_clubb_scalar_config_outside_params_is_not_a_parameter():
    """Only CLUBBConfig.params counts: a traced scalar elsewhere in the config
    gets a zero cotangent under the override.  w_tol (the w variance floor)
    is read by the PROGNOSTIC kernel as a traced value, and its exact
    derivative is checked non-zero first, so the zero is the override's."""
    wrapped = G.apply_kernel_backward("clubb", C.clubb_turbulence_prognostic, _FROZEN)
    p0 = _p0(("C14",), _CL_CFG.params)

    def L(fn, s):
        c = _CL_CFG._replace(w_tol=s)
        o, _ = fn(_CL_U, 0.3 * _CL_U, _CL_T, _CL_QV, _CL_MOM, _CL_PF, _CL_PH, _ZF, _ZH, _CL_TS,
                  _CL_QS, _CL_RHO, _DT, c._replace(params=c.params._replace(**p0)),
                  surface_flux=_CL_SFC, q_c=_CL_QC)
        return 1e3 * jnp.sum(o.dq_v_dt) + jnp.sum(o.dT_dt)
    s0 = float(_CL_CFG.w_tol)
    exact = float(jax.jit(jax.grad(lambda s: L(C.clubb_turbulence_prognostic, s)))(s0))
    assert exact != 0.0, "control: the prognostic kernel must depend on w_tol"
    assert float(jax.jit(jax.grad(lambda s: L(wrapped, s)))(s0)) == 0.0


def _nested(kernel_call):
    def run(p, checkpoint):
        def body(carry, _):
            T, q = carry

            def f(T2, q2):
                return kernel_call(T2, q2, p)
            o = (jax.checkpoint(f) if checkpoint else f)(T, q)
            return (T + _DT * o.dT_dt, q + _DT * o.dq_v_dt), None
        return body
    return run


@pytest.mark.parametrize("kernel", ["morrison", "clubb"])
def test_checkpoint_scan_with_a_traced_parameter(kernel):
    """Production nesting (the closure-bug regression): the parameter is traced
    in the outer scan trace, the kernel sits under jax.checkpoint.  Finite and
    equal to the same chain unrolled without checkpoint."""
    if kernel == "morrison":
        fn = G.apply_kernel_backward("morrison", morrison_microphysics, _FROZEN)
        call = lambda T, q, p: _mg2(fn, T, q, _MG2_HYD, {"autocon_fact": p})  # noqa: E731
        x0, p0 = (_MG2_T, _MG2_QV), float(_MCFG.autocon_fact)
    else:
        fn = G.apply_kernel_backward("clubb", C.clubb_turbulence_prognostic, _FROZEN)
        call = lambda T, q, p: _clubb(fn, _CL_U, T, q, _CL_MOM, {"C14": p})[0]  # noqa: E731
        x0, p0 = (_CL_T, _CL_QV), float(_CL_CFG.params.C14)
    body = _nested(call)

    def scanned(p):
        (T, q), _ = jax.lax.scan(body(p, True), x0, None, length=2)
        return jnp.sum(T) + 1e3 * jnp.sum(q)

    def unrolled(p):
        c = x0
        for _ in range(2):
            c, _ = body(p, False)(c, None)
        return jnp.sum(c[0]) + 1e3 * jnp.sum(c[1])
    gs = float(jax.jit(jax.grad(scanned))(p0))
    gu = float(jax.jit(jax.grad(unrolled))(p0))
    assert np.isfinite(gs) and gs != 0.0
    np.testing.assert_allclose(gs, gu, rtol=1e-10)


# ------------------------------------------------------------------- mechanism (PR B hooks)
def _toy_kernel(x, b, cfg, scale=1.0):
    """out = (cfg.a * x**2 * b, extra); cfg.a a scalar parameter, cfg.f a forcing array."""
    return {"y": cfg["a"] * x ** 2 * b + cfg["f"], "z": x * b}, scale * x


def _toy_keep(path):
    return (path and isinstance(path[0], jax.tree_util.SequenceKey) and path[0].idx == 0
            and isinstance(path[1], jax.tree_util.DictKey) and path[1].key == "y")


def test_with_backward_custom_state_rule_residual_and_exact_slots():
    """The hook PR B plugs into: a custom state backward that reads a residual
    of the forward output, the exact parameter partial of the kept output, and
    an exact single-call partial for a named boundary input."""
    x0, b0 = jnp.linspace(0.5, 2.0, 4), jnp.linspace(1.0, 3.0, 4)
    cfg0 = {"a": 1.5, "f": jnp.ones(4)}

    def state_bwd(a, k, res, ct, a_idx, k_idx):
        # a "simplified" rule: dy/dx taken as res (= 2 x b from the forward), z ignored
        return {a_idx[0]: res * ct[0]["y"]}
    fn = G.with_backward(_toy_kernel, "toy", "test", state_bwd, _toy_keep, (2, "cfg"),
                         residual=lambda out: 2.0 * out[1] / 1.0, exact_slots=((1, "b"),))
    assert _leaves_equal(fn(x0, b0, cfg0), _toy_kernel(x0, b0, cfg0))

    def L(f):
        def loss(x, b, a, fv):
            (o, extra) = f(x, b, {"a": a, "f": fv})
            return jnp.sum(o["y"]) + jnp.sum(o["z"]) + jnp.sum(extra)
        return loss
    gx, gb, ga, gf = jax.grad(L(fn), argnums=(0, 1, 2, 3))(x0, b0, 1.5, cfg0["f"])
    np.testing.assert_allclose(gx, 2.0 * x0)                       # the custom rule, res = 2 x
    np.testing.assert_allclose(gb, 1.5 * x0 ** 2)                  # exact, kept output y only
    np.testing.assert_allclose(float(ga), float(jnp.sum(x0 ** 2 * b0)))   # exact parameter
    assert float(jnp.max(jnp.abs(gf))) == 0.0                     # array config leaf: zero
    # parameter partial is a true derivative (FD), to second order
    from jax.test_util import check_grads
    check_grads(lambda a: L(fn)(x0, b0, a, cfg0["f"]), (1.5,), order=2, modes=["rev"])
    # a keyword-passed config is found too
    g_kw = jax.grad(lambda a: jnp.sum(fn(x0, b0, cfg={"a": a, "f": cfg0["f"]})[0]["y"]))(1.5)
    np.testing.assert_allclose(float(g_kw), float(jnp.sum(x0 ** 2 * b0)))
    # nothing traced: the kernel is called directly
    assert _leaves_equal(fn(np.asarray(x0), np.asarray(b0), {"a": 1.5, "f": np.ones(4)}),
                         _toy_kernel(np.asarray(x0), np.asarray(b0), {"a": 1.5, "f": np.ones(4)}))


def test_clubb_exact_slots_keep_the_surface_partials():
    """exact_slots on the real CLUBB kernel: T_sfc / q_sfc (positional 9 / 10)
    get the exact single-call partial of the kept outputs (the SST path)."""
    exact = C.clubb_turbulence_prognostic
    spec = G._KERNELS["clubb"]
    fn = G.with_backward(exact, "clubb", "test", lambda *a: {}, G._keep_outputs(spec),
                         spec.config_slot, exact_slots=((9, "T_sfc"), (10, "q_sfc")))
    p0 = _p0(("C14",), _CL_CFG.params)

    def L(f, ts, qs):
        return _clubb_loss(f, kept_only=True, flux=False, t_sfc=ts, q_sfc=qs)(
            _CL_U, _CL_T, _CL_QV, _CL_MOM, p0)
    g = jax.jit(jax.grad(lambda ts, qs: L(fn, ts, qs), argnums=(0, 1)))(_CL_TS, _CL_QS)
    ref = jax.jit(jax.grad(lambda ts, qs: L(exact, ts, qs), argnums=(0, 1)))(_CL_TS, _CL_QS)
    for a, b, slot in zip(g, ref, ("T_sfc", "q_sfc")):
        assert float(jnp.max(jnp.abs(b))) > 0.0, slot
        assert _rel(a, b) < 1e-10, slot
    # without exact_slots the frozen override gives them a zero cotangent
    frozen = G.apply_kernel_backward("clubb", exact, _FROZEN)
    g0 = jax.jit(jax.grad(lambda ts, qs: L(frozen, ts, qs), argnums=(0, 1)))(_CL_TS, _CL_QS)
    assert all(float(jnp.max(jnp.abs(x))) == 0.0 for x in g0)

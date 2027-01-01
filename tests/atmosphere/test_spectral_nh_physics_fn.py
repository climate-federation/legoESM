"""Physics hook of the spectral NH dycore (``step(..., physics_fn=...)``).

Pins the contract used by the matrix DCMIP-2025 TC3 spectral row: the
callback returns SPECTRAL tendencies added at every RK stage.  A callback
returning zeros must reproduce the plain dynamics step; the Kessler callback
(shared grid-space core with the MPAS arm) must change theta' and the water
tracers.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.spectral_nh import (  # noqa: E402
    SpectralCompressibleEulerModel,
    SpectralNHConfig,
    dcmip25_tc3_init_spectral,
    tag_tracer_tendency_encoding,
)
from legoesm.grids.gaussian import create_gaussian_grid  # noqa: E402
from scripts.matrix.run_atmosphere_test_matrix import (  # noqa: E402
    _make_kessler_spectral_nh_physics_fn,
)

_DT = 3.0


@pytest.fixture(scope="module")
def tc3():
    state, hcoord, tmetric = dcmip25_tc3_init_spectral(
        create_gaussian_grid(21), n_levels=40)
    cfg = SpectralNHConfig(
        n_acoustic_substeps=25, semi_implicit_acoustic=True,
        sponge_width=8000.0, sponge_coeff=0.15, hyperdiff_coeff=0.0,
        small_earth_factor=60.0, rotating=False)
    model = SpectralCompressibleEulerModel(
        create_gaussian_grid(21, radius=constants.R_earth / 60.0),
        hcoord, tmetric, cfg)
    return model, state, hcoord


def _assert_same_step(a, b):
    """Equal to rounding: with physics the compiled program is another one."""
    for x, y in zip(*map(jax.tree_util.tree_leaves, (a, b)), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-13 * np.abs(y).max() + 1e-18)


@pytest.fixture(scope="module")
def cloudy(tc3):
    """The TC3 start plus cloud water, a tenth of the vapour.  The start itself is
    clear and below saturation, where Kessler does nothing since fe2803391c."""
    model, state, hcoord = tc3
    rq = state.tracers_hat.data
    return model, state._replace(tracers_hat=state.tracers_hat.replace(
        data=rq.at[..., 1].set(0.1 * rq[..., 0]))), hcoord


def test_zero_physics_fn_equals_plain_step(tc3):
    model, state, _ = tc3

    @tag_tracer_tendency_encoding
    def zero_fn(s, grid, hcoord, tmetric):
        return jax.tree_util.tree_map(jnp.zeros_like, s)

    _assert_same_step(model.step(state, _DT, physics_fn=zero_fn),
                      model.step(state, _DT))


def test_kessler_physics_fn_changes_step(cloudy):
    model, state, hcoord = cloudy
    phys = _make_kessler_spectral_nh_physics_fn(hcoord, _DT)

    tend = phys(state, model.grid, model.height_coord, model.terrain_metric)
    assert float(jnp.max(jnp.abs(tend.theta_prime_hat.data))) > 0.0
    assert float(jnp.max(jnp.abs(tend.tracers_hat.data))) > 0.0
    for f in ("vor_hat", "div_hat", "w_hat", "jrho_prime_hat", "phis_hat"):
        assert float(jnp.max(jnp.abs(getattr(tend, f).data))) == 0.0

    plain = model.step(state, _DT)
    moist = model.step(state, _DT, physics_fn=phys)
    assert np.all(np.isfinite(np.asarray(moist.tracers_hat.data)))
    d_theta = np.max(np.abs(np.asarray(
        moist.theta_prime_hat.data - plain.theta_prime_hat.data)))
    d_q = np.max(np.abs(np.asarray(
        moist.tracers_hat.data - plain.tracers_hat.data)))
    assert d_theta > 0.0 and d_q > 0.0


def test_physics_fn_evaluated_at_every_rk_stage(tc3):
    """The callback runs once per outer SSP-RK3 stage (3 trace-time calls
    in one step), and a ``(tendencies, diagnostics)`` tuple is unwrapped."""
    model, state, _ = tc3
    calls = []

    @tag_tracer_tendency_encoding
    def counting_zero_fn(s, grid, hcoord, tmetric):
        calls.append(1)
        return jax.tree_util.tree_map(jnp.zeros_like, s), {}

    out = model.step(state, _DT, physics_fn=counting_zero_fn)
    assert len(calls) == 3
    _assert_same_step(out, model.step(state, _DT))


def _terrain_metric(model, hcoord):
    """A J != 1, spatially varying terrain metric on the model grid (the
    TC3 case is flat; the adapters must still divide/multiply by J)."""
    from legoesm.grids.vertical import compute_terrain_metric
    g = model.grid
    zs = 1500.0 * (1.0 + jnp.cos(g.lat)[:, None] * jnp.sin(g.lon2d)) / 2.0
    tm = compute_terrain_metric(zs, hcoord)
    assert float(jnp.ptp(tm.jacobian)) > 0.05
    return tm


def test_kessler_adapter_returns_tracer_density_tendency(cloudy):
    """tracers_hat is J*rho*q and jrho_prime_hat is J*rho': the adapter must
    hand Kessler q = (J rho q)/(J rho) and rho' = (J rho')/J, and return
    J * rho * dq/dt (rho varies 1.2 -> 0.09 kg/m^3 with height, so a missing
    rho is a factor-of-ten error; J != 1 here so a missing J shows too)."""
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
    from scripts.matrix.run_atmosphere_test_matrix import (
        _make_kessler_nh_grid_fn,
    )
    model, state, hcoord = cloudy
    g = model.grid
    tm = _terrain_metric(model, hcoord)
    J = tm.jacobian
    n_sh, nlev, n_tr = state.tracers_hat.data.shape
    tend = _make_kessler_spectral_nh_physics_fn(hcoord, _DT)(
        state, g, model.height_coord, tm)
    theta_p = sh_synthesis_3d(g, state.theta_prime_hat.data)
    rho_p = sh_synthesis_3d(g, state.jrho_prime_hat.data) / J[..., None]
    rho = (hcoord.rho_ref + rho_p)[..., None]
    rq = sh_synthesis_3d(g, state.tracers_hat.data.reshape(n_sh, nlev * n_tr)
                         ).reshape(g.n_lat, g.n_lon, nlev, n_tr) / J[..., None, None]
    _, dq = _make_kessler_nh_grid_fn(hcoord, _DT, density="total")(theta_p, rho_p, rq / rho)
    expect = sh_analysis_3d(
        g, (J[..., None, None] * rho * dq).reshape(g.n_lat, g.n_lon, nlev * n_tr)
    ).reshape(n_sh, nlev, n_tr)
    assert float(jnp.max(jnp.abs(expect))) > 0.0
    np.testing.assert_allclose(np.asarray(tend.tracers_hat.data),
                               np.asarray(expect), rtol=0, atol=1e-18)
    # J-weighted tendency metadata.
    assert (tend.tracers_hat.units, tend.jrho_prime_hat.units) == (
        "kg/m^3/s", "kg/m^3/s")
    assert (tend.tracers_hat.name, tend.jrho_prime_hat.name) == (
        state.tracers_hat.name, state.jrho_prime_hat.name)
    assert float(rho.max() / rho.min()) > 5.0


def test_mixing_ratio_physics_adapter_converts_legacy_convention(tc3):
    """Opt-in adapter for physics written for (q, unweighted rho') in and
    (dq/dt, drho'/dt) out: the legacy function must SEE q and rho' and its
    tendencies must come back as d(J rho q)/dt = J (rho dq/dt + q drho'/dt)
    and d(J rho')/dt = J drho'/dt; vor/div/theta' pass through; the tuple
    return and the stateful tag survive."""
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        mixing_ratio_physics_adapter,
    )
    from legoesm.atmosphere.physics.thermodynamics import sanitize_theta_rho
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
    from legoesm.timestepping.integration import physics_requires_phys_state
    model, state, hcoord = tc3
    g = model.grid
    tm = _terrain_metric(model, hcoord)
    J = tm.jacobian
    n_sh, nlev, n_tr = state.tracers_hat.data.shape
    # Non-trivial rho' so the q * drho' term and rho != rho_ref matter.
    rho_p_in = 0.01 * hcoord.rho_ref * jnp.cos(g.lon2d)[..., None]
    state = state._replace(jrho_prime_hat=state.jrho_prime_hat.replace(
        data=sh_analysis_3d(g, J[..., None] * rho_p_in)))
    zs = hcoord.z_full[None, None, :] / 10000.0
    dq_grid = jnp.stack([1e-6 * jnp.sin(g.lon2d)[..., None] * zs
                         * (t + 1) for t in range(n_tr)], axis=-1)
    drho_grid = 1e-5 * jnp.cos(2 * g.lon2d)[..., None] * zs
    seen = {}

    from legoesm.core.field import Field

    def legacy(s, grid, hc, tmetric):
        seen["state"] = s
        tend = jax.tree_util.tree_map(jnp.zeros_like, s)
        # Legacy code builds its OWN output fields with legacy metadata.
        tend = tend._replace(
            theta_prime_hat=tend.theta_prime_hat.replace(
                data=jnp.ones_like(s.theta_prime_hat.data)),
            jrho_prime_hat=Field(
                data=sh_analysis_3d(grid, drho_grid), name="rho_prime_hat",
                dims=s.jrho_prime_hat.dims, units="kg/m^3/s"),
            tracers_hat=Field(data=sh_analysis_3d(
                grid, dq_grid.reshape(g.n_lat, g.n_lon, nlev * n_tr)
            ).reshape(n_sh, nlev, n_tr), name="tracers_hat",
                dims=s.tracers_hat.dims, units="kg/kg/s"))
        return tend, {"diag": 1}

    legacy._requires_phys_state = True
    wrapped = mixing_ratio_physics_adapter(legacy)
    assert physics_requires_phys_state(wrapped)
    # A legacy-encoded state is refused, not decoded as J-weighted.
    with pytest.raises(ValueError):
        wrapped(state._replace(jrho_prime_hat=state.jrho_prime_hat.replace(
            name="rho_prime_hat")), g, hcoord, tm)
    # The spectral NH step threads no PhysicsState: a stateful legacy
    # callback must be refused loudly through the adapter too.
    with pytest.raises(NotImplementedError):
        model.step(state, _DT, physics_fn=wrapped)
    tend, diag = wrapped(state, g, hcoord, tm)
    assert diag == {"diag": 1}
    # What the legacy function saw: unweighted rho', q in kg/kg.
    theta_p = sh_synthesis_3d(g, state.theta_prime_hat.data)
    rho_p = sh_synthesis_3d(g, state.jrho_prime_hat.data) / J[..., None]
    _, rho = sanitize_theta_rho(hcoord.theta_ref + theta_p, hcoord.rho_ref + rho_p)
    q = (sh_synthesis_3d(g, state.tracers_hat.data.reshape(n_sh, nlev * n_tr)
                         ).reshape(g.n_lat, g.n_lon, nlev, n_tr)
         / J[..., None, None] / rho[..., None])
    v = seen["state"]
    assert v.tracers_hat.units == "kg/kg"
    assert (v.jrho_prime_hat.name, v.tracers_hat.name) == (
        "rho_prime_hat", "tracers_hat")                 # legacy metadata in
    np.testing.assert_allclose(
        np.asarray(v.jrho_prime_hat.data), np.asarray(sh_analysis_3d(g, rho_p)),
        rtol=0, atol=1e-18)
    np.testing.assert_allclose(
        np.asarray(v.tracers_hat.data),
        np.asarray(sh_analysis_3d(g, q.reshape(g.n_lat, g.n_lon, nlev * n_tr)
                                  ).reshape(n_sh, nlev, n_tr)),
        rtol=0, atol=1e-16)
    # Converted tendencies, against the analytic conversion of the GRID
    # tendencies the legacy function returned.
    drho_s = sh_synthesis_3d(g, sh_analysis_3d(g, drho_grid))
    dq_s = sh_synthesis_3d(g, sh_analysis_3d(
        g, dq_grid.reshape(g.n_lat, g.n_lon, nlev * n_tr))
    ).reshape(g.n_lat, g.n_lon, nlev, n_tr)
    rho_raw = hcoord.rho_ref + rho_p          # prognostic density (conversion)
    exp_tr = sh_analysis_3d(g, (J[..., None, None] * (
        rho_raw[..., None] * dq_s + q * drho_s[..., None])).reshape(
            g.n_lat, g.n_lon, nlev * n_tr)).reshape(n_sh, nlev, n_tr)
    exp_rho = sh_analysis_3d(g, J[..., None] * drho_s)
    assert float(jnp.max(jnp.abs(exp_tr))) > 0.0
    np.testing.assert_allclose(np.asarray(tend.tracers_hat.data),
                               np.asarray(exp_tr), rtol=0,
                               atol=1e-12 * float(jnp.max(jnp.abs(exp_tr))))
    np.testing.assert_allclose(np.asarray(tend.jrho_prime_hat.data),
                               np.asarray(exp_rho), rtol=0,
                               atol=1e-12 * float(jnp.max(jnp.abs(exp_rho))))
    assert (tend.tracers_hat.units, tend.jrho_prime_hat.units) == (
        "kg/m^3/s", "kg/m^3/s")
    assert (tend.jrho_prime_hat.name, tend.tracers_hat.name) == (
        state.jrho_prime_hat.name, state.tracers_hat.name)  # J-weighted out
    np.testing.assert_array_equal(np.asarray(tend.theta_prime_hat.data),
                                  np.ones_like(state.theta_prime_hat.data))
    # The q * drho' term is not negligible here (it would hide a dropped term).
    q_term = sh_analysis_3d(g, (J[..., None, None] * q * drho_s[..., None]).reshape(
        g.n_lat, g.n_lon, nlev * n_tr))
    assert float(jnp.max(jnp.abs(q_term))) > 1e-3 * float(jnp.max(jnp.abs(exp_tr)))


def test_step_requires_explicit_tracer_tendency_encoding(tc3):
    """A mixing-ratio and a J-weighted tracer tendency have the same shape:
    step() must reject a physics_fn with a missing or incompatible tag, and
    the adapter must refuse an already J-weighted function."""
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        mixing_ratio_physics_adapter,
    )
    model, state, _ = tc3

    def untagged(s, grid, hcoord, tmetric):
        return jax.tree_util.tree_map(jnp.zeros_like, s)

    with pytest.raises(ValueError, match="no tracer_tendency_encoding"):
        model.step(state, _DT, physics_fn=untagged)

    def wrong(s, grid, hcoord, tmetric):
        return jax.tree_util.tree_map(jnp.zeros_like, s)
    wrong.tracer_tendency_encoding = "mixing_ratio"
    with pytest.raises(ValueError, match="incompatible"):
        model.step(state, _DT, physics_fn=wrong)
    # ... the adapter accepts a mixing-ratio-tagged (or untagged) function
    # and tags it, but refuses any other explicit encoding.
    assert mixing_ratio_physics_adapter(wrong).tracer_tendency_encoding == "J_rho_q"
    assert mixing_ratio_physics_adapter(untagged).tracer_tendency_encoding == "J_rho_q"

    def other(s, grid, hcoord, tmetric):
        return jax.tree_util.tree_map(jnp.zeros_like, s)
    other.tracer_tendency_encoding = "rho_q"
    with pytest.raises(ValueError, match="not the mixing-ratio"):
        mixing_ratio_physics_adapter(other)
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(tag_tracer_tendency_encoding(untagged))
    # step() trusts only a declaration on the EXACT callable it is given:
    # wrappers that run something else cannot be verified by introspection.
    import functools
    import types

    @tag_tracer_tendency_encoding
    def tagged3(s, grid, hcoord, tmetric, scale=1.0):
        return jax.tree_util.tree_map(jnp.zeros_like, s)
    part = functools.partial(tagged3, scale=2.0)
    with pytest.raises(ValueError, match="no tracer_tendency_encoding"):
        model.step(state, _DT, physics_fn=part)          # not inferred ...
    model.step(state, _DT, physics_fn=tag_tracer_tendency_encoding(
        functools.partial(tagged3, scale=2.0)))          # ... re-declared ok
    # A copied label (default update_wrapper) on a partial that RUNS a
    # J-weighted fn: a partial is not a plain function, so step() reads no
    # declaration at all; the adapter sees J_rho_q in the chain -> refuses.
    copied = functools.update_wrapper(functools.partial(tagged3), wrong)
    assert copied.tracer_tendency_encoding == "mixing_ratio"
    with pytest.raises(ValueError, match="no tracer_tendency_encoding"):
        model.step(state, _DT, physics_fn=copied)
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(copied)
    # A forwarding wrapper around it, and a partial subclass, are judged by
    # their own declaration only; the adapter refuses any chain reaching a
    # J_rho_q function.
    @functools.wraps(copied)
    def forward(*a):
        return copied(*a)
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(forward)

    class Sub(functools.partial):
        def __call__(self, *a):
            return wrong(*a)
    with pytest.raises(ValueError, match="no tracer_tendency_encoding"):
        model.step(state, _DT, physics_fn=Sub(tagged3))
    # Attribute delegation does not count as a declaration ...
    class Delegating:
        def __init__(self, target):
            self._t = target

        def __getattr__(self, name):
            return getattr(self._t, name)

        def __call__(self, *a):
            return wrong(*a)
    deleg = Delegating(tagged3)
    assert deleg.tracer_tendency_encoding == "J_rho_q"      # via __getattr__
    with pytest.raises(ValueError, match="no tracer_tendency_encoding"):
        model.step(state, _DT, physics_fn=deleg)

    class DictProxy:                       # __dict__ property -> target's dict
        __dict__ = property(lambda self: tagged3.__dict__)

        def __call__(self, *a):
            return wrong(*a)
    with pytest.raises(ValueError, match="no tracer_tendency_encoding"):
        model.step(state, _DT, physics_fn=DictProxy())

    class SlotTag:                         # slot accepts the attribute ...
        __slots__ = ("tracer_tendency_encoding",)

        def __call__(self, s, grid, hcoord, tmetric):
            return jax.tree_util.tree_map(jnp.zeros_like, s)
    # ... but tag_ returns a declared plain-function wrapper step() accepts.
    model.step(state, _DT, physics_fn=tag_tracer_tendency_encoding(SlotTag()))
    # ... a partial subclass shadowing .func cannot hide its stored target
    class Shadow(functools.partial):
        func = property(lambda self: untagged)
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(Shadow(tagged3))
    # ... nor a callable instance whose __call__ is declared J-weighted
    class TaggedCall:
        @tag_tracer_tendency_encoding
        def __call__(self, s, grid, hcoord, tmetric):
            return jax.tree_util.tree_map(jnp.zeros_like, s)
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(TaggedCall())
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(functools.partial(TaggedCall()))
    class PM:                              # __call__ via partialmethod
        @tag_tracer_tendency_encoding
        def _run(self, s, grid, hcoord, tmetric, k=1):
            return jax.tree_util.tree_map(jnp.zeros_like, s)
        __call__ = functools.partialmethod(_run, k=2)
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(PM())

    class FnLike:                          # proxy reporting FunctionType
        __class__ = types.FunctionType

        @tag_tracer_tendency_encoding
        def __call__(self, s, grid, hcoord, tmetric):
            return jax.tree_util.tree_map(jnp.zeros_like, s)
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(FnLike())
    # ... and the adapter refuses ANY non-mixing-ratio tag in the chain.
    with pytest.raises(ValueError, match="not the mixing-ratio"):
        mixing_ratio_physics_adapter(functools.partial(other))
    # A (re-declared) partial of an ADAPTED function is fine.
    model.step(state, _DT, physics_fn=tag_tracer_tendency_encoding(
        functools.partial(mixing_ratio_physics_adapter(wrong))))
    with pytest.raises(ValueError, match="do not adapt"):
        mixing_ratio_physics_adapter(part)               # no double conversion

    # ... and a callable whose attributes cannot be set gets a tagged wrapper.
    class Slotted:
        __slots__ = ()

        def __call__(self, s, grid, hcoord, tmetric):
            return jax.tree_util.tree_map(jnp.zeros_like, s)
    wrapped_slot = tag_tracer_tendency_encoding(Slotted())
    assert wrapped_slot.tracer_tendency_encoding == "J_rho_q"
    kessler = _make_kessler_spectral_nh_physics_fn(model.height_coord, _DT)
    assert kessler.tracer_tendency_encoding == "J_rho_q"


def test_adapter_tracer_budget(tc3):
    """Budget check of the adapter's conversion (a mis-tagged or mis-scaled
    conversion passes the tag check but fails here): a legacy source
    dq_v/dt = S (uniform, kg/kg/s) must add exactly S * (dry air mass) of
    vapour per second -- sum over the grid of the converted tendency equals
    S * sum (J rho_ref + J rho') dz dA, to round-off -- over terrain J != 1
    and with rho' != 0; and through model.step the vapour mass gains
    S * M * dt to leading order while dynamics alone conserve it."""
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        mixing_ratio_physics_adapter,
    )
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
    model, state, hcoord = tc3
    g = model.grid
    tm = _terrain_metric(model, hcoord)
    J = tm.jacobian
    n_sh, nlev, n_tr = state.tracers_hat.data.shape
    # rho' with a NONZERO mean, so the conversion must use rho_ref + rho'
    # (rho_ref alone would miss its contribution to the dry mass).
    rho_p_in = hcoord.rho_ref * (0.02 + 0.01 * jnp.cos(g.lon2d)[..., None])
    st = state._replace(jrho_prime_hat=state.jrho_prime_hat.replace(
        data=sh_analysis_3d(g, J[..., None] * rho_p_in)))
    S = 1e-7
    src = jnp.zeros((n_sh, nlev, n_tr), dtype=state.tracers_hat.data.dtype)
    src = src.at[..., 0].set(sh_analysis_3d(g, jnp.full((g.n_lat, g.n_lon, nlev), S)))

    def legacy(s, grid, hc, tmetric):
        tend = jax.tree_util.tree_map(jnp.zeros_like, s)
        return tend._replace(tracers_hat=tend.tracers_hat.replace(data=src))

    tend = mixing_ratio_physics_adapter(legacy)(st, g, hcoord, tm)
    dz, dA = hcoord.dz, g.grid_area
    rate = jnp.einsum("ijk,k,ij->", sh_synthesis_3d(g, tend.tracers_hat.data[..., 0]), dz, dA)
    air = jnp.einsum("ijk,k,ij->", J[..., None] * hcoord.rho_ref
                     + sh_synthesis_3d(g, st.jrho_prime_hat.data), dz, dA)
    assert abs(float(rate / (S * air)) - 1.0) < 1e-12
    air_ref = jnp.einsum("ijk,k,ij->", J[..., None] * hcoord.rho_ref, dz, dA)
    assert abs(float(air / air_ref) - 1.0) > 1e-2     # rho' matters measurably
    for t in range(1, n_tr):                       # no other tracer touched
        assert float(jnp.max(jnp.abs(tend.tracers_hat.data[..., t]))) < 1e-30
    # Through the dycore on the TERRAIN model (J != 1 reaches physics):
    # vapour mass gains S*M*dt while dynamics alone conserve it.
    model_t = SpectralCompressibleEulerModel(g, hcoord, tm, model.config)
    wrapped = mixing_ratio_physics_adapter(legacy)
    m0 = model_t.compute_tracer_mass(st)
    m_dyn = model_t.compute_tracer_mass(model_t.step(st, _DT))
    m_phys = model_t.compute_tracer_mass(model_t.step(st, _DT, physics_fn=wrapped))
    M = float(model_t.compute_dry_mass(st))
    gain = float(m_phys[0] - m_dyn[0])
    assert abs(float(m_dyn[0] - m0[0])) < 1e-12 * float(m0[0])
    assert abs(gain / (S * M * _DT) - 1.0) < 1e-6, gain / (S * M * _DT)


@pytest.mark.parametrize("density", ["dry", "total"])
def test_kessler_grid_fn_sees_the_dynamics_moist_eos(tc3, monkeypatch, density):
    """The matrix Kessler callback (MPAS-NH: dry density; spectral NH: total
    density) hands Kessler p and T from the dycore's moist EOS, not the dry
    one; with q_v = 0.014 the dry EOS would sit ~1-3 % low in p."""
    import legoesm.atmosphere.physics.microphysics.kessler as kmod
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        compute_exner_perturbation, moist_theta_factors)
    from scripts.matrix.run_atmosphere_test_matrix import _make_kessler_nh_grid_fn

    _, _, hcoord = tc3
    nlev = int(hcoord.dz.shape[0])
    theta_p = jnp.zeros((2, 3, nlev))
    rho_p = jnp.zeros((2, 3, nlev))
    tr = jnp.zeros((2, 3, nlev, 3)).at[..., 0].set(0.014)
    theta = hcoord.theta_ref + theta_p
    exner = hcoord.exner_ref + compute_exner_perturbation(
        rho_p, theta_p + moist_theta_factors(theta, tr, density=density)[0], hcoord)
    dry_exner = hcoord.exner_ref + compute_exner_perturbation(rho_p, theta_p, hcoord)
    assert float(jnp.min(exner / dry_exner)) > 1.003

    cap = {}
    real = kmod.kessler_microphysics

    def _spy(T, q_v, hydro, p_full, *a, **k):
        cap["T"], cap["p"] = T, p_full
        return real(T, q_v, hydro, p_full, *a, **k)

    monkeypatch.setattr(kmod, "kessler_microphysics", _spy)
    _make_kessler_nh_grid_fn(hcoord, _DT, density=density)(theta_p, rho_p, tr)
    np.testing.assert_allclose(np.asarray(cap["T"]).reshape(exner.shape),
                               np.asarray(theta * exner), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(cap["p"]).reshape(exner.shape),
        np.asarray(constants.p_ref * exner ** (constants.c_pd / constants.R_d)),
        rtol=1e-12)


def test_kessler_wrappers_pick_their_core_density(monkeypatch):
    """MPAS-NH's wrapper reads the dry-density EOS, spectral NH's the total one."""
    import scripts.matrix.run_atmosphere_test_matrix as m
    from legoesm.core.state import MPASNonHydrostaticTendencies
    seen = []
    monkeypatch.setattr(m, "_make_kessler_nh_grid_fn",
                        lambda hc, dt, density: seen.append(density))
    m._make_kessler_nh_physics_fn(None, 1.0, MPASNonHydrostaticTendencies)
    m._make_kessler_spectral_nh_physics_fn(None, 1.0)
    assert seen == ["dry", "total"]

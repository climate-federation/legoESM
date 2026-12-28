"""Tests for control vector transforms."""

import jax
import jax.numpy as jnp
import pytest

from legoesm.core.field import Field
from legoesm.core.state import ShallowWaterState, HydrostaticState
from legoesm.ocean.state import OceanState
from legoesm.da.control_vector import (
    ParamModel,
    augment_state,
    build_control_spec,
    state_to_control,
    control_to_state,
    control_to_increment,
    split_state,
)


def _make_sw_state(shape_2d):
    """Create a ShallowWaterState with given 2D shape."""
    return ShallowWaterState(
        h=Field(data=jnp.ones(shape_2d) * 10000.0, name="h", dims=(), units="m"),
        u=Field(data=jnp.ones(shape_2d) * 5.0, name="u", dims=(), units="m/s"),
        v=Field(data=jnp.ones(shape_2d) * -3.0, name="v", dims=(), units="m/s"),
        h_s=Field(data=jnp.zeros(shape_2d), name="h_s", dims=(), units="m"),
    )


def _make_hydrostatic_state(shape_2d, nlev=5):
    """Create a HydrostaticState."""
    shape_3d = shape_2d + (nlev,)
    return HydrostaticState(
        u=Field(data=jnp.ones(shape_3d) * 10.0, name="u", dims=(), units="m/s"),
        v=Field(data=jnp.ones(shape_3d) * -5.0, name="v", dims=(), units="m/s"),
        T=Field(data=jnp.ones(shape_3d) * 280.0, name="T", dims=(), units="K"),
        p_s=Field(data=jnp.ones(shape_2d) * 1e5, name="p_s", dims=(), units="Pa"),
        phis=Field(data=jnp.zeros(shape_2d), name="phis", dims=(), units="m2/s2"),
        tracers=None,
    )


def _make_ocean_state(shape_2d, nlev=3):
    """Create an OceanState."""
    shape_3d = shape_2d + (nlev,)
    return OceanState(
        u=Field(data=jnp.ones(shape_3d) * 0.1, name="u", dims=(), units="m/s"),
        v=Field(data=jnp.ones(shape_3d) * -0.05, name="v", dims=(), units="m/s"),
        T=Field(data=jnp.ones(shape_3d) * 15.0, name="T", dims=(), units="degC"),
        S=Field(data=jnp.ones(shape_3d) * 35.0, name="S", dims=(), units="PSU"),
        eta=Field(data=jnp.zeros(shape_2d), name="eta", dims=(), units="m"),
        H_bathy=Field(data=jnp.ones(shape_2d) * 4000.0, name="H_bathy", dims=(), units="m"),
        land_mask=Field(data=jnp.ones(shape_2d), name="land_mask", dims=(), units=""),
    )


# ---- Round-trip tests ----

class TestRoundTrip:
    """state -> control -> state round-trip recovers original."""

    def test_shallow_water_cubed_sphere(self):
        state = _make_sw_state((6, 4, 4))
        spec = build_control_spec(state)
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        for name in ("h", "u", "v"):
            orig = getattr(state, name).data
            rec = getattr(recovered, name).data
            assert jnp.allclose(orig, rec, atol=1e-6), f"Round-trip failed for {name}"

    def test_shallow_water_latlon(self):
        state = _make_sw_state((16, 32))
        spec = build_control_spec(state)
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        assert jnp.allclose(state.h.data, recovered.h.data, atol=1e-6)

    def test_shallow_water_voronoi(self):
        state = _make_sw_state((642,))
        spec = build_control_spec(state)
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        assert jnp.allclose(state.u.data, recovered.u.data, atol=1e-6)

    def test_hydrostatic(self):
        state = _make_hydrostatic_state((6, 4, 4), nlev=5)
        spec = build_control_spec(state)
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        for name in ("u", "v", "T", "p_s"):
            orig = getattr(state, name).data
            rec = getattr(recovered, name).data
            assert jnp.allclose(orig, rec, atol=1e-6), f"Round-trip failed for {name}"

    def test_ocean(self):
        state = _make_ocean_state((6, 4, 4), nlev=3)
        spec = build_control_spec(state)
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        for name in ("u", "v", "T", "S", "eta"):
            orig = getattr(state, name).data
            rec = getattr(recovered, name).data
            assert jnp.allclose(orig, rec, atol=1e-6), f"Round-trip failed for {name}"

    def test_static_fields_preserved(self):
        """Static fields (phis, h_s, H_bathy, land_mask) must be preserved."""
        state = _make_hydrostatic_state((6, 4, 4))
        spec = build_control_spec(state)
        x = state_to_control(state, spec)
        # Modify control vector
        x_mod = x + 1.0
        recovered = control_to_state(x_mod, spec, state)
        # phis should be unchanged
        assert jnp.allclose(state.phis.data, recovered.phis.data)


# ---- Spec correctness ----

class TestSpec:
    def test_total_size(self):
        state = _make_sw_state((6, 4, 4))
        spec = build_control_spec(state)
        expected = 3 * 6 * 4 * 4  # h, u, v (not h_s)
        assert spec.total_size == expected

    def test_excludes_static(self):
        state = _make_hydrostatic_state((6, 4, 4), nlev=5)
        spec = build_control_spec(state)
        field_names = [e.field_name for e in spec.entries]
        assert "phis" not in field_names

    def test_custom_fields(self):
        state = _make_hydrostatic_state((6, 4, 4), nlev=5)
        spec = build_control_spec(state, fields=("T", "p_s"))
        field_names = [e.field_name for e in spec.entries]
        assert field_names == ["T", "p_s"]

    def test_ocean_excludes_bathy_mask(self):
        state = _make_ocean_state((6, 4, 4))
        spec = build_control_spec(state)
        field_names = [e.field_name for e in spec.entries]
        assert "H_bathy" not in field_names
        assert "land_mask" not in field_names


# ---- Transforms ----

class TestTransforms:
    def test_log_transform_round_trip(self):
        state = _make_hydrostatic_state((6, 4, 4))
        spec = build_control_spec(state, fields=("p_s",), transforms={"p_s": "log"})
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        assert jnp.allclose(state.p_s.data, recovered.p_s.data, rtol=1e-5)

    def test_softplus_transform_round_trip(self):
        state = _make_hydrostatic_state((6, 4, 4))
        # Use T as a field that should be positive
        spec = build_control_spec(state, fields=("T",), transforms={"T": "softplus"})
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        assert jnp.allclose(state.T.data, recovered.T.data, rtol=1e-4)


# ---- Differentiability ----

class TestDifferentiability:
    def test_grad_through_round_trip(self):
        """jax.grad through state_to_control(control_to_state(x)) should work."""
        state = _make_sw_state((4, 4))
        spec = build_control_spec(state)
        x0 = state_to_control(state, spec)

        def f(x):
            s = control_to_state(x, spec, state)
            return jnp.sum(s.h.data ** 2) + jnp.sum(s.u.data)

        grad = jax.grad(f)(x0)
        assert grad.shape == x0.shape
        assert jnp.all(jnp.isfinite(grad))

    def test_identity_jacobian(self):
        """Round-trip Jacobian should be identity."""
        state = _make_sw_state((2, 2))
        spec = build_control_spec(state)
        x0 = state_to_control(state, spec)

        def round_trip(x):
            return state_to_control(control_to_state(x, spec, state), spec)

        J = jax.jacobian(round_trip)(x0)
        assert jnp.allclose(J, jnp.eye(x0.shape[0]), atol=1e-5)


# ---- Control to increment ----

class TestControlToIncrement:
    def test_zero_increment(self):
        state = _make_sw_state((4, 4))
        spec = build_control_spec(state)
        dx = jnp.zeros(spec.total_size)
        inc = control_to_increment(dx, spec, state)
        assert jnp.allclose(inc.h.data, 0.0)
        assert jnp.allclose(inc.u.data, 0.0)

    def test_nonzero_increment(self):
        state = _make_sw_state((4, 4))
        spec = build_control_spec(state)
        dx = jnp.ones(spec.total_size) * 2.0
        inc = control_to_increment(dx, spec, state)
        assert jnp.allclose(inc.h.data, 2.0)


# ---- Tracers ----

class TestTracers:
    def test_hydrostatic_with_tracers(self):
        shape_2d = (6, 4, 4)
        nlev = 5
        shape_3d = shape_2d + (nlev,)
        state = HydrostaticState(
            u=Field(data=jnp.ones(shape_3d), name="u", dims=(), units="m/s"),
            v=Field(data=jnp.ones(shape_3d), name="v", dims=(), units="m/s"),
            T=Field(data=jnp.ones(shape_3d) * 280.0, name="T", dims=(), units="K"),
            p_s=Field(data=jnp.ones(shape_2d) * 1e5, name="p_s", dims=(), units="Pa"),
            phis=Field(data=jnp.zeros(shape_2d), name="phis", dims=(), units="m2/s2"),
            tracers={
                "q_v": Field(data=jnp.ones(shape_3d) * 0.01, name="q_v", dims=(), units="kg/kg"),
                "q_c": Field(data=jnp.ones(shape_3d) * 0.001, name="q_c", dims=(), units="kg/kg"),
            },
        )
        spec = build_control_spec(state)
        x = state_to_control(state, spec)
        recovered = control_to_state(x, spec, state)
        assert jnp.allclose(recovered.tracers["q_v"].data, 0.01, atol=1e-6)
        assert jnp.allclose(recovered.tracers["q_c"].data, 0.001, atol=1e-6)


@pytest.mark.parametrize("transform", ["identity", "log", "softplus"])
def test_wet_masks_keep_dry_values_and_gradients_clean(transform):
    """Dry entries keep the template value and get a zero, finite gradient even where the control overflows
    exp(); a mask over the leading axis covers all levels; the increment is zero there."""
    from collections import namedtuple

    State = namedtuple("State", ("q",))
    template = State(jnp.full((2, 3), 7.0, jnp.float32))
    spec = build_control_spec(template, transforms={"q": transform}, wet_masks={"q": jnp.array([1.0, 0.0])})
    x = jnp.concatenate([jnp.zeros(3), jnp.full(3, 200.0)]).astype(jnp.float32)
    out = control_to_state(x, spec, template).q
    assert jnp.all(out[1] == 7.0) and jnp.all(out[0] != 7.0)
    g = jax.grad(lambda x: jnp.sum(control_to_state(x, spec, template).q))(x)
    assert jnp.all(g[:3] > 0.0) and jnp.all(g[3:] == 0.0)
    assert jnp.all(control_to_increment(x + 1.0, spec, template).q == jnp.array([[1.0] * 3, [0.0] * 3]))
    with pytest.raises(ValueError, match="not in the control"):
        build_control_spec(template, wet_masks={"T": jnp.ones(2)})
    with pytest.raises(ValueError, match="leading axes"):
        build_control_spec(template, wet_masks={"q": jnp.ones(3)})


def test_parameters_join_the_state_control():
    """State augmentation on a decay model x' = -k x: the parameter is stepped with the state, its log
    transform keeps it positive, and dJ/d ln k is the analytic -x0 k T exp(-k T)."""
    from collections import namedtuple

    State, Config = namedtuple("State", ("x",)), namedtuple("Config", ("k",))

    class Decay:
        config = Config(k=5.0)

        def step(self, state, dt):
            return State(state.x * jnp.exp(-self.config.k * dt))

    model, state = Decay(), State(jnp.array([2.0]))
    aug = augment_state(state, {"k": 0.3})
    spec = build_control_spec(aug, fields=("x", "params"), transforms={"params.k": "log"})
    assert [e.field_name for e in spec.entries] == ["x", "params.k"]

    def end(control):
        s = control_to_state(control, spec, aug)
        joint = ParamModel(model, fields=("k",))
        return jax.lax.scan(lambda c, _: (joint.step(c, 0.5), None), s, None, length=4)[0]

    control = state_to_control(aug, spec)
    out, params = split_state(end(control))
    assert type(out) is State and jnp.allclose(out.x, 2.0 * jnp.exp(-0.6)) and jnp.allclose(params["k"], 0.3)
    g = jax.grad(lambda c: end(c).x[0])(control)
    assert jnp.allclose(g, jnp.array([jnp.exp(-0.6), -2.0 * 0.6 * jnp.exp(-0.6)]), rtol=1e-5)
    assert model.config.k == 5.0
    with pytest.raises(ValueError, match="not among"):       # only named fields may come from the state
        ParamModel(model).step(aug, 0.5)


def test_the_periodic_u_column_is_one_control():
    """A lat-lon C-grid state stores the periodic u face twice; the step overwrites the second copy."""
    from collections import namedtuple

    State = namedtuple("State", ("u", "u_mask"))
    state = State(jnp.zeros((2, 4)), jnp.ones((2, 4)))
    spec = build_control_spec(state, fields=("u",))
    x = jnp.arange(8.0)
    u = control_to_state(x, spec, state).u
    assert u.tolist() == [[0.0, 1.0, 2.0, 0.0], [4.0, 5.0, 6.0, 4.0]]
    assert (control_to_increment(x, spec, state).u == u).all()

    def total(control, spec):
        return jnp.sum(control_to_state(control, spec, state).u)

    assert jax.grad(total)(x, spec).tolist() == [2.0, 1.0, 1.0, 0.0, 2.0, 1.0, 1.0, 0.0]
    # An overflow in the unused copy does not reach the gradient.
    log = build_control_spec(state, fields=("u",), transforms={"u": "log"})
    assert jax.grad(total)(jnp.zeros(8).at[3].set(1e3), log).tolist() == [2.0, 1.0, 1.0, 0.0, 2.0, 1.0, 1.0, 0.0]

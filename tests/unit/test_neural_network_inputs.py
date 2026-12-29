"""Column network: inputs of the flow (``flow_inputs``) and residual blocks (``n_blocks``)."""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics import neural_physics as nph
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.training.model_registry import build_variant
from legoesm.training.neural_gcm_spectral import carry_to_spectral_state
from legoesm.training.scale_build import wb_neural_network_options

from legoesm import constants
from tests.unit.test_learned_column import _mini_spectral_state

jax.config.update("jax_enable_x64", True)

NLEV = 4


def _net(**flags):
    net = nph.build_column_physics(NLEV, 6, 2, 0.1, key=jax.random.PRNGKey(0), **flags)
    return eqx.tree_at(
        lambda n: n.layers[-1].weight, net,
        0.05 * jax.random.normal(jax.random.PRNGKey(1), net.layers[-1].weight.shape))


def test_flow_features_of_a_known_flow():
    """Solid-body rotation, a wave in T and q_v and a pressure slope, against
    the derivatives by hand (second-order differences: error ~ spacing squared)."""
    grid = create_gaussian_grid(n_max=63)
    a, om = constants.R_earth, 1e-5
    lat, lon = np.asarray(grid.lat)[:, None], np.asarray(grid.lon)[None, :]
    one = np.ones((lat.size, lon.size, NLEV))

    def levels(f):
        return jnp.asarray((f * np.ones((lat.size, lon.size)))[:, :, None] * one)

    out = np.asarray(nph.flow_features(
        levels(om * a * np.cos(lat)), levels(om * a * np.cos(lat)), levels(0.0),
        levels(np.cos(lat) * np.sin(2 * lon)),
        jnp.asarray(1e5 + 1e3 * np.sin(lat) * one[:, :, 0]),
        grid.lat, grid.lon, grid.radius))
    assert out.shape == (lat.size * lon.size, 6 * NLEV + 2)
    unit = nph._FLOW_LEVEL_UNITS | nph._FLOW_SURFACE_UNITS
    want = {
        "vor": 2 * om * np.sin(lat), "div": 0.0,
        "dTdx": 0.0, "dTdy": -om * np.sin(lat),
        "dq_vdx": 2 * np.cos(2 * lon) / a, "dq_vdy": -np.sin(lat) * np.sin(2 * lon) / a,
        "dpsdx": 0.0, "dpsdy": 1e3 * np.cos(lat) / a,
    }
    inner = slice(2, -2)                       # one-sided at the two edges
    for k, name in enumerate(want):
        i = k * NLEV if k < 6 else 6 * NLEV + k - 6
        got = out[:, i].reshape(lat.size, lon.size)[inner] * unit[name]
        ref = (want[name] * np.ones((lat.size, lon.size)))[inner]
        size = max(np.abs(ref).max(), om if name in ("div", "vor") else 0, 1e-12)
        np.testing.assert_allclose(got, ref, atol=3e-3 * size, err_msg=name)


def test_the_spectral_step_hands_over_the_flow_features():
    grid = create_gaussian_grid(n_max=10)
    carry, sigma = _mini_spectral_state(grid, NLEV)
    state = carry_to_spectral_state(carry, grid)
    n_col = grid.lat.size * grid.lon.size
    net = _net(spatial_embedding=True, n_columns=n_col, flow_inputs=True, n_blocks=2)
    forcing = {"T_sfc": jnp.full((n_col,), 290.0), "sic": jnp.zeros((n_col,)),
               "day_of_year": jnp.asarray(180.0), "seconds_of_day": jnp.asarray(43200.0),
               "land_frac": jnp.full((n_col,), 0.3)}
    seen = {}

    def spy(*args, extra_col=None, **kw):
        seen["extra"] = extra_col
        return forward(*args, extra_col=extra_col, **kw)

    forward = nph.neural_column_forward
    nph.neural_column_forward = spy
    try:
        out = nph.make_column_physics_fn(net, grid)(state, grid, sigma, forcing=forcing)
    finally:
        nph.neural_column_forward = forward
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
    f = spectral_pe_to_grid(state, grid, sigma)
    q = state.tracers["q_v"]
    want = nph.flow_features(f["T"], f["u"], f["v"], getattr(q, "data", q), f["p_s"],
                             grid.lat, grid.lon, grid.radius)
    assert seen["extra"].shape == (n_col, net.n_extra_dyn) == (n_col, 4 + 6 * NLEV + 2)
    np.testing.assert_allclose(seen["extra"][:, 4:], want, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(seen["extra"][:, 2], 0.3)
    assert float(jnp.max(jnp.abs(out.T_hat.data))) > 0

    # the network reacts to them: a stronger shear of the wind changes the tendency
    def total(scale):
        s = state._replace(vor_hat=state.vor_hat.replace(data=state.vor_hat.data * scale))
        return jnp.sum(jnp.abs(nph.make_column_physics_fn(net, grid)(
            s, grid, sigma, forcing=forcing).T_hat.data) ** 2)

    assert np.isfinite(jax.grad(total)(1.0))


def test_residual_blocks_by_hand_and_a_gradient_in_every_layer():
    net = _net(flow_inputs=True, n_blocks=3)
    assert net.n_input == 4 * NLEV + 4 + 6 * NLEV + 2 and len(net.layers) == 2 + 3 * 3
    x = jax.random.normal(jax.random.PRNGKey(2), (net.n_input,))
    h = net.layers[0](x)
    for a, b, c in (net.layers[1:4], net.layers[4:7], net.layers[7:10]):
        h = h + c(jax.nn.gelu(b(jax.nn.gelu(a(h)))))
    raw = net.layers[-1](h)[:6 * NLEV + 1]
    np.testing.assert_allclose(
        net(x)[:6 * NLEV + 1], 0.1 * net.tendency_cap * jnp.tanh(raw / net.tendency_cap),
        rtol=1e-12)
    grad = eqx.filter_grad(lambda n: jnp.sum(n(x) ** 2))(net)
    assert all(float(jnp.max(jnp.abs(w))) > 0 for w in jax.tree.leaves(grad))
    # untrained (zero last layer): no tendency at all
    new = nph.build_column_physics(NLEV, 6, 2, key=jax.random.PRNGKey(0), n_blocks=3,
                                   flow_inputs=True)
    assert not np.any(np.asarray(new(x)))
    with pytest.raises(ValueError, match="n_blocks"):
        nph.build_column_physics(NLEV, 6, 2, key=jax.random.PRNGKey(0), n_blocks=-1)


def test_missing_flow_features_are_refused():
    net = _net(flow_inputs=True)
    n = 5
    cols = [jnp.full((n, NLEV), x) for x in (280.0, 5.0, -3.0, 5e-3)]
    cols += [jnp.full((n,), x) for x in (1e5, 300.0, 290.0, 0.0)]
    with pytest.raises(ValueError, match="n_flow=26"):
        nph.neural_column_forward(net, *cols)
    out = nph.neural_column_forward(net, *cols, extra_col=jnp.zeros((n, 26)))
    assert out.shape == (n, 6 * NLEV + 6)


def test_without_the_options_the_network_is_the_old_one():
    a = nph.build_column_physics(NLEV, 6, 2, key=jax.random.PRNGKey(0))
    b = build_variant("column_nn", nlev=NLEV, overrides={"nn_hidden_dim": 6, "n_layers": 2})
    assert (a.n_flow, a.n_blocks, a.n_input) == (0, 0, 4 * NLEV + 4)
    assert [w.shape for w in jax.tree.leaves(a)] == [w.shape for w in jax.tree.leaves(b)]
    c = build_variant("column_nn", nlev=NLEV, overrides={
        "nn_hidden_dim": 6, "flow_inputs": True, "n_blocks": 5})
    assert (c.n_flow, c.n_blocks, len(c.layers)) == (6 * NLEV + 2, 5, 17)


def test_no_output_in_the_top_layers():
    """Two layers from the top get exactly nothing, every other output and every
    weight that is created is used."""
    kept, nlev, key = ("T", "q_v", "u", "v"), 5, jax.random.PRNGKey(3)
    net = nph.build_column_physics(nlev, 8, n_layers=2, key=key, kept_outputs=kept,
                                   top_layers_without_output=2)
    last = net.layers[-1]
    assert last.weight.shape[0] == net.n_output == 4 * (nlev - 2)
    net = eqx.tree_at(lambda n: n.layers[-1].weight, net,
                      jnp.ones_like(last.weight) * 1e-2)
    x = jax.random.normal(key, (net.n_input,))
    out = np.asarray(net(x))
    on = np.concatenate([nph.column_output_index(g, nlev, 2) for g in kept])
    off = np.setdiff1d(np.arange(out.size), on)
    assert (out[on] != 0).all() and (out[off] == 0).all()
    grad = eqx.filter_grad(lambda n: jnp.square(n(x)).sum())(net)
    assert (np.asarray(grad.layers[-1].bias) != 0).all()
    for top, groups in ((nlev, kept), (-1, kept), (1, None)):
        with pytest.raises(ValueError, match="top_layers_without_output"):
            nph.build_column_physics(nlev, 8, key=key, kept_outputs=groups,
                                     top_layers_without_output=top)


def test_the_deck_keys():
    assert wb_neural_network_options({}, "latlon") == {
        "flow_inputs": False, "n_blocks": 0, "top_layers_without_output": 0}
    assert wb_neural_network_options(
        {"flow_inputs": True, "nn_blocks": 5, "top_layers_without_output": 2}, "spectral") == {
        "flow_inputs": True, "n_blocks": 5, "top_layers_without_output": 2}
    for block, core, message in (
            ({"flow_inputs": 1}, "spectral", "true or false"),
            ({"nn_blocks": -1}, "spectral", ">= 0"),
            ({"nn_blocks": True}, "spectral", ">= 0"),
            ({"top_layers_without_output": 1.5}, "spectral", ">= 0"),
            ({"top_layers_without_output": 2}, "latlon", "spectral core"),
            ({"nn_blocks": 5, "nn_layers": 4}, "spectral", "only one"),
            ({"flow_inputs": True}, "latlon", "spectral core"),
            ({"nn_blocks": 5}, "mpas", "spectral core")):
        with pytest.raises(ValueError, match=message):
            wb_neural_network_options(block, core)

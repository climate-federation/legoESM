"""The emulator's final step closes air, vapour, energy and momentum to round-off."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.grids.fv3_native_gridstruct import FV3_GRAV, FV3_OMEGA, FV3_RADIUS_M, FV3_RDGAS
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.neural_conservation import conserve_native_totals, native_totals

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs x64")
KM = 6
W = 1e-8    # kg/kg
S = 10800.0  # s, the length of the step


@pytest.fixture(scope="module")
def case():
    grid = create_gaussian_grid(10)
    area = np.asarray(grid.grid_area, dtype=np.float64)
    rng = np.random.default_rng(0)
    bk = np.linspace(0.0, 1.0, KM + 1) ** 1.5
    ak = np.linspace(2000.0, 0.0, KM + 1)
    phis = FV3_GRAV * rng.uniform(0.0, 2000.0, area.shape)
    shape = area.shape + (KM,)
    ps = rng.uniform(8.0e4, 1.02e5, area.shape)
    t = np.linspace(210.0, 290.0, KM) + rng.normal(0.0, 5.0, shape)
    pe = ak + bk * ps[..., None]
    state = dict(ps=ps, t=t, u=rng.normal(0.0, 20.0, shape), v=rng.normal(0.0, 20.0, shape),
                 w=rng.normal(0.0, 0.1, shape), q=rng.uniform(1e-6, 1e-2, shape),
                 delz=-FV3_RDGAS * t / FV3_GRAV * np.diff(np.log(pe), axis=-1))
    noise = dict(ps=100.0, t=1.0, u=1.0, v=1.0, w=0.05, q=1e-4, delz=5.0)
    pred = {k: v + noise[k] * (0.3 + rng.normal(size=v.shape)) for k, v in state.items()}
    geometry = tuple(jnp.asarray(x, jnp.float64) for x in (phis, ak, bk, area, grid.lat))
    return state, pred, geometry


def _drift(state, start, geometry, turned=None):
    """Relative errors; ``turned`` = what the mountains gave since the start (one step)."""
    now = native_totals(state, *geometry)
    if turned is None:
        turned = S * (start["torque"] + now["torque"]) / 2
    return {k: abs(float((now[k] - turned * (k == "momentum")) / start[k]) - 1)
            for k in ("air", "vapour", "energy", "momentum")}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_totals_close_to_round_off_and_only_with_the_step(case, dtype):
    state, pred, geometry = case
    target = native_totals(state, *geometry)
    pred = {k: v.astype(dtype) for k, v in pred.items()}
    before = _drift(pred, target, geometry)
    assert min(before.values()) > 1e-6                       # the planted drift is seen
    out = conserve_native_totals(pred, target, *geometry, q_width=W, seconds=S)
    assert max(_drift(out, target, geometry).values()) < 1e-14
    dry = lambda s: (lambda n: float(n["air"] - n["vapour"]))(native_totals(s, *geometry))  # noqa: E731
    assert abs(dry(out) / dry(state) - 1) < 1e-14
    for k in ("v", "w", "delz"):
        assert np.array_equal(out[k], pred[k])
    assert np.ptp(np.asarray(out["t"]) - pred["t"]) < 1e-10
    turn = (np.asarray(out["u"]) - pred["u"]) / np.cos(np.asarray(geometry[4]))[:, None, None]
    assert np.ptp(turn) < 1e-10 < 1e-3 < abs(turn.mean())          # a solid-body rotation


@pytest.mark.parametrize("skipped", ["ps", "q", "u", "t"])
def test_each_correction_is_needed(case, skipped):
    state, pred, geometry = case
    target = native_totals(state, *geometry)
    out = {**conserve_native_totals(pred, target, *geometry, q_width=W, seconds=S), skipped: pred[skipped]}
    assert max(_drift(out, target, geometry).values()) > 1e-7


def test_a_state_that_conserves_is_left_alone(case):
    state, _, geometry = case
    out = conserve_native_totals(state, native_totals(state, *geometry), *geometry, q_width=W, seconds=0.0)
    for k, v in state.items():
        np.testing.assert_allclose(out[k], v, rtol=1e-13, atol=0.0)


def test_energy_of_columns_over_terrain_by_hand(case):
    """Layer by layer from the ground up, written out in Python floats."""
    state, _, (phis, ak, bk, area, lat) = case
    cv = 1004.6 - FV3_RDGAS  # const-ok: FV3's cp, written out as the hand check
    ak, bk, phis = (np.asarray(x) for x in (ak, bk, phis))
    for i, j in ((0, 0), (3, 7), (9, 2)):
        one = {k: v[i:i + 1, j:j + 1] for k, v in state.items()}
        got = native_totals(one, phis[i:i + 1, j:j + 1], ak, bk, np.full((1, 1), 2.0), lat[i:i + 1])
        c = {k: v[0, 0] for k, v in one.items()}
        phi, energy, air, vapour, momentum = phis[i, j], 0.0, 0.0, 0.0, 0.0
        arm = FV3_RADIUS_M * float(np.cos(lat[i]))
        for k in reversed(range(KM)):
            mass = 2.0 * (ak[k + 1] - ak[k] + (bk[k + 1] - bk[k]) * c["ps"]) / FV3_GRAV
            top = phi + FV3_GRAV * -c["delz"][k]
            speed2 = c["u"][k] ** 2 + c["v"][k] ** 2 + c["w"][k] ** 2
            energy += mass * (cv * c["t"][k] + (phi + top) / 2 + speed2 / 2)
            air, vapour, phi = air + mass, vapour + mass * c["q"][k], top
            momentum += mass * arm * (c["u"][k] + FV3_OMEGA * arm)
        energy += 2.0 * ak[0] * phi / FV3_GRAV
        np.testing.assert_allclose([got[k] for k in ("air", "vapour", "energy", "momentum")],
                                   [air, vapour, energy, momentum], rtol=1e-13)


def test_the_torque_of_a_mountain_by_hand(case):
    """High pressure on the mountain's eastern slope pushes the air to the east."""
    state, _, (_, ak, bk, area, lat) = case
    lon = 2.0 * np.pi * np.arange(area.shape[1]) / area.shape[1]
    c2 = np.cos(np.asarray(lat))[:, None] ** 2
    east = {**state, "ps": 9.5e4 + 800.0 * c2 * np.sin(lon)}
    got = native_totals(east, FV3_GRAV * 1500.0 * c2 * np.cos(lon), ak, bk, area, lat)["torque"]
    np.testing.assert_allclose(got, 1500.0 * 800.0 * 4.0 / 15.0 * float(area.sum()), rtol=1e-12)


def test_an_entirely_negative_humidity_still_closes(case):
    """Far below -W the softplus itself is zero everywhere."""
    state, pred, geometry = case
    bad = {k: jnp.asarray(v) for k, v in {**pred, "q": pred["q"] * 0.0 - 1e-3}.items()}
    for scale in (1.0, 0.0):
        target = native_totals({**state, "q": scale * state["q"]}, *geometry)
        out = conserve_native_totals(bad, target, *geometry, q_width=W, seconds=S)
        assert np.isfinite(out["q"]).all() and float(out["q"].min()) >= 0.0
        now = native_totals(out, *geometry)
        assert float(now["vapour"]) == pytest.approx(float(target["vapour"]), rel=1e-14, abs=0.0)
        grads = jax.grad(lambda p, t=target: jnp.sum(conserve_native_totals(
            p, t, *geometry, q_width=W, seconds=S)["q"] ** 2))(bad)
        assert all(np.isfinite(g).all() for g in grads.values())


def test_negative_humidity_becomes_positive_and_the_vapour_still_closes(case):
    state, pred, geometry = case
    target = native_totals(state, *geometry)
    bad = {**pred, "q": pred["q"] - 3e-3}
    assert (bad["q"] < 0).mean() > 0.1
    out = conserve_native_totals(bad, target, *geometry, q_width=W, seconds=S)
    assert float(out["q"].min()) >= 0.0
    assert max(_drift(out, target, geometry).values()) < 1e-14


def test_a_dry_atmosphere_stays_dry_with_finite_gradients(case):
    state, pred, geometry = case
    dry = {k: jnp.asarray(v) for k, v in {**state, "q": 0.0 * state["q"]}.items()}
    target = native_totals(dry, *geometry)
    guess = {k: jnp.asarray(v) for k, v in {**pred, "q": pred["q"] - state["q"]}.items()}
    step = lambda p: conserve_native_totals(p, target, *geometry, q_width=W, seconds=S)  # noqa: E731
    out = step(guess)
    assert float(jnp.abs(out["q"]).max()) == 0.0
    assert abs(float(native_totals(out, *geometry)["energy"] / target["energy"]) - 1) < 1e-14
    grads = jax.grad(lambda p: sum(jnp.sum(x) for x in step(p).values()))(guess)
    assert all(np.isfinite(g).all() for g in grads.values())


def test_single_precision_geometry_and_chained_steps_stay_closed(case):
    state, pred, geometry = case
    g32 = tuple(np.asarray(x, dtype=np.float32) for x in geometry)
    start = native_totals(state, *g32)
    s, turned, rng = state, 0.0, np.random.default_rng(1)
    for _ in range(20):
        target = native_totals(s, *g32)
        s = {k: np.asarray(v, np.float32) + (pred[k] - state[k]).astype(np.float32)
             * rng.uniform(-0.1, 0.1) for k, v in s.items()}
        s = conserve_native_totals(s, target, *g32, q_width=W, seconds=S)
        turned += S * (target["torque"] + native_totals(s, *g32)["torque"]) / 2
    assert max(_drift(s, start, g32, turned).values()) < 1e-13
    rounded = {k: np.asarray(v, np.float32) for k, v in s.items()}
    assert max(_drift(rounded, start, g32, turned).values()) > 1e-12     # why the state stays fp64


def test_compiled_closure_at_the_production_shape():
    mu, weight = np.polynomial.legendre.leggauss(384)
    area = np.repeat(weight[:, None], 768, 1) * FV3_RADIUS_M ** 2 * 2 * np.pi / 768
    km, rng = 64, np.random.default_rng(2)
    bk, ak = np.linspace(0.0, 1.0, km + 1) ** 1.5, np.linspace(200.0, 0.0, km + 1)
    phis = np.maximum(rng.normal(0.0, 1.0e4, area.shape), 0.0)
    shape = area.shape + (km,)
    f32 = lambda lo, hi, s=shape: rng.uniform(lo, hi, s).astype(np.float32)  # noqa: E731
    make = lambda: dict(ps=f32(6e4, 1.02e5, area.shape), t=f32(200, 300), u=f32(-50, 50),  # noqa: E731
                        v=f32(-50, 50), w=f32(-1, 1), q=f32(0, 1e-2), delz=f32(-900, -20))
    geometry = tuple(jnp.asarray(x) for x in (phis, ak, bk, area, np.arcsin(mu)))
    target = jax.jit(native_totals)(make(), *geometry)
    out = jax.jit(lambda p: conserve_native_totals(p, target, *geometry, q_width=W, seconds=S))(make())
    assert max(_drift(out, target, geometry).values()) < 1e-14


def test_jit_parity_and_gradients(case):
    state, pred, geometry = case
    target = native_totals(state, *geometry)
    step = lambda p: conserve_native_totals(p, target, *geometry, q_width=W, seconds=S)  # noqa: E731
    pred = {k: jnp.asarray(v) for k, v in pred.items()}
    eager, compiled = step(pred), jax.jit(step)(pred)
    for k in eager:
        # one rotation for all of u: its round-off shows where u is small
        np.testing.assert_allclose(compiled[k], eager[k], rtol=1e-12, atol=1e-11 * (k == "u"))
    scale = dict(ps=1e5, t=250.0, u=20.0, v=20.0, w=1.0, q=1e-2, delz=1e3)
    unit = {k: v / scale[k] for k, v in pred.items()}

    def loss(x):
        out = step({k: v * scale[k] for k, v in x.items()})
        return sum(jnp.mean((out[k] / scale[k]) ** 2) for k in out)
    check_grads(loss, (unit,), order=2, modes=("rev",), rtol=1e-4)
    grads = jax.grad(loss)(unit)
    assert all(np.isfinite(g).all() and np.abs(g).max() > 0 for g in grads.values())

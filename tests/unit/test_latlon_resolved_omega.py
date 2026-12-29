"""The lat-lon schemes that read the resolved vertical wind read the core's own Dp/Dt (#3366)."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonHydrostaticState, CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel)
from legoesm.atmosphere.physics import _shared
from legoesm.atmosphere.physics.convection import integration as CI
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.vertical import create_sigma_coordinate, make_hybrid_levels

NLEV, U = 10, 20.0
AXIS = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)


def _flow(n, coord):
    """A wind that is the same on all levels, D = div(v) = 2 U AXIS.x / a, over a wave of
    surface pressure: every column of air stretches alike, Dp/Dt = -(p - p_lid) D
    (p_lid: the constant pressure of the top; 0 on sigma levels, whose top moves)."""
    grid = create_latlon_grid(n, 2 * n, dtype=jnp.float64)
    levels = make_hybrid_levels(NLEV) if coord == "hybrid" else create_sigma_coordinate(NLEV)
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    d = lon[1] - lon[0]

    def place(la, lo):
        la, lo = np.meshgrid(la, lo, indexing="ij")
        x = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
        east = np.stack([-np.sin(lo), np.cos(lo), 0 * lo], -1)
        return x, U * ((x @ AXIS)[..., None] * x - AXIS), east

    x, wind, east = place(lat, np.append(lon - d / 2, lon[-1] + d / 2))
    u = (wind * east).sum(-1)
    x, wind, east = place(np.linspace(-np.pi / 2, np.pi / 2, n + 1), lon)
    v = (wind * np.cross(x, east)).sum(-1)
    v[[0, -1]] = 0.0
    x = place(lat, lon)[0]
    p_s = 1.0e5 * (1.0 + 0.03 * x[..., 0] - 0.02 * x[..., 1])
    column = lambda f: jnp.asarray(np.repeat(f[..., None], NLEV, -1))  # noqa: E731
    state = CGridLatLonHydrostaticState(
        u=column(u), v=column(v), T=jnp.full((n, 2 * n, NLEV), 280.0),
        p_s=jnp.asarray(p_s), phis=jnp.zeros((n, 2 * n)))
    p = np.asarray(levels.pressure_at_full(state.p_s))
    lid = np.asarray(levels.pressure_at_half(0.0 * state.p_s))[..., :1]
    exact = -(p - lid) * (2.0 * U / constants.R_earth * (x @ AXIS))[..., None]
    model = CGridLatLonPrimitiveEquationModel(
        grid, levels, CGridLatLonPrimitiveEquationConfig(fix_mass=False))
    return model, state, exact, np.asarray(grid.area)[..., None]


@pytest.mark.parametrize("coord", ["sigma", "hybrid"])
def test_a_flow_with_a_known_pressure_velocity(coord):
    """The same relative error on every level, the top and the lowest one included."""
    error = []
    for n in (24, 48):
        model, state, exact, area = _flow(n, coord)
        got = np.asarray(model.host_pressure_velocity(state, 300.0))
        rms = lambda f: np.sqrt((f**2 * area).sum((0, 1)) / area.sum())  # noqa: E731, B023
        error.append(rms(got - exact) / rms(exact))
    assert error[0].max() < 0.01 and (error[0] > 3.0 * error[1]).all(), error


@pytest.mark.parametrize("coord", ["sigma", "hybrid"])
def test_gradient(coord):
    model, state, _, _ = _flow(8, coord)

    def loss(u, p_s):
        return jnp.sum(model.host_pressure_velocity(state._replace(u=u, p_s=p_s), 300.0) ** 2)

    g_u, g_p = jax.grad(loss, (0, 1))(state.u, state.p_s)
    assert np.isfinite(g_u).all() and np.isfinite(g_p).all()
    rng = np.random.default_rng(3)
    d_u, d_p = rng.standard_normal(g_u.shape), 10.0 * rng.standard_normal(g_p.shape)
    h = 1e-3
    slope = (loss(state.u + h * d_u, state.p_s + h * d_p)
             - loss(state.u - h * d_u, state.p_s - h * d_p)) / (2 * h)
    np.testing.assert_allclose(jnp.vdot(g_u, d_u) + jnp.vdot(g_p, d_p), slope, rtol=1e-6)
    assert slope != 0.0


WRF = dict(convection="tiedtke", turbulence="mynn25", microphysics="thompson")
two_devices = pytest.mark.skipif(
    jax.device_count() < 2, reason="needs XLA_FLAGS=--xla_force_host_platform_device_count=2")


@pytest.mark.parametrize("schemes, coord, lane, precision", [
    (WRF, "sigma", "segments", "fp64"), (WRF, "hybrid", "segments", "fp64"),
    (dict(convection="kain_fritsch"), "sigma", "steps", "fp64"),
    (dict(convection="kain_fritsch"), "hybrid", "segments", "fp32"),
    (dict(convection="kuo"), "hybrid", "segments", "fp64"),
    pytest.param(dict(convection="kuo"), "sigma", "bands", "fp64", marks=two_devices)])
def test_the_schemes_read_the_core_s_own(schemes, coord, lane, precision, tmp_path, monkeypatch):
    """What each reads is the core's field, value by value, taken at the pressure that enters
    the physics, and for convection, the first to run, at the temperature; none is diagnosed
    from the cell-centre winds."""
    def refuse(*args, **kw):
        raise AssertionError("pressure velocity diagnosed from cell-centre winds")

    seen, native = [], []
    convert, core = _shared.diagnose_grid_w_from_omega, CGridLatLonPrimitiveEquationModel.host_pressure_velocity

    def record(convection, *fields):
        jax.debug.callback(lambda *x: seen.append((convection, *(np.ravel(f) for f in x))), *fields)

    def spy(omega, T, p_full, *args):  # Tiedtke takes omega itself
        record(schemes is not WRF, omega, p_full, T)
        return convert(omega, T, p_full, *args)

    def spy_core(self, state, *args, **kw):
        omega = core(self, state, *args, **kw)
        jax.debug.callback(lambda *x: native.append([np.ravel(f) for f in x]),
                           omega, self.sigma_coord.pressure_at_full(state.p_s), state.T)
        return omega

    monkeypatch.setattr(CI, "diagnose_omega_columns_hydrostatic", refuse)
    monkeypatch.setattr(CGridLatLonPrimitiveEquationModel, "host_pressure_velocity", spy_core)
    monkeypatch.setattr(_shared, "diagnose_grid_w_from_omega", spy)
    driver = ModelDriver(ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=NLEV, vertical_coord=coord),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="latlon_cgrid", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=901.0 / 86400.0, dataset="analytical", distributed=False,
        n_devices=2 if lane == "bands" else 1, enable_latlon_spmd=lane == "bands",
        radiation="gray", gravity_wave_drag="none", cloud_scheme="none", precision=precision,
        **{"turbulence": "louis", "microphysics": "kessler", **schemes}), output_dir=str(tmp_path))
    driver.setup()
    if schemes is WRF:
        tiedtke = driver.physics.convection_fn

        def spy_tiedtke(T, q_v, p_full, *args, omega, **kw):
            record(True, omega, p_full, T)
            return tiedtke(T, q_v, p_full, *args, omega=omega, **kw)

        driver.physics.convection_fn = spy_tiedtke
    assert driver.run(compiled=lane != "steps") == "COMPLETED"
    jax.effects_barrier()
    readers = 3 if schemes is WRF else 1  # once each per step
    assert native and len(seen) == readers * len(native), (len(seen), len(native))
    assert all(0.0 < np.abs(own[0]).max() < 10.0 for own in native)
    rtol = 1e-6 if precision == "fp32" else 1e-14
    for convection, omega, p, T in seen:
        assert any(np.array_equal(omega, own[0]) and np.allclose(p, own[1], rtol=rtol, atol=0.0)
                   and (not convection or np.array_equal(T, own[2])) for own in native)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(driver.state))

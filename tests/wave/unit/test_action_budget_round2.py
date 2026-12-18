"""Synthetic fp64 regressions for PR 2690 round 2 (not oracle skill).

The optional WAVE_BUDGET_PATH records raw measurements even on a failed
baseline assertion. Run baseline and candidate with identical inputs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.coupler.grid_remap import make_latlon_remapper
from legoesm.coupler.wave_coupling import wave_remap_grid, wave_to_remap
from legoesm.driver.coupled_esm_driver import CoupledESMDriver
from legoesm.wave.config import WaveGSEConfig, WaveTimeConfig
from legoesm.wave.grid import prepare_env, wave_cell_area
from legoesm.wave.indices import stokes_drift
from legoesm.wave.physics.flux import first_order_flux, quickest_flux, theta_flux
from legoesm.wave.physics.integrator import model_advance
from legoesm.wave.physics.tendencies import y_tendency
from tests.wave.unit.test_wave_coupling import _RegularGrid, _global_wave_config


def _case():
    cfg = _global_wave_config(lon_step=45., lat_step=45.)
    cfg = cfg._replace(
        time=WaveTimeConfig(dt_global_s=1, dt_x_s=0, dt_y_s=1,
                            dt_th_s=0, dt_k_s=0, dt_stot_s=0, dt_gse_s=0),
        gse=WaveGSEConfig(enabled=False))
    depth = jnp.full((1, 8, 4), 50., dtype=jnp.float64)
    env = prepare_env(cfg, depth)
    # Distinct signed directional contributions avoid a cancelling isotropic
    # polar leak; all spectra are positive initially.
    s = jnp.arange(1, 513, dtype=jnp.float64).reshape(1, 8, 4, 4, 4) / 512
    return cfg, depth, env, s


def _integrals(s, env):
    weight = wave_cell_area(env)*env.quadrature_df*env.dth
    return dict(variance_m4=float(jnp.sum(s*weight)),
                action_m4_s=float(jnp.sum(s*weight/(2*jnp.pi*env.freq))))


def _record(name, before, after):
    row = dict(before=before, after=after)
    print('WAVE_BUDGET ' + json.dumps({name: row}), flush=True)
    if path := os.environ.get('WAVE_BUDGET_PATH'):
        p = Path(path)
        data = json.loads(p.read_text()) if p.exists() else {}
        data[name] = row
        p.write_text(json.dumps(data, indent=2) + '\n')


def _assert_closed(before, after):
    for key in before:
        np.testing.assert_allclose(after[key], before[key], rtol=64*np.finfo(float).eps, atol=0)


def _first_order(N, Cg, land_mask, **kwargs):
    # This kernel does not take dt/spacing: adapt its existing API only.
    return first_order_flux(N, Cg, land_mask, target_dim=kwargs['target_dim'],
                            mode=kwargs.get('mode'))


@pytest.mark.parametrize('flux', [quickest_flux, theta_flux, _first_order])
@pytest.mark.parametrize('with_land', [False, True])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_polar_action_closes_for_every_flux(flux, with_land, sign):
    cfg, depth, env, s = _case()
    env = env._replace(group_velocity=sign*env.group_velocity)
    mask = jnp.ones(depth.shape, dtype=bool) if with_land or flux is _first_order else None
    t = y_tendency(s, 1., env, cfg.physics, land_mask=mask, flux_fn=flux)
    before, after = _integrals(s, env), _integrals(s+t, env)
    _record(f'polar_{flux.__name__}_{with_land}_{sign}', before, after)
    # Row-wise changes ensure closing the budget has not disabled transport.
    assert float(jnp.max(jnp.abs(t))) > 0
    _assert_closed(before, after)


def test_polar_real_split_integrator_closes_action():
    cfg, depth, env, s = _case()
    out = model_advance(s, jnp.zeros_like(s), depth[..., None, None], env, cfg,
                        jnp.ones(depth.shape, dtype=bool), jnp.zeros_like(s))
    before, after = _integrals(s, env), _integrals(out, env)
    _record('polar_integrator', before, after)
    _assert_closed(before, after)


def _projection_case():
    cfg, depth, env, s = _case()
    cfg = cfg._replace(time=cfg.time._replace(dt_y_s=0, dt_stot_s=1))
    wet = jnp.ones(depth.shape, dtype=bool).at[:, 0, 0].set(False)
    fixed = jnp.zeros(depth.shape, dtype=bool).at[:, -1, -1].set(True)
    boundary = jnp.where(fixed[..., None, None], 3., 0.)*jnp.ones_like(s)
    # One entire cell is net-negative, but every frequency pool is positive.
    raw = s.at[:, 2, 1].set(-.2).at[:, 0, 0].set(1.e4)
    active = wet & ~fixed
    expected = jnp.where(active[..., None, None], raw, boundary)

    def advance(value, audit=False):
        return model_advance(s, jnp.zeros_like(s), depth[..., None, None], env, cfg,
                             wet, boundary, boundary_mask=fixed,
                             stot_advance=lambda *args, **kwargs: value, audit_clipping=audit)
    return advance, raw, expected, env, active, fixed, boundary


def test_projection_conserves_each_frequency_and_excludes_boundaries():
    advance, raw, expected, env, active, fixed, boundary = _projection_case()
    out, potential = advance(raw, True)
    before, after = _integrals(expected, env), _integrals(out, env)
    _record('projection', before, after)
    assert float(potential[0]) > 0  # potential naive creation, not actual creation
    _assert_closed(before, after)
    w = wave_cell_area(env)*env.dth
    np.testing.assert_allclose(jnp.sum(out*w, axis=(1, 2, 3)),
                               jnp.sum(expected*w, axis=(1, 2, 3)),
                               rtol=64*np.finfo(float).eps, atol=0)
    np.testing.assert_array_equal(out[:, -1, -1], boundary[:, -1, -1])
    np.testing.assert_array_equal(out[:, 0, 0], 0.)
    assert bool(jnp.all(out >= 0))
    # Both mode branches must implement the same correction.
    np.testing.assert_array_equal(out, advance(raw))
    np.testing.assert_allclose(jax.jit(advance)(raw), out, rtol=1e-14, atol=1e-15)


def test_projection_gradient_through_borrow_is_finite_and_nonzero():
    advance, raw, _, _, _, _, _ = _projection_case()
    def loss(scale):
        value = raw.at[:, 2, 1].set(-.2*scale)
        return jnp.sum(advance(value)**2)
    g = jax.grad(loss)(jnp.asarray(1.))
    assert bool(jnp.isfinite(g)) and abs(float(g)) > 1.e-6
    check_grads(loss, (jnp.asarray(1.),), order=1, modes=['fwd', 'rev'], atol=1e-5, rtol=1e-5)


def test_projection_net_negative_pool_retains_signed_budget():
    advance, raw, _, env, active, _, boundary = _projection_case()
    raw = raw.at[..., 0].set(-.2)
    out = advance(raw)
    expected = jnp.where(active[..., None, None], raw, boundary)
    _assert_closed(_integrals(expected, env), _integrals(out, env))
    np.testing.assert_array_equal(out[..., 0], expected[..., 0])


def test_stage_stokes_uses_wet_normalised_coastal_remap():
    cfg, depth, env, s = _case()
    wave_grid = wave_remap_grid(cfg)
    ocean = _RegularGrid(lon=wave_grid.lon[::2], lat_v=wave_grid.lat_v[::2], n_lat=2, n_lon=4)
    remap = SimpleNamespace(o2a=make_latlon_remapper(wave_grid, ocean))
    wet = jnp.zeros(depth.shape, dtype=bool).at[:, ::2, :2].set(True)
    s = jnp.zeros_like(s).at[..., 0, :].set(wet[..., None]*.01)
    state = SimpleNamespace(spectra=s, mask=wet, depth=depth)
    stub = SimpleNamespace(_wave_state=state, _wave_env=env, _wave_ocean_remap=remap)
    magnitude = stokes_drift(s, env, depth)['stokes_magnitude'][0]
    reference = float(magnitude[0, 0])
    assert reference > 0
    CoupledESMDriver._stage_wave_stokes(stub)
    expected = np.zeros((2, 4))
    expected[1, :] = reference  # descending wave latitude -> ascending ocean
    np.testing.assert_allclose(stub._wave_stokes, expected, rtol=1e-13, atol=1e-15)
    # Identity remapping still masks inactive cells, and is finite at zero coverage.
    stub._wave_ocean_remap = SimpleNamespace(o2a=None)
    CoupledESMDriver._stage_wave_stokes(stub)
    np.testing.assert_allclose(stub._wave_stokes, wave_to_remap(magnitude), rtol=1e-13)


def test_polar_closure_does_not_change_regional_faces():
    cfg, depth, _, s = _case()
    cfg = cfg._replace(grid=cfg.grid._replace(lat_deg=(30., 20., 10., 0.)))
    env = prepare_env(cfg, depth)
    # Independent reference: raw QUICKest on the regional geometry stays open.
    spacing = env.dlat*env.y_metric*env.cos_lat
    speed = env.group_velocity*env.cos_theta*env.cos_lat
    minus, plus = quickest_flux(s, speed, spacing, target_dim=2, dt=1.)
    np.testing.assert_allclose(y_tendency(s, 1., env, cfg.physics),
                               (minus-plus)/spacing, rtol=1e-14, atol=1e-15)


def test_action_budget_figure_rejects_mismatched_fixtures(tmp_path):
    from scripts.plot.plot_wave_action_budget import plot_budget
    rows = {key: {'before': {'action_m4_s': 10.}, 'after': {'action_m4_s': 11.}}
            for key in ('polar_integrator', 'projection')}
    corrected = {key: {'before': {'action_m4_s': 10.}, 'after': {'action_m4_s': 10.}}
                 for key in rows}
    plot_budget(rows, corrected, tmp_path/'budget.png')
    assert (tmp_path/'budget.png').stat().st_size > 1000
    corrected['projection']['before']['action_m4_s'] = 20.
    with pytest.raises(ValueError, match='different initial action'):
        plot_budget(rows, corrected, tmp_path/'invalid.png')


def test_real_shoreline_sink_is_not_borrowed_back():
    from legoesm.wave.physics.tendencies import x_tendency
    cfg, depth, env, s = _case()
    cfg = cfg._replace(time=cfg.time._replace(dt_x_s=1, dt_y_s=0))
    wet = jnp.ones(depth.shape, dtype=bool).at[:, 2, :].set(False)
    depth = jnp.where(wet, depth, 0.)
    # Incident sea-cell velocities survive at dry faces through the existing
    # WW3 fallback; dry-cell fields themselves are sanitised by the integrator.
    env = env._replace(group_velocity=jnp.where(wet[..., None, None], env.group_velocity, 0),
                       wavenum=jnp.where(wet[..., None, None], env.wavenum, 0))
    s = jnp.where(wet[..., None, None], s, 0)
    raw = jnp.where(wet[..., None, None],
                    s+x_tendency(s, 1., env, cfg.physics, land_mask=wet), 0)
    out = model_advance(s, jnp.zeros_like(s), depth[..., None, None], env, cfg,
                        wet, jnp.zeros_like(s))
    initial, expected, actual = _integrals(s, env), _integrals(raw, env), _integrals(out, env)
    assert expected['action_m4_s'] < initial['action_m4_s']
    _assert_closed(expected, actual)


def test_stokes_remap_gradient_excludes_dry_cells():
    cfg, depth, env, s = _case()
    wave_grid = wave_remap_grid(cfg)
    ocean = _RegularGrid(lon=wave_grid.lon[::2], lat_v=wave_grid.lat_v[::2], n_lat=2, n_lon=4)
    remap = SimpleNamespace(o2a=make_latlon_remapper(wave_grid, ocean))
    wet = jnp.zeros(depth.shape, dtype=bool).at[:, ::2, :].set(True)
    s = jnp.zeros_like(s).at[..., 0, :].set(.01)
    # Nonzero dry spectra prove exclusion rather than multiplying a zero.
    def loss(value):
        stub = SimpleNamespace(_wave_state=SimpleNamespace(
            spectra=value, mask=wet, depth=depth), _wave_env=env, _wave_ocean_remap=remap)
        CoupledESMDriver._stage_wave_stokes(stub)
        return jnp.sum(stub._wave_stokes)
    gradient = jax.jit(jax.grad(loss))(s)
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(jnp.max(jnp.abs(jnp.where(wet[..., None, None], gradient, 0)))) > 0
    np.testing.assert_array_equal(jnp.where(wet[..., None, None], 0, gradient), 0)


def test_projection_signed_pool_is_continuous_through_zero():
    from legoesm.wave.physics.integrator import _conserve_spectral_positivity
    _, depth, env, s = _case()
    wet = jnp.ones(depth.shape, dtype=bool)
    # Same spatial area, opposite directions: total crosses zero as a single
    # positive bin changes. Raw-field fallback below zero would jump by O(1).
    base = jnp.zeros_like(s).at[0, 0, 0, 0, :].set(-1.)
    def project(delta):
        return _conserve_spectral_positivity(
            base.at[0, 0, 0, 1, :].set(1.+delta), env, wet)
    for delta in (-1.e-6, 0., 1.e-6):
        out = project(delta)
        assert float(jnp.max(jnp.abs(out))) < 2.e-6
        raw = base.at[0, 0, 0, 1, :].set(1.+delta)
        w = wave_cell_area(env)*env.quadrature_df*env.dth
        # Absolute roundoff bound uses total variation, since net action is 0.
        residual = jnp.sum((out-raw)*w)
        assert abs(float(residual)) <= 64*np.finfo(float).eps*float(jnp.sum(jnp.abs(raw)*w))


def test_polar_face_values_are_zero_without_changing_internal_fluxes():
    from legoesm.wave.physics.flux import close_polar_faces
    _, _, env, s = _case()
    minus, plus = close_polar_faces(s, 2*s, env.lat, env.dlat)
    np.testing.assert_array_equal(minus[:, :, 0], 0)
    np.testing.assert_array_equal(plus[:, :, -1], 0)
    np.testing.assert_array_equal(minus[:, :, 1:], s[:, :, 1:])
    np.testing.assert_array_equal(plus[:, :, :-1], 2*s[:, :, :-1])


def test_local_negative_is_repaid_by_its_own_cell():
    from legoesm.wave.physics.integrator import _conserve_spectral_positivity
    _, depth, env, s = _case()
    wet = jnp.ones(depth.shape, dtype=bool)
    raw = s.at[0, 2, 1, 0].set(-.01)
    out = _conserve_spectral_positivity(raw, env, wet)
    elsewhere = jnp.ones(depth.shape, dtype=bool).at[0, 2, 1].set(False)
    np.testing.assert_array_equal(out[elsewhere], raw[elsewhere])
    assert float(jnp.min(out)) >= 0
    _assert_closed(_integrals(raw, env), _integrals(out, env))
    # A cell that is negative in every direction has to borrow from others.
    raw = s.at[0, 2, 1].set(-.01)
    out = _conserve_spectral_positivity(raw, env, wet)
    assert float(jnp.min(out)) >= 0
    assert float(jnp.max(jnp.abs(out-raw)[elsewhere])) > 0
    _assert_closed(_integrals(raw, env), _integrals(out, env))


def test_negative_column_has_finite_diagnostics_and_gradients():
    from legoesm.wave.indices import wave_parameters
    _, depth, env, s = _case()
    raw = s.at[0, 2, 1].set(-.01)
    for diagnose in (lambda x: wave_parameters(x, env), lambda x: stokes_drift(x, env, depth)):
        fields = diagnose(raw)
        assert all(bool(jnp.all(jnp.isfinite(f))) for f in fields.values())
        grad = jax.grad(lambda x: sum(jnp.sum(f) for f in diagnose(x).values()))(raw)
        assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(wave_parameters(raw, env)['swh'][0, 2, 1]) == 0


@pytest.mark.parametrize('row', [[100., -2.e-19], [-100., 2.e-19], [1.e-20, -1.e-21], [3., -1.]])
def test_borrow_fp32_derivatives_stay_finite(row):
    from legoesm.wave.physics.integrator import _signed_borrow
    q = jnp.asarray([row], dtype=jnp.float32)
    w = jnp.ones_like(q)
    out, tangent = jax.jvp(lambda x: _signed_borrow(x, w), (q,), (jnp.ones_like(q),))
    grad = jax.grad(lambda x: jnp.sum(_signed_borrow(x, w)**2))(q)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in (out, tangent, grad))
    np.testing.assert_allclose(jnp.sum(out), jnp.sum(q), rtol=4*np.finfo(np.float32).eps)
    if row == [3., -1.]:
        # The total is conserved, so its derivative is the sum of the tangents.
        # The other rows round onto a clip edge, where JAX splits derivatives.
        np.testing.assert_allclose(jnp.sum(tangent), 2., rtol=1e-5)


@pytest.mark.parametrize('sign', [1, -1])
def test_borrow_leaves_one_signed_pools_bitwise_unchanged(sign):
    from legoesm.wave.physics.integrator import _signed_borrow
    rng = np.random.default_rng(0)
    q = jnp.asarray(sign*rng.random((400, 24)), dtype=jnp.float32)
    w = jnp.asarray(1 + rng.random((400, 24)), dtype=jnp.float32)
    np.testing.assert_array_equal(jax.jit(_signed_borrow)(q, w), q)

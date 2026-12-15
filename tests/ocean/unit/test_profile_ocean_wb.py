"""Controls for the profiling instrument; no ocean integration needed."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("profile_wb", Path(__file__).resolve().parents[3] / "scripts/bench/profile_ocean_wb.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_compare_detects_nonzero_gradient_error():
    result = M.compare_values(np.array([2., -4.]), np.array([3., -4.]))
    assert result == {"finite": True, "max_abs": 1., "max_rel": .5}
    assert M.compare_values([2.], [2.])["max_abs"] == 0
    assert not M.compare_values([2.], [np.nan])["finite"]


def test_timer_synchronizes_and_preserves_nonzero_result():
    import jax.numpy as jnp
    result, duration = M.timed(lambda: jnp.dot(jnp.array([2., 3.]), jnp.array([4., 5.])))
    assert float(result) == 23
    assert duration > 0


def test_array_equality_control_rejects_changed_output():
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.array([2.]), np.array([2.1]))


@pytest.mark.parametrize('precision,batch', [('fp64',1), ('fp32',1), ('fp64',2)])
def test_profile_analytic_loss_and_fd_gate(tmp_path, monkeypatch, precision, batch):
    import contextlib
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import json

    class Params(eqx.Module):
        raw: jax.Array

    monkeypatch.setenv('OWB_PROFILE_PRECISION', precision)
    monkeypatch.setenv('OWB_PROFILE_BATCH', str(batch))
    monkeypatch.setattr(jax.profiler, 'trace', lambda *a, **k: contextlib.nullcontext())
    with jax.enable_x64(True):
        closed_scale = jnp.array(1., dtype=jnp.float64)
        M.profile_loss(lambda p, x: jnp.sum((p.raw*x*closed_scale)**2),
                       Params(jnp.array([2., 3.])), jnp.array([1., 2.]), tmp_path, {},
                       days=1, date='analytic', names=('a', 'b'), fd_eps=(1e-5,1e-6),
                       fd_agrees=lambda a,b: abs(a-b)<1e-5)
    record = json.loads((tmp_path/'profile.json').read_text())
    expected_dtype = 'float32' if precision == 'fp32' else 'float64'
    assert record['value_and_grad_output_dtypes'] == [expected_dtype, expected_dtype]
    if precision == 'fp32':
        assert record['value_and_grad_hlo_f64_array_mentions'] == 0
    assert record['loss'] == 40
    assert record['gradients'] == [4.,24.]
    assert record['final_cache_sizes'] == ([1,1] if batch == 1 else [0,1])
    if precision == 'fp64' and batch == 1:
        assert all(g['passed'] for g in record['ad_fd_gate'])


def test_fd_control_rejects_planted_wrong_gradient(tmp_path, monkeypatch):
    import contextlib
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import json

    class Params(eqx.Module):
        raw: jax.Array

    original_vg = jax.value_and_grad
    def corrupt_gradient(loss):
        real = original_vg(loss)
        def wrong(p, x):
            value, grad = real(p, x)
            return value, eqx.tree_at(lambda g: g.raw, grad, grad.raw + 1)
        return wrong
    monkeypatch.setenv('OWB_PROFILE_PRECISION', 'fp64')
    monkeypatch.setenv('OWB_PROFILE_BATCH', '1')
    monkeypatch.setattr(jax, 'value_and_grad', corrupt_gradient)
    monkeypatch.setattr(jax.profiler, 'trace', lambda *a, **k: contextlib.nullcontext())
    with jax.enable_x64(True):
        M.profile_loss(lambda p,x: jnp.sum((p.raw*x)**2), Params(jnp.array([2.])),
                       jnp.array([3.]), tmp_path, {}, days=1, date='planted', names=('a',),
                       fd_eps=(1e-5,1e-6), fd_agrees=lambda a,b: abs(a-b)<1e-5)
    record = json.loads((tmp_path/'profile.json').read_text())
    assert record['gradients'] == [37.]
    assert not record['ad_fd_gate_passed']
    assert all(not g['passed'] for g in record['ad_fd_gate'])


def test_timer_accepts_checkpoint_without_array_result():
    assert M.timed(lambda: None)[0] is None


def test_real6_preserves_five_mae_calls_and_gate_repeats(tmp_path, monkeypatch):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import json
    class Params(eqx.Module):
        raw: jax.Array
    calls = []
    def logged(phase, call, **metadata):
        calls.append((phase, metadata))
        return call()
    loss = lambda p, x: jnp.sum((p.raw*x)**2)
    monkeypatch.setenv('OWB_PROFILE_BATCH', '1')
    M.profile_real6(jax.jit(jax.value_and_grad(loss)),
        jax.jit(lambda p,x: {k:loss(p,x) for k in ('T','S','u','v','eta')}),
        Params(jnp.array([2.])), jnp.array([3.]), tmp_path,
        days=6, date='fixture', names=['a'], fields=['T','S','u','v','eta'],
        setup={}, sample_index=7, epoch=30, wall_call=logged, loss=loss)
    record = json.loads((tmp_path/'real6.json').read_text())
    assert record['loss'] == 36
    assert record['gradients'] == [36]
    assert record['gradient_repeat_bitwise_equal']
    assert record['nonzero_finite_gradients']
    assert len([c for c in calls if c[0] == 'profile_actual_mae']) == 10
    assert [c[1]['field'] for c in calls if c[0] == 'profile_actual_mae'] == ['T','S','u','v','eta']*2

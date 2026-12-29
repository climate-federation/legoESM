"""A non-finite tracer stops the MPAS host loop at the step that made it and
the PRE-step state is dumped.  Before this the finite guard looked at winds,
temperature and pressure only: a NaN rain number ran 30 days and was scored.
"""
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.driver.model_driver import ModelDriver
from tests.unit.test_mpas_multilayer_land_port import (
    _build_driver, _patch_land_loaders, FOUR_STEPS_DAYS)


def _fake(tracer):
    f = SimpleNamespace(data=jnp.ones((4, 3)))
    s = SimpleNamespace(u=f, T=f, p_s=f, phis=f,
                        tracers={"q_v": f, "N_r": SimpleNamespace(data=tracer)})
    d = SimpleNamespace(state=s, _voronoi_layout=None, config=SimpleNamespace(),
                        model=SimpleNamespace(mesh=SimpleNamespace(
                            latCell=np.arange(4.0), lonCell=np.arange(4.0) + 10)))
    d._checkpoint_state_finite = ModelDriver._checkpoint_state_finite.__get__(d)
    d._nonfinite_report = ModelDriver._nonfinite_report.__get__(d)
    return d


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_bad_tracer_cell_fails_the_check_and_is_located(bad):
    assert _fake(jnp.ones((4, 3)))._checkpoint_state_finite()
    x = np.ones((4, 3))
    x[2, 1] = bad
    d = _fake(jnp.asarray(x))
    assert not d._checkpoint_state_finite()
    rep = d._nonfinite_report()
    assert "N_r: 1 non-finite, first index (2, 1) lat 2.0000 lon 12.0000" in rep
    assert "q_v" not in rep


def test_a_bad_v_on_a_cell_wind_column_lane_fails_the_check():
    d = _fake(jnp.ones((4, 3)))
    d.state.v = SimpleNamespace(data=jnp.ones((4, 3)))
    assert d._checkpoint_state_finite()
    d.state.v.data = d.state.v.data.at[1, 0].set(jnp.nan)
    assert not d._checkpoint_state_finite()
    assert "v: 1 non-finite, first index (1, 0)" in d._nonfinite_report()
    # a bare array is read like a wrapped one
    d.state.v = jnp.ones((4, 3))
    assert d._checkpoint_state_finite()
    d.state.v = d.state.v.at[1, 0].set(jnp.nan)
    assert not d._checkpoint_state_finite()


def _run_with_nan_on_second_step(monkeypatch, tmp_path):
    _patch_land_loaders(monkeypatch)
    d = _build_driver(str(tmp_path), FOUR_STEPS_DAYS, precision="fp32",
                      use_multilayer=False, microphysics="kessler")
    name = sorted(d.state.tracers)[-1]
    real, calls = d.model.step, []

    def step(state, *a, **k):
        out = real(state, *a, **k)
        calls.append(state)
        if len(calls) == 2:
            f = out.tracers[name]
            out = out._replace(tracers={
                **out.tracers, name: f.replace(data=f.data.at[0, 0].set(jnp.nan))})
        return out

    monkeypatch.setattr(d.model, "step", step)
    return d, calls


def test_run_stops_at_the_bad_step_and_dumps_the_pre_step_state(
        monkeypatch, tmp_path):
    d, calls = _run_with_nan_on_second_step(monkeypatch, tmp_path)
    assert d.run().startswith("BLOWUP")
    assert len(calls) == 2, "the loop must not step past the bad state"
    # after the loop the driver still holds the FAILING state ...
    assert not d._checkpoint_state_finite()
    # ... and the dump is the state that ENTERED the failing step
    out = Path(d._output_dir)
    (dump,) = out.glob("blowup_state_day_*.npz")
    z, pre = np.load(dump), calls[1]
    np.testing.assert_array_equal(z["T"], np.asarray(pre.T.data))
    for name, f in pre.tracers.items():
        key = name if name in z.files else "trc_" + name.removeprefix("trc_")
        np.testing.assert_array_equal(z[key], np.asarray(f.data))
        assert np.isfinite(z[key]).all()
    assert not list(out.glob("checkpoint_day_*"))
    assert not list(out.glob("cmor_accum_day_*"))
    assert "Status: BLOWUP" in (out / "results.txt").read_text()


def test_a_clean_run_is_not_stopped(monkeypatch, tmp_path):
    d, calls = _run_with_nan_on_second_step(monkeypatch, tmp_path)
    calls.extend([None, None])     # the NaN is planted on call 2 only
    assert d.run() == "COMPLETED"
    assert len(calls) == 6

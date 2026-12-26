"""The 2-device lat-band SPMD operator-split lane carries a moist run's
moisture in its C-grid dycore state, like the serial compiled lane: the band
step advects it and loads it into the density temperature.

Two production ``ModelDriver.run`` steps of a Kessler deck on 2 lat bands:
switching the dycore's tracer transport off must leave a different q_v, and
forcing its T_rho dry must move the face winds; the lane agrees with the
serial compiled lane to 1e-11 of each field's max.  Fails with the band
step's moisture wiring (``advect_moisture``) reverted.

Needs ``XLA_FLAGS=--xla_force_host_platform_device_count=2`` (skipped
otherwise) and ``JAX_ENABLE_X64=1``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.driver.config import (
    DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
from legoesm.driver.model_driver import ModelDriver

_DT = 300.0
_N = 2

pytestmark = pytest.mark.skipif(jax.device_count() < 2,
                                reason="needs 2 host devices")


def _cfg(out, spmd: bool):
    return ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=8),
        dycore=DycoreConfig(model_type="hydrostatic",
                            discretization="latlon_cgrid", dt=_DT,
                            fix_mass=True, energy_fixer=False),
        output=OutputConfig(output_dir=str(out), diag_days=0,
                            checkpoint_days=0),
        days=_N * _DT / 86400.0, radiation="none", convection="none",
        microphysics="kessler", turbulence="none", gravity_wave_drag="none",
        precision="fp64", enable_latlon_spmd=spmd, distributed=False,
        n_devices=2 if spmd else 1)


def _run(out, spmd=True):
    jax.clear_caches()
    d = ModelDriver(_cfg(out, spmd), output_dir=str(out))
    d.setup()
    assert d.run(compiled=True) == "COMPLETED"
    st = d.cell_centre_state()
    f = {k: np.asarray(getattr(st, k).data, np.float64)
         for k in ("T", "u", "v", "p_s")}
    f["q_v"] = np.asarray(d.tracers["q_v"], np.float64)
    return d, f


def _moved(a, b, what):
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), what
    diff = float(np.sqrt(np.mean((a - b) ** 2)))
    floor = 64 * np.finfo(np.float64).eps * float(np.max(np.abs(a)))
    assert np.isfinite(diff) and diff > floor, (
        f"{what} (rms change {diff:.3e}, floor {floor:.3e})")


def test_spmd_lane_moisture_is_advected_and_buoyant(tmp_path, monkeypatch,
                                                    request):
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as peg
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pl
    from tests.parallel._spmd_lane_spy import SpmdSpy
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    request.addfinalizer(jax.clear_caches)
    # every lat-band kernel EXECUTION recorded: steps advanced, output
    # sharded over 2 devices, input == the previous execution's output
    spy = SpmdSpy(monkeypatch)

    def lane_ran(what, d):
        spy.check("opsplit", _N, what)
        assert all(b[3].get("advect_moisture") is True for b in spy.builds), (
            what, spy.builds)
        # (spy.check: every execution carried T, u, v, p_s AND q_v,
        # latitude-banded -- the kernels were built advect_moisture=True)
        # the driver's final state IS the last kernel output, bit for bit
        # (dtype, shape, bytes): every native prognostic (C-grid faces; the
        # north-pole v face is not carried and stays 0) and the moisture
        last, st = spy._last, d.state
        assert st.v_f.data.shape[0] == last.v.shape[0] + 1, what
        for k, nat in (("T", st.T.data), ("p_s", st.p_s.data),
                       ("u", st.u_f.data), ("v", st.v_f.data[:-1]),
                       ("q_v", d.tracers["q_v"])):
            a, b = np.asarray(getattr(last, k)), np.asarray(nat)
            assert (a.dtype, a.shape) == (b.dtype, b.shape), (what, k)
            assert a.tobytes() == b.tobytes(), (what, k)
        assert not np.any(np.asarray(st.v_f.data[-1])), what
        spy.reset()

    d, moist = _run(tmp_path / "moist")
    assert d._latlon_moist_in_dycore() and d._moisture_advection_active()
    # the run took the 2-band operator-split lane, with moisture advected
    lane_ran("moist", d)
    assert float(moist["q_v"].max()) > 0.0
    # the serial compiled lane, same deck: agreement to 1e-11 of each
    # field's max (measured 2026-12-14, relative to max|field|: T 5.6e-16,
    # p_s 1.5e-16, q_v 3.0e-14, u 5.5e-13, v 6.8e-13 -- band reduction
    # order; ~15x headroom on the largest)
    _, ser = _run(tmp_path / "serial", spmd=False)
    assert not spy.execs and not spy.builds, "the serial run took SPMD"
    assert sorted(ser) == sorted(moist)
    for k, a in moist.items():
        scale = max(float(np.max(np.abs(ser[k]))), 1e-30)
        assert float(np.max(np.abs(a - ser[k]))) <= 1e-11 * scale, k
    with monkeypatch.context() as mp:
        mp.setattr(pl, "latlon_tracer_tendencies",
                   lambda tracers, *a, **k: {n: jnp.zeros_like(v)
                                             for n, v in tracers.items()})
        d_still, still = _run(tmp_path / "still")
    lane_ran("transport-off control", d_still)
    _moved(moist["q_v"], still["q_v"], "SPMD lane does not advect q_v")
    monkeypatch.setattr(peg, "moist_density_temperature",
                        lambda T, tracers, condensate=None: T)
    d_dry, dry = _run(tmp_path / "dry")
    lane_ran("dry-T_rho control", d_dry)
    for k in ("u", "v"):
        _moved(moist[k], dry[k],
               f"SPMD lane {k} does not see the moisture (T_rho forced dry)")

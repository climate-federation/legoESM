"""Pure parts of scripts/validate/ocean_fidelity/kpp_cvmix_oracle.py: the MOM6 oracle inputs agree with the
port's own, by two independent constructions, and the statistics are area-weighted quantiles."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

_PATH = Path(__file__).resolve().parents[3] / "scripts/validate/ocean_fidelity/kpp_cvmix_oracle.py"


@pytest.fixture(scope="module")
def mod():
    x64, prev = jax.config.jax_enable_x64, get_policy()
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        spec = importlib.util.spec_from_file_location("kpp_cvmix_oracle", _PATH)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        yield m
    finally:
        set_policy(prev)
        jax.config.update("jax_enable_x64", x64)


def test_surface_layer_weights(mod):
    dz = np.array([1.0, 2.0, 30.0, 60.0])
    W = mod.surface_layer_weights(dz, 0.1)
    np.testing.assert_allclose(W.sum(1), 1.0, rtol=1e-14)
    # centre 4 at 63 m: layer 6.3 m = 1 m of cell 1, 2 m of cell 2, 3.3 m of cell 3
    np.testing.assert_allclose(W[3], np.array([1.0, 2.0, 3.3, 0.0]) / 6.3, rtol=1e-14)


def test_oracle_inputs_match_the_port(mod):
    rng = np.random.default_rng(0)
    dz = np.geomspace(1.0, 60.0, 20)
    z = np.cumsum(dz) - 0.5 * dz
    T = 5.0 + 20.0 * np.exp(-z / 200.0) + 0.01 * rng.standard_normal((6, 20))
    S = 35.0 + 0.5 * rng.standard_normal((6, 1)) + 1e-3 * z
    u, v = 0.1 * rng.standard_normal((2, 6, 20))
    db, dv2, n = mod.oracle_inputs(T, S, u, v, dz, mod.CVMIX.epsilon_lmd)
    J = jnp.asarray
    drho, dv2_p = mod.kpp._mom6_surface_layer_deltas(
        J(T), J(S), J(u), J(v), J(np.broadcast_to(dz, T.shape)), J(np.broadcast_to(z, T.shape)), mod.CVMIX,
        mod.wright_eos, mod.G)
    n_p = mod.kpp._mom6_cell_n(J(T), J(S), J(np.broadcast_to(dz, T.shape)), mod.wright_eos, mod.G)
    np.testing.assert_allclose(db, mod.G / mod.RHO0 * np.asarray(drho), rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(dv2, dv2_p, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(n[:, 1:], n_p, rtol=1e-9, atol=2e-15)


def test_stats_weighted_quantile(mod):
    s = mod.stats(np.array([3.0, 1.0, 2.0]), np.array([1.0, 8.0, 1.0]))
    # cumulated weight at the middle of 1, 2, 3: 0.4, 0.85, 0.95
    assert s["median"] == pytest.approx(1 + 0.1 / 0.45) and s["p95"] == pytest.approx(3.0)
    assert s["mean"] == pytest.approx(1.3) and s["n"] == 3


def test_hard_limit_gate(mod):
    h = np.linspace(5.0, 100.0, 2000)
    assert mod.hard_limit_share(h * (1 + 1e-6), h) == 1.0
    with pytest.raises(SystemExit, match="hard-limit"):
        mod.hard_limit_share(np.where(h == h[7], 2 * h, h), h)     # one wrong column is enough


def test_load_day_channel_order(mod, tmp_path):
    from types import SimpleNamespace

    planes = np.arange(4 * 75 + 4, dtype=np.float32)[:, None, None] * np.ones((1, 2, 3), np.float32)
    np.save(tmp_path / "2019-01-15.npy", planes)
    q, fl = mod.load_day(SimpleNamespace(oras5=tmp_path, era5=tmp_path, nlev=46), "2019-01-15")
    assert [q[k][0, 0, 0] for k in "TSuv"] == [0, 75, 150, 225]
    assert q["ice"][0, 0] == 302 and q["mlotst"][0, 0] == 301 and fl["ssr"][0, 0] == 12


def test_columns_with_missing_ice_or_reference_are_left_out(mod):
    q = {k: np.ones((3, 1, 5)) for k in "TSuv"} | {"ice": np.array([[0.0, 0.5, np.nan, 0.0, 0.0]])}
    q_end = {k: np.ones((3, 1, 5)) for k in "TS"}
    q_end["T"][0, 0, 3] = np.nan
    assert mod.ice_free_columns(q, q_end).tolist() == [[True, False, False, False, True]]


def test_time_step_must_divide_the_forcing_interval(mod, tmp_path):
    args = [f"--{k}={tmp_path}" for k in ("driver", "oras5", "era5", "dz-file", "out")]
    with pytest.raises(SystemExit, match="divide"):
        mod.main([*args, "--dt=1000"])

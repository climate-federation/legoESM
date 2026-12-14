"""RCEMIP plane restart loader (``scripts/run/rce_checkpoint.py``) never
deletes condensate (#2812, #2813) and refuses mass-without-number (#2814).

Budget asserted per restart path, x64, on a REAL plane state:
  water   W = sum(rho dz (q_v + q_c + q_r + q_i + q_s + q_g))
  energy  E = sum(rho dz (c_vd T + L_v q_v - L_f q_ice))
with ``T`` recomputed from each state's LIVE EOS (cells are fixed volumes, so
internal energy is ``c_vd T``; the plane microphysics bridge's
``dtheta = L dq/(c_pd Pi)`` is ``dT = L dq/c_vd`` at fixed density).
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts" / "run")):
    if p not in sys.path:
        sys.path.insert(0, p)

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402

RTOL = 1e-12  # VOTED (author/GLM/codex), x64 round-off


def _m():
    import run_rcemip_plane
    return run_rcemip_plane


def _state(n_tracers, nlev=20):
    m = _m()
    hc = m.create_height_coordinate(
        nlev, H=33_000.0, p_sfc=101_480.0,
        theta_ref_fn=lambda z: m._rcemip_theta_profile(z, T_sfc=300.0),
    )
    grid = m.create_plane_grid(nx=4, ny=4, nlev=nlev, dx=4000.0, dy=4000.0)
    state = m._build_rcemip_initial_state(
        grid, hc, theta_noise_amp=0.0, n_tracers=n_tracers)
    return state, hc


def _cloudy(state):
    """Put a few g/kg of every condensate species (and numbers) in the state,
    plus a small advective undershoot, so every slot carries water."""
    tr = state.tracers.data
    nlev = tr.shape[2]
    prof = jnp.exp(-((jnp.arange(nlev) - nlev / 3) / 3.0) ** 2)
    rng = np.random.default_rng(0)
    for k in range(1, min(tr.shape[-1], 6)):
        q = 1e-3 * k * prof * (1 + rng.random(tr.shape[:3]))
        tr = tr.at[..., k].set(q)
    tr = tr.at[0, 0, 0, 1].set(-1e-7)  # signed undershoot is conserved too
    for k in range(6, tr.shape[-1]):
        tr = tr.at[..., k].set(1e6 * prof)
    return state._replace(tracers=state.tracers.replace(data=tr))


def _budget(state, hc):
    m = _m()
    T, _, _, rho = m.live_thermo(state, hc)
    tr = state.tracers.data
    n = tr.shape[-1]
    q_tot = sum(tr[..., k] for k in range(min(n, 6)))
    q_ice = sum((tr[..., k] for k in range(3, min(n, 6))),
                jnp.zeros_like(tr[..., 0]))
    w = rho * hc.dz
    W = float(jnp.sum(w * q_tot))
    E = float(jnp.sum(w * (constants.c_vd * T
                           + constants.L_v * tr[..., 0]
                           - constants.L_f * q_ice)))
    return W, E


def _roundtrip(tmp_path, n_ckpt, n_tmpl, **kw):
    import rce_checkpoint
    src, hc = _state(n_ckpt)
    src = _cloudy(src)
    path = rce_checkpoint.save(tmp_path, 7, 42.0, src)
    tmpl, _ = _state(n_tmpl)
    out, step, t_s = rce_checkpoint.load(path, tmpl, hc=hc, **kw)
    assert (step, t_s) == (7, 42.0)
    return src, out, hc


def _assert_closes(src, out, hc):
    W0, E0 = _budget(src, hc)
    W1, E1 = _budget(out, hc)
    np.testing.assert_allclose(W1, W0, rtol=RTOL)
    np.testing.assert_allclose(E1, E0, rtol=RTOL)


def test_reset_condensate_returns_water_and_heat(tmp_path):
    """#2812: Morrison -> Morrison with --restart-reset-condensate."""
    src, out, hc = _roundtrip(tmp_path, 11, 11, reset_condensate=True)
    tr = np.asarray(out.tracers.data)
    assert np.all(tr[..., 1:] == 0.0)
    assert float(jnp.max(src.theta_prime.data - out.theta_prime.data)) > 1.0
    _assert_closes(src, out, hc)


def test_truncation_returns_ice_to_vapour(tmp_path):
    """#2813: Morrison checkpoint into a 3-slot Kessler/Sundqvist state."""
    src, out, hc = _roundtrip(tmp_path, 11, 3)
    np.testing.assert_array_equal(np.asarray(out.tracers.data[..., 1:3]),
                                  np.asarray(src.tracers.data[..., 1:3]))
    _assert_closes(src, out, hc)


def test_same_layout_is_exact_copy(tmp_path):
    src, out, hc = _roundtrip(tmp_path, 11, 11)
    np.testing.assert_array_equal(np.asarray(out.tracers.data),
                                  np.asarray(src.tracers.data))
    np.testing.assert_array_equal(np.asarray(out.theta_prime.data),
                                  np.asarray(src.theta_prime.data))


def test_single_to_double_moment_without_flag_raises(tmp_path):
    """#2814: Kessler checkpoint resumed under Morrison, no flag."""
    with pytest.raises(ValueError, match="zero number"):
        _roundtrip(tmp_path, 3, 11)


def test_single_to_double_moment_seed_numbers_keeps_mass(tmp_path):
    src, out, hc = _roundtrip(tmp_path, 3, 11, seed_numbers=True)
    _assert_closes(src, out, hc)
    q_r = np.asarray(src.tracers.data[..., 2])
    N_r = np.asarray(out.tracers.data[..., 7])
    assert np.all(N_r[q_r > 0] > 0.0)
    np.testing.assert_allclose(N_r, np.clip(q_r, 0.0, None) / 1.0e-8,
                               rtol=RTOL)


def test_dropping_condensate_without_hc_raises(tmp_path):
    import rce_checkpoint
    src, _ = _state(11)
    path = rce_checkpoint.save(tmp_path, 1, 1.0, _cloudy(src))
    tmpl, _ = _state(3)
    with pytest.raises(ValueError, match="needs hc"):
        rce_checkpoint.load(path, tmpl)


def test_budget_plot_measures_the_fixed_loader():
    sys.path.insert(0, str(REPO / "scripts" / "plot"))
    import plot_rce_checkpoint_budget as plot
    rows = plot.measure(str(REPO / "scripts" / "run" / "rce_checkpoint.py"))
    for _, dW, _, W in rows:
        assert abs(dW) <= RTOL * W


def test_evaporation_below_eos_floor_raises(tmp_path):
    """Cooling a cell to the EOS temperature floor would be clipped silently."""
    import rce_checkpoint
    src, hc = _state(11)
    tr = src.tracers.data.at[0, 0, -1, 3].set(0.5)  # 500 g/kg ice aloft
    src = src._replace(tracers=src.tracers.replace(data=tr))
    path = rce_checkpoint.save(tmp_path, 1, 1.0, src)
    with pytest.raises(ValueError, match="EOS floor"):
        rce_checkpoint.load(path, _state(11)[0], hc=hc, reset_condensate=True)

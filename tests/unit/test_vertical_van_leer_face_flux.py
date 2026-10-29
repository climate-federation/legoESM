"""Face values / face flux split out of ``vertical_advection_hybrid_van_leer``.

The refactor that exposes the limited interface values (for the FCT tracer
transport's high-order vertical flux) must leave the existing tendency
BIT-IDENTICAL.  The reference below is the pre-refactor body verbatim
(commit b5dd7db879), frozen here so the comparison survives the refactor.
"""
from __future__ import annotations

import pathlib

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.grids import vertical as V
from legoesm.grids.vertical import (
    compute_mass_flux_from_cumsum, dp_from_hybrid, make_cam6_l32_levels,
    pressure_from_hybrid, vertical_advection_hybrid_van_leer,
    vertical_advection_hybrid_van_leer_face_flux,
    vertical_advection_hybrid_van_leer_face_values)


def _reference_pre_refactor(field, mass_flux, p_s, coord):
    dp = dp_from_hybrid(coord, p_s)
    dc = jnp.diff(pressure_from_hybrid(coord, p_s, full=True), axis=-1)
    q_pos, q_neg = V._van_leer_face_values(field, dc, dp)
    donor_pos = jnp.concatenate([field[..., :1], field], axis=-1)
    donor_neg = jnp.concatenate([field, field[..., -1:]], axis=-1)
    nlev = field.shape[-1]
    edge = jnp.zeros(nlev + 1, dtype=bool).at[jnp.array([1, nlev - 1])].set(True)
    q_pos = jnp.where(edge, donor_pos, q_pos)
    q_neg = jnp.where(edge, donor_neg, q_neg)
    q_face = jnp.where(mass_flux > 0, q_pos, q_neg)
    inc_top = mass_flux[..., :-1] * (q_face[..., :-1] - field)
    inc_bot = mass_flux[..., 1:] * (q_face[..., 1:] - field)
    return -(inc_bot - inc_top) / jnp.clip(dp, 1e-10, None)


def _coord(dtype):
    coord = make_cam6_l32_levels()
    return coord._replace(**{k: jnp.asarray(getattr(coord, k), dtype)
                             for k in ("A_half", "B_half", "A_full", "B_full", "dA", "dB")})


def _columns(dtype, seed=0, ncol=256):
    """CAM L32 columns: varying p_s, a continuity-built mass flux of both
    signs, and a tracer with sharp layers and noise (limiter active)."""
    rng = np.random.default_rng(seed)
    coord = _coord(dtype)
    nlev = coord.A_full.shape[0]
    p_s = jnp.asarray(1.0e5 + 3.0e3 * rng.standard_normal(ncol), dtype)
    div = jnp.asarray(1.0e-5 * rng.standard_normal((ncol, nlev)), dtype)
    cums = jnp.cumsum(div * dp_from_hybrid(coord, p_s), axis=-1)
    F = compute_mass_flux_from_cumsum(cums, cums[..., -1:], coord).astype(dtype)
    q = rng.random((ncol, nlev)) * (rng.random((ncol, nlev)) > 0.4)
    return coord, p_s, F, jnp.asarray(1.0e-3 * q, dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("jit", [False, True])
def test_tendency_bit_identical_to_pre_refactor(dtype, jit):
    coord, p_s, F, q = _columns(dtype)
    new, ref = vertical_advection_hybrid_van_leer, _reference_pre_refactor
    if jit:     # coord closed over, as the dycore's jitted step does
        new = jax.jit(lambda *a, _f=new: _f(*a, coord))
        ref = jax.jit(lambda *a, _f=ref: _f(*a, coord))
    else:
        new = lambda *a, _f=new: _f(*a, coord)   # noqa: E731
        ref = lambda *a, _f=ref: _f(*a, coord)   # noqa: E731
    a = np.asarray(new(q, F, p_s))
    b = np.asarray(ref(q, F, p_s))
    assert a.dtype == np.dtype(dtype)
    assert np.count_nonzero(b) > 0.5 * b.size
    np.testing.assert_array_equal(a, b)


def test_face_flux_is_mass_flux_times_face_values_and_closes_the_column():
    coord, p_s, F, q = _columns(jnp.float64, seed=1)
    qf = vertical_advection_hybrid_van_leer_face_values(q, F, p_s, coord)
    G = vertical_advection_hybrid_van_leer_face_flux(q, F, p_s, coord)
    assert G.shape == F.shape
    np.testing.assert_array_equal(np.asarray(G), np.asarray(F * qf))
    # Flux divergence + q * d(mdot) reproduces the face-minus-cell tendency.
    dp = dp_from_hybrid(coord, p_s)
    div_form = -(jnp.diff(G, axis=-1) - q * jnp.diff(F, axis=-1)) / dp
    tend = vertical_advection_hybrid_van_leer(q, F, p_s, coord)
    scale = float(jnp.max(jnp.abs(tend)))
    assert float(jnp.max(jnp.abs(div_form - tend))) <= 1e-12 * scale


def test_face_flux_gradients_where_the_limiter_is_active():
    """check_grads (order 1, fwd + rev, fp64) through the limited face flux
    w.r.t. the tracer, the interior mass flux and p_s."""
    # O(1) tracer and interior mass flux bounded away from zero, so the
    # finite-difference step (1e-4) crosses no limiter kink or flux sign change.
    rng = np.random.default_rng(2)
    coord, p_s, _, _ = _columns(jnp.float64, seed=2, ncol=3)
    nlev = coord.A_full.shape[0]
    q = jnp.asarray(1.0 + rng.random((3, nlev)))   # no two equal neighbours
    f_int = rng.choice([-1.0, 1.0], (3, nlev - 1)) * (0.2 + rng.random((3, nlev - 1)))
    z = np.zeros((3, 1))
    F = jnp.asarray(np.concatenate([z, f_int, z], axis=-1))
    # Limiter active: faces where the van-Leer value fell back to the donor
    # cell (an extremum) while the two neighbours differ.
    qf = vertical_advection_hybrid_van_leer_face_values(q, F, p_s, coord)
    above, below = q[:, :-1], q[:, 1:]
    interior = qf[:, 1:-1]
    donor = jnp.where(F[:, 1:-1] > 0, above, below)
    n_first_order = int(jnp.sum((interior == donor) & (above != below)))
    n_limited = int(jnp.sum((interior != donor) & (interior != 0.5 * (above + below))))
    assert n_first_order > 0 and n_limited > 0, (n_first_order, n_limited)

    def f(field, f_int, ps):
        z = jnp.zeros(f_int.shape[:-1] + (1,), f_int.dtype)
        mf = jnp.concatenate([z, f_int, z], axis=-1)
        return vertical_advection_hybrid_van_leer_face_flux(field, mf, ps, coord)

    check_grads(f, (q, F[:, 1:-1], p_s), order=1, modes=("fwd", "rev"))


_CKPT = pathlib.Path("/work/bb1596/b309178/diffESM/amip_runs/jan1979_main1027_detrain/"
                     "checkpoint_day_0005.npz")
_MESH_CACHE = pathlib.Path("/work/bb1596/b309178/diffESM/legoesm_mesh_cache")


@pytest.mark.skipif(not (_CKPT.exists() and _MESH_CACHE.exists()),
                    reason="production AMIP checkpoint / mesh cache not on this machine")
def test_bit_identical_on_production_checkpoint_columns(monkeypatch):
    """All 40962 columns x 10 tracers of a day-5 AMIP checkpoint, with the
    dycore's own vertical mass flux, fp64 and fp32."""
    monkeypatch.setenv("LEGOESM_MESH_CACHE_DIR", str(_MESH_CACHE))
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, mpas_hydrostatic_tendencies)
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    from legoesm.grids.factory import create_grid

    d = np.load(_CKPT, allow_pickle=True)
    mesh = create_grid("mpas", 6, lloyd_iterations=50)
    coord = make_cam6_l32_levels()
    p_s = jnp.asarray(d["p_s"])
    st = HydrostaticState(
        u=Field(jnp.asarray(d["u"]), "u", ("nEdges", "nlev")),
        T=Field(jnp.asarray(d["T"]), "T", ("nCells", "nlev")),
        p_s=Field(p_s, "p_s", ("nCells",)),
        phis=Field(jnp.asarray(d["phis"]), "phis", ("nCells",)))
    cfg = MPASPrimitiveEquationConfig()._replace(vert_advection_scheme="sb")
    _, terms = mpas_hydrostatic_tendencies(st, mesh, coord, cfg, dt=112.5,
                                           return_thermo_terms=True)
    F = terms.sigma_dot * jnp.maximum(p_s, 1.0)[:, None]
    for name in [str(n) for n in d["tracer_names"]]:
        q = jnp.asarray(d[f"trc_{name}"])
        for dt_ in (jnp.float64, jnp.float32):
            args = (q.astype(dt_), F.astype(dt_), p_s.astype(dt_), _coord(dt_))
            a = np.asarray(vertical_advection_hybrid_van_leer(*args))
            assert a.dtype == np.dtype(dt_)
            np.testing.assert_array_equal(
                a, np.asarray(_reference_pre_refactor(*args)), err_msg=name)

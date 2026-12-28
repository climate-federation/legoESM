"""Aerosol functions of the WRF v4.8.0 Thompson scheme (mp_physics=28) vs the RUNNING oracle.

Fixture ``oracle_fixtures/thompson_wrf_aerosol_functions.npz``: arguments and
results of the unmodified ``phys/module_mp_thompson.F`` (tag v4.8.0, commit
06d4240ae989cc3e50af412bb472df3d9048783c) compiled in fp64, written by
``scripts/validate/oracle/thompson/make_aerosol_fixture.py``.

Tolerance as in ``test_thompson_wrf_oracle.py``: relative difference
``|a-b| / max(|a|, |b|) <= 1e-10`` in fp64, without a floor, op by op (eager).
Measured: every sample bit-equal except ``iceKoop`` (2.1e-12, one ulp of an
``exp`` amplified by the steep fit of log10 J), the profiles (2e-16) and
``tnc_wev`` (1e-15).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.physics.microphysics import thompson_wrf_aerosol as A
from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W

jax.config.update("jax_enable_x64", True)

FIXTURE = (Path(__file__).resolve().parents[1]
           / "oracle_fixtures/thompson_wrf_aerosol_functions.npz")
TOL = 1.0e-10
#: function -> (callable, argument names in the fixture)
FUNCS = {
    **{f"eff_aero_{s}": (lambda *a, s=s: A.eff_aero(*a, s), ("D", "Da", "visc", "rhoa", "temp"))
       for s in "rsg"},
    "activ_ncloud": (A.activ_ncloud, ("temp", "w", "nccn")),
    "ice_demott": (A.ice_demott, ("tempc", "qv", "qvs", "qvsi", "rho", "nifa")),
    "ice_koop": (A.ice_koop, ("temp", "qv", "qvs", "naero", "dt")),
    "delta_p": (A.delta_p, ("yy", "y1", "y2", "aa", "bb")),
}


@pytest.fixture(scope="module")
def fx():
    return dict(np.load(FIXTURE))


def _args(fx, name, dtype=np.float64):
    return [jnp.asarray(fx[f"{name}_{a}"], dtype) for a in FUNCS[name][1]]


def _rel(a, b, floor=0.0):
    """Relative difference beyond the absolute ``floor``."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    m = np.maximum(np.abs(a), np.abs(b))
    return np.maximum(np.abs(a - b) - floor, 0.0) / np.where(m > 0, m, 1.0)


@pytest.mark.parametrize("name", FUNCS)
def test_function_matches_oracle(fx, name):
    out = FUNCS[name][0](*_args(fx, name))
    err = _rel(out, fx[f"{name}_out"])
    i = int(np.argmax(err))
    print(f"{name}: max rel diff {err[i]:.2e} of {err.size} samples, "
          f"{np.mean(np.asarray(out) == fx[f'{name}_out']):.0%} bit-equal")
    assert err[i] <= TOL, [float(x[i]) for x in _args(fx, name)]


def test_profiles_match_oracle(fx):
    out = A.wrf_aerosol_profiles(jnp.asarray(fx["profile_hgt"]))
    err = {v: float(_rel(o, fx[f"profile_{v}"]).max())
           for v, o in zip(("nwfa", "nifa", "nwfa2d"), out)}
    print("profiles: max rel diff", err)
    assert max(err.values()) <= TOL, err


def test_drop_evap_table_matches_oracle(fx):
    t = A.drop_evap_number_table()
    err = {"slices": _rel(t[fx["tnc_wev_idx_d"]], fx["tnc_wev_slices"]).max(),
           "samples": _rel(t[tuple(fx["tnc_wev_idx"].T.astype(int))], fx["tnc_wev_val"]).max(),
           "sums": _rel(t.sum(axis=0).sum(axis=1), fx["tnc_wev_sum"]).max()}
    print("tnc_wev: max rel diff", err)
    assert max(err.values()) <= TOL, err


def test_ccn_table_is_wrf_verbatim(fx):
    """The shipped file is WRF's byte for byte, and is read as the scheme reads it."""
    sha = hashlib.sha256(A.CCN_ACTIVATE.read_bytes()).hexdigest()
    assert sha == "f2b8d3916560f9046f89f8ac5f32c5292a1800498fd75301e422f147c82a3dbd"
    t = A.ccn_activation_table()
    assert t.dtype == np.float32
    np.testing.assert_array_equal(t, fx["tnccn_act"])              # as the Fortran read it
    # the WRF commit the fixture was made from: tag v4.8.0
    assert json.loads(str(fx["meta"]))["sha"] == "06d4240ae989cc3e50af412bb472df3d9048783c"


# (function, constant of one branch or bound, changed value)
BRANCHES = [
    ("eff_aero_r", "_ST2_A", 1e30), ("eff_aero_s", "_ST2_A", 1e30), ("eff_aero_g", "_ST2_A", 1e30),
    ("eff_aero_g", "_EFF_MIN", 0.0), ("eff_aero_g", "_EFF_MAX", 2.0),
    ("activ_ncloud", "_NA_IN", 2.0), ("activ_ncloud", "_WW_IN", 0.002),
    ("activ_ncloud", "_TA_TK1", 243.1501), ("activ_ncloud", "_IDX_RA", 4),
    ("activ_ncloud", "_IDX_KA", 3), ("ice_demott", "_DM_NIFA_MIN", 0.0),
    ("ice_koop", "_KOOP_N_MAX", 1e12),
]


@pytest.mark.parametrize("name,const,value", BRANCHES)
def test_oracle_sees_both_sides_of_every_branch(fx, monkeypatch, name, const, value):
    """Changing one branch breaks the agreement on some samples and not on all."""
    monkeypatch.setattr(A, const, value)
    off = _rel(FUNCS[name][0](*_args(fx, name)), fx[f"{name}_out"]) > TOL
    assert 0 < off.sum() < off.size, (const, off.sum())


@pytest.mark.parametrize("const,value", [("_HGT_LOW", 1600.0), ("_HGT_HIGH", 2600.0)])
def test_oracle_sees_the_terrain_branches(fx, monkeypatch, const, value):
    monkeypatch.setattr(A, const, value)
    off = _rel(A.wrf_aerosol_profiles(jnp.asarray(fx["profile_hgt"]))[0], fx["profile_nwfa"]) > TOL
    assert off.any() and not off.all()


# Points the kernel passes on masked levels or that sit on a bound of the hard form
EDGES = {
    "eff_aero_r": ([0., -1., 1e-5, 2.07e-5, 3.75e-5, 9e-3], 0.04e-6, 1.7e-5, 1.0, 270.),
    "eff_aero_s": ([0., -1., 1e-9, 1e-6, 1e-3, 5e-2], 2e-5, 1.7e-5, 1.0, 270.),
    "eff_aero_g": ([0., -1., 1e-9, 1e-6, 1e-3, 5e-2], 0.8e-6, 1.7e-5, 1.0, 270.),
    "activ_ncloud": ([180., 243.15, 268.15, 273., 303., 330.], [-3., 0., 0.01, 1., 100., 300.],
                     [0., 1e7, 1e8, 1e9, 1e10, 1e12]),
    "ice_demott": ([-90., -20., -1e-7, 0., 1e-7, 40.], 1e-3, 1e-3, 1e-3, 1.0,
                   [0., 1e3, 1e6, 1e6, 1e8, 1e11]),
    "ice_koop": ([180., 210., 230., 238., 273., 310.], [1e-10, 1e-4, 2e-4, 0., 1e-2, 1e-1],
                 [1e-6, 5e-5, 2e-4, 3e-4, 4e-3, 4e-2], [0., 1e6, 1e10, 1e8, 1e8, 1e8], 60.),
    "delta_p": ([-50., -35., -30., -25., -10., 0.], -35., -25., 0.2, 1.0),
}


def _roundoff(name, args, eps):
    """What fused arithmetic (jit) may change: ``iceKoop``'s probability ``1 - exp(-x)`` is
    a multiple of eps/2; the expanded cubic of ``delta_p`` cancels terms of size ``a y^3``."""
    a = [np.asarray(x, dtype=np.float64) for x in args]
    if name == "ice_koop":
        return 4 * eps * a[3]
    if name == "delta_p":
        yy, y1, y2, aa, bb = a
        return 8 * eps * np.abs(6 * (aa - bb) / (y2 - y1) ** 3) * np.max(np.abs(a[:3]), axis=0) ** 3
    return 0.0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", FUNCS)
def test_finite_values_and_gradients_jit_vmap_and_dtype(fx, name, dtype):
    """At the fixture's points and at the edges: finite, dtype kept, jit = vmap = eager."""
    f = FUNCS[name][0]
    n = len(EDGES[name][0])
    rtol = TOL if dtype == "float64" else 1e-2
    for args in (_args(fx, name, dtype),
                 [jnp.broadcast_to(jnp.asarray(x, dtype), (n,)) for x in EDGES[name]]):
        out = f(*args)
        assert out.dtype == dtype and np.all(np.isfinite(out))
        assert name == "delta_p" or np.all(np.asarray(out) >= 0.0)
        floor = _roundoff(name, args, np.finfo(dtype).eps)
        for g in (jax.jit(f), jax.vmap(f)):
            assert _rel(g(*args), out, floor).max() <= rtol
        grads = jax.grad(lambda *x: jnp.sum(f(*x)), argnums=tuple(range(len(args))))(*args)
        for arg, g in zip(FUNCS[name][1], grads):
            assert np.all(np.isfinite(g)), arg


def test_scalars_broadcast_and_unknown_species():
    D = jnp.full((2, 3), 1e-3, jnp.float32)
    out = A.eff_aero(D, 0.8e-6, 1.7e-5, 1.0, jnp.full((1, 3), 270.0, jnp.float32), "s")
    assert out.shape == (2, 3) and out.dtype == jnp.float32
    assert A.activ_ncloud(273.0, 1.0, 1.0e8).shape == ()
    prof = A.wrf_aerosol_profiles(jnp.asarray([[0.0, 50.0, 200.0]], jnp.float32))
    assert [p.dtype for p in prof] == [jnp.float32] * 3 and prof[2].shape == (1,)
    with pytest.raises(ValueError, match="species"):
        A.eff_aero(D, 0.8e-6, 1.7e-5, 1.0, 270.0, "i")


def test_gradient_with_respect_to_the_aerosol_numbers():
    """The seeding path: d(droplets)/d(nwfa, w) and d(ice nuclei)/d(nifa, T)."""
    check_grads(lambda ln, lw: jnp.log(A.activ_ncloud(270.0, jnp.exp(lw), jnp.exp(ln))),
                (jnp.log(4.0e8), jnp.log(0.6)), order=2, modes=("rev",))
    check_grads(lambda ln, t: jnp.log(A.ice_demott(t, 0.0, 1.0, 1.0, 1.1, jnp.exp(ln))),
                (jnp.log(3.0e6), -17.0), order=2, modes=("rev",))


def test_delta_p_samples_every_if(fx):
    """Its branches carry no constant to change: count the samples on every side."""
    yy, y1, y2, aa, bb = (fx[f"delta_p_{a}"] for a in FUNCS["delta_p"][1])
    for side in (yy <= y1, yy >= y2, (yy > y1) & (yy < y2) & (aa < bb), aa > bb):
        assert side.any()


# One entry (i, j, k, m) (0-based) of each freezing table at m = 0, 9, 27, 45, 54, read from
# freezeH2O.dat, the table file the compiled WRF v4.8.0 writes; mp_physics=8 reads m = 27 only.
FREEZE_ORACLE = [
    ([(24, 24, 11, 0), (31, 19, 8, 9), (8, 6, 22, 27), (32, 27, 18, 45), (30, 30, 22, 54)],
     [7.116366732612704e-13, 8.777031168223259e-14, 9.677047651503936e-09,
      3.518381357734077e-07, 9.148962345170186e-05]),
    ([(28, 12, 13, 0), (28, 18, 14, 9), (1, 7, 3, 27), (5, 10, 36, 45), (1, 31, 32, 54)],
     [0.00011185773947927712, 0.0017186021791431993, 3.0817268554861407e-09,
      1122.4597466754753, 6691.465625135685]),
    ([(30, 31, 4, 0), (12, 6, 43, 9), (12, 36, 38, 27), (32, 15, 11, 45), (10, 9, 1, 54)],
     [1.9844176929430847e-13, 3.6854675135540365e-05, 4.6493730064288274e-07,
      1.8251006366272758e-06, 4.607424887300147e-14]),
    ([(35, 6, 34, 0), (11, 23, 41, 9), (19, 26, 6, 27), (30, 23, 22, 45), (29, 1, 37, 54)],
     [3694.09753743825, 202.47217319520374, 7.039582321494208e-06,
      8926.492215550721, 1113.384023855019]),
    ([(17, 27, 36, 0), (12, 18, 25, 9), (33, 90, 35, 27), (30, 26, 40, 45), (25, 66, 11, 54)],
     [3.6447200062489665e-05, 9.800722467182627e-10, 0.00592380814029277,
      0.0015923095486506016, 1.5159357889559527e-12]),
    ([(30, 21, 42, 0), (6, 10, 7, 9), (2, 69, 3, 27), (8, 19, 17, 45), (35, 61, 24, 54)],
     [2632603.5070976145, 1.7578782031443895e-07, 4.554777570191992e-09,
      0.272468760488664, 795691.5212095141]),
]


def test_freezing_tables_match_oracle():
    *tab, idx = W.freeze_h2o_all()
    for a, (points, values) in zip(tab, FREEZE_ORACLE, strict=True):
        i, j, k, m = np.array(points).T
        assert _rel(a[i, j, idx[k, m]], values).max() <= TOL


@pytest.mark.parametrize("table", [A.ccn_activation_table, A.drop_evap_number_table,
                                   W.freeze_h2o_coordinate, lambda: W.freeze_h2o_all()[0]])
def test_cached_tables_are_read_only(table):
    """One cached array serves every caller: writing to it must fail."""
    with pytest.raises(ValueError, match="read-only"):
        table()[...] = 0.0


def test_compact_freezing_tables_equal_the_plain_ones():
    """``idx`` and ``x``: bit for bit freeze_h2o(m), and x = k - 3 + log10(Nt_IN(m))."""
    *tab, idx = W.freeze_h2o_all()
    x = W.freeze_h2o_coordinate()
    assert idx.shape == (W.N_TC, W.NTB_IN) and np.all(np.diff(x) > 0)
    k = np.arange(1, W.N_TC + 1)[:, None]
    np.testing.assert_allclose(x[idx], k - 3.0 + np.log10(W.NT_IN), rtol=0, atol=1e-13)
    for m in (1, 14, 28, 55):
        for a, b in zip(tab, W.freeze_h2o(m), strict=True):
            np.testing.assert_array_equal(a[..., idx[:, m - 1]], b)

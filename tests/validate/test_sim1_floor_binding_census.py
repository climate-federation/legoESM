"""Direct test of scripts/validate/fv3_native/sim1_floor_binding_census.py.

The instrument is run on SIM1 columns whose answer is known: with p_fac
above every natural ratio the floor binds in every cell (count == size,
min ratio == p_fac); with p_fac = 0 it binds nowhere and the recovered
ratio equals (p1+pm)/pm from an unfloored call.
"""
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from legoesm.core.fv3_nh_core import sim1_solver  # noqa: E402
from tests.grids.test_fv3_nh_core import (  # noqa: E402
    FV3_KAPPA, FV3_RDGAS, GAMA, _perturbed_inputs)

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "sim1_floor_binding_census",
    _ROOT / "scripts/validate/fv3_native/sim1_floor_binding_census.py")
m = importlib.util.module_from_spec(_SPEC)
sys.modules["sim1_floor_binding_census"] = m
_SPEC.loader.exec_module(m)

DT = 75.0


def _census(p_fac):
    recs = []
    w = m.make_wrapper(sim1_solver, recs, None, 1e-9)
    dm, pm2, pem, w2, dz2, pt2, ws = (jnp.asarray(a) for a in _perturbed_inputs())
    out = w(DT, FV3_RDGAS, GAMA, FV3_KAPPA, dm, pm2, pem, w2, dz2, pt2, ws, p_fac)
    jax.effects_barrier()
    return recs, out, (dm, pm2, pt2)


def test_floor_everywhere_when_p_fac_above_natural_ratio():
    (mn, cnt, n, pf, bad, *_), = _census(0.0)[0]
    assert bad == 0 and cnt == 0 and 0.0 < mn < 50.0
    (mn, cnt, n, pf, bad, *_), = _census(50.0)[0]
    assert cnt == n and pf == 50.0
    np.testing.assert_allclose(mn, 50.0, rtol=1e-12)


def test_ratio_inverts_dz_backout():
    _, (pe, _w, dz), (dm, pm2, pt2) = _census(0.0)
    r = np.asarray(m.floor_ratio(dz, dm, pt2, pm2, FV3_RDGAS, FV3_KAPPA))
    # rebuild dz from the recovered ratio: must reproduce SIM1's dz
    dz_back = -dm * FV3_RDGAS * pt2 * (r * pm2) ** (FV3_KAPPA - 1.0)
    np.testing.assert_allclose(np.asarray(dz_back), np.asarray(dz), rtol=1e-12)


def test_floored_ratio_equals_max_of_p_fac_and_unfloored_ratio():
    # Independent of the dz round trip: SIM1's p1 recurrence never reads the
    # floored dz, so the floored run's p_eff/pm must equal
    # max(p_fac, unfloored ratio) cell by cell, and the census count must be
    # the number of unfloored cells at or below p_fac.
    _, (_pe, _w, dz0), (dm, pm2, pt2) = _census(0.0)
    r0 = np.asarray(m.floor_ratio(dz0, dm, pt2, pm2, FV3_RDGAS, FV3_KAPPA))
    p_fac = float(np.median(r0))
    recs, (_pe, _w, dz1), _ = _census(p_fac)
    r1 = np.asarray(m.floor_ratio(dz1, dm, pt2, pm2, FV3_RDGAS, FV3_KAPPA))
    np.testing.assert_allclose(r1, np.maximum(p_fac, r0), rtol=1e-12)
    (mn, cnt, n, pf, bad, *_), = recs
    assert bad == 0
    assert 0 < cnt < n
    assert cnt == int(np.sum(r0 <= p_fac * (1.0 + 1e-9)))
    np.testing.assert_allclose(mn, p_fac, rtol=1e-12)


def test_work_signs_quadrature_jit_gradient_and_inactive_bits(monkeypatch):
    from legoesm.core.fv3_dynamics import fv3_nh_column_energy
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV

    dm, pm, pem, w, dz, pt, ws = map(jnp.asarray, _perturbed_inputs())
    args = (DT, FV3_RDGAS, GAMA, FV3_KAPPA, dm, pm, pem, w, dz, pt, ws)
    raw = sim1_solver(*args, 0.05)
    records = []
    observed = m.make_wrapper(sim1_solver, records, None, 1e-9)(*args, 0.05)
    jax.effects_barrier()
    for a, b in zip(raw, observed):
        np.testing.assert_array_equal(a, b)
    assert records[0][5] == records[0][6] == 0.0
    # Alternate top-only and bottom-only forcing: both signs are deliberate,
    # rather than depending on random columns to happen to straddle zero.
    forced = jnp.zeros(pm.shape, bool).at[::2, 0].set(True).at[1::2, -1].set(True)

    def limited_solve(solver_args):
        # p_fac is one number per solve and changes thickness only.
        pe_, w_, dz_ = sim1_solver(*solver_args, 0.05)
        return pe_, w_, jnp.where(forced, sim1_solver(*solver_args, 1.027)[2], dz_)

    unlimited = sim1_solver(*args, 0.0)
    limited = limited_solve(args)
    # The projection transfers neither layer mass nor solved momentum.
    # limited_solve is a per-layer floor only if this holds at 1.027 too.
    for a, b, c in zip(limited[:2], unlimited[:2], sim1_solver(*args, 1.027)[:2]):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(c, b)
    dz_u, dz_l = unlimited[2], limited[2]
    work = m.floor_work(dm, pt, dz_l, dz_u, FV3_RDGAS, FV3_KAPPA, pem[:, 0])

    def energy(dz):
        pressure = (-dm * FV3_RDGAS * pt / dz) ** GAMA
        temp = pt * pressure ** FV3_KAPPA
        return fv3_nh_column_energy(
            temp, dm * FV3_GRAV, dz, w, jnp.zeros(dm.shape[0]),
            lambda e: jnp.sum(dm * FV3_GRAV * e, axis=-1),
            cv=FV3_RDGAS * (1-FV3_KAPPA)/FV3_KAPPA, grav=FV3_GRAV
        ) / FV3_GRAV - pem[:, 0] * jnp.sum(dz, axis=-1)

    expected = energy(dz_l) - energy(dz_u)
    # Subtracting full O(1e9) totals loses precision; envelope in energy units.
    atol = 64 * np.finfo(float).eps * float(jnp.max(jnp.abs(energy(dz_u))))
    np.testing.assert_allclose(work, expected, rtol=0, atol=atol)
    assert float(jnp.min(work)) < 0 < float(jnp.max(work))
    assert float(jnp.sum(jnp.abs(work))) > abs(float(jnp.sum(work)))
    records.clear()
    m.make_wrapper(sim1_solver, records, None, 1e-9)(*args, 1.027)
    jax.effects_barrier()
    scalar_work = m.floor_work(dm, pt, sim1_solver(*args, 1.027)[2], dz_u,
                               FV3_RDGAS, FV3_KAPPA, pem[:, 0])
    np.testing.assert_allclose(records[0][5:7],
                               [jnp.sum(scalar_work), jnp.sum(jnp.abs(scalar_work))],
                               rtol=0, atol=atol)
    assert records[0][7] == dm.shape[0]

    def fn(x):
        scaled = (*args[:9], pt*x, ws)
        limited = limited_solve(scaled)[2]
        unlimited = sim1_solver(*scaled, 0.0)[2]
        return jnp.sum(m.floor_work(dm, pt*x, limited, unlimited,
                                   FV3_RDGAS, FV3_KAPPA, pem[:, 0]))

    np.testing.assert_allclose(jax.jit(fn)(1.0), fn(1.0), rtol=0, atol=atol)
    assert np.isfinite(float(jax.grad(fn)(1.0)))
    assert float(jax.grad(fn)(1.0)) != 0.0
    with np.testing.assert_raises(AssertionError):
        np.testing.assert_allclose(-work, expected, rtol=0, atol=atol)
    # Planted mixed-sign callback data: |sum(W)|=4 cannot stand in for
    # sum(|W|)=28. These are nonzero independent expected totals.
    monkeypatch.setattr(m, "floor_work", lambda *a: jnp.asarray([1., -2., 3., -4., 5., -6., 7.]))
    records.clear()
    m.make_wrapper(sim1_solver, records, None, 1e-9)(*args, 1.027)
    jax.effects_barrier()
    np.testing.assert_array_equal(records[0][5:7], [4.0, 28.0])


def test_nonpositive_unlimited_pressure_reaches_nonfinite_path():
    dm, pm, pem, w, dz, pt, ws = map(jnp.asarray, _perturbed_inputs())
    # Extreme imposed motion creates nonpositive unlimited pressure. The
    # enormous forced floor formerly hid it behind a finite thickness.
    records = []
    out = m.make_wrapper(sim1_solver, records, None, 1e-9)(
        DT, FV3_RDGAS, GAMA, FV3_KAPPA, dm, pm, pem, w * 1e8,
        dz, pt, ws, 1e8)
    jax.effects_barrier()
    assert not np.isfinite(np.asarray(out[2])).all()
    assert records[0][4] > 0
    from legoesm.driver.model_driver import ModelDriver
    bundle = {"state": {"delz": out[2], "u": out[1], "v": out[1]*0},
              "press": {"ps": pm[:, 0]}, "q": []}
    _, bad, _ = ModelDriver._fv3_duo_snapshot_fields_and_blowup(None, bundle)
    assert "delz" in bad


def test_census_plot_with_signed_budget_rows(tmp_path):
    import json
    import pytest

    spec = importlib.util.spec_from_file_location(
        "sim1_floor_plot", _ROOT / "scripts/plot/plot_sim1_floor_census.py")
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    data = {"args": {"n": 12, "km": 10, "eta": "analytic", "dt": 60,
                     "p_fac": None, "case": "synthetic plot control"},
            "rows": [{"day": 60/86400, "p_fac_seen": [0.05], "min_ratio": 0.99,
                      "n_floored": 0, "n_cells": 10,
                      "work_by_stage": {"synthetic": {"signed_mean_J_m2": -2.0,
                                                         "absolute_mean_J_m2": 3.0}}}]}
    path, budget, out = (tmp_path / name for name in ("census.json", "budget.jsonl", "plot.png"))
    path.write_text(json.dumps(data))
    budget.write_text(json.dumps(dict(stage="D", sign="loss", on_residual_J_m2=0.0,
                                      off_residual_J_m2=-100.0))+"\n")
    args = [str(path), "--p-fac", "0.05", "--out", str(out), "--budget-jsonl", str(budget)]
    plot.main(args)
    assert out.stat().st_size > 0
    budget.write_text(json.dumps(dict(stage="D", sign="loss", on_residual_J_m2=float("nan"),
                                      off_residual_J_m2=-100.0))+"\n")
    with pytest.raises(ValueError, match="nonfinite"):
        plot.main(args)

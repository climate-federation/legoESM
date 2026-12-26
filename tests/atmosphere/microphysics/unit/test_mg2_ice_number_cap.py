"""MG2's cap of the ice-number process tendency (``cirrus_number_cap: mg2_nimax``).

Oracle = micro_mg2_0.F90:1974-1976 in loop form.  fp64.  RULE 5 trio: hard
limit, stored per-case gaps at the default width (re-measure on purpose:
``MG2_NI_CAP_WRITE_GAPS=1``), gradient at the default.
"""
from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice import mg2_ice_number_cap  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402

from tests.atmosphere.microphysics.unit.test_mg2_snow_accretes_rain import (  # noqa: E402
    _cfg, _col, _columns, _run)

GAPS = Path(__file__).resolve().parents[1] / "oracle_fixtures" / "mg2_ice_number_cap_gaps.npz"
DT = 1800.0
W_DEFAULT = MorrisonConfig._field_defaults["cirrus_rel_width"]


def _fortran(ni, nitend, nimax, dt):
    out = nitend.copy()
    for i in range(ni.size):
        if nitend[i] > 0.0 and ni[i] + nitend[i] * dt > nimax[i]:
            out[i] = max(0.0, (nimax[i] - ni[i]) / dt)
    return out


def _points(n=4000, seed=11):
    r = np.random.default_rng(seed)
    ni = 10.0 ** r.uniform(1.0, 7.0, n)
    nimax = np.where(r.random(n) < 0.3, 0.0, 10.0 ** r.uniform(1.0, 7.0, n))
    tend = 10.0 ** r.uniform(-3.0, 4.0, n) * np.where(r.random(n) < 0.25, -1.0, 1.0)
    tend[:50] = 0.0
    return ni, tend, nimax


# fixed cases across the cap: (nimax - ni) / (tendency dt) = these ratios
RATIOS = np.array([0.0, 0.5, 0.9, 0.99, 1.0, 1.01, 1.1, 2.0, 100.0])


def _cases():
    ni = np.full(RATIOS.size, 1.0e4)
    tend = np.full(RATIOS.size, 2.0)
    return ni, tend, ni + RATIOS * tend * DT


def test_hard_limit_is_mg2():
    ni, tend, nimax = _points()
    capped, sink = mg2_ice_number_cap(jnp.asarray(ni), jnp.asarray(tend), jnp.asarray(nimax), DT, 0.0)
    ref = _fortran(ni, tend, nimax, DT)
    np.testing.assert_allclose(np.asarray(capped), ref, rtol=1e-13, atol=0.0)
    assert (np.abs(ref - tend) > 0).sum() > 500          # the cap binds in the sample


@pytest.mark.parametrize("width", [0.0, W_DEFAULT])
def test_number_budget_closes_and_cap_is_never_looser(width):
    ni, tend, nimax = _points()
    capped, sink = map(np.asarray, mg2_ice_number_cap(
        jnp.asarray(ni), jnp.asarray(tend), jnp.asarray(nimax), DT, width))
    np.testing.assert_allclose(capped + sink, tend, rtol=1e-14, atol=0.0)
    assert (sink >= 0.0).all() and (sink[tend <= 0.0] == 0.0).all()
    ref = _fortran(ni, tend, nimax, DT)
    assert (capped <= ref + 1e-13 * np.abs(ref)).all()


def test_default_width_gaps_per_case():
    ni, tend, nimax = _cases()
    capped = np.asarray(mg2_ice_number_cap(
        jnp.asarray(ni), jnp.asarray(tend), jnp.asarray(nimax), DT, W_DEFAULT)[0])
    gap = capped / tend - np.minimum(RATIOS, 1.0)        # share of the tendency, smooth - hard
    if os.environ.get("MG2_NI_CAP_WRITE_GAPS") == "1":
        np.savez(os.environ.get("MG2_NI_CAP_GAPS_OUT", GAPS), ratios=RATIOS, gap=gap, width=W_DEFAULT)
        print("GAPS", gap)
    stored = np.load(GAPS)
    assert float(stored["width"]) == W_DEFAULT
    np.testing.assert_array_equal(stored["ratios"], RATIOS)
    np.testing.assert_allclose(gap, stored["gap"], rtol=1e-6, atol=1e-12)
    assert (gap <= 1e-15).all() and gap.min() < -1e-3    # trims near ratio 1, never adds


def test_gradient_at_default_is_finite_and_nonzero_through_the_cap():
    ni, tend, nimax = (jnp.asarray(x[2:7]) for x in _cases())

    def f(t, m):
        return jnp.sum(mg2_ice_number_cap(ni, t, m, DT, W_DEFAULT)[0])
    gt, gm = jax.grad(f, argnums=(0, 1))(tend, nimax)
    assert np.isfinite(gt).all() and np.isfinite(gm).all()
    assert (np.asarray(gm) > 0.0).all() and (np.asarray(gt)[-1] > 0.0)
    check_grads(f, (tend, nimax), order=2, modes=("rev",), rtol=1e-5)


# ----------------------------------------------------------------- whole call
def _lp(**kw):
    return _cfg(do_graupel=False, cirrus_nucleation="cam6_liu_penner",
                homogeneous_ice_nucleation=True, **kw)


def test_whole_call_cap_removes_number_reports_it_and_keeps_the_water_budget():
    g = _columns()
    naai = jnp.zeros_like(g["T"])                        # no nuclei: nimax = 0 everywhere
    off = _run(g, _lp(), naai=naai)
    on = _run(g, _lp(cirrus_number_cap="mg2_nimax"), naai=naai)
    assert off.ni_cap_sink is None
    sink = np.asarray(on.ni_cap_sink)
    assert (sink >= 0.0).all() and sink.max() > 0.0
    d = np.asarray(off.dN_i_dt - on.dN_i_dt)
    assert d.max() > 0.0 and (d >= -1e-12 * np.abs(np.asarray(off.dN_i_dt)).max()).all()
    # the cap takes number only: the column water budget still closes (the ice
    # MASS moves differently only because sedimentation sizes the capped number,
    # as in MG2, where the cap precedes sedimentation)
    scale = np.abs(_col(g, off.dq_i_dt)).max()
    for o in (on, off):
        water = _col(g, o.dq_v_dt + o.dq_c_dt + o.dq_r_dt + o.dq_i_dt + o.dq_s_dt + o.dq_g_dt)
        assert np.abs(water + np.asarray(o.precipitation)).max() <= 1e-12 * scale


def test_selection_errors():
    g = _columns()
    with pytest.raises(ValueError, match="cirrus_number_cap"):
        _run(g, _lp(cirrus_number_cap="nimax"), naai=jnp.zeros_like(g["T"]))
    with pytest.raises(ValueError, match="read only under"):
        _run(g, _cfg(do_graupel=False, cirrus_number_cap="mg2_nimax"))


def test_switch_wiring():
    from scripts.run.run_amip import build_arg_parser

    from legoesm.atmosphere.physics.microphysics.config import (
        ThompsonConfig, apply_microphysics_experiment_flags)
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    flat, leaf, value = "morrison_cirrus_number_cap", "cirrus_number_cap", "mg2_nimax"
    base = MorrisonConfig()
    assert base.cirrus_number_cap == "none" == ExperimentConfig._field_defaults[flat]
    assert getattr(apply_microphysics_experiment_flags(base, "morrison", **{flat: value}), leaf) == value
    with pytest.raises(ValueError, match=flat):
        apply_microphysics_experiment_flags(ThompsonConfig(), "thompson", **{flat: value})
    with pytest.raises(ValueError, match=flat):
        apply_microphysics_experiment_flags(base, "morrison", **{flat: "bogus"})
    assert thread_morrison_scalars(ExperimentConfig(microphysics="morrison"), "morrison", base) is base
    assert getattr(thread_morrison_scalars(
        ExperimentConfig(microphysics="morrison", **{flat: value}), "morrison", base), leaf) == value
    args = build_arg_parser().parse_args(
        ["--dataset", "analytical", "--microphysics", "morrison", "--morrison-cirrus-number-cap", value])
    assert getattr(args, flat) == value
    with pytest.raises(ValueError, match="morrison_cirrus_number_cap"):
        ExperimentConfig(microphysics="morrison", **{flat: value}).validate_strict()

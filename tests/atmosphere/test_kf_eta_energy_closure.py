"""Column energy of the wrapped WRF KF-Eta port (issue #3102).

Every stored column (the 15 audit columns under each arm's winds, w, time step
and trigger, and the sweep columns) is run through the public dispatch as a
HOST column.  With the default ``wrf_enthalpy_correction = "exact"`` the host's
``sum((c_pd dT/dt + L_v dq_v/dt) dp/g)`` is zero to round-off; ``"off"`` is WRF
as written and leaves up to 3.6 kW/m2 open.  All condensate leaves the wrapper as
liquid, so the host energy has no ice term here.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.convection.config import KainFritschConfig
from legoesm.atmosphere.physics.convection.kain_fritsch import kain_fritsch_convection
from legoesm.atmosphere.physics.convection.kain_fritsch_wrf import _KF_REF_DX_M

from legoesm import constants
from tests.atmosphere.test_kain_fritsch_oracle import (
    _FIX,
    _FIX_HOST,
    _WRF,
    _WRF_DEFAULT,
    _arms,
    _wrapper_inputs,
)

_CFG = {"hard": _WRF, "default": _WRF_DEFAULT}
_FX = dict(np.load(_FIX))


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    """Each case compiles a fresh KF graph (see test_kf_eta_rule5_local.py)."""
    yield
    jax.clear_caches()


def _host_cases():
    """{case: (columns, trigger)}; one case per distinct wrapper input."""
    cases = {}
    for arm in _arms():
        m, x = _wrapper_inputs(_FX, arm)
        if m["cs"] == "L" and m["warm_rain"]:
            x = {k: v for k, v in x.items() if k not in ("dt", "conv_prog_profile")}
            n = x["T"].shape[0]
            cases[arm] = (dict(x, dt=jnp.full(n, m["dt"]), dx=jnp.full(n, _KF_REF_DX_M)),
                          m["trigger"])
    # a sweep column keeps its audit column's pressures: take p_half from there
    p_td = _FX["sweep_p"][:, ::-1]
    base = np.abs(p_td[:, None] - _FX["p_full"][None]).max(axis=2)
    assert np.all(base.min(axis=1) == 0.0)
    p_half = _FX["p_half"][base.argmin(axis=1)]
    trig = np.array([int(c[1]) for c in _FX["sweep_combos"]])[_FX["sweep_combo"]]
    for t in np.unique(trig):
        s = trig == t
        prof = {k: jnp.asarray(_FX[f"sweep_{n}"][s][:, ::-1]) for k, n in
                (("T", "T"), ("q_v", "q"), ("p_full", "p"), ("u", "u"), ("v", "v"), ("w_grid", "w"))}
        cases[f"sweep_t{t}"] = (dict(prof, p_half=jnp.asarray(p_half[s]),
                                     dt=jnp.asarray(_FX["sweep_dt"][s]),
                                     dx=jnp.asarray(_FX["sweep_dx"][s])), int(t))
    return cases


_CASES = _host_cases()


def _run(case, cfg, dtype=jnp.float64):
    cols, trigger = _CASES[case]
    cols = {k: jnp.asarray(v, dtype) for k, v in cols.items()}
    cfg = cfg._replace(enable_rh_trigger_perturb=trigger == 3)

    def one(c):
        x = {k: v[None] for k, v in c.items() if k not in ("dt", "dx")}
        out, _ = kain_fritsch_convection(
            **x, conv_prog_profile=jnp.zeros_like(x["T"]), dt=c["dt"],
            config=cfg._replace(dtlcl_dx_scale=c["dx"] / _KF_REF_DX_M))
        return {k: getattr(out, k)[0] for k in ("dT_dt", "dq_v_dt", "dq_c_conv_dt", "dq_r_conv_dt",
                                                "convective_mask", "energy_correction")}

    out = {k: np.asarray(v) for k, v in jax.jit(jax.vmap(one))(cols).items()}
    ph = np.asarray(cols["p_half"], np.float64)
    out["mass"] = (ph[:, 1:] - ph[:, :-1]) / constants.g
    return out


def _budgets(o):
    """(energy, energy scale, water, water scale) per column [W/m2, kg/m2/s]."""
    heat = o["mass"] * constants.c_pd * o["dT_dt"].astype(np.float64)
    lat = o["mass"] * constants.L_v * o["dq_v_dt"].astype(np.float64)
    w = [o["mass"] * o[k].astype(np.float64) for k in ("dq_v_dt", "dq_c_conv_dt", "dq_r_conv_dt")]
    return ((heat + lat).sum(axis=1), (np.abs(heat) + np.abs(lat)).sum(axis=1),
            sum(w).sum(axis=1), sum(np.abs(x) for x in w).sum(axis=1))


@pytest.mark.parametrize("mode", ["hard", "default"])
@pytest.mark.parametrize("case", list(_CASES))
def test_energy_and_water_close_in_every_stored_column(mode, case):
    eps = 64 * np.finfo(np.float64).eps
    o = _run(case, _CFG[mode]._replace(wrf_enthalpy_correction="exact"))
    raw = _run(case, _CFG[mode]._replace(wrf_enthalpy_correction="off"))
    energy, escale, water, wscale = _budgets(o)
    fired = o["convective_mask"] > 0
    assert fired.any()
    assert np.all(np.abs(energy) <= eps * escale), (energy, escale)
    assert np.all(np.abs(water) <= eps * wscale), (water, wscale)
    # the reported size is WRF's own residual, and only the heating moved
    np.testing.assert_allclose(o["energy_correction"], -_budgets(raw)[0], rtol=1e-9, atol=1e-9)
    assert np.all(raw["energy_correction"] == 0.0)
    for k in ("dq_v_dt", "dq_c_conv_dt", "dq_r_conv_dt", "convective_mask"):
        np.testing.assert_array_equal(o[k], raw[k], err_msg=k)
    np.testing.assert_array_equal(o["dT_dt"][~fired], 0.0)
    # WRF's own form fails the same gate in every convecting column
    e_raw, s_raw = _budgets(raw)[:2]
    assert np.all(np.abs(e_raw[fired]) > eps * s_raw[fired])
    print("KF_ENERGY", mode, case, "off max %.3f" % np.abs(e_raw).max(),
          "exact max %.3e" % np.abs(energy).max())


def test_wrf_form_leaves_the_known_kilowatts_open():
    """The size of the defect that "exact" removes (non-vacuity of the gate)."""
    e = _budgets(_run("L_nat_w05_t1", _WRF_DEFAULT._replace(wrf_enthalpy_correction="off")))[0]
    assert np.abs(e).max() > 2.0e3


def test_energy_closes_in_single_precision():
    o = _run("L_nat_w05_t1", _WRF_DEFAULT, jnp.float32)
    energy, scale, _, _ = _budgets(o)
    assert np.all(np.abs(energy) <= 64 * np.finfo(np.float32).eps * scale)


def test_correction_is_heat_over_the_updraft_layer_only():
    """The added heating is one-signed and follows the updraft: none where the
    updraft is absent, so a layer below an elevated source is left alone."""
    on, off = (_run("L_nat_w05", _WRF._replace(wrf_enthalpy_correction=m)) for m in ("exact", "off"))
    added = on["dT_dt"] - off["dT_dt"]
    f = on["convective_mask"] > 0
    lc = np.load(_FIX_HOST)["L_nat_w05_lc"]
    elevated = np.where(f & (lc > 1))[0]
    assert elevated.size
    for i in np.where(f)[0]:
        tol = 1e-12 * np.abs(on["dT_dt"][i]).max()
        assert np.all(added[i] * np.sign(on["energy_correction"][i]) >= -tol)
    assert np.all(np.abs(added[elevated, -1]) <= 1e-12 * np.abs(on["dT_dt"][elevated]).max(axis=1))


@pytest.mark.parametrize("col", [0, 10])
def test_correction_gradient_matches_finite_differences(col):
    """RULE 5: the correction is a smooth function of the state at the defaults."""
    cols = {k: v[col:col + 1] for k, v in _CASES["L_nat_w05_t1"][0].items()}
    cfg = _WRF_DEFAULT._replace(enable_rh_trigger_perturb=False)
    x = {k: v for k, v in cols.items() if k not in ("dt", "dx", "T")}

    def f(s):
        out, _ = kain_fritsch_convection(T=cols["T"].at[0, -3:].add(s), **x, dt=300.0,
                                         conv_prog_profile=jnp.zeros_like(cols["T"]), config=cfg)
        # the correction and, weighted by height, the heating it is spread into
        return out.energy_correction[0] + 1e5 * jnp.sum(out.dT_dt[0] * lev)

    lev = jnp.linspace(1.0, 0.0, cols["T"].shape[1])
    f = jax.jit(f)
    g = float(jax.grad(f)(0.0))
    h = 1e-5
    fd = float(8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)
    assert np.isfinite(g) and abs(g) > 1.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


def test_unknown_mode_raises_and_the_surrogate_refuses_the_field():
    x = _wrapper_inputs(_FX, "L_nat_w05")[1]
    with pytest.raises(ValueError, match="wrf_enthalpy_correction"):
        kain_fritsch_convection(**x, config=_WRF._replace(wrf_enthalpy_correction="typo"))
    with pytest.raises(ValueError, match="wrf_enthalpy_correction"):
        kain_fritsch_convection(**x, config=KainFritschConfig(wrf_enthalpy_correction="off"))

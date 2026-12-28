"""Aerosol-aware WRF v4.8.0 Thompson step (mp_physics=28) vs the RUNNING oracle.

Fixture ``tests/atmosphere/microphysics/oracle_fixtures/thompson_wrf_aerosol.npz``:
columns run through the unmodified WRF ``phys/module_mp_thompson.F`` (tag
v4.8.0, commit 06d4240ae989cc3e50af412bb472df3d9048783c) in fp64, through its
own ``thompson_init`` + ``mp_gt_driver`` with ``nc``, ``nwfa``, ``nifa`` and
their surface sources (``scripts/validate/oracle/thompson/make_aerosol_fixture.py``;
provenance and the number of cells in which each path acts are in ``meta``).

Tolerance: ``|port - oracle| <= 1e-10 * max(|port|, |oracle|) + floor``.  The
floors are the round-off of the numbers a result is the difference of, not of
the result: a species that a process removes completely is left as the last
bits of what was there.  They are a few hundred units in the last place of the
largest value each variable takes in the fixture, listed next to it below.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "tests/atmosphere/microphysics/oracle_fixtures/thompson_wrf_aerosol.npz"
TOL = 1.0e-10
FIN = ("T", "p", "dz", "w", "qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr")
AERO = ("nc", "nwfa", "nifa", "nwfa2d", "nifa2d")
WATER = ("qv", "qc", "qi", "qr", "qs", "qg")
PPT = ("pptrain", "pptsnow", "pptgraul", "pptice")
#: state variable -> (its tendency, floor): kg/kg for species (largest about
#: 0.02), 1/kg for numbers (largest about 1e6 for ice and rain, 1e10 for
#: droplets and aerosols), K; precipitation in kg/m^2
STATE = {"T": ("tten", 1.0e-11), "qv": ("qvten", 1.0e-16), "qc": ("qcten", 1.0e-16),
         "qi": ("qiten", 1.0e-16), "qr": ("qrten", 1.0e-16), "qs": ("qsten", 1.0e-16),
         "qg": ("qgten", 1.0e-16), "ni": ("niten", 1.0e-8), "nr": ("nrten", 1.0e-8),
         "nc": ("ncten", 1.0e-4), "nwfa": ("nwfaten", 1.0e-4), "nifa": ("nifaten", 1.0e-4)}
#: floors of compiled against eager code.  The compiler fuses multiply and add,
#: so every last bit differs, and a small cloud left between qv and qvs carries
#: that of the vapour; a number is known no better than its mass.  1e-16 kg/kg
#: (the floor of the masses) is 0.3 to 0.5 droplets of the smallest mean size of
#: the scheme (D0c), 1e-4 new crystals (xm0i) or 1.5e-6 drops of D0r; droplets
#: and crystals are taken from and given back to the aerosols one by one.
FLOORS_COMPILED = {"nc": 0.3, "nwfa": 0.3, "ni": 1.0e-4, "nifa": 1.0e-4, "nr": 1.5e-6}


@functools.lru_cache(maxsize=1)
def _fx():
    return dict(np.load(FIXTURE))


@functools.lru_cache(maxsize=1)
def _meta():
    return json.loads(str(_fx()["meta"]))


#: every one-step set of the file
SETS = tuple(t for t, info in _meta()["sets"].items() if info["nstep"] == 1)


def _n_sed_max():
    from legoesm.atmosphere.physics.microphysics.config import ThompsonConfig
    return ThompsonConfig().sed_substeps_max


def _call(a, dt, opt, aero=AERO, form="wrf"):
    """The one place that calls the kernel: with WRF's own switches (the hard limit of
    RULE 5), or with ``form="smooth"`` in the differentiable default."""
    from legoesm.atmosphere.physics.microphysics.thompson_wrf import thompson_wrf_step
    from legoesm.atmosphere.physics.microphysics.thompson_wrf_smooth import (
        THOMPSON_HARD,
        ThompsonSmoothing,
    )
    return thompson_wrf_step(*(a[v] for v in FIN), dt, n_sed_max=_n_sed_max(),
                             cloud_sed_to_rain=False, aer_init_opt=opt,
                             smoothing={"wrf": THOMPSON_HARD, "smooth": ThompsonSmoothing()}[form],
                             **{v: a[v] for v in aero})


def _inputs(tag, dtype=jnp.float64):
    fx = _fx()
    return ({v: jnp.asarray(fx[f"{tag}_{v}"], dtype) for v in FIN + AERO},
            float(fx[f"{tag}_dt"]), int(fx[f"{tag}_aer_init_opt"]))


def _miss(a, b, atol):
    """|a-b| in units of the tolerance: <= 1 passes."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    return np.abs(a - b) / (TOL * np.maximum(np.abs(a), np.abs(b)) + atol)


def _compare(out, ref, dt, names, what, floors=None):
    """Worst cell of every variable; ``out`` and ``ref`` map names to arrays."""
    worst = {}
    for v, (t, atol) in STATE.items():
        atol = (floors or {}).get(v, atol)
        worst[v] = _miss(out[v], ref[v], atol)
        if t in ref:
            worst[t] = _miss(out[t], ref[t], atol / dt)
    for v in PPT:
        if v in ref:
            worst[v] = _miss(out[v], ref[v], 1.0e-13)
    msg = {v: (float(e.max()), str(names[np.unravel_index(np.argmax(e), e.shape)[0]]),
               tuple(int(i) for i in np.unravel_index(np.argmax(e), e.shape)))
           for v, e in worst.items()}
    print(what, "worst |port - oracle| / tolerance", msg)
    bad = {v: m for v, m in msg.items() if not m[0] <= 1.0}
    assert not bad, bad


def _oracle(tag, i=None):
    fx = _fx()
    ref = {v: fx[f"{tag}_out_{v}"] for v in STATE}
    ref |= {t: fx[f"{tag}_ten_{t}"] for t, _ in STATE.values()}
    ref |= {v: fx[f"{tag}_{v}"] for v in PPT}
    return ref if i is None else {k: v[i] for k, v in ref.items()}


@pytest.mark.parametrize("tag", SETS)
def test_step_matches_oracle(tag):
    """State, tendencies and precipitation of one step, every column and level."""
    a, dt, opt = _inputs(tag)
    out = _call(a, dt, opt)
    print(tag, "sub-steps (rain, ice, snow, graupel)", np.asarray(out.nstep_required).max(0))
    _compare(out._asdict(), _oracle(tag), dt, _fx()[f"{tag}_names"], tag)


def test_every_aerosol_path_acts_in_the_fixture():
    """Not a happy path: the oracle's own process rates say in how many
    columns and levels each aerosol path acts."""
    fx, meta = _fx(), _meta()
    assert meta["tag"] == "v4.8.0"
    assert meta["sha"] == "06d4240ae989cc3e50af412bb472df3d9048783c"
    assert meta["dump_matches_unpatched_bitwise"] is True
    levels = {p: sum(n for _, n in c.values()) for p, c in meta["paths_columns_levels"].items()}
    print(levels)
    assert min(levels.values()) >= 1, levels
    assert {int(fx[f"{t}_aer_init_opt"]) for t in SETS} == {1, 2}


def test_many_steps_match_oracle():
    """The oracle's sequence: imposed heating, then a step, many times."""
    fx = _fx()
    a, dt, opt = _inputs("seq")
    heat = jnp.asarray(fx["seq_dTdt"]) * dt
    steps = [int(s) for s in fx["seq_steps"]]
    ppt = {v: 0.0 for v in PPT}
    for it in range(1, steps[-1] + 1):
        out = _call(dict(a, T=a["T"] + heat), dt, opt)
        a.update({v: getattr(out, v) for v in STATE})
        ppt = {v: ppt[v] + getattr(out, v) for v in PPT}
        if it in steps:
            _compare(dict(out._asdict(), **ppt), _oracle("seq", steps.index(it)), dt,
                     fx["seq_names"], f"after {it} steps")


@pytest.mark.parametrize("tag", ["dt300", "points"])
def test_jit_equals_eager(tag):
    a, dt, opt = _inputs(tag)
    ref = _call(a, dt, opt)
    out = jax.jit(lambda x: _call(x, dt, opt))(a)
    _compare(out._asdict(), {k: np.asarray(v) for k, v in ref._asdict().items()}, dt,
             _fx()[f"{tag}_names"], f"{tag} compiled", FLOORS_COMPILED)


def test_missing_numbers_are_refused():
    a, dt, opt = _inputs("dt60")
    for missing in ("nc", "nifa"):
        with pytest.raises(ValueError, match="needs nc and nifa"):
            _call(a, dt, opt, aero=tuple(v for v in AERO if v != missing))
    with pytest.raises(ValueError, match="give nwfa too"):
        _call(a, dt, opt, aero=("nc",))
    with pytest.raises(ValueError, match="aer_init_opt"):
        _call(a, dt, 3)


def test_without_aerosols_the_aerosol_module_is_not_used(monkeypatch):
    """mp_physics=8 is untouched: its results are gated by
    test_thompson_wrf_oracle.py; here none of its lines reads the aerosol module."""
    from legoesm.atmosphere.physics.microphysics import thompson_wrf as TW
    a, dt, _ = _inputs("dt60")
    ref = _call(a, dt, 1, aero=())
    monkeypatch.setattr(TW, "WA", None)
    out = _call(a, dt, 1, aero=())
    assert all(getattr(out, v) is None for v in ("nc", "nwfa", "nifa", "nwfaten", "nifaten"))
    for v in ("T", "qc", "ncten", "pptrain"):
        np.testing.assert_array_equal(np.asarray(getattr(out, v)), np.asarray(getattr(ref, v)))
    with pytest.raises(AttributeError):
        _call(a, dt, 1)


_FP32 = r"""
import sys
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, sys.argv[1])
import test_thompson_wrf_aerosol_oracle as T
jax.config.update("jax_enable_x64", False)
for tag in T.SETS:
    a, dt, opt = T._inputs(tag, jnp.float32)
    for out in (T._call(a, dt, opt), jax.jit(lambda x: T._call(x, dt, opt))(a)):
        for v, x in out._asdict().items():
            assert np.all(np.isfinite(np.asarray(x))), (tag, v)
            assert x.dtype in (jnp.float32, jnp.int32), (tag, v, x.dtype)
print("FP32 FINITE")
"""


def test_single_precision_is_finite():
    env = dict(os.environ, JAX_ENABLE_X64="0", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, "-c", _FP32, str(Path(__file__).parent)], env=env,
                       capture_output=True, text=True)
    assert "FP32 FINITE" in r.stdout, r.stderr[-3000:]


# --------------------------------------------------------------- budgets

def _cell(T, p, qv, **kw):
    """Four equal levels 1e15 m deep, so that nothing falls out of a level."""
    x = dict({v: 0.0 for v in FIN + AERO}, T=T, p=p, dz=1.0e15, w=0.2, qv=qv, nwfa=300.0e6,
             nifa=1.0e6)
    x.update(kw)
    return {v: jnp.full((1,) if v.endswith("2d") else (1, 4), float(x[v])) for v in x}


def _sat(p, T, ice):
    from legoesm.atmosphere.physics.microphysics.thompson_wrf import rsif, rslf
    return float((rsif if ice else rslf)(jnp.asarray(p), jnp.asarray(T)))


#: process -> (cell, latent heat of the change [J/kg] at T, species that lose
#: and gain mass, numbers that lose and gain)
def _cells():
    from legoesm import constants
    from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W

    def lvap(T):
        return W.LVAP0 + (constants.c_pi - constants.c_pw) * (T - W.T_0)
    return {
        # solution drops and dust freeze: vapour to ice, CCN and dust to ice
        "koop": (_cell(225.0, 2.5e4, 1.5 * _sat(2.5e4, 225.0, True)), W.LSUB, "qv", "qi",
                 ("nwfa", "nifa"), "ni"),
        # dust alone (too warm for Koop)
        "dust": (_cell(245.0, 4.0e4, 1.3 * _sat(4.0e4, 245.0, True) * 0.99), W.LSUB, "qv", "qi",
                 ("nifa",), "ni"),
        # activation: vapour to cloud, CCN to droplets
        "activation": (_cell(285.0, 9.0e4, 1.01 * _sat(9.0e4, 285.0, False)), lvap(285.0), "qv",
                       "qc", ("nwfa",), "nc"),
        # droplets evaporate in part: cloud to vapour, droplets to CCN
        "evaporation": (_cell(285.0, 9.0e4, 0.9995 * _sat(9.0e4, 285.0, False), qc=8.0e-6,
                              nc=30.0e6), -lvap(285.0), "qc", "qv", ("nc",), "nwfa"),
    }


@pytest.mark.parametrize("form", ["wrf", "smooth"])
@pytest.mark.parametrize("name", ["koop", "dust", "activation", "evaporation"])
def test_new_paths_close_water_heat_and_number(name, form):
    """Each aerosol path alone, in a cell where nothing else acts: the mass
    that leaves one species arrives in the other, its latent heat warms the air
    of heat capacity cp(1+0.887 qv), and every new crystal or droplet is taken
    from (or an evaporated one given back to) the aerosol it came from."""
    from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W
    a, heat, src, dst, n_src, n_dst = _cells()[name]
    out = _call(a, 60.0, 1, form=form)
    d = {v: np.asarray(getattr(out, v) - a[v]) for v in STATE}
    moved = d[dst]
    assert np.all(moved > 0.0), d
    others = [q for q in WATER if q not in (src, dst)]
    assert all(np.all(d[q] == 0.0) for q in others), d
    np.testing.assert_allclose(-d[src], moved, rtol=1e-9)
    cp = W.CP * (1.0 + 0.887 * np.asarray(a["qv"]))
    np.testing.assert_allclose(d["T"] * cp, heat * moved, rtol=1e-6)
    np.testing.assert_allclose(-sum(d[n] for n in n_src), d[n_dst], rtol=1e-6)
    assert np.all(d[n_dst] > 0.0)


@pytest.mark.parametrize("form", ["wrf", "smooth"])
@pytest.mark.parametrize("tag", SETS)
def test_water_and_heat_close_in_every_level(tag, form):
    """All processes of a level together, for every level of the fixture, made
    1e15 m deep so that nothing falls out.  Left out is what WRF itself does
    not close (list with sizes in the module docstring of thompson_wrf): levels
    in which rain meets snow or cloud ice (these close in the smooth form),
    negative input and, for the heat,
    levels above 0 C.  Bounds: a species below R1 = 1e-12 kg/kg is dropped at
    the start and at the end of the step (five species); every stage takes the
    latent heat of its own temperature, 8e-4 of it per K."""
    from legoesm import constants
    from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W
    a, dt, opt = _inputs(tag)
    a = dict(a, dz=jnp.full_like(a["dz"], 1.0e15))
    out = _call(a, dt, opt, form=form)
    x = {v: np.asarray(a[v]) for v in STATE}
    d = {v: np.asarray(getattr(out, v)) - x[v] for v in STATE}
    closes = np.all([x[q] >= 0.0 for q in WATER], axis=0)
    if form == "wrf":
        closes &= ~((x["qr"] > W.R1) & ((x["qs"] > W.R1) | (x["qi"] > W.R1)))
    water = np.abs(sum(d[q] for q in WATER))[closes]
    ice, liquid = d["qi"] + d["qs"] + d["qg"], d["qc"] + d["qr"]
    lvap = W.LVAP0 + (constants.c_pi - constants.c_pw) * (x["T"] - W.T_0)
    miss = np.abs(W.CP * (1.0 + 0.887 * x["qv"]) * d["T"] - W.LSUB * ice - lvap * liquid)
    gross = W.LSUB * np.abs(ice) + lvap * np.abs(liquid)
    cold = closes & (x["T"] < W.T_0) & (gross > 1.0)          # 1 J/kg is 1 mK
    print(tag, form, f"{closes.sum()} of {closes.size} levels, water {water.max():.1e} kg/kg;",
          f"{cold.sum()} levels, heat {(miss / np.where(cold, gross, 1.0))[cold].max(initial=0.0):.1e}")
    assert closes.sum() >= closes.size // 2
    assert np.all(water <= 10.0 * W.R1)
    assert np.all(miss[cold] <= 1.0e-3 * gross[cold])


@pytest.mark.parametrize("name,wrt,out", [
    ("dust", "nifa", "ni"), ("koop", "nwfa", "ni"), ("activation", "nwfa", "nc"),
    ("activation", "w", "nc")])
def test_gradient_reaches_ice_and_droplets(name, wrt, out):
    """Between the hard switches of the Fortran the step has a derivative: from
    dust and CCN to ice crystals, from CCN and updraught to droplets.  It equals
    central differences."""
    a = _cells()[name][0]

    def f(s):
        return jnp.sum(getattr(_call(dict(a, **{wrt: a[wrt] * s}), 60.0, 1), out)) * 1.0e-6

    h = 1.0e-5
    differences = float((f(1.0 + h) - f(1.0 - h)) / (2.0 * h))
    gradient = float(jax.jit(jax.grad(f))(1.0))
    print(name, wrt, out, gradient, differences)
    assert abs(differences) > 1.0e-6
    np.testing.assert_allclose(gradient, differences, rtol=1.0e-6)

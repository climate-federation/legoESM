"""Smooth, water-conserving default of the WRF Thompson step without aerosols (mp_physics=8).

RULE 5: the hard limit against the compiled WRF is in ``test_thompson_wrf_oracle.py``; here
the gap of the default per fixture column, its closed water and its derivatives.  The
forms themselves are tested one by one in ``test_thompson_wrf_smooth.py``.
"""
from __future__ import annotations

import functools
import importlib.util
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import thompson_wrf_smooth as SM
from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W
from legoesm.atmosphere.physics.microphysics.thompson_wrf import thompson_air_density

jax.config.update("jax_enable_x64", True)

_spec = importlib.util.spec_from_file_location(
    "make_smooth_gaps",
    Path(__file__).resolve().parents[4] / "scripts/validate/oracle/thompson/make_smooth_gaps.py")
GEN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GEN)
FX = GEN.fixture8()
WATER = ("qv", "qc", "qi", "qr", "qs", "qg")


@functools.lru_cache(maxsize=1)
def _gaps():
    return GEN.gaps8()


def test_gap_to_wrf_is_the_recorded_one():
    """Every fixture column keeps its measured mismatch to 1e-6, with a floor of 1e-12 of
    the largest value the variable takes."""
    want, got = json.loads(GEN.OUT8.read_text()), _gaps()
    print(GEN.summary(got))
    assert set(got) == set(want) == set(FX)
    bad = {}
    for key, rec in want.items():
        assert got[key]["names"] == rec["names"] == FX[key][3]
        for kind in ("gap", "wrf", "smooth"):
            for v, w in rec[kind].items():
                top = float(jnp.max(jnp.abs(FX[key][2][v]))) if kind == "gap" else max(w)
                miss = np.abs(np.array(got[key][kind][v]) - w)
                over = miss / (1e-6 * np.abs(w) + 1e-12 * top + 1e-300)
                if not over.max() <= 1.0:                 # also true for a NaN
                    bad[key, kind, v, rec["names"][int(over.argmax())]] = float(over.max())
    assert not bad, bad


@pytest.mark.parametrize("key", list(FX))
def test_water_closes_and_nothing_is_negative(key):
    """What a column loses falls out of it, to round-off, also with negative input vapour
    (``dry``).  No amount is negative, except a negative input."""
    a, dt, _, names = FX[key]
    mass = np.asarray(thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"])
    before = np.asarray(sum(a[v] for v in WATER))
    made = {}
    for form, sm in (("smooth", SM.ThompsonSmoothing()), ("wrf", SM.THOMPSON_HARD)):
        o = GEN.step(a, dt, 1, smoothing=sm, cloud_sed_to_rain=True)
        made[form] = ((np.asarray(sum(getattr(o, v) for v in WATER)) - before) * mass).sum(1) \
            + np.asarray(sum(getattr(o, v) for v in GEN.PPT))
        j = int(np.abs(made[form]).argmax())
        print(key, form, "water made", made[form][j], "kg/m2 of", (before * mass).sum(1)[j],
              "in", names[j])
        if form == "smooth":
            for v in WATER + ("ni", "nr") + GEN.PPT:
                x, had = np.asarray(getattr(o, v)), np.asarray(a.get(v, 0.0))
                assert np.all(np.isfinite(x)) and np.all(x >= np.minimum(had, 0.0)), v
    assert np.all(np.abs(made["smooth"]) <= 1e-13 * (np.abs(before) * mass).sum(1))
    if key.startswith("cols"):                            # rain meets snow and cloud ice
        assert made["wrf"][names.index("sc_drizzle")] > 0.2


def test_fixed_numbers_read_wrfs_entry():
    """Frozen cloud water at a node content is WRF's table entry for Nt_c and 1000 nuclei."""
    droplets, nuclei = SM.fixed_numbers()
    c = W.init_constants()
    bin_ = math.floor(1.5 + W.NBC * math.log(W.NT_C / c["t_Nc"][0]) / c["nic1"])
    assert abs(droplets / W.NT_C - 1.0) < 0.04
    table = W.freeze_h2o(28)[4]
    content = float(W.R_C[20]) * nuclei / 1.0e3           # with the same mean truncation
    for degree in (12, 20, 30):
        got = float(SM.freeze_cloud(content, droplets, -float(degree), nuclei)[0])
        np.testing.assert_allclose(got, table[20, bin_ - 1, degree - 1], rtol=1e-9)


def test_derivatives_equal_finite_differences():
    """d(ice, precipitation)/d(warmer, moister) of every column after 300 s.  The columns
    are built with levels exactly at water saturation, where condensation itself begins
    (derivative of one side, difference of both), so the start is moved off it."""
    a, dt, _, names = FX["cols_dt300"]
    mass = thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"]

    def f(s):
        o = GEN.step(dict(a, T=a["T"] + s[0], qv=a["qv"] * (1.0 + s[1])), dt, 1,
                     cloud_sed_to_rain=True)
        return jnp.stack([jnp.sum((o.qi + o.qs + o.qg) * mass, 1),
                          sum(getattr(o, v) for v in GEN.PPT)])

    f, h = jax.jit(f), 1.0e-6
    for x in (jnp.array([0.013, 0.0]), jnp.array([-0.03, 1.0e-3])):
        exact = np.asarray(jax.jit(jax.jacfwd(f))(x))
        diff = np.stack([np.asarray(f(x.at[i].add(h)) - f(x.at[i].add(-h))) / (2 * h)
                         for i in range(2)], axis=-1)
        scale = np.maximum(np.abs(exact), np.abs(diff)).max(axis=1, keepdims=True)
        miss = np.abs(exact - diff) / scale
        k, i, _ = np.unravel_index(miss.argmax(), miss.shape)
        print("start", x, "worst", miss.max(), ("ice", "precipitation")[k], names[i])
        assert np.all(np.isfinite(exact)) and np.count_nonzero(exact) > exact.size // 2
        assert np.all(miss < 1e-5), miss.max()

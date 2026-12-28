"""Single precision of the aerosol-aware Thompson step, default form.

Graupel that melts completely leaves a rest of rounding, about 1e-9 kg/kg, far above
WRF's cut-off R1 = 1e-12.  WRF gives the level the fall speed of that rest (0.8 m/s), not
that of the graupel from above (9 m/s), and the graupel piles up in the level.  The default
form does not count the rest (``fall_speed`` in ``thompson_wrf.py``); the hard form keeps
WRF's test.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import thompson_wrf as TW

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "thompson_wrf_aerosol_oracle", HERE / "test_thompson_wrf_aerosol_oracle.py")
ORACLE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ORACLE)


@pytest.mark.parametrize("tag", list(ORACLE._meta()["sets"]))
def test_double_precision_keeps_every_bit(tag, monkeypatch):
    a, dt, opt = ORACLE._inputs(tag)
    new = ORACLE._call(a, dt, opt, form="smooth")
    monkeypatch.setattr(TW, "_REST_ULP", 0.0)
    old = ORACLE._call(a, dt, opt, form="smooth")
    for v, x in new._asdict().items():
        assert np.asarray(x).tobytes() == np.asarray(getattr(old, v)).tobytes(), v


#: one 300 s step of the 40 aimed columns; argv: directory of the tests, output, x64, rest
_RUN = r"""
import sys
sys.path.insert(0, sys.argv[1])
import test_thompson_wrf_aerosol_oracle as T
import jax, jax.numpy as jnp, numpy as np
from legoesm.atmosphere.physics.microphysics import thompson_wrf as TW
jax.config.update("jax_enable_x64", False)
a, dt, opt = T._inputs("dt300", jnp.float32)
for name, rest in (("cure", TW._REST_ULP), ("without", 0.0)):
    TW._REST_ULP = rest
    o = TW.thompson_wrf_step(*(a[v] for v in T.FIN), dt, n_sed_max=T._n_sed_max(),
                             cloud_sed_to_rain=True, aer_init_opt=opt, **{v: a[v] for v in T.AERO})
    assert o.qg.dtype == jnp.float32
    np.savez(f"{sys.argv[2]}/{name}.npz", fell=sum(getattr(o, v) for v in T.PPT),
             **{v: getattr(o, v) for v in T.WATER})
"""


def test_melted_graupel_does_not_hold_up_what_falls(tmp_path):
    """300 s in 32-bit mode against double precision, the 40 aimed columns."""
    env = dict(os.environ, JAX_ENABLE_X64="0", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, "-c", _RUN, str(HERE), str(tmp_path)], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    a, dt, opt = ORACLE._inputs("dt300")
    ref = TW.thompson_wrf_step(*(a[v] for v in ORACLE.FIN), dt, n_sed_max=ORACLE._n_sed_max(),
                               cloud_sed_to_rain=True, aer_init_opt=opt,
                               **{v: a[v] for v in ORACLE.AERO})
    fell = np.asarray(sum(getattr(ref, v) for v in ORACLE.PPT))
    names = [str(n) for n in ORACLE._fx()["dt300_names"]]
    storm, drizzle = names.index("storm_scavenging"), names.index("marine_sc")
    mass = np.asarray(TW.thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"])
    before = (np.asarray(sum(a[v] for v in ORACLE.WATER)) * mass).sum(axis=1)
    fine = np.all([np.asarray(a[v]) >= 0.0 for v in ORACLE.WATER], axis=(0, 2))  # < 0 becomes 0
    wet, pile, share, made = fell > 1.0e-3, {}, {}, {}
    assert wet[storm] and wet[drizzle]
    for form in ("cure", "without"):
        with np.load(tmp_path / f"{form}.npz") as x:
            pile[form] = np.abs(x["qg"] - np.asarray(ref.qg)).max(axis=1)
            share[form] = x["fell"] / np.where(wet, fell, 1.0)
            after = (sum(x[v].astype(np.float64) for v in ORACLE.WATER) * mass).sum(axis=1)
            made[form] = np.abs(after + x["fell"] - before) / before
        print(form, "graupel differs by at most", 1e3 * pile[form].max(), "g/kg; precipitation",
              "single/double", share[form][wet].min(), "to", share[form][wet].max(),
              "storm", share[form][storm], "drizzle", share[form][drizzle],
              "; column water made", made[form][fine].max())
    # the defect: graupel held up in the storm, drizzle in the marine cloud
    assert pile["without"][storm] > 1.0e-2 and share["without"][storm] < 0.7
    assert share["without"][drizzle] < 0.1
    assert np.all(pile["cure"] < 1.0e-6)
    assert np.all(np.abs(share["cure"][wet] - 1.0) < 1.0e-4)
    assert np.all(made["cure"][fine] < 1.0e-6)    # the rest stays in the budget

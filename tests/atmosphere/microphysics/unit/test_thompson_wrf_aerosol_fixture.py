"""The aerosol-aware Thompson oracle fixtures (WRF v4.8.0, mp_physics=28): the
committed generator rebuilds their inputs, and every aerosol path of the scheme
acts in them.  They were made by RUNNING the unmodified Fortran, see
``scripts/validate/oracle/thompson/make_aerosol_fixture.py``.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
FIXTURES = ROOT / "tests/atmosphere/microphysics/oracle_fixtures"
GENERATOR = ROOT / "scripts/validate/oracle/thompson/make_aerosol_fixture.py"
# last-digit libm differences across machines, as in test_thompson_wrf_oracle.py
REBUILD_RTOL = 1e-13


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("thompson_make_aerosol_fixture", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(name):
    fx = dict(np.load(FIXTURES / f"{name}.npz"))
    return fx, json.loads(str(fx.pop("meta")))


@pytest.mark.parametrize("name", ["thompson_wrf_aerosol", "thompson_wrf_aerosol_functions"])
def test_provenance(gen, name):
    fx, meta = _load(name)
    assert meta["tag"] == "v4.8.0" and meta["sha"] == gen.mf.WRF_SHA
    assert meta["source_sha256"] == gen.mf.SOURCE_SHA256
    assert meta["ccn_activate_sha256"] == gen.CCN_SHA256
    assert meta["dump_matches_unpatched_bitwise"] is True
    for k, v in fx.items():
        assert v.dtype.kind not in "f" or np.all(np.isfinite(v)), k


def test_function_arguments_reproduce(gen):
    fx, _ = _load("thompson_wrf_aerosol_functions")
    for f, (names, args) in gen.function_samples().items():
        for n, a in zip(names, args):
            np.testing.assert_allclose(fx[f"{f}_{n}"], a, rtol=REBUILD_RTOL, atol=0.0)
    np.testing.assert_array_equal(fx["profile_hgt"], gen.terrain_heights())


def test_column_inputs_reproduce(gen):
    fx, meta = _load("thompson_wrf_aerosol")
    sets = gen.column_sets()
    assert set(meta["sets"]) == set(sets)
    for tag, (cols, dt, opt, nstep, _) in sets.items():
        assert list(fx[f"{tag}_names"]) == [n for n, _ in cols]
        assert (float(fx[f"{tag}_dt"]), int(fx[f"{tag}_aer_init_opt"])) == (dt, opt)
        for v in gen.FIN + ("nwfa2d", "nifa2d") + (("dTdt",) if nstep > 1 else ()):
            np.testing.assert_allclose(fx[f"{tag}_{v}"], np.stack([c[v] for _, c in cols]),
                                       rtol=REBUILD_RTOL, atol=0.0, err_msg=f"{tag} {v}")


def test_every_aerosol_path_acts():
    """Counted from the scheme's own process rates when the fixture was made."""
    _, meta = _load("thompson_wrf_aerosol")
    counts = meta["paths_columns_levels"]
    ncol = {p: max(c[0] for c in sets.values()) for p, sets in counts.items()}
    assert len(ncol) >= 20
    assert min(ncol.values()) >= 1, ncol

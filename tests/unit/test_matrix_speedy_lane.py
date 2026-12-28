"""The atmosphere matrix's SPEEDY variant lane and the mass-attribution probe."""
import importlib.util
import json
import os
import pathlib

import numpy as np
import sys

os.environ.setdefault("JAX_ENABLE_X64", "1")

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_speedy_lane_registered():
    m = _load("scripts/matrix/run_atmosphere_test_matrix.py", "_atm_matrix_speedy")
    cases = {(t.case, t.resolution, t.vertical_coord)
             for t in m._build_test_matrix() if t.grid_type == "speedy"}
    assert cases == {("held_suarez", "T30", "speedy"), ("baroclinic", "T30", "speedy"),
                     ("baroclinic_steady", "T30", "speedy")}
    # the lane never enters the cross-grid comparisons (own L8 table)
    assert "speedy" not in m.GRID_TYPES
    args = m.build_parser().parse_args(["--grid", "speedy", "--quick"])
    sel = m.filter_tests(m._build_test_matrix(), args)
    assert len(sel) == 3 and all(t.grid_type == "speedy" for t in sel)


def test_speedy_lane_builds_and_steps():
    m = _load("scripts/matrix/run_atmosphere_test_matrix.py", "_atm_matrix_speedy2")
    tc = next(t for t in m._build_test_matrix()
              if t.grid_type == "speedy" and t.case == "held_suarez")
    (grid, sigma, dt, model, state, step_fn, check_fn, scalar_fn,
     extract_fn) = m._speedy_lane(tc)
    assert (grid.n_lon, grid.n_lat, sigma.n_levels, dt) == (96, 48, 8, 2400.0)
    s = step_fn(step_fn(state, dt), dt)
    ok, _ = check_fn(s)
    assert ok and set(scalar_fn(s)) >= {"mass", "total_energy", "max_wind"}


def test_mass_attribution_probe_smoke(tmp_path):
    mod = _load("scripts/validate/speedy_mass_attribution.py", "_speedy_mass_attr")
    mod.main(["--days", "1", "--out", str(tmp_path)])
    r = json.loads((tmp_path / "speedy_mass_attribution.json").read_text())
    f = r["faithful"][-1]
    assert abs(f["mean_lnps_abs"]) < 1e-13          # int ln p_s is SPEEDY's invariant
    # the faithful drift IS the Jensen term of the fixed ln p_s mean (to
    # round-off), and is not round-off itself
    assert abs(f["mass_rel"]) > 1e-8
    assert abs(f["mass_rel"] - f["jensen_pred"]) < 1e-13
    # the legoESM default (n = 0 from the conserved mass) drifts far less
    d = r["default"][-1]
    assert abs(d["mass_rel"]) < 0.5 * abs(f["mass_rel"])


def test_mass_budget_terms_probe_smoke(tmp_path):
    """The probe's replay of a step is the model's own leapfrog step (so its
    per-term split describes the model); spatial residual is round-off."""
    mod = _load("scripts/validate/speedy_mass_budget_terms.py", "_speedy_mass_terms")
    rows = mod.decompose(4, 2400.0)
    for r in rows[1:]:
        assert abs(r["total"] - r["model_total"]) < 1e-14
        assert abs(r["spatial"]) < 1e-15


def test_tracer_transport_probe_smoke(tmp_path):
    mod = _load("scripts/validate/speedy_tracer_transport_probe.py", "_speedy_tr_probe")
    mod.main(["--days", "1", "--every", "1", "--out", str(tmp_path)])
    r = json.loads((tmp_path / "speedy_tracer_transport.json").read_text())["rows"][-1]
    assert r["one_err"] < 1e-12 and r["qv_min"] >= 0 and 0 <= r["band_min"] <= r["band_max"] <= 1 + 1e-12
    # the air is conserved to round-off by default: compare at its level
    assert abs(r["air_rel"]) < 1e-13
    np.testing.assert_allclose(r["tracer_rel"]["one"], r["air_rel"], rtol=1e-6, atol=1e-14)

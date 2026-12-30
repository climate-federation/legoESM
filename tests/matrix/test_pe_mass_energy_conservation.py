"""Hydrostatic 3-D dycore rows (lat-lon C-grid 72x144, MPAS ico5): the air
mass is conserved to roundoff WITHOUT a mass fixer, and every row reports
the scheme's total energy.

The DCMIP 2012 2-0-0 rest-over-terrain ICs (and the DCMIP 2008 dry ones)
inherited the fp32 storage dtype of the grids (``T``/``p_s``/``phis``).  An
fp32 ``p_s`` stays fp32 through the ico step: +9.8e-6 of the air mass per
day with the fixer off (the fixer hid it); lat-lon took a one-off +1.3e-8
on step 1.  ``_state_run_precision`` promotes the ICs under the x64 matrix;
the rows then run with no mass fixer (user directive 2026-11-28).
"""
from __future__ import annotations

import importlib.util
import pathlib
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_SCRIPT = (pathlib.Path(__file__).resolve().parents[2]
           / "scripts" / "matrix" / "run_atmosphere_test_matrix.py")


@pytest.fixture(scope="module")
def x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


@pytest.fixture(scope="module")
def M(x64):
    spec = importlib.util.spec_from_file_location("_atmmatrix_pe_cons",
                                                  _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop(spec.name, None)


def _rate(notes: str, key: str) -> float:
    m = re.search(rf"{key}=([-+0-9.e]+)", notes)
    assert m, f"{key} missing from notes: {notes}"
    return float(m.group(1))


def _capture_configs(monkeypatch, model_cls):
    seen = []
    orig = model_cls.__init__

    def init(self, *a, **kw):
        orig(self, *a, **kw)
        seen.append(self.config)
    monkeypatch.setattr(model_cls, "__init__", init)
    return seen


@pytest.mark.parametrize("grid_type,res", [("icosahedral", "ico5"),
                                           ("latlon", "72x144")])
def test_rest_state_topo_conserves_mass_without_fixer(M, tmp_path,
                                                      monkeypatch, grid_type,
                                                      res):
    """2-0-0 over a 2 km mountain, 0.25 d (one 6-hourly diagnostic sample
    after t = 0), fixer off: |dM/M| per day at roundoff.  fp32 ICs give
    ~1e-5/day (ico) and ~5e-8/day (lat-lon, the step-1 jump over 0.25 d)."""
    if grid_type == "icosahedral":
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel as cls)
    else:
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationModel as cls)
    configs = _capture_configs(monkeypatch, cls)
    tc = M.TestCase("hydrostatic", "rest_state_topo", grid_type, res,
                    "hybrid", 7, 1, {"h_0": 2000.0})
    status, _, notes = M.run_baroclinic(tc, tmp_path, 0.25)
    assert status == "PASS", notes
    assert configs and all(not c.fix_mass for c in configs)
    if grid_type == "latlon":
        assert all(not c.zero_mean_ps_tendency for c in configs)
    assert abs(_rate(notes, "dM/M/day")) < 1e-12, notes
    assert np.isfinite(_rate(notes, "dE/E/day"))
    if grid_type == "latlon":
        # mass-weighted flux-form A_h T diffusion (default, 2026-11-28),
        # measured over this 0.25 d: -2.4e-7/day (-0.0069 W/m^2, the u,v
        # del-2 KE sink + adjustment); the former CAM3 form +6.5e-6/day
        # (+0.19 W/m^2), which this bound rejects.
        assert all(c.A_h_T_form == "mass_flux" for c in configs)
        assert abs(_rate(notes, "dE/E/day")) < 1e-6, notes
    assert "mass fixer off" in notes


@pytest.mark.parametrize("case", ["held_suarez", "held_suarez_topo"])
@pytest.mark.parametrize("grid_type,res", [("icosahedral", "ico5"),
                                           ("latlon", "72x144")])
def test_held_suarez_conserves_mass_without_fixer(M, tmp_path, monkeypatch,
                                                   grid_type, res, case):
    """Held-Suarez rows (flat and over the 2 km mountain), hybrid, 0.25 d,
    fixer off under x64: |dM/M| per day at roundoff.  The HS forcing returns
    a zero p_s tendency, so continuity alone sets the mass (measured fixer
    off over 2-3 d: ~-2e-14/day on both lanes, flat and topo)."""
    if grid_type == "icosahedral":
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel as cls)
    else:
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationModel as cls)
    configs = _capture_configs(monkeypatch, cls)
    kw = {"h_0": 2000.0} if case == "held_suarez_topo" else {}
    tc = M.TestCase("hydrostatic", case, grid_type, res, "hybrid", 200, 2, kw)
    status, _, notes = M.run_held_suarez(tc, tmp_path, 0.25)
    assert status == "PASS", notes
    assert configs and all(not c.fix_mass for c in configs)
    if grid_type == "latlon":
        assert all(not c.zero_mean_ps_tendency for c in configs)
    assert abs(_rate(notes, "dM/M/day")) < 1e-12, notes
    assert "mass fixer off" in notes


@pytest.mark.parametrize("grid_type,res", [("icosahedral", "ico4"),
                                           ("latlon", "12x24")])
def test_held_suarez_rrtmgp_keeps_fixer(M, tmp_path, monkeypatch, grid_type,
                                        res):
    """RRTMGP HS (radiation p_s / tracer tendencies, not measured fixer-off)
    keeps the anchored fixer under x64; the config is read at model
    construction and the run stopped there."""
    if grid_type == "icosahedral":
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel as cls)
    else:
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationModel as cls)
    seen = []

    class _Stop(Exception):
        pass

    def init(self, *a, **kw):
        seen.append(next(x for x in list(a) + list(kw.values())
                         if hasattr(x, "fix_mass")))
        raise _Stop
    monkeypatch.setattr(cls, "__init__", init)
    tc = M.TestCase("hydrostatic", "held_suarez", grid_type, res, "hybrid",
                    200, 30)
    with pytest.raises(_Stop):
        M.run_held_suarez(tc, tmp_path, 0.25, radiation="rrtmgp")
    assert seen and seen[0].fix_mass and seen[0].anchor_mass_to_initial


def test_pe_ics_promoted_to_fp64(M):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.atmosphere.idealized.dcmip2012.rest_state_topography import (
        lapse_rate_state_topography_init_mpas)
    mesh = create_voronoi_mesh(4)
    sigma = M._create_vertical(10, "hybrid")
    raw = lapse_rate_state_topography_init_mpas(mesh, sigma, h_0=2000.0)
    # The IC is fp64 under x64 now; hand the promotion an fp32 one.
    raw = jax.tree.map(
        lambda x: x.astype(jnp.float32)
        if jnp.issubdtype(x.dtype, jnp.floating) else x, raw)
    assert jnp.dtype(jnp.float32) in {
        x.dtype for x in jax.tree.leaves(raw)}, "fixture no longer fp32"
    up = M._state_run_precision(raw)
    assert {x.dtype for x in jax.tree.leaves(up)
            if jnp.issubdtype(x.dtype, jnp.floating)} == {
                jnp.dtype(jnp.float64)}


def test_latlon_pe_energy_matches_hand_integral(M):
    """Both wind components, terrain and level-varying fields: the lat-lon
    energy equals a cell-by-cell loop over the four faces of every cell,
    K_c = (A_u[j](u_W^2 + u_E^2) + A_v[j] v_S^2 + A_v[j+1] v_N^2) / (4 A_c),
    E = sum_c A_c [sum_k (c_pd T + K) dp_k / g + phis p_s / g]."""
    from legoesm import constants as C
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonHydrostaticState)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics)
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    grid = create_latlon_grid(12, 24)
    sigma = M._create_vertical(8, "hybrid")
    nj, ni = grid.n_lat, grid.n_lon
    nk = int(np.asarray(sigma.pressure_at_half(jnp.ones((1,)))).shape[-1]) - 1
    rng = np.random.default_rng(0)
    u = rng.normal(0.0, 10.0, (nj, ni + 1, nk))
    u[:, ni] = u[:, 0]                       # periodic duplicate face
    v = rng.normal(0.0, 10.0, (nj + 1, ni, nk))
    v[0] = v[-1] = 0.0                       # pole walls
    T = 220.0 + 60.0 * rng.random((nj, ni, nk))
    p_s = 9.0e4 + 1.0e4 * rng.random((nj, ni))
    phis = 2.0e4 * rng.random((nj, ni))
    s = CGridLatLonHydrostaticState(
        u=jnp.asarray(u), v=jnp.asarray(v), T=jnp.asarray(T),
        p_s=jnp.asarray(p_s), phis=jnp.asarray(phis), tracers={})
    e = M._latlon_pe_energy_fn(grid, sigma)(s)

    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, latlon_sw_grid_operators(grid))
    A_u, A_v = np.asarray(l_u * d_u, np.float64), np.asarray(l_v * d_v, np.float64)
    area = np.asarray(grid.area, np.float64)
    ph = np.asarray(sigma.pressure_at_half(jnp.asarray(p_s)), np.float64)
    expect = 0.0
    for j in range(nj):
        for i in range(ni):
            K = (A_u[j] * (u[j, i] ** 2 + u[j, i + 1] ** 2)
                 + A_v[j] * v[j, i] ** 2 + A_v[j + 1] * v[j + 1, i] ** 2
                 ) / (4.0 * area[j, i])
            dp = ph[j, i, 1:] - ph[j, i, :-1]
            expect += area[j, i] * (np.sum((C.c_pd * T[j, i] + K) * dp)
                                    + phis[j, i] * p_s[j, i]) / C.g
    assert e == pytest.approx(expect, rel=1e-13)


def test_pe_conservation_note_rates(M):
    """Rates over the SAMPLED interval (first sample after t = 0), the mass
    excursion, and the flux over the given area."""
    diag = {"times": [0.5, 1.0, 2.5], "mass": [1.0, 1.5, 0.7],
            "total_energy": [1.0e9, 1.0e9, 1.0e9 + 4.0 * 86400.0]}
    note = M._pe_conservation_note(diag, total_area=2.0)
    assert "dM/M/day=-1.50e-01" in note          # -0.3 over 2 days
    assert "max |dM/M| 5.0e-01" in note
    assert "(+1 W/m^2)" in note                  # 2 W over 2 m^2
    assert M._pe_conservation_note({"times": [0.0], "mass": [1.0]}, 1.0) == ""


def test_mass_fixer_kept_without_x64(M):
    """fp32 matrix: ICs stay fp32 and do not conserve mass -> fixer kept."""
    assert M._pe_mass_fixer_kw("latlon") == dict(
        fix_mass=False, anchor_mass_to_initial=False,
        zero_mean_ps_tendency=False)
    jax.config.update("jax_enable_x64", False)
    try:
        assert M._pe_mass_fixer_kw("latlon") == dict(
            fix_mass=True, anchor_mass_to_initial=True)
        assert M._pe_mass_fixer_kw("mpas") == dict(
            fix_mass=True, anchor_mass_to_initial=True)
    finally:
        jax.config.update("jax_enable_x64", True)
    with pytest.raises(ValueError):
        M._pe_mass_fixer_kw("spectral")


def test_pe_conservation_note_fp32_energy_not_resolved(M):
    diag = {"times": [0.0, 1.0], "mass": [1.0, 1.0],
            "total_energy": [1.0e9, 2.0e9]}
    jax.config.update("jax_enable_x64", False)
    try:
        note = M._pe_conservation_note(diag, 1.0)
    finally:
        jax.config.update("jax_enable_x64", True)
    assert "energy rate not resolved (fp32 matrix)" in note
    assert "dE/E/day" not in note


@pytest.fixture(scope="module")
def jw_latlon_energy(M):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        hydrostatic_to_cgrid)
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_latlon
    grid = create_latlon_grid(72, 144)
    sigma = M._create_vertical(M.DEFAULT_NLEV, "hybrid")
    s = M._state_run_precision(hydrostatic_to_cgrid(
        baroclinic_wave_init_latlon(grid, sigma, perturbed=True), grid))
    return M._latlon_pe_energy_fn(grid, sigma)(s)


def test_spectral_energy_step_zero(M, jw_latlon_energy):
    """Spectral JW IC energy (runner fields + Gaussian quadrature) matches the
    lat-lon one of the same analytic IC (measured 7e-6 apart): catches area /
    g / layer-mass scaling errors in the spectral wiring."""
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_spectral
    grid = create_gaussian_grid(21)
    sigma = M._create_vertical(M.DEFAULT_NLEV, "hybrid")
    f = spectral_pe_to_grid(baroclinic_wave_init_spectral(
        grid, sigma, perturbed=True), grid, sigma)
    e = M._pe_total_energy(f["T"], 0.5 * (f["u"] ** 2 + f["v"] ** 2),
                           f["p_s"], f["phis"], sigma, grid.grid_area)
    assert e == pytest.approx(jw_latlon_energy, rel=1e-4)


def test_duo_energy_step_zero(M, jw_latlon_energy):
    """FV3 duo energies on the JW IC vs the lat-lon enthalpy-form energy.
    H (the matrix's total_energy: the same enthalpy form, D-grid KE) matches
    it (RATIO_H, measured below); FV3's te0_2d is below it by its lid term
    -p_top Phi_top / g (measured 0.36 % on CAM6 L32).  Catches
    compute-window area weighting and the division by g (each an O(1) or
    larger factor) and a lost lid correction in H (0.36 %)."""
    from scripts.matrix._cube_duo_adapters import build_duo_hydro
    duo = build_duo_hydro(36, perturbed=True,
                          **M._duo_vertical_kw("hybrid", M.DEFAULT_NLEV))
    h, te = M._duo_pe_energy_fn(duo)(duo.state)
    print("H/E_latlon", h / jw_latlon_energy, "te/E_latlon",
          te / jw_latlon_energy)
    assert 0.990 < te / jw_latlon_energy < 0.999
    assert abs(h / jw_latlon_energy - 1.0) < 1e-3
    # a +1 K warming at fixed delp (fixed ps, ptop, terrain): H - te moves
    # by exactly the lid term ptop*dPhi_top/g = ptop*R*1K*ln(ps/ptop)/g
    # per unit area, i.e. H is recomputed per state, not offset once
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV, FV3_RDGAS
    b1 = {**duo.state,
          "state": {**duo.state["state"], "pt": duo.state["state"]["pt"] + 1.0}}
    h1, te1 = M._duo_pe_energy_fn(duo)(b1)
    ptop = float(duo.model.ptop)
    ps = np.asarray(duo.ps(duo.state))
    want = np.sum(np.asarray(duo.area) * ptop * FV3_RDGAS
                  * np.log(ps / ptop)) / FV3_GRAV
    assert (h1 - te1) - (h - te) == pytest.approx(want, rel=1e-9)


def test_ico_sigma_jw_energy_with_sb(M, tmp_path, monkeypatch):
    """Ico SIGMA rows run the conservative Simmons-Burridge vertical T
    transport (user decision 2026-11-28: sigma = hybrid with A = 0; the model
    refused 'sb' on sigma before).  JW baroclinic wave, ico4, 1 d, x64, no
    fixer: energy flux measured -0.0016 W/m^2 with 'sb' vs +0.28 W/m^2 with
    the former first-order upwind (ico5 2 d: +0.30), mass at roundoff.
    Reverting either the model wiring (raises) or the row setting (upwind
    gain) fails this."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationModel)
    configs = _capture_configs(monkeypatch, MPASPrimitiveEquationModel)
    tc = M.TestCase("hydrostatic", "baroclinic", "icosahedral", "ico4",
                    "sigma", 10, 2, {})
    status, _, notes = M.run_baroclinic(tc, tmp_path, 1.0)
    assert status == "PASS", notes
    assert configs and all(c.vert_advection_scheme == "sb" for c in configs)
    assert abs(_rate(notes, "dM/M/day")) < 1e-12, notes
    m = re.search(r"\(([-+0-9.e]+) W/m\^2\)", notes)
    assert m, notes
    assert abs(float(m.group(1))) < 0.02, notes

"""Direct tests for the esoteric-climate checkpoint diagnostics
(``scripts/validate/esoteric/``): each reduction is checked on a synthetic field
with a known answer. The scripts are loaded from their files (scripts/ is not a
package); their directory goes on sys.path so their shared helper resolves.
"""

from __future__ import annotations

import contextlib
import importlib.util
import pathlib
import shutil
import subprocess
import sys

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

_DIR = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate" / "esoteric"
# Tolerances from a measurement on the level-3 mesh (2026-11-28), with the
# pre-fix value each one rejects:
# band eastward wind, solid body U=20: reconstruction max err 0.055 m/s;
#   the old 2*mean(u_n*cos(angleEdge)) over edges erred up to 0.43 m/s.
ZONAL_ATOL = 0.06
# cell eastward wind |lat|<60: reconstruction max err 0.41 m/s (stale accumulator -99 m/s).
PANEL_ATOL = 0.5
# wave-1 snapshot RMS / (A/sqrt2), non-polar bands: within 2.5 %.
EDDY_RTOL = 0.03
_SBATCH = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "cluster" / "esoteric" / "em_report.sbatch"


def _load(name):
    if str(_DIR) not in sys.path:
        sys.path.insert(0, str(_DIR))
    spec = importlib.util.spec_from_file_location(f"_esd_{name}", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mesh():
    from legoesm.grids.voronoi import create_voronoi_mesh
    return create_voronoi_mesh(3)


def _solid_body_edge_u(mesh, U, nlev=2):
    """Edge-normal components of u_east = U*cos(lat), v_north = 0."""
    un = U * np.cos(np.asarray(mesh.latEdge)) * np.cos(np.asarray(mesh.angleEdge))
    return np.repeat(un[:, None], nlev, axis=1)


# ---------------------------------------------------------------- zonal_state
def test_band_eastward_wind_matches_solid_body(mesh):
    zs, com = _load("zonal_state"), _load("_common")
    U = 20.0
    lat = np.degrees(np.asarray(mesh.latCell)); area = np.asarray(mesh.areaCell)
    got = com.band_means(zs.cell_u_east(_solid_body_edge_u(mesh, U), mesh), lat, area)[:, 0]
    want = com.band_means(U * np.cos(np.radians(lat)), lat, area)
    np.testing.assert_allclose(got, want, rtol=0, atol=ZONAL_ATOL)


def test_zonal_state_cli_prints_band_wind_and_checks_day(tmp_path, mesh, capsys):
    zs = _load("zonal_state")
    n = np.asarray(mesh.latCell).size
    ck = tmp_path / "checkpoint_day_0030.npz"
    np.savez(ck, T=np.full((n, 2), 250.0), u=_solid_body_edge_u(mesh, 20.0), p_s=np.full(n, 1.0e5),
             day=np.array(30.0))
    zs.main([str(ck), "3", "30"])
    row = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("k= 1"))
    u_eq = float(row.split("| u")[1].split()[3])   # 10S-10N band
    assert u_eq == pytest.approx(19.88, abs=0.05)
    with pytest.raises(ValueError, match="stamped day 30"):
        zs.main([str(ck), "3", "24"])


def test_band_means_area_weighted_and_refuses_empty_band():
    com = _load("_common")
    lat = np.array([-80.0, -80.0, 0.0])
    got = com.band_means(np.array([1.0, 3.0, 5.0]), lat, np.array([3.0, 1.0, 1.0]),
                         bands=[(-90, -60), (-10, 10)])
    np.testing.assert_allclose(got, [1.5, 5.0])
    with pytest.raises(ValueError, match="no cells"):
        com.band_means(np.ones(3), lat, np.ones(3), bands=[(30, 60)])


# ---------------------------------------------------------------- ocean_heat
def test_storage_rate_uniform_warming():
    from legoesm import constants
    oh = _load("ocean_heat")
    h = np.full((3, 2), 50.0); T0 = np.full((3, 2), 10.0); area = np.array([1.0, 2.0, 3.0])
    days = 4
    want = constants.rho_ocean * constants.c_sw * 100.0 * 1.0 / (days * 86400.0)
    assert oh.storage_rate(T0, h, T0 + 1.0, h, area, days) == pytest.approx(want, rel=1e-12)


def test_storage_rate_counts_ssh_volume_change():
    """Same temperature, 1 m more water at 10 C: storage rises by rho*c*10*1."""
    from legoesm import constants
    oh = _load("ocean_heat")
    T = np.full((2, 2), 10.0); area = np.ones(2)
    h0 = np.full((2, 2), 50.0); h1 = h0 * (101.0 / 100.0)
    want = constants.rho_ocean * constants.c_sw * 10.0 * 1.0 / 86400.0
    assert oh.storage_rate(T, h0, T, h1, area, 1) == pytest.approx(want, rel=1e-12)


def test_ocean_heat_cli_counts_ssh(tmp_path):
    """End to end on a level-2 mesh: day-N = rebuilt IC warmed 1 K everywhere with
    SSH +2 m. Fixed rate = rho*c*sum(h0)*1/t; live minus fixed = rho*c*sum(T1*dh)/t,
    globally and on a band row."""
    import json
    from legoesm import constants
    from legoesm.forcing.analytical import qobs_sst_C
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.init_mpas import REST_T_DEEP_C, rest_state_mpas_ocean
    from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

    nlev, Hmax, day, step = 4, 4000.0, 2, 768
    out = tmp_path / "out"; (out / "coupled").mkdir(parents=True)
    (out / "coupled" / "run_manifest.json").write_text(json.dumps(
        {"config": {"precision": "fp64", "resolved_config": {"cli_args": {"dt": 225.0}},
                    "coupled": {"ocean_nlev": nlev, "ocean_H_max_m": Hmax, "ocean_ic": "qobs"}}}))
    mesh = create_voronoi_mesh(2); z = create_ocean_z_star(nlev, H_max=Hmax)
    Ts = qobs_sst_C(np.degrees(np.asarray(mesh.latCell)))
    s0 = rest_state_mpas_ocean(mesh, z, T_water_init_C=Ts, T_deep=np.minimum(REST_T_DEEP_C, Ts),
                               H_max=Hmax, land_lat_threshold=90.0)
    T0, S0, H, wet = (np.asarray(f.data) for f in (s0.T, s0.S, s0.H_bathy, s0.land_mask))
    eta1 = np.full(T0.shape[0], 2.0)
    k = lambda n: f"ocean3d_.{n}.[<flat index 0>]"
    T1 = T0 + 1.0
    np.savez(out / f"coupled_day_{day:04d}.npz", **{k("T"): T1, k("S"): S0, k("eta"): eta1, k("H_bathy"): H,
             k("land_mask"): wet, "_atm_step": np.array(step)})
    np.savez(out / f"checkpoint_day_{day:04d}.npz", step=np.array(step), day=np.array(float(day)))
    r = subprocess.run([sys.executable, str(_DIR / "ocean_heat.py"), str(out), "2", str(day)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    line = next(l for l in r.stdout.splitlines() if l.startswith("global ocean heat-storage"))
    fixed, live = (float(x.split()[0]) for x in line.split("thickness ")[1:])
    h0 = np.asarray(compute_layer_thickness(0 * eta1, H, z))
    dh = np.asarray(compute_layer_thickness(eta1, H, z)) - h0
    lat = np.degrees(np.asarray(mesh.latCell)); area = np.asarray(mesh.areaCell) * (wet > 0.5)
    rc = constants.rho_ocean * constants.c_sw / (day * 86400.0)
    want_fixed = rc * np.sum(h0.sum(1) * area) / area.sum()
    want_vol = rc * np.sum((T1 * dh).sum(1) * area) / area.sum()
    assert abs(want_fixed) > 10.0 and abs(want_vol) > 10.0
    # T1 is saved from a float32 rebuild, the script rebuilds T0 in float64: the
    # ~1e-6 K residual on a 4 km column gives ~3e-7 relative on the fixed rate
    assert fixed == pytest.approx(want_fixed, rel=2e-6)
    assert live - fixed == pytest.approx(want_vol, abs=0.02)
    row = next(l for l in r.stdout.splitlines() if l.startswith(" -30..-10"))
    rf, rl = (float(x) for x in row.split("|")[2].split("/"))
    m = (lat >= -30) & (lat < -10) & (wet > 0.5); am = area[m]
    assert rf == pytest.approx(rc * np.sum(h0[m].sum(1) * am) / am.sum(), rel=2e-6, abs=0.06)
    assert rl - rf == pytest.approx(rc * np.sum((T1[m] * dh[m]).sum(1) * am) / am.sum(), rel=2e-6, abs=0.11)


def test_ocean_heat_band_rows_keep_the_pole_cells(tmp_path):
    """Level-2 mesh with its two most poleward cells moved ONTO the poles; only
    those cells warm (10 K). The 60..90 and -90..-60 rows must report them (a
    half-open lat < 90 row dropped a cell centred on +90). The script runs in a
    subprocess with the same patched mesh, so its precision policy cannot leak."""
    import json
    import legoesm.grids.voronoi as vor
    from legoesm.forcing.analytical import qobs_sst_C
    from legoesm.ocean.init_mpas import REST_T_DEEP_C, rest_state_mpas_ocean
    from legoesm.ocean.vertical import create_ocean_z_star

    nlev, Hmax, day, step = 4, 4000.0, 2, 768
    base = vor.create_voronoi_mesh(2)
    latc = np.asarray(base.latCell).copy()
    poles = [int(np.argmax(latc)), int(np.argmin(latc))]
    latc[poles] = [np.pi / 2, -np.pi / 2]
    mesh = base._replace(latCell=latc)
    out = tmp_path / "out"; (out / "coupled").mkdir(parents=True)
    (out / "coupled" / "run_manifest.json").write_text(json.dumps(
        {"config": {"precision": "fp64", "resolved_config": {"cli_args": {"dt": 225.0}},
                    "coupled": {"ocean_nlev": nlev, "ocean_H_max_m": Hmax, "ocean_ic": "qobs"}}}))
    z = create_ocean_z_star(nlev, H_max=Hmax)
    lat = np.degrees(latc); area = np.asarray(mesh.areaCell)
    assert lat.max() == 90.0 and lat.min() == -90.0
    Ts = qobs_sst_C(lat)
    s0 = rest_state_mpas_ocean(mesh, z, T_water_init_C=Ts, T_deep=np.minimum(REST_T_DEEP_C, Ts),
                               H_max=Hmax, land_lat_threshold=90.0)
    T0, S0, H, wet = (np.array(f.data, dtype=np.float64) for f in (s0.T, s0.S, s0.H_bathy, s0.land_mask))
    wet[poles] = 1.0   # the rest-state IC marks |lat| >= threshold (90) as land
    T1 = T0.copy(); T1[poles, 0] += 10.0
    k = lambda n: f"ocean3d_.{n}.[<flat index 0>]"
    np.savez(out / f"coupled_day_{day:04d}.npz", **{k("T"): T1, k("S"): S0, k("eta"): 0 * T0[:, 0],
             k("H_bathy"): H, k("land_mask"): wet, "_atm_step": np.array(step)})
    np.savez(out / f"checkpoint_day_{day:04d}.npz", step=np.array(step), day=np.array(float(day)))
    code = ("import sys, runpy, numpy as np; import legoesm.grids.voronoi as v; m = v.create_voronoi_mesh(2); "
            "l = np.asarray(m.latCell).copy(); l[np.argmax(l)] = np.pi / 2; l[np.argmin(l)] = -np.pi / 2; "
            "v.create_voronoi_mesh = lambda lev: m._replace(latCell=l); sys.argv = sys.argv[1:]; "
            "sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0]); runpy.run_path(sys.argv[0], run_name='__main__')")
    r = subprocess.run([sys.executable, "-c", code, str(_DIR / "ocean_heat.py"), str(out), "2", str(day)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rows = {l.split("|")[0].strip(): float(l.split("|")[1]) for l in r.stdout.splitlines()
            if l.strip().startswith(("60..", "-90.."))}
    for key, i, band in (("60.. 90", poles[0], lat >= 60), ("-90..-60", poles[1], lat < -60)):
        want = 10.0 * area[i] / area[band & (wet > 0.5)].sum()
        assert want > 0.05
        assert rows[key] == pytest.approx(want, abs=0.01), key


def test_snapshot_rms_bins_keep_the_pole_cells():
    """Four cells in each polar 5-degree bin, one centred ON the pole: the bin
    must keep all four (MIN_CELLS_PER_BIN), so both polar bands are non-empty."""
    ev = _load("snapshot_zonal_rms")
    lat = np.array([-90.0, -89.0, -88.0, -87.0, 87.0, 88.0, 89.0, 90.0])
    x = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
    got = ev.snapshot_spatial_rms(x, lat, np.ones(8), np.ones(8, bool),
                                  bands=[(-90, -60), (60, 90)])
    np.testing.assert_allclose(got, np.sqrt(1.25), rtol=1e-12)


def test_find_key_nested():
    com = _load("_common")
    assert com.find_key({"a": {"b": {"ocean_nlev": 20}}}, "ocean_nlev") == 20
    assert com.find_key({"a": {}}, "x") is None


def test_ocean_heat_refuses_unrebuildable_runs():
    oh = _load("ocean_heat")
    oh.check_supported("qobs", np.full(4, 5200.0), 5200.0)
    with pytest.raises(ValueError, match="qobs"):
        oh.check_supported("rest", np.full(4, 5200.0), 5200.0)
    with pytest.raises(ValueError, match="geography"):
        oh.check_supported("qobs", np.full(4, 5200.0), 5200.0, geography="unused.nc")
    with pytest.raises(ValueError, match="partial-cell"):
        oh.check_supported("qobs", np.array([5200.0, 3000.0]), 5200.0)


def test_ocean_heat_refuses_checkpoint_of_another_day():
    """Paired by the atmosphere checkpoint's own step/day stamps, so a run
    whose setup reduced dt (30 d at 240 s = step 10800) is accepted."""
    oh = _load("ocean_heat")
    atm = {"step": np.array(10800), "day": np.array(30.0)}
    oh.check_ocean_day({"_atm_step": np.array(10800)}, atm, 30)
    with pytest.raises(ValueError, match="requested day 30"):
        oh.check_ocean_day({"_atm_step": np.array(11000)}, atm, 30)
    with pytest.raises(ValueError, match="requested day 60"):
        oh.check_ocean_day({"_atm_step": np.array(10800)}, atm, 60)


# ------------------------------------------------------- snapshot_zonal_rms
def test_ocean_heat_cli_between_two_checkpoints(tmp_path):
    """day_from: reference = that day's checkpoint, rate over (day - day_from).
    day 2 = T+1 K with SSH -1 m (not the IC's 0, so h_from is pinned), day 6 = T+3 K
    with SSH +2 m: fixed = rho*c*sum(h2*2 K)/(4 d), live = rho*c*sum(h6*T6 - h2*T2)/(4 d).
    A wet-mask change between the two checkpoints is refused."""
    import json
    from legoesm import constants
    from legoesm.forcing.analytical import qobs_sst_C
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.init_mpas import REST_T_DEEP_C, rest_state_mpas_ocean
    from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

    nlev, Hmax, dt = 4, 4000.0, 225.0
    out = tmp_path / "out"; (out / "coupled").mkdir(parents=True)
    def manifest(ic):
        (out / "coupled" / "run_manifest.json").write_text(json.dumps(
            {"config": {"precision": "fp64", "resolved_config": {"cli_args": {"dt": dt}},
                        "coupled": {"ocean_nlev": nlev, "ocean_H_max_m": Hmax, "ocean_ic": ic}}}))
    manifest("qobs")
    mesh = create_voronoi_mesh(2); z = create_ocean_z_star(nlev, H_max=Hmax)
    Ts = qobs_sst_C(np.degrees(np.asarray(mesh.latCell)))
    s0 = rest_state_mpas_ocean(mesh, z, T_water_init_C=Ts, T_deep=np.minimum(REST_T_DEEP_C, Ts),
                               H_max=Hmax, land_lat_threshold=90.0)
    T0, S0, H, wet = (np.array(f.data, dtype=np.float64) for f in (s0.T, s0.S, s0.H_bathy, s0.land_mask))
    k = lambda n: f"ocean3d_.{n}.[<flat index 0>]"

    def save(day, T, eta, mask, Hb=H, S=S0):
        np.savez(out / f"coupled_day_{day:04d}.npz", **{k("T"): T, k("S"): S, k("eta"): eta,
                 k("H_bathy"): Hb, k("land_mask"): mask, "_atm_step": np.array(int(day * 86400 / dt))})
        np.savez(out / f"checkpoint_day_{day:04d}.npz", step=np.array(int(day * 86400 / dt)),
                 day=np.array(float(day)))

    eta2, eta6 = np.full(T0.shape[0], -1.0), np.full(T0.shape[0], 2.0)
    save(2, T0 + 1.0, eta2, wet); save(6, T0 + 3.0, eta6, wet)
    cmd = [sys.executable, str(_DIR / "ocean_heat.py"), str(out), "2", "6", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    line = next(l for l in r.stdout.splitlines() if l.startswith("global ocean heat-storage"))
    assert "over days 2-6" in line
    fixed, live = (float(x.split()[0]) for x in line.split("thickness ")[1:])
    h2 = np.asarray(compute_layer_thickness(eta2, H, z))
    h6 = np.asarray(compute_layer_thickness(eta6, H, z))
    area = np.asarray(mesh.areaCell) * (wet > 0.5)
    rc = constants.rho_ocean * constants.c_sw / (4 * 86400.0)
    want_fixed = rc * np.sum(2.0 * h2.sum(1) * area) / area.sum()
    want_live = rc * np.sum((h6 * (T0 + 3.0) - h2 * (T0 + 1.0)).sum(1) * area) / area.sum()
    assert abs(want_fixed) > 10.0 and abs(want_live - want_fixed) > 10.0
    assert fixed == pytest.approx(want_fixed, rel=1e-6)
    assert live == pytest.approx(want_live, rel=1e-6, abs=0.02)
    mask2 = wet.copy(); mask2[0] = 1.0 - mask2[0]
    save(2, T0 + 1.0, eta2, mask2)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "wet mask differs" in r.stderr
    bad = T0 + 1.0; bad[np.flatnonzero(wet > 0.5)[0], 0] = np.nan
    save(2, bad, eta2, wet)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "day2 [False, True, True]" in r.stderr
    bad_eta = eta2.copy(); bad_eta[np.flatnonzero(wet > 0.5)[0]] = np.nan
    save(2, T0 + 1.0, bad_eta, wet)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "day2 [True, True, False]" in r.stderr
    save(2, T0 + 1.0, eta2, wet); save(6, T0 + 3.0, bad_eta + 3.0, wet)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "day6 [True, True, False]" in r.stderr
    bad_s = S0.copy(); bad_s[np.flatnonzero(wet > 0.5)[0], 0] = np.nan
    save(6, T0 + 3.0, eta6, wet, S=bad_s)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "day6 [True, False, True]" in r.stderr
    save(6, T0 + 3.0, eta6, wet); save(2, T0 + 1.0, eta2, wet, S=bad_s)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "day2 [True, False, True]" in r.stderr
    save(2, T0 + 1.0, eta2, wet); save(6, bad + 2.0, eta6, wet)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "day6 [False, True, True]" in r.stderr
    lat = np.degrees(np.asarray(mesh.latCell))
    dry = wet.copy(); dry[0] = 0.0; dry[lat >= 60.0] = 0.0   # NaN only in a dry cell; 60-90N all land
    nan_dry = lambda a: np.where(np.arange(a.shape[0]).reshape((-1,) + (1,) * (a.ndim - 1)) == 0, np.nan, a)
    save(2, nan_dry(T0 + 1.0), nan_dry(eta2), dry, S=nan_dry(S0))
    save(6, nan_dry(T0 + 3.0), nan_dry(eta6), dry, S=nan_dry(S0))
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "nan" not in r.stdout.lower() and "  60.. 90 | no wet cells" in r.stdout
    save(2, T0 + 1.0, eta2, np.where(np.arange(wet.size) == 0, np.nan, wet))
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "values other than 0/1" in r.stderr
    save(2, (T0 + 1.0)[:-1], eta2, wet); save(6, (T0 + 3.0)[:-1], eta6, wet)   # both T one cell short
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "bad ocean shapes day6: {'T'" in r.stderr
    r = subprocess.run(cmd[:-1], capture_output=True, text=True)              # rebuilt-IC path too
    assert r.returncode != 0 and "bad ocean shapes day6: {'T'" in r.stderr
    save(6, T0 + 3.0, eta6, wet); r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "bad ocean shapes day2: {'T'" in r.stderr
    for d in ("6", "0"):
        r = subprocess.run(cmd[:-1] + [d], capture_output=True, text=True)
        assert r.returncode != 0 and "day_from" in r.stderr
    save(2, T0 + 1.0, eta2, wet); manifest("rest")      # not Qobs: no IC rebuild needed between checkpoints
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(cmd[:-1], capture_output=True, text=True)
    assert r.returncode != 0 and "ocean_ic='qobs' only" in r.stderr


def test_ocean_heat_cli_partial_cell_checkpoints(tmp_path, mesh):
    """60 m columns (cutting the 10/105/200 m ladder) south of 20N, full 315 m north of it, land north of 60N."""
    import json
    from legoesm import constants

    out = tmp_path / "out"
    (out / "coupled").mkdir(parents=True)
    (out / "coupled" / "run_manifest.json").write_text(json.dumps(
        {"config": {"precision": "fp64", "atmosphere": {"geography": "unused.nc"},
                    "coupled": {"ocean_nlev": 3, "ocean_H_max_m": 315.0,
                                "ocean_ic": "deepmip_eocene"},
                    "resolved_physics": {"ocean": {"min_water_column_m": 0.5}}}}))
    lat = np.degrees(np.asarray(mesh.latCell))
    shallow, land, shoal = lat < 20.0, lat >= 60.0, lat < -60.0
    H = np.where(shallow, 60.0, 315.0)
    full = np.where(shallow[:, None], [10.0, 50.0, 0.0], [10.0, 105.0, 200.0])
    k = lambda name: f"ocean3d_.{name}.[<flat index 0>]"
    T, h = {}, {}
    # The shoal's SSH leaves 0.2 m of water on day 2, below the 0.5 m minimum column.
    for day, eta0, t in ((2, -6.0, [10.0, 4.0, 70.0]), (6, 12.0, [14.0, 8.0, 90.0])):
        eta = np.where(shoal & (day == 2), -59.8, eta0)
        T[day] = np.tile(t, (lat.size, 1))
        T[day][shallow, 2] = 1000.0 * day      # below the seabed: must not reach any number
        T[day][land] = -500.0 * day            # land: likewise
        h[day] = full * (np.maximum(H + eta, 0.5) / H)[:, None]
        np.savez(out / f"coupled_day_{day:04d}.npz", _atm_step=day, **{
            k("T"): T[day], k("S"): np.full((lat.size, 3), 35.0), k("eta"): eta,
            k("H_bathy"): H, k("land_mask"): (~land).astype(float),
        })
        np.savez(out / f"checkpoint_day_{day:04d}.npz", step=day, day=float(day))

    cmd = [sys.executable, str(_DIR / "ocean_heat.py"), str(out), "3", "6", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    area = np.asarray(mesh.areaCell) * ~land
    scale = constants.rho_ocean * constants.c_sw / (4 * 86400.0)
    rate = lambda h1: scale * np.sum((h1 * T[6] - h[2] * T[2]).sum(1) * area) / area.sum()
    line = next(l for l in r.stdout.splitlines() if l.startswith("global ocean heat-storage"))
    got = [float(x.split()[0]) for x in line.split("thickness ")[1:]]
    assert got == pytest.approx([rate(h[2]), rate(h[6])], abs=0.006)

    bands = {l.split("|")[0].strip(): l.split("|")[-1].split()
             for l in r.stdout.splitlines() if ".." in l.split("|")[0] and "no wet cells" not in l}
    deep = {name: levels[2] for name, levels in bands.items()}
    assert set(deep.values()) == {"dry", "+20.00"}      # never the 1000 K/day set below the seabed
    assert all(levels[:2] == ["+4.00", "+4.00"] for levels in bands.values())


def test_far_from_ridge_wraps_longitude():
    ev = _load("snapshot_zonal_rms")
    got = ev.far_from_ridge(np.array([0.0, 29.0, 31.0, 331.0, 329.0, 180.0]), 0.0)
    np.testing.assert_array_equal(got, [False, False, True, False, True, True])
    np.testing.assert_array_equal(ev.far_from_ridge(np.array([350.0, 10.0, 60.0]), 20.0), [False, False, True])


def test_snapshot_rms_wave_one_and_zonally_uniform(mesh):
    ev = _load("snapshot_zonal_rms")
    lat = np.degrees(np.asarray(mesh.latCell)); lon = np.asarray(mesh.lonCell)
    area = np.asarray(mesh.areaCell); sel = np.ones(lat.size, bool)
    assert np.all(ev.snapshot_spatial_rms(np.full(lat.size, 7.0), lat, area, sel) < 1e-9)
    A = 2.0
    got = ev.snapshot_spatial_rms(A * np.cos(lon), lat, area, sel)
    np.testing.assert_allclose(got[1:-1], A / np.sqrt(2.0), rtol=EDDY_RTOL)


def test_snapshot_rms_refuses_empty_band(mesh):
    ev = _load("snapshot_zonal_rms")
    lat = np.degrees(np.asarray(mesh.latCell)); area = np.asarray(mesh.areaCell)
    with pytest.raises(ValueError, match="empty band"):
        ev.snapshot_spatial_rms(np.ones(lat.size), lat, area, lat < 0)


# ----------------------------------------------------------------- snap_maps
def test_panel_wind_is_snapshot_reconstruction(mesh):
    sm = _load("snap_maps")
    U, nlev = 15.0, 32
    lat = np.asarray(mesh.latCell)
    ck = {"T": np.tile(200.0 + np.arange(nlev), (lat.size, 1)), "p_s": np.full(lat.size, 1.0e5),
          # only the LOWEST level carries the wind: a wrong level index maps zero
          "u": np.where(np.arange(nlev) == nlev - 1, _solid_body_edge_u(mesh, U, nlev), 0.0),
          # a stale accumulator that must NOT be what is mapped
          "land_win_n": np.array(1.0), "land_win_sum_u_lowest": np.full(lat.size, -99.0)}
    f = sm.panel_fields(ck, mesh)
    mid = np.abs(np.degrees(lat)) < 60
    np.testing.assert_allclose(f[2][mid], U * np.cos(lat[mid]), atol=PANEL_ATOL)
    np.testing.assert_array_equal(f[0], 200.0 + nlev - 1)   # lowest level
    np.testing.assert_array_equal(f[3], 220.0)              # level 20
    np.testing.assert_array_equal(f[1], 1000.0)             # Pa -> hPa
    ck["T"] = ck["T"].copy(); ck["T"][0, -1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sm.panel_fields(ck, mesh)


# ------------------------------------------------------------- report sbatch
def test_report_sbatch_maps_only_numbered_days_up_to_n(tmp_path):
    out = tmp_path / "run" / "out"; (out / "coupled").mkdir(parents=True)
    for d in ("0030", "0060", "0090", "final", "0030_backup"):
        (out / f"checkpoint_day_{d}.npz").write_text("")
    wt = tmp_path / "wt"; (wt / "packages" / "core").mkdir(parents=True); (wt / "src").mkdir()
    diag = tmp_path / "diag"; diag.mkdir()
    for g in (wt, diag):
        subprocess.run(["git", "init", "-q", str(g)], check=True)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["-C", str(wt), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    sha = subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    py = tmp_path / "py"   # stub interpreter: answers the manifest read, echoes every other call
    # the manifest's package_path is a FILE inside the imported tree; the
    # report resolves the tree's root from it (not from the launch directory)
    py.write_text('#!/bin/bash\nif [ "$1" = -c ]; then echo %s %s False; else echo "CALL $*"; fi\n'
                  % (wt / "packages" / "core" / "stamp.py", sha))
    py.chmod(0o755)
    # minimal PATH plus the directory holding git (not in /usr/bin on every cluster)
    env = {"PATH": f"/usr/bin:/bin:{pathlib.Path(shutil.which('git')).parent}", "DIAG_DIR": str(diag)}
    # "0060" must mean day 60 (bash would read a leading-zero number as octal)
    r = subprocess.run(["bash", str(_SBATCH), str(out), "0060", "5", "0.0", str(py)], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert f"model code {wt.resolve()} @" in r.stdout
    assert any("zonal_state.py" in l and "checkpoint_day_0060.npz 5 60" in l for l in r.stdout.splitlines())
    maps = [l for l in r.stdout.splitlines() if "snap_maps.py" in l]
    assert len(maps) == 1 and "day_0030" in maps[0] and "day_0060" in maps[0]
    assert "day_0090" not in maps[0] and "final" not in maps[0] and "backup" not in maps[0]
    # a run the manifest records as launched from a dirty tree is refused
    py.write_text(py.read_text().replace(" False;", " True;"))
    r = subprocess.run(["bash", str(_SBATCH), str(out), "60", "5", "0.0", str(py)], capture_output=True,
                       text=True, env=env)
    assert r.returncode != 0 and "dirty tree" in r.stderr
    py.write_text(py.read_text().replace(" True;", " False;"))
    # a run worktree that moved off the run's commit is refused
    subprocess.run(git + ["-C", str(wt), "commit", "-q", "--allow-empty", "-m", "y"], check=True)
    r = subprocess.run(["bash", str(_SBATCH), str(out), "60", "5", "0.0", str(py)], capture_output=True,
                       text=True, env=env)
    assert r.returncode != 0 and "not at the run's commit" in r.stderr
    # a tree without src/ is refused, never run with a broken PYTHONPATH
    (wt / "src").rmdir()
    r = subprocess.run(["bash", str(_SBATCH), str(out), "60", "5", "0.0", str(py)], capture_output=True,
                       text=True, env=env)
    assert r.returncode != 0 and "has no packages/ and src/" in r.stderr


def test_report_sbatch_parses_and_requires_diag_dir():
    assert subprocess.run(["bash", "-n", str(_SBATCH)]).returncode == 0
    r = subprocess.run(["bash", str(_SBATCH), "/nonexistent", "30"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "DIAG_DIR" in r.stderr


# ---------------------------------------------------------------- polar_heat_budget
_PLAT = np.array([-90.0, -80.0, -65.0, 0.0, 65.0, 80.0, 90.0])
_PAREA = np.array([0.5, 1.0, 3.0, 5.0, 3.0, 1.0, 0.5])


def test_polar_budget_recovers_imposed_nonradiative_heating():
    """Q_rad varying by time, cell and level: residual = dT/dt - mean of the two
    area-weighted end-point Q_rad, and |dQ| = their difference."""
    pb = _load("polar_heat_budget")
    days = [0, 30, 50]                                  # unequal intervals: a fixed divisor fails
    rng = np.random.default_rng(0)
    q_cell = rng.uniform(-3.0, 1.0, (3, 7, 5))          # K/day, per time, cell, level
    rate = -0.5
    stats = [pb.cap_stats(np.full((7, 5), 200.0 + rate * d), q_cell[j] / 86400.0, _PLAT, _PAREA, 160.0)
             for j, d in enumerate(days)]
    tm, qm = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
    dtdt, qmid, res, dq = pb.budget(days, tm, qm)
    m = _PLAT >= 60.0                                   # cap (60, 90) incl. the pole cell
    qcap = np.array([(_PAREA[m] @ q_cell[j][m]) / _PAREA[m].sum() for j in range(3)])
    np.testing.assert_allclose(dtdt[:, 2], rate, rtol=1e-12)
    np.testing.assert_allclose(qmid[:, 2], 0.5 * (qcap[1:] + qcap[:-1]), rtol=1e-12)
    np.testing.assert_allclose(res[:, 2], rate - 0.5 * (qcap[1:] + qcap[:-1]), rtol=1e-12)
    np.testing.assert_allclose(dq[:, 2], np.abs(np.diff(qcap, axis=0)), rtol=1e-12)
    with pytest.raises(ValueError, match="must increase"):
        pb.budget([0, 0], tm[:2], qm[:2])


def test_polar_cap_stats_min_floor_share_and_both_poles():
    pb = _load("polar_heat_budget")
    T = np.full((7, 5), 200.0); T[1, 0] = 155.0; T[6, 1] = 150.0   # 80S top; north-pole cell k=1
    tm, _, tmin, cold = pb.cap_stats(T, np.zeros((7, 5)), _PLAT, _PAREA, 160.0)
    # caps: (-90,-70), (-90,-60), (60,90), (70,90)
    assert tmin[0, 0] == 155.0 and tmin[2, 0] == 200.0
    assert tmin[3, 1] == 150.0 and tmin[2, 1] == 150.0           # +90 cell is inside the northern caps
    np.testing.assert_allclose(cold[:, 0], [1.0 / 1.5, 1.0 / 4.5, 0.0, 0.0])
    np.testing.assert_allclose(cold[:, 1], [0.0, 0.0, 0.5 / 4.5, 0.5 / 1.5])
    np.testing.assert_allclose(tm[1, 0], (0.5 * 200.0 + 155.0 + 3 * 200.0) / 4.5)


@contextlib.contextmanager
def _precision_restored():
    """Put back the process-wide precision policy, module overrides and x64 flag."""
    import jax
    from legoesm.core.precision import (clear_module_overrides, get_module_overrides, get_policy,
                                        set_module_override, set_policy)
    policy, overrides, x64 = get_policy(), get_module_overrides(), jax.config.jax_enable_x64
    try:
        yield
    finally:
        set_policy(policy)
        clear_module_overrides()
        for module, roles in overrides.items():
            set_module_override(module, **roles)
        jax.config.update("jax_enable_x64", x64)


def test_polar_cli_refuses_mixed_vertical_grids(tmp_path, mesh):
    import json
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    pb = _load("polar_heat_budget")
    n = np.asarray(mesh.latCell).size
    (tmp_path / "coupled").mkdir()
    (tmp_path / "coupled" / "run_manifest.json").write_text(json.dumps({"precision": "fp64"}))
    (tmp_path / "experiment_config.json").write_text(json.dumps({"rrtmgp_gas_tables": "full"}))
    for d, a_top in ((30, 0.002), (60, 0.003)):
        np.savez(tmp_path / f"checkpoint_day_{d:04d}.npz", T=np.full((n, 5), 200.0),
                 physstate_rad_heating=np.zeros((n, 5)), p_s=np.full(n, 1.0e5), day=np.array(float(d)),
                 meta_vgrid=np.array([[a_top, 0.01, 0.02, 0.03, 0.04, 0.0], [0, 0, 0, 0, 0.5, 1.0]]))
    with _precision_restored():
        set_policy(PrecisionPolicy.fp32())              # known start, so the restore is checkable
        with _precision_restored():
            with pytest.raises(ValueError, match="different vertical grid"):
                pb.main([str(tmp_path), "3", "30", "60"])   # applies the run's fp64 policy
        assert get_policy() == PrecisionPolicy.fp32()


def test_polar_level_pressure_from_hybrid_pair():
    pb = _load("polar_heat_budget")
    vg = np.array([[0.002, 0.01, 0.0], [0.0, 0.0, 1.0]])   # A_half, B_half
    np.testing.assert_allclose(pb.level_pressure_hpa(vg, 1.0e5, 9.0e4), [6.0, 455.0])


def test_polar_table_floor_read_from_active_lookup(tmp_path, monkeypatch):
    import xarray as xr
    from legoesm.atmosphere.physics.radiation.rrtmgp import rrtmgp
    pb = _load("polar_heat_budget")
    assert pb.table_floor_k("full") == 160.0
    with pytest.raises(ValueError, match="names no file"):
        pb.table_floor_k("reduced")
    f = tmp_path / "lw.nc"
    xr.Dataset({"temp_ref": ("temperature", np.array([170.0, 150.0, 300.0]))}).to_netcdf(f)
    monkeypatch.setattr(rrtmgp, "gas_table_files", lambda tables: (str(f), ""))
    assert pb.table_floor_k("any") == 150.0


# --- sponge_ke -------------------------------------------------------------------
# Ridge ctrl run log (2026-12-07): "MPAS top sponge ON: coeff=0.20/day above
# sigma=0.047 (top-level decay 0.99949/step)" at dt 225 s on CAM6 L32.
SPONGE_LOGGED_TOP_DECAY = 0.99949


def test_sponge_rate_reproduces_the_run_log_and_stops_at_sigma_top():
    from legoesm.grids.vertical import make_cam6_l32_levels

    sk = _load("sponge_ke")
    coord = make_cam6_l32_levels()
    k = sk.sponge_rate_per_s(coord.sigma_full, 0.2, 0.0471)
    assert abs(np.exp(-k[0] * 225.0) - SPONGE_LOGGED_TOP_DECAY) < 5e-6
    sig = np.asarray(coord.sigma_full)
    assert np.all(k[sig >= 0.0471] == 0.0) and np.all(k[sig < 0.0471] > 0.0)


def test_sponge_ke_loss_equals_energy_removed_by_one_decay_step(mesh):
    """Per level, instrument x dt == (1 - d_k^2) E_k(u): the model multiplies u by d_k =
    exp(-k dt) and the TRiSK KE is quadratic in u, so E_k(d u) = d_k^2 E_k(u)."""
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    from legoesm.grids.vertical import make_cam6_l32_levels

    sk = _load("sponge_ke")
    coord, dt, rng = make_cam6_l32_levels(), 225.0, np.random.default_rng(0)
    u = rng.normal(0.0, 30.0, (mesh.nEdges, coord.n_levels))
    ps = 1.0e5 + rng.normal(0.0, 1500.0, mesh.nCells)
    d = np.exp(-sk.sponge_rate_per_s(coord.sigma_full, 0.2, 0.0471) * dt)
    area = np.asarray(mesh.areaCell); dp = np.asarray(coord.layer_thickness_dp(jnp.asarray(ps)))
    ke = np.asarray(kinetic_energy_cell_3d(jnp.asarray(u), mesh))
    e_lev = np.sum(area[:, None] * ke * dp, axis=0) / constants.g / area.sum()
    got = sk.sponge_ke_loss(u, ps, mesh, coord, 0.2, 0.0471, dt) * dt
    np.testing.assert_allclose(got, (1.0 - d**2) * e_lev, rtol=1e-9, atol=1e-12)
    assert got[0] > 0 and got[-1] == 0.0


def test_sponge_ke_loss_uniform_normal_wind_matches_hand_profile(mesh):
    """u_e = U everywhere gives TRiSK K = U^2 (sum_e dc*dv/4 = cell area), so level k loses
    U^2 (1 - exp(-2 k_k dt))/dt dp_k/g, with the sin^2 taper written out here and dp from the
    raw A/B table at p_s != p_ref. sigma_top 0.3 reaches hybrid layers with dB != 0."""
    from legoesm import constants
    from legoesm.grids.vertical import CAM6_L32_HYAI, CAM6_L32_HYBI, CAM6_L32_P0, make_cam6_l32_levels

    sk = _load("sponge_ke")
    coord, dt, U, ps, top, kmax = make_cam6_l32_levels(), 225.0, 40.0, 9.0e4, 0.3, 0.2
    sig = np.asarray(coord.sigma_full, np.float64)
    k = kmax / 86400.0 * np.sin(0.5 * np.pi * np.clip((top - sig) / top, 0.0, 1.0)) ** 2
    dB = np.diff(CAM6_L32_HYBI)
    assert np.any((k > 0) & (dB > 0))
    dp = np.diff(CAM6_L32_HYAI) * CAM6_L32_P0 + dB * ps
    hand = (1.0 - np.exp(-2.0 * k * dt)) / dt * U**2 * dp / constants.g
    got = sk.sponge_ke_loss(np.full((mesh.nEdges, coord.n_levels), U), np.full(mesh.nCells, ps),
                            mesh, coord, kmax, top, dt)
    on = hand > 0
    assert np.array_equal(got > 0, on)
    np.testing.assert_allclose(got[on], hand[on], rtol=1e-3)   # measured 6.4e-4 on level 3 (planar edge kites)


@pytest.mark.parametrize("cfg, msg", [
    ({"sponge_enabled": False, "grid": {"grid_type": "mpas", "resolution": 3}, "dycore": {"dt": 225.0}}, "sponge_enabled"),
    ({"sponge_enabled": True, "sponge_coeff_per_day": 0.2, "sponge_sigma_top": 0.0471,
      "grid": {"grid_type": "latlon", "resolution": 3}, "dycore": {"dt": 225.0}}, "grid_type"),
    ({"sponge_enabled": True, "sponge_coeff_per_day": 0.2, "sponge_sigma_top": 0.0471,
      "grid": {"grid_type": "mpas", "resolution": 3}, "dycore": {"dt": 225.0}},
     "regenerated its mesh"),   # #2900: a regenerated mesh's cell order is not portable
])
def test_sponge_ke_cli_refuses_unmeasurable_runs(tmp_path, cfg, msg):
    import json

    sk = _load("sponge_ke")
    (tmp_path / "experiment_config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match=msg):
        sk.main([str(tmp_path), "390"])


def _sponge_run(tmp_path, sha_override=None):
    """A level-2 run directory on a SAVED, hash-pinned mesh, one checkpoint."""
    import json
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.grids.vertical import make_cam6_l32_levels
    from legoesm.grids.voronoi_mesh_file import save_voronoi_mesh

    from legoesm.runtime.precision import apply_precision

    with _precision_restored():   # the mesh in the dtypes the fp64 run loads it with
        apply_precision("fp64")
        mesh = create_voronoi_mesh(2)
        sha = save_voronoi_mesh(mesh, tmp_path / "mesh.npz", resolution=2)
    out = tmp_path / "out"; (out / "coupled").mkdir(parents=True)
    (out / "experiment_config.json").write_text(json.dumps(
        {"sponge_enabled": True, "sponge_coeff_per_day": 0.2, "sponge_sigma_top": 0.0471,
         "vertical_coord": "cam_l32", "dycore": {"dt": 225.0},
         "grid": {"grid_type": "mpas", "resolution": 2, "mpas_mesh_file": str(tmp_path / "mesh.npz"),
                  "mpas_mesh_sha256": sha_override or sha}}))
    (out / "coupled" / "run_manifest.json").write_text(json.dumps(
        {"config": {"precision": "fp64"}, "legoESM": {"commit": "abc123runcommit"}}))
    coord = make_cam6_l32_levels()
    np.savez(out / "checkpoint_day_0010.npz", day=np.array(10.0),
             u=np.full((mesh.nEdges, coord.n_levels), 20.0), p_s=np.full(mesh.nCells, 1.0e5),
             meta_vgrid=np.stack([np.asarray(coord.A_half, np.float64),
                                  np.asarray(coord.B_half, np.float64)]))
    return out


def test_sponge_ke_cli_reads_pinned_mesh_and_stamps_provenance(tmp_path):
    """#2900: the KE is computed on the run's own hash-pinned mesh, and the output carries
    the probe SHA, the run commit and the sha256 of the config and every checkpoint read."""
    import hashlib
    out = _sponge_run(tmp_path)
    r = subprocess.run([sys.executable, str(_DIR / "sponge_ke.py"), str(out), "10"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    ck_sha = hashlib.sha256((out / "checkpoint_day_0010.npz").read_bytes()).hexdigest()
    cfg_sha = hashlib.sha256((out / "experiment_config.json").read_bytes()).hexdigest()
    assert "provenance: probe " in r.stdout and "abc123runcommit" in r.stdout
    assert ck_sha in r.stdout and cfg_sha in r.stdout
    assert "KE loss" in r.stdout


def test_sponge_ke_cli_refuses_a_mesh_file_of_another_hash(tmp_path):
    out = _sponge_run(tmp_path, sha_override="0" * 64)
    r = subprocess.run([sys.executable, str(_DIR / "sponge_ke.py"), str(out), "10"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "sha" in r.stderr.lower()

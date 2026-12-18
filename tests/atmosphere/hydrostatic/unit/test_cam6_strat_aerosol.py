"""CAM prescribed stratospheric aerosol: zonal-mean file reader (synthetic file, known answers) and CAM's
tropopause cut (hard limit vs the CAM6 translation; recorded gap and gradient at the smooth default)."""
import hashlib
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as clim

FIX = Path(__file__).parents[2] / "radiation" / "oracle_fixtures"
NAME = "ozone_strataero_WACCM_L70_zm5day_18500101-20150103_CMIP6ensAvg_c180923.nc"
NLEV, NLAT = 3, 5
HYAM, HYBM, P0 = np.array([0.05, 0.1, 0.0]), np.array([0.0, 0.3, 0.9]), 1.0e5
DATES = (19781227, 19790101, 19790106, 19790111)
HARD = clim.Cam6StratAerosolConfig(use_chemtrop=False, cut_width_pa=0.0)


@pytest.fixture()
def strat(tmp_path, monkeypatch):
    path = tmp_path / NAME
    lat = np.linspace(-90.0, 90.0, NLAT)
    pat = 1.0 + 0.25 * np.arange(NLAT)
    ps = 9.5e4 + 1.0e3 * pat
    pin = P0 * HYAM[:, None] + ps[None] * HYBM[:, None]
    with netCDF4.Dataset(path, "w") as d:
        for n, s in (("time", len(DATES)), ("lev", NLEV), ("lat", NLAT)):
            d.createDimension(n, s)
        for n, v in (("lat", lat), ("hyam", HYAM), ("hybm", HYBM)):
            d.createVariable(n, "f8", ("lev",) if n.startswith("hy") else (n,))[:] = v
        d.createVariable("P0", "f8", ())[...] = P0
        d.createVariable("date", "i4", ("time",))[:] = DATES
        d.createVariable("datesec", "i4", ("time",))[:] = 0
        d.createVariable("PS", "f8", ("time", "lat"))[:] = np.broadcast_to(ps, (len(DATES), NLAT))
        for k, (_, v) in enumerate(clim.STRAT_MASS_FIELDS + clim.STRAT_DIAMETER_FIELDS):
            d.createVariable(v, "f8", ("time", "lev", "lat"))[:] = (
                (k + 1) * np.arange(1, len(DATES) + 1)[:, None, None] * pat[None, None] * pin[None] / P0)
    monkeypatch.setitem(clim.STRAT_SHA256, NAME, hashlib.sha256(path.read_bytes()).hexdigest())
    return path, lat, pat, ps


def test_serial_reader_known_answers_and_refuses_times_outside_the_file(strat):
    path, lat, pat, ps = strat
    lat_c = np.deg2rad(np.array([lat[1], 0.5 * (lat[2] + lat[3])]))
    pat_c, ps_c = np.array([pat[1], 0.5 * (pat[2] + pat[3])]), np.array([ps[1], 0.5 * (ps[2] + ps[3])])
    f = clim.open_strat_aerosol_file(path, lat_c, cyclic=False)
    np.testing.assert_allclose(f.times[:2], [365.0 * 1978 + 360.0, 365.0 * 1979 + 0.0])
    t = clim.serial_noleap_days(1979, 0.0 + 0.2 * 5.0)  # one fifth from record 2 to record 3
    held, aer = clim.strat_aerosol_forcing(f, t)
    assert held[0] == (1, 2)
    pin = P0 * HYAM[None] + ps_c[:, None] * HYBM[None]
    pmid = jnp.asarray(0.5 * (pin[:, 1:] + pin[:, :-1]))
    mass, radius = clim.strat_aerosol_at_model_levels(aer, f, pmid, jnp.ones_like(pmid))
    # column 0 sits on a file latitude: exact; column 1 lies between two (field x pressure is not linear there)
    for k, (name, _) in enumerate(clim.STRAT_MASS_FIELDS):
        np.testing.assert_allclose(mass[name][0], (k + 1) * 2.2 * pat_c[0] * np.asarray(pmid[0]) / P0, rtol=1e-12)
    for k, (name, _) in enumerate(clim.STRAT_DIAMETER_FIELDS):
        np.testing.assert_allclose(radius[name][0], 0.5 * (k + 4) * 2.2 * pat_c[0] * np.asarray(pmid[0]) / P0, rtol=1e-12)
    assert np.isfinite(np.asarray(mass["VOLC_MMR1"][1])).all() and float(mass["VOLC_MMR1"][1, 0]) > 0.0
    for bad in (clim.serial_noleap_days(1978, 300.0), clim.serial_noleap_days(1979, 10.0)):
        with pytest.raises(ValueError, match="outside the file"):
            clim.strat_aerosol_forcing(f, bad)
    assert clim.strat_aerosol_forcing(f, t + 1.0, held)[0] is held


def test_cyclic_reader_wraps(strat, monkeypatch):
    path, lat, _pat, _ps = strat
    f = clim.open_strat_aerosol_file(path, np.deg2rad(lat[:1]), cyclic=False)
    cyc = f._replace(times=np.array([0.0, 100.0, 200.0, 360.0]), cyclic=True)
    held, aer = clim.strat_aerosol_forcing(cyc, 362.5)
    assert held[0] == (3, 0) and float(aer["fact1"]) == pytest.approx((365.0 - 362.5) / 5.0)


def _cut_fixture():
    f = np.load(FIX / "cam6_strat_aerosol_cut.npz")
    lev0 = np.where(f["trop_lev_fortran"] < 0, -1, f["trop_lev_fortran"] - 1)
    return f, jnp.asarray(f["pmid"]), jnp.asarray(f["lat"]), jnp.asarray(lev0)


def test_hard_cut_is_cam():
    f, pmid, lat, lev = _cut_fixture()
    keep = np.asarray(clim.strat_aerosol_keep(pmid, lat, lev, HARD))
    np.testing.assert_array_equal(keep[None] * f["mass"], f["mass_out"])
    kept = f["mass_out"] > 0.0  # CAM zeroes the radius with the mass; the port leaves it (optics are mass x table)
    np.testing.assert_array_equal((0.5 * f["diameter"])[kept], f["radius_out"][kept])
    tropical = np.abs(np.rad2deg(np.asarray(lat))) <= 50.0
    assert 0.1 < keep.mean() < 0.9 and (keep[(np.asarray(lev) < 0) & tropical] == 0.0).all()


def test_chemtrop_branch_cuts_at_the_tropopause_layer_everywhere():
    _f, pmid, lat, lev = _cut_fixture()
    keep = np.asarray(clim.strat_aerosol_keep(pmid, lat, lev, HARD._replace(use_chemtrop=True)))
    k = np.arange(pmid.shape[1])[None, :]
    np.testing.assert_array_equal(keep, (k < np.asarray(lev)[:, None]).astype(float))
    polar = np.abs(np.rad2deg(np.asarray(lat))) > 50.0
    assert (keep[polar] != np.asarray(clim.strat_aerosol_keep(pmid, lat, lev, HARD))[polar]).any()


@pytest.mark.parametrize("chem", [False, True])
def test_recorded_gap_at_the_default_width(chem):
    """Per column: (smooth - CAM) kept fraction summed over layers, stored with the test."""
    _f, pmid, lat, lev = _cut_fixture()
    cfg = clim.Cam6StratAerosolConfig(use_chemtrop=chem)
    hard = clim.strat_aerosol_keep(pmid, lat, lev, cfg._replace(cut_width_pa=0.0))
    soft = clim.strat_aerosol_keep(pmid, lat, lev, cfg)
    gap = np.asarray(jnp.sum(soft - hard, axis=1))
    assert (gap <= 0.0).all() and (gap < 0.0).any()  # the ramp only removes aerosol just above the cut
    path = FIX / "cam6_strat_aerosol_cut_gaps.json"
    stored = json.loads(path.read_text()) if path.exists() else {}
    key = f"chemtrop_{chem}"
    if os.environ.get("LEGOESM_WRITE_GAPS"):
        stored[key] = gap.tolist()
        path.write_text(json.dumps(stored))
    np.testing.assert_allclose(gap, np.asarray(stored[key]), rtol=1e-6, atol=1e-12)


def test_gradient_through_the_cut_at_the_default():
    cfg = clim.Cam6StratAerosolConfig(use_chemtrop=False)
    lat, lev = jnp.asarray([1.2, 0.1]), jnp.asarray([0, 2])  # polar column: 300 hPa cut; tropical: layer 2

    def fn(p):
        return jnp.sum(clim.strat_aerosol_keep(p, lat, lev, cfg) * jnp.asarray([[1.0, 2.0, 3.0]]))
    p = jnp.asarray([[2.0e4, 2.96e4, 4.0e4], [1.0e4, 1.95e4, 2.0e4]])
    g = jax.grad(fn)(p)
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.abs(g[0, 1])) > 0.0 and float(jnp.abs(g[1, 1])) > 0.0
    check_grads(fn, (p,), order=1, modes=["rev"], rtol=1e-4)

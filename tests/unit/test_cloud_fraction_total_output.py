"""Total layer cloud fraction output: monthly 3-D ``cl`` and the checkpoint
``cloud_fraction_total``.

The checkpointed ``physstate_cloud_fraction`` is only the CLUBB liquid
fraction.  The total layer cloud fraction (the field whose maximum-random
overlap is ``clt``) now reaches (1) the MPAS-lane monthly CMOR feed as the
3-D ``cl`` [%] on plev19 and (2) the MPAS checkpoint as
``cloud_fraction_total`` [0-1].  Both read
``DiagnosticCollector.cloud_fraction_layers`` -- the same call ``clt`` uses --
so the tests pin that they agree with ``clt`` and with each other.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from legoesm.atmosphere.physics.clouds.config import build_cloud_config
from legoesm.diagnostics.cloud_overlap import maximum_random_overlap
from legoesm.driver.diagnostics import DiagnosticCollector
from legoesm.driver.model_driver import ModelDriver
from legoesm.grids.factory import create_grid

NLEV = 6


@pytest.fixture(scope="module")
def mesh():
    # Level-2 SCVT mesh = 162 cells; cheap, exercises the real IDW regrid.
    return create_grid("mpas", 2, lloyd_iterations=10)


def _collector(mesh, cloud_config):
    sigma_full = np.linspace(0.05, 0.98, NLEV)
    dc = DiagnosticCollector(
        nlev=NLEV, sigma_full=sigma_full,
        dsigma=np.full(NLEV, 1.0 / NLEV),
        experiment_id="amip", monthly_means=True, cmip_output=True,
        n_days=30, cmip_resolution_deg=10.0, start_year=1979,
        cloud_config=cloud_config,
    )
    dc.set_cmip_grid_info(grid_type="mpas", grid=mesh, start_year=1979)
    return dc, sigma_full


def _fields(mesh, sigma_full):
    """Partly cloudy columns (mid-level condensate, heaviest in the tropics)."""
    latc = np.asarray(mesh.latCell)
    n = int(mesh.nCells)
    T = 250.0 + 40.0 * sigma_full[None, :] + 10.0 * np.cos(latc)[:, None]
    q_v = 1.0e-3 * (1.0 - sigma_full)[None, :] * np.ones((n, 1))
    vert = np.exp(-((sigma_full - 0.55) ** 2) / 0.02)
    q_c = 3.0e-4 * vert[None, :] * np.cos(latc)[:, None] ** 2
    return dict(T=T, p_s=np.full(n, 1.0e5), q_v=q_v, q_c=q_c,
                lat_deg=np.degrees(latc), phis=np.zeros(n),
                precip=np.full(n, 2.0e-5))


def _feed(dc, f, **kw):
    return dc.feed_cmip_accumulators_native(
        15.0, T=f["T"], p_s=f["p_s"], lat_deg=f["lat_deg"], q_v=f["q_v"],
        precip=f["precip"], phis=f["phis"], **kw)


def _mean_3d(dc, name):
    for month in dc._spatial_monthly._data_3d.values():
        if name in month:
            total, count = month[name]
            return np.asarray(total, dtype=float) / max(float(count), 1.0)
    return None


def _mean_2d(dc, name):
    for month in dc._spatial_monthly._data_2d.values():
        if name in month:
            total, count = month[name]
            return np.asarray(total, dtype=float) / max(float(np.max(count)), 1.0)
    return None


def test_cl_reaches_the_monthly_feed_as_the_clt_layer_field(mesh):
    """``cl`` is published, in %, and is EXACTLY the plev19 interpolation +
    regrid of the per-layer fraction whose max-random overlap is ``clt``."""
    dc, sig = _collector(mesh, build_cloud_config("xu_randall"))
    f = _fields(mesh, sig)
    assert _feed(dc, f, q_c=f["q_c"]) is True
    cl = _mean_3d(dc, "cl")
    assert cl is not None, "cl absent from the MPAS CMOR feed"
    assert cl.shape[-1] == 19
    assert np.all(np.isfinite(cl)) and cl.min() >= 0.0 and cl.max() <= 100.0
    assert 0.5 < float(cl.max()) < 100.0, "degenerate fixture (no partial cloud)"

    props, shape = dc.cloud_fraction_layers(f["T"], f["p_s"], f["q_v"], f["q_c"])
    layer = np.reshape(np.asarray(props.cloud_fraction), f["T"].shape)
    expect = dc._regrid_to_latlon_3d(dc._interp_to_plev19(100.0 * layer, f["p_s"]))
    np.testing.assert_allclose(cl, expect, rtol=0, atol=1e-12)
    # The same layer field reduces to the published clt (model levels, exact).
    clt_native = np.asarray(maximum_random_overlap(props.cloud_fraction)) * 100.0
    np.testing.assert_allclose(
        _mean_2d(dc, "clt"), dc._regrid_to_latlon_2d(clt_native), rtol=0, atol=1e-12)


def test_clt_unchanged_by_the_refactor(mesh):
    """``_clt_percent`` still equals the overlap of ``cloud_fraction_layers``."""
    dc, sig = _collector(mesh, build_cloud_config("xu_randall"))
    f = _fields(mesh, sig)
    clt = dc._clt_percent(f["T"], f["p_s"], f["q_v"], f["q_c"])
    props, shape = dc.cloud_fraction_layers(f["T"], f["p_s"], f["q_v"], f["q_c"])
    assert shape == (int(mesh.nCells),)
    np.testing.assert_array_equal(
        clt, np.asarray(maximum_random_overlap(props.cloud_fraction)) * 100.0)


def test_cl_absent_without_a_cloud_scheme(mesh):
    dc, sig = _collector(mesh, None)
    f = _fields(mesh, sig)
    _feed(dc, f, q_c=f["q_c"])
    assert _mean_3d(dc, "cl") is None
    assert _mean_3d(dc, "ta") is not None   # the 3-D feed itself ran


def test_cl_is_a_vendored_amon_variable_on_plev():
    """Without the table entry the monthly writer drops ``cl`` silently
    (it swallows KeyError), so the vendored entry is part of the wiring."""
    from legoesm.io.cmor_output import lookup_cmor_entry

    table, entry = lookup_cmor_entry("cl")
    assert table == "Amon" and entry["units"] == "%"
    assert "plev" in entry["dimensions"]


def _stub_driver(mesh, dc):
    return types.SimpleNamespace(
        diagnostics=dc, config=types.SimpleNamespace(cloud_scheme="xu_randall"),
        _grid_global=None, grid=mesh)


def test_checkpoint_cloud_fraction_total_matches_the_clt_layer_field(mesh):
    dc, sig = _collector(mesh, build_cloud_config("xu_randall"))
    f = _fields(mesh, sig)
    save = {"T": f["T"], "p_s": f["p_s"], "trc_q_v": f["q_v"], "trc_q_c": f["q_c"]}
    out = ModelDriver._checkpoint_cloud_fraction(_stub_driver(mesh, dc), save)
    cf = out["cloud_fraction_total"]
    assert cf.shape == f["T"].shape
    assert cf.min() >= 0.0 and cf.max() <= 1.0 and cf.max() > 0.005
    np.testing.assert_allclose(
        np.asarray(maximum_random_overlap(cf)) * 100.0,
        dc._clt_percent(f["T"], f["p_s"], f["q_v"], f["q_c"]), rtol=0, atol=1e-12)
    # stratiform part exists only for cam6_clubb
    assert "cloud_fraction_stratiform" not in out


def test_checkpoint_cloud_fraction_skipped_without_moisture_or_scheme(mesh):
    dc, sig = _collector(mesh, None)
    f = _fields(mesh, sig)
    save = {"T": f["T"], "p_s": f["p_s"], "trc_q_v": f["q_v"], "trc_q_c": f["q_c"]}
    assert ModelDriver._checkpoint_cloud_fraction(_stub_driver(mesh, dc), save) == {}
    dc2, _ = _collector(mesh, build_cloud_config("xu_randall"))
    assert ModelDriver._checkpoint_cloud_fraction(
        _stub_driver(mesh, dc2), {"T": f["T"], "p_s": f["p_s"]}) == {}

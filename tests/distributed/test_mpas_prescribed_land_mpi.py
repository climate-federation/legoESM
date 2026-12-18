"""Prescribed ERA5 land on the MPAS lane: a live multi-rank run against serial.

    mpirun -n 2 python -m pytest tests/distributed/test_mpas_prescribed_land_mpi.py
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mpi4jax")
MPI = pytest.importorskip("mpi4py.MPI")

from legoesm.driver.config import (  # noqa: E402
    DycoreConfig, ExperimentConfig, GridConfig,
)
from legoesm.driver.model_driver import ModelDriver  # noqa: E402
from tests.distributed.test_mpas_multilayer_land_mpi import (  # noqa: E402
    _land_mask_path, _shared_tmpdir,
)

_ENTRIES = ("evaporation", "precipitation", "sensible", "latent", "radiation",
            "net water", "net energy", "stress x", "stress y")


def _write_climatology(path):
    """Every field varies in space, so a wrong column is visible."""
    import xarray as xr
    from legoesm.forcing.time_utils import NOLEAP_DAYS_PER_MONTH, NOLEAP_MONTH_STARTS
    mid = np.asarray(NOLEAP_MONTH_STARTS[:12]) + 0.5 * np.asarray(NOLEAP_DAYS_PER_MONTH)
    lat, lon = np.arange(-89.5, 90.0), np.arange(0.5, 360.0)
    y, x = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    wave = np.cos(y) * np.sin(x)
    dims, up = ("time", "lat", "lon"), {"units": "W m-2", "positive": "up"}

    def full(a):
        return np.broadcast_to(a, (12, *a.shape)).copy()

    xr.Dataset(
        {"land_fraction": (dims[1:], 0.5 + 0.4 * np.sin(2 * x) * np.cos(y), {"units": "1"}),
         "ts": (dims, full(285.0 + 20.0 * wave), {"units": "K"}),
         "hfss": (dims, full(20.0 + 30.0 * wave), up),
         "hfls": (dims, full(60.0 - 40.0 * wave), up),
         "albedo": (dims, full(0.3 + 0.1 * wave), {"units": "1"}),
         "z0m": (dims, full(0.1 * np.exp(wave)), {"units": "m"})},
        coords={"time": mid, "lat": lat, "lon": lon}).to_netcdf(path)


def _build(distributed, mask, flux_file, out):
    driver = ModelDriver(ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=10),
        dycore=DycoreConfig(discretization="mpas", dt=300.0),
        days=900.0 / 86400.0, dataset="analytical", radiation="gray",
        turbulence="louis", precision="fp64",
        land_mask_path=mask, use_multilayer_land=False,
        land_prescribed_channels="ts_fluxes", land_prescribed_flux_file=flux_file,
        land_prescribed_z0m_from_file=True,
        land_prescribed_ice_sheet_bulk_sensible=False, land_prescribed_z0_m=0.1,
        distributed=distributed), output_dir=out)
    driver.setup()
    return driver


def _assert_same_exchange(got, want):
    for name, g, w in zip(_ENTRIES, got, want, strict=True):
        np.testing.assert_allclose(
            g, w, rtol=0, atol=1e-6 * np.abs(w).max() + 1e-12, err_msg=name)


def test_two_ranks_book_the_serial_land_exchange():
    comm = MPI.COMM_WORLD
    if comm.Get_size() < 2:
        pytest.skip("needs mpirun -n >= 2")
    out, mask = _shared_tmpdir("presc_land_"), _land_mask_path()
    flux_file = f"{out}/climatology.nc"
    if comm.Get_rank() == 0:
        _write_climatology(flux_file)
    comm.Barrier()
    ref = _build(False, mask, flux_file, f"{out}/serial{comm.Get_rank()}")
    mpi = _build(True, mask, flux_file, f"{out}/mpi")
    part = mpi._voronoi_layout.partition
    n, local = part.n_owned_cells, np.asarray(part.local_cells)
    ids = local[:n]
    assert comm.allreduce(n) == ref.grid.nCells > n
    # The placeholder start draws its temperature noise per rank, so the ranks
    # take the serial start state.
    mpi.state = mpi.state._replace(
        T=mpi.state.T.replace(data=ref.state.T.data[local]),
        p_s=mpi.state.p_s.replace(data=ref.state.p_s.data[local]))
    assert set(mpi.tracers) == set(ref.tracers)
    mpi.tracers = {k: v[local] for k, v in ref.tracers.items()}
    assert ref.run() == "COMPLETED"
    assert mpi.run() == "COMPLETED"

    np.testing.assert_array_equal(np.asarray(mpi._f_land)[:n], np.asarray(ref._f_land)[ids])
    for name in ("ts", "hfss", "hfls", "albedo", "z0m"):
        np.testing.assert_array_equal(
            getattr(mpi._land_presc, name)[:, :n], getattr(ref._land_presc, name)[:, ids])
    got = np.asarray(mpi._prescribed_land_budget)[:, :n]
    want = np.asarray(ref._prescribed_land_budget)[:, ids]
    assert (np.ptp(want, axis=1)[[0, 2, 3, 4, 5, 6, 7, 8]] > 0).all()
    print("EXCHANGE_MAX_RELATIVE_GAP", dict(zip(
        _ENTRIES, np.abs(got - want).max(axis=1) / np.maximum(np.abs(want).max(axis=1), 1e-30))))
    _assert_same_exchange(got, want)
    # planted failure: the neighbouring columns must not pass
    with pytest.raises(AssertionError):
        _assert_same_exchange(np.roll(got, 1, axis=1), want)

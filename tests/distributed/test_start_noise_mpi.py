"""The placeholder start state must not depend on the number of ranks (#2984)."""
from __future__ import annotations

import jax
import numpy as np
import pytest

pytest.importorskip("mpi4jax")
MPI = pytest.importorskip("mpi4py.MPI")

from legoesm.driver.config import (  # noqa: E402
    DycoreConfig,
    ExperimentConfig,
    GridConfig,
)
from legoesm.driver.model_driver import ModelDriver  # noqa: E402
from legoesm.grids.halo import set_halo_backend  # noqa: E402
from legoesm.parallel.latlon_mpi import make_latlon_band_layout  # noqa: E402

N_LAT, N_LON = 16, 32


def _start(grid_type, distributed, out):
    mpas = grid_type == "mpas"
    driver = ModelDriver(ExperimentConfig(
        grid=GridConfig(grid_type=grid_type, resolution=3 if mpas else N_LAT,
                        nlev=10, vertical_coord="hybrid"),
        dycore=(DycoreConfig(discretization="mpas", dt=300.0) if mpas else
                DycoreConfig(discretization="finite_volume", dt=600.0,
                             time_integrator="ssp_rk3_scan", energy_fixer=False)),
        days=1, dataset="analytical", radiation="gray", convection="none",
        turbulence="none", precision="fp64", distributed=distributed),
        output_dir=out)
    driver.setup()
    return driver, np.asarray(driver.state.T.data)


@pytest.mark.parametrize("grid_type", ["mpas", "latlon"])
def test_start_temperature_matches_serial_cell_by_cell(grid_type, tmp_path):
    comm = MPI.COMM_WORLD
    if comm.Get_size() < 2:
        pytest.skip("needs mpirun -n >= 2")
    set_halo_backend("local")
    ref, want = _start(grid_type, False, str(tmp_path / "serial"))
    # the serial start is the plain global draw
    noise = jax.random.normal(jax.random.PRNGKey(42), want.shape[:-1], dtype=want.dtype)
    np.testing.assert_array_equal(want[..., -1], ref.config.T_init + np.asarray(noise))

    if grid_type == "latlon":
        band = make_latlon_band_layout(
            rank=comm.Get_rank(), n_ranks=comm.Get_size(), n_lat=N_LAT, n_lon=N_LON)
        set_halo_backend("mpi", band)
    mpi, got = _start(grid_type, True, str(tmp_path / "mpi"))
    index = (slice(band.lat_start, band.lat_end) if grid_type == "latlon"
             else np.asarray(mpi._voronoi_layout.partition.local_cells))  # halo too
    assert got.shape[0] < want.shape[0]
    np.testing.assert_array_equal(got, want[index])

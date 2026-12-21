"""Two-rank restart coverage for ICON Seifert–Beheng option tracers.

Run under ``srun -n 2``. The companion lat-lon gather/scatter tests also
run with other communicator sizes.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("mpi4py")
pytest.importorskip("mpi4jax")
from mpi4py import MPI  # noqa: E402

from legoesm.driver.config import (  # noqa: E402
    DycoreConfig,
    ExperimentConfig,
    GridConfig,
    OutputConfig,
)
from legoesm.driver.model_driver import ModelDriver  # noqa: E402


def test_latlon_mpi_checkpoint_round_trips_icon_2mom_tracers():
    """A global restart restores each rank's ICON option tracers bit for bit."""
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "Run this test with exactly two MPI ranks (srun -n 2)"
    rank = comm.Get_rank()
    names = ("N_s", "N_g", "q_h", "N_h", "n_inact")
    dt = 600.0
    day = dt / 86400.0
    config = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=16, nlev=20,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="finite_volume", dt=dt,
                            energy_fixer=False),
        output=OutputConfig(diag_days=0, checkpoint_days=0, checkpoint_format="npz"),
        days=day, start_day=0.0, dataset="analytical", ic="standard",
        precision="fp64", distributed=True, distributed_mode="mpi",
        radiation="none", convection="none", turbulence="none",
        gravity_wave_drag="none", microphysics="seifert_beheng",
        seifert_beheng_variant="icon_2mom",
    )

    # Rank 0 owns the temporary directory on the shared checkout filesystem.
    shared = (TemporaryDirectory(prefix="latlon-ckpt-", dir=Path.cwd() / "results")
              if rank == 0 else nullcontext())
    with shared as root_dir:
        root = Path(comm.bcast(root_dir, root=0))

        def setup_driver(cfg, directory):
            driver = ModelDriver(cfg, output_dir=root / directory)
            driver.setup()
            assert driver._is_latlon_mpi()
            return driver

        source = setup_driver(config, "source")
        expected = {}
        for index, name in enumerate(names, start=1):
            # Distinct values expose rank swaps, tracer swaps and zero fills.
            source.tracers[name] = jnp.full_like(
                source.tracers[name], 1e-6 * (rank * len(names) + index))
            expected[name] = np.asarray(source.tracers[name]).copy()
        source.save_checkpoint(step=1, day=day)
        path = root / "source" / "checkpoint_day_0000.npz"

        restored = setup_driver(config, "restored")
        step_day = restored.load_checkpoint(path)

        legacy = setup_driver(config._replace(seifert_beheng_variant="gsam_m2005"),
                              "legacy")
        with pytest.raises(RuntimeError, match=r"Checkpoint carries option tracers .* absent"):
            legacy.load_checkpoint(path)

        assert step_day == (1, day)
        assert set(names).isdisjoint(legacy.tracers)
        for name, before in expected.items():
            after = np.asarray(restored.tracers[name])
            assert after.shape == before.shape, name
            assert after.dtype == before.dtype, name
            np.testing.assert_array_equal(
                after.ravel().view(np.uint8), before.ravel().view(np.uint8),
                err_msg=f"rank {rank}, tracer {name}",
            )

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
from legoesm.driver.restart import collective_root_gate  # noqa: E402


OPTION_NAMES = ("N_s", "N_g", "q_h", "N_h", "n_inact")
LWF_NAMES = ("qgl", "qhl")


@pytest.fixture(params=[False, True], ids=["s7", "lwf"])
def icon_2mom_config(request):
    dt = 600.0
    return ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=16, nlev=20,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="finite_volume", dt=dt,
                            energy_fixer=False),
        output=OutputConfig(diag_days=0, checkpoint_days=0, checkpoint_format="npz"),
        days=dt / 86400.0, start_day=0.0, dataset="analytical", ic="standard",
        precision="fp64", distributed=True, distributed_mode="mpi",
        radiation="none", convection="none", turbulence="none",
        gravity_wave_drag="none", microphysics="seifert_beheng",
        seifert_beheng_variant="icon_2mom",
        icon_2mom_lprogmelt=request.param,
    )


def _row_values(name, index, rows):
    # Small liquid fractions keep the row-encoded subsets below both parents.
    factor = 0.1 if name in LWF_NAMES else 1.0
    return factor * 1e-6 * (index * 1000 + rows)


def test_latlon_mpi_checkpoint_round_trips_icon_2mom_tracers(icon_2mom_config):
    """A global restart restores each rank's ICON option tracers bit for bit."""
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "Run this test with exactly two MPI ranks (srun -n 2)"
    rank = comm.Get_rank()
    config = icon_2mom_config
    names = OPTION_NAMES + LWF_NAMES if config.icon_2mom_lprogmelt else OPTION_NAMES
    day = config.days

    # Rank 0 owns the temporary directory on the shared checkout filesystem.
    shared = (TemporaryDirectory(prefix="latlon-ckpt-")
              if rank == 0 else nullcontext())
    with shared as root_dir:
        root = Path(comm.bcast(root_dir, root=0))

        def setup_driver(cfg, directory):
            driver = ModelDriver(cfg, output_dir=root / directory)
            driver.setup()
            assert driver._is_latlon_mpi()
            return driver

        source = setup_driver(config, "source")
        layout = source._layout
        local_rows = np.arange(layout.lat_start, layout.lat_end)[:, None, None]
        if config.icon_2mom_lprogmelt:
            source.tracers["q_g"] = jnp.full_like(source.tracers["q_g"], 1e-3)
        expected = {}
        for index, name in enumerate(names, start=1):
            # Encode the tracer and global row so shifts within a band are visible.
            tracer = source.tracers[name]
            values = _row_values(name, index, local_rows)
            source.tracers[name] = jnp.broadcast_to(
                jnp.asarray(values, dtype=tracer.dtype), tracer.shape)
            expected[name] = np.asarray(source.tracers[name]).copy()
        source.save_checkpoint(step=1, day=day)
        path = root / "source" / "checkpoint_day_0000.npz"

        def check_global_tracers():
            global_rows = np.arange(layout.n_lat_global)[:, None, None]
            with np.load(path) as checkpoint:
                for index, name in enumerate(names, start=1):
                    local = expected[name]
                    values = _row_values(name, index, global_rows).astype(local.dtype)
                    global_field = np.broadcast_to(
                        values, (layout.n_lat_global, *local.shape[1:]))
                    np.testing.assert_array_equal(
                        checkpoint[f"carry_dmtr_{name}"], global_field, err_msg=name)

        collective_root_gate(check_global_tracers, "check global ICON option tracers")

        restored = setup_driver(config, "restored")
        step_day = restored.load_checkpoint(path)

        legacy_variant = "icon_2mom" if config.icon_2mom_lprogmelt else "gsam_m2005"
        legacy = setup_driver(config._replace(seifert_beheng_variant=legacy_variant,
                                              icon_2mom_lprogmelt=False), "legacy")
        refused = LWF_NAMES if config.icon_2mom_lprogmelt else names
        with pytest.raises(RuntimeError, match=r"Checkpoint carries option tracers .* absent") as error:
            legacy.load_checkpoint(path)
        assert all(name in str(error.value) for name in refused)

        assert step_day == (1, day)
        assert set(refused).isdisjoint(legacy.tracers)
        for name, before in expected.items():
            after = np.asarray(restored.tracers[name])
            assert after.shape == before.shape, name
            assert after.dtype == before.dtype, name
            np.testing.assert_array_equal(
                after.ravel().view(np.uint8), before.ravel().view(np.uint8),
                err_msg=f"rank {rank}, tracer {name}",
            )


def test_latlon_mpi_checkpoint_zero_fills_missing_icon_2mom_tracers(icon_2mom_config):
    """An older checkpoint restores matching tracers and zeros missing extras."""
    comm = MPI.COMM_WORLD
    assert comm.Get_size() == 2, "Run this test with exactly two MPI ranks (srun -n 2)"
    rank = comm.Get_rank()
    day = icon_2mom_config.days
    missing = LWF_NAMES if icon_2mom_config.icon_2mom_lprogmelt else OPTION_NAMES

    shared = (TemporaryDirectory(prefix="latlon-ckpt-")
              if rank == 0 else nullcontext())
    with shared as root_dir:
        root = Path(comm.bcast(root_dir, root=0))

        # The banded writer refuses legacy double-moment runs. The serial
        # writer supplies a global NPZ with all standard tracers.
        # Both ranks join setup's provenance check, using distinct output dirs.
        legacy_config = icon_2mom_config._replace(
            distributed=False, n_devices=1,
            seifert_beheng_variant="icon_2mom" if icon_2mom_config.icon_2mom_lprogmelt else "gsam_m2005",
            icon_2mom_lprogmelt=False)
        source = ModelDriver(legacy_config, output_dir=root / f"source-{rank}")
        source.setup()
        nlat = source.q_v.shape[0]
        for index, name in enumerate(source.tracer_registry.names, start=1):
            tracer = source.tracers[name]
            rows = jnp.arange(nlat, dtype=tracer.dtype)[:, None, None]
            source.tracers[name] = jnp.broadcast_to(
                1e-6 * (index * nlat + rows), tracer.shape)
        collective_root_gate(
            lambda: source.save_checkpoint(step=1, day=day), "write pre-option checkpoint")

        restored = ModelDriver(icon_2mom_config, output_dir=root / "restored")
        restored.setup()
        assert restored._is_latlon_mpi()
        for name in missing:
            restored.tracers[name] = jnp.ones_like(restored.tracers[name])
        path = root / "source-0" / "checkpoint_day_0000.npz"
        assert restored.load_checkpoint(path) == (1, day)
        assert set(missing).isdisjoint(source.tracers)

        band = slice(restored._layout.lat_start, restored._layout.lat_end)
        for name in source.tracer_registry.names:
            before = np.asarray(source.tracers[name])[band]
            after = np.asarray(restored.tracers[name])
            assert after.shape == before.shape, name
            assert after.dtype == before.dtype, name
            np.testing.assert_array_equal(
                after.ravel().view(np.uint8), before.ravel().view(np.uint8),
                err_msg=f"rank {rank}, tracer {name}",
            )
        for name in missing:
            assert restored.tracers[name].shape == restored.q_v.shape, name
            np.testing.assert_array_equal(
                restored.tracers[name], 0.0, err_msg=f"rank {rank}, tracer {name}")

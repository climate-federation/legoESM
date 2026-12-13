"""#1311: --budget-ledger on the MPAS lean loop must never be SILENTLY inert.

The 2026-07-23 1-yr chains passed ``--budget-ledger`` and got no ledger (and
no conv-pairing gate) with no trace, so the flag was first made to fail
loudly.  The MPAS lane now writes its own per-column ledger
(``budget_ledger_columns.npz``, #1311 MPAS port / #2171), so the guard is:
a requested ledger is written, finite, one row per cell.
"""

from __future__ import annotations

import numpy as np

from legoesm.driver.config import (
    ExperimentConfig, GridConfig, DycoreConfig, OutputConfig,
)
from legoesm.diagnostics.process_ledger import LEDGER_PROCESSES
from legoesm.driver.model_driver import ModelDriver


def test_budget_ledger_on_mpas_is_written(tmp_path):
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=8,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0,
                            budget_ledger=True),
        days=300.0 / 86400.0, dataset="analytical", radiation="gray",
        convection="none", turbulence="none", precision="fp64",
        distributed=False,
    )
    d = ModelDriver(cfg, output_dir=str(tmp_path))
    d.setup()
    d.run()
    files = sorted(tmp_path.rglob("budget_ledger_columns.npz"))
    assert len(files) == 1, f"requested MPAS ledger not written: {files}"
    z = np.load(files[0], allow_pickle=False)
    rates = z["ledger_rates"]
    n_cells = 10 * 4 ** cfg.grid.resolution + 2      # icosahedral Voronoi mesh
    # the full per-process schema, both water and energy (not the file's own
    # labels: a ledger that dropped a process or the water column must fail)
    procs = list(z["processes"])
    assert procs == list(LEDGER_PROCESSES)
    assert list(z["columns"]) == ["water_kg_m2_s", "energy_W_m2"]
    assert rates.shape == (n_cells, len(LEDGER_PROCESSES), 2)
    assert z["area_cell"].shape == (n_cells,)
    assert np.all(np.isfinite(z["area_cell"])) and np.all(z["area_cell"] > 0)
    assert int(z["n_steps"]) >= 1
    assert np.isfinite(rates).all()
    # the flag really accumulates: gray radiation heats/cools every column, so
    # its energy row is non-zero (an all-zero ledger would pass the shape checks)
    e = list(z["columns"]).index("energy_W_m2")
    assert np.abs(rates[:, procs.index("radiation"), e]).max() > 1.0

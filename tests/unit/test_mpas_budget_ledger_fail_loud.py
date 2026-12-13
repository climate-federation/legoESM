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
    assert rates.shape == (z["area_cell"].shape[0], z["processes"].shape[0],
                           z["columns"].shape[0])
    assert int(z["n_steps"]) >= 1
    assert np.isfinite(rates).all()

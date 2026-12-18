"""The IC figure must read result markers, and refuse mismatched fixtures."""
import importlib.util
import json
from pathlib import Path

import pytest


def test_audit_plot_uses_markers_and_refuses_different_fixtures(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "ic_budget_plot", Path(__file__).parents[2] / "scripts/plot/plot_icon_era5_ic_budget.py")
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    row = dict(moist=True, n_columns=320, fixture="synthetic-test", target_mass_kg_m2=10000.0,
               total_mass_kg_m2=1.0, dry_mass_kg_m2=0.9, water_kg_m2=0.1, surface_pressure_Pa=10.0)
    before, after, out = (tmp_path / name for name in ("before.log", "after.log", "audit.png"))
    before.write_text('    print("IC_BUDGET source echo")\nVARYING_Q_IC_BUDGET {}\nIC_BUDGET '
                      + json.dumps(row) + '\n')
    after.write_text('IC_BUDGET ' + json.dumps({**row, "water_kg_m2": 0.05}) + '\n')
    assert plot.read_audit(before) == row
    gradients, gradient_out = tmp_path / "gradients.log", tmp_path / "gradients.png"
    fields = ("vn", "w", "rho", "exner", "theta_v", "exner_pr", "tracer_0", "tracer_1")
    values = {k: 1e-12 for k in fields}
    values.update({"public_" + k: (1e-4 if k == "tracer_1" else 1e-12) for k in fields})
    gradients.write_text("tests/parallel/test_icon_nh_spmd_parity.py .....GRAD_REL " + json.dumps(values) + "\n")
    assert plot.read_audit(gradients, marker="GRAD_REL", moist_only=False) == values
    plot.main(["--before", str(before), "--after", str(after), "--out", str(out),
               "--gradient-log", str(gradients), "--gradient-out", str(gradient_out)])
    assert gradient_out.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert out.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    with pytest.raises(SystemExit):
        plot.main(["--before", str(before), "--after", str(after), "--out", str(out),
                   "--gradient-log", str(gradients)])
    after.write_text('IC_BUDGET ' + json.dumps({**row, "n_columns": 321}) + '\n')
    with pytest.raises(ValueError, match="Different IC fixtures"):
        plot.main(["--before", str(before), "--after", str(after), "--out", str(out)])

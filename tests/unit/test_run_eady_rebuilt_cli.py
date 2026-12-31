"""The command line of run_eady_rebuilt.py reaches the case it builds."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "run_eady_rebuilt", Path(__file__).resolve().parents[2] / "scripts" / "run" / "run_eady_rebuilt.py")
eady = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eady)


@pytest.mark.parametrize("solver", ["implicit_cn", "explicit_substep"])
def test_the_case_is_built_from_the_command_line(tmp_path, monkeypatch, capsys, solver):
    """Zero days: grid, state and model are built and the diagnostics written, no step."""
    monkeypatch.setattr(sys, "argv", ["run_eady_rebuilt.py", "--resolution", "12x16", "--days", "0",
                                      "--barotropic-solver", solver, "--out", str(tmp_path)])
    assert eady.main() == 0
    assert f"12x16, dt=600s, 0d, fp64 | {solver}/trac=weno5/mom=weno5" in capsys.readouterr().out
    assert (tmp_path / "eady_rebuilt_12x16.npz").exists()

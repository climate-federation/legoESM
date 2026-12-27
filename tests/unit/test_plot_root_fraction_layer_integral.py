"""Smoke test for scripts/plot/plot_root_fraction_layer_integral.py."""

import importlib.util
from pathlib import Path

_PATH = (Path(__file__).resolve().parents[2]
         / "scripts/plot/plot_root_fraction_layer_integral.py")
_spec = importlib.util.spec_from_file_location("plot_root_fraction_layer_integral", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_writes_figure(tmp_path):
    assert mod.main(str(tmp_path)).exists()

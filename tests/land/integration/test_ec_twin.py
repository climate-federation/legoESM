"""Direct test for scripts/run/run_ec_twin.py: site table resolves to valid
carbon configs (the twin's carbon pass would otherwise fail only after the
expensive land run)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

_REPO = pathlib.Path(__file__).resolve().parents[3]


def test_every_twin_site_builds_a_carbon_config():
    sys.path[:0] = [str(_REPO / "scripts" / "run"), str(_REPO / "scripts" / "validate")]
    spec = importlib.util.spec_from_file_location("run_ec_twin", _REPO / "scripts" / "run" / "run_ec_twin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for site, row in mod.SITES.items():
        assert len(row) == 10, site
        cfg = mod.build_pixel_config(row[8], "loam", False, 10, 2.0, row[9]).carbon
        assert 0.0 < cfg.f_auto < 1.0, site

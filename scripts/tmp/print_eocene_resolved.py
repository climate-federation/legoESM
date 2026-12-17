"""Print the resolved Eocene deck settings (authored by codex, 2026-12-17)."""
import importlib.util
import sys
import tempfile
from pathlib import Path


def _load():
    spec = importlib.util.spec_from_file_location(
        "run_coupled", "scripts/run/run_coupled.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    rc = _load()
    for deck in (
        "config/esoteric/deepmip_eocene_5x.yaml",
        "config/esoteric/deepmip_eocene_1x.yaml",
    ):
        d = rc.main(
            ["--config", deck, "--output", tempfile.mkdtemp(), "--days", "1"],
            build_only=True,
        )
        a, c = d._atm.config, d.coupled_cfg
        print(
            Path(deck).name, a.geography_regrid, a.topo_smoothing, c.ocean_ic,
            a.co2_ppmv, a.cfc11_pptv, a.cfc12_pptv, a.hcfc22_pptv,
            a.ccl4_pptv, a.cf4_pptv, a.dycore.mpas_ps_del4_t_ref_K,
            a.dycore.vertical_form, a.geography,
        )
        a.validate_strict()
        print("OK")


if __name__ == "__main__":
    main()

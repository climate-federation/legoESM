"""Check the resolved Eocene deck settings (authored by codex, 2026-12-17)."""
import importlib.util
import sys
import tempfile
from pathlib import Path


def main():
    spec = importlib.util.spec_from_file_location("run_coupled", "scripts/run/run_coupled.py")
    rc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rc
    spec.loader.exec_module(rc)

    mismatches = []
    for multiplier, co2 in (("5x", 1400.0), ("1x", 280.0)):
        deck = Path(f"config/esoteric/deepmip_eocene_{multiplier}.yaml")
        EXP = {
            "geography_regrid": "binned_max", "topo_smoothing": 0,
            "ocean_ic": "deepmip_eocene", "co2_ppmv": co2,
            "cfc11_pptv": 0.0, "cfc12_pptv": 0.0, "hcfc22_pptv": 0.0,
            "ccl4_pptv": 0.02500043, "cf4_pptv": 34.04999924,
            "gravity_wave_drag": "mcfarlane",
            "mpas_ps_del4_t_ref_K": 300.0, "vertical_form": "as83",
        }
        with tempfile.TemporaryDirectory() as output:
            d = rc.main(["--config", str(deck), "--output", output, "--days", "1"], build_only=True)
            a, c = d._atm.config, d.coupled_cfg
            a.validate_strict()
            sources = {"ocean_ic": c, "mpas_ps_del4_t_ref_K": a.dycore, "vertical_form": a.dycore}
            for key, expected in EXP.items():
                value = getattr(sources.get(key, a), key)
                print(f"{deck.name} {key}={value}")
                if not (value == expected):
                    mismatches.append(f"{deck.name} {key}={value!r} (expected {expected!r})")

    if mismatches:
        print("FAIL", mismatches)
        sys.exit(1)
    print("GATE PASS")


if __name__ == "__main__":
    main()

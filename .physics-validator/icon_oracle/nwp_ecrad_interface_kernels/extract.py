"""Sha-check the ICON sources of the ecRad-interface oracle and copy line spans (RULES.md O2, votes B1/B4/F3).

The two scheme files are compiled WHOLE by the sbatch file; this script only checks their
sha256.  Everything the wrapper and the stand-in modules need from OTHER ICON files
(defaults that live in namelist readers, one caller-side expression, ICON's own
declarations in mo_ecrad, the Tegen DATA statements) is copied BYTE FOR BYTE by line
range into ``<name>.inc`` files that the Fortran harness ``#include``s, so no ICON
number or expression is retyped.  File and span sha256 are printed (banked as
``banked/extract_manifest.txt``).

    python extract.py <icon_src_dir> <out_dir>
"""
import hashlib
import pathlib
import sys

ICON_SHA256 = {  # release-2026.10-public 7de853356c
    "atm_phy_nwp/mo_nwp_ecrad_utilities.f90":
        "408697f0a74e9df8f0163711ad6fb0d82a9b58a533f9ed0116c1438342e5bd03",
    "atm_phy_nwp/mo_nwp_ecrad_prep_aerosol.f90":
        "79406a4f74b3044c1d83edde67f430f2d253d91bc490239b673e5d651e0d8fa5",
    "atm_phy_nwp/mo_ecrad.f90":
        "a765eea798ca66d96bdb251652e314ad3b3026ace20621fb0c64d053dc2083d3",
    "namelists/mo_radiation_nml.f90":
        "505f992adbcb78b8b49249f2d200ad89425f34f9a14313d641a159d89309fc89",
    "namelists/mo_nwp_tuning_nml.f90":
        "edbf3e52f8e4c63a78701bc6cf57091ef58223cc154d7b5b29fef816aef438de",
    "atm_phy_nwp/mo_nwp_ecrad_init.f90":
        "f7218dcfb346af05ecf8c43c54e5170f0240c94eeeac80f51e0859a196219db9",
    "atm_phy_nwp/mo_nwp_ecrad_interface.f90":
        "fa01bda3e2905e683b7e88faa8969c87be177591c01e85f90ac0cd224c947a6a",
    "atm_phy_schemes/mo_aerosol_util.f90":
        "c308012a4fb44b9a681078b86e0c950d019fda044efc6c86d3113d483568c5fe",
}

# name -> (file, first line, last line); copied byte for byte, 1-based inclusive.
INCLUDES = {
    # ICON's own declarations in mo_ecrad (band weights, t_opt_ptrs, hydrometeor list and indices)
    "mo_ecrad_decl": ("atm_phy_nwp/mo_ecrad.f90", 109, 156),
    "mo_ecrad_proc": ("atm_phy_nwp/mo_ecrad.f90", 160, 176),
    # namelist defaults (read_radiation_namelist, nwp_tuning namelist), ecRad configuration, caller expression
    "nml_irad": ("namelists/mo_radiation_nml.f90", 280, 287),
    "nml_vmr": ("namelists/mo_radiation_nml.f90", 295, 300),
    "nml_decorr": ("namelists/mo_radiation_nml.f90", 305, 306),
    "nml_check_input": ("namelists/mo_radiation_nml.f90", 309, 309),
    "nml_fsd": ("namelists/mo_radiation_nml.f90", 318, 318),
    "nml_difrad_3dcont": ("namelists/mo_nwp_tuning_nml.f90", 570, 570),
    "init_clc_threshold": ("atm_phy_nwp/mo_nwp_ecrad_init.f90", 333, 333),
    "iface_fact_reffc": ("atm_phy_nwp/mo_nwp_ecrad_interface.f90", 202, 202),
    # Tegen band scaling tables of the RRTM gas model (30 bands x 5 species), vote F3
    "tegen_decl": ("atm_phy_schemes/mo_aerosol_util.f90", 43, 50),
    "tegen_data": ("atm_phy_schemes/mo_aerosol_util.f90", 111, 177),
}


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = {}
    for rel, pinned in ICON_SHA256.items():
        raw = (src / rel).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != pinned:
            raise SystemExit(f"{rel}: sha256 {sha} != pinned {pinned}")
        print(f"file {rel} sha256 {sha}")
        lines[rel] = raw.decode().splitlines(keepends=True)
    for name, (rel, b, e) in INCLUDES.items():
        text = "".join(lines[rel][b - 1:e])
        print(f"  include {name}.inc = {rel}:{b}-{e} sha256 {hashlib.sha256(text.encode()).hexdigest()}")
        (out / f"{name}.inc").write_text(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""Copy the module arrays the port needs from the bank into the package (rules N1, N2; vote B2).

    python extract_tables.py <banked dir> <package data dir>

Writes icon_upatmo_nlte.npz, ICON's compiled arrays byte for byte (banked/tables.npz, written by the oracle job), and
icon_upatmo_nlte.json with their sha256.  No number is typed or computed here.
"""
import hashlib
import json
import pathlib
import sys

import numpy as np

BASES = (150, 360, 540, 720)
NAMES = ("co2bas", "uco2ro", "alo", *(f"cor{c}" for c in BASES), *(f"co2col{c}" for c in BASES),
         *(f"{s}{c}" for s in "ab" for c in BASES), "ao3", "refcol", "co2inta", "co2intb", "nir_refcol", "nir_heat")


def main(banked, out):
    banked, out = pathlib.Path(banked), pathlib.Path(out)
    manifest = dict(line.split(" ", 1) for line in (banked / "manifest.txt").read_text().splitlines()
                    if line.startswith(("icon_sha ", "scheme_sha256 ")))
    with np.load(banked / "tables.npz") as z:
        arrays = {k: z[f"out_{k}"] for k in NAMES}
    np.savez_compressed(out / "icon_upatmo_nlte.npz", **arrays)
    meta = {
        "description": "Tables of ICON's non-LTE CO2/O3 infrared scheme (V. Fomichev 1998) as the compiled module holds them: "
                       "co2bas basic CO2 mixing ratios [mol/mol]; a*, b* matrix coefficients at the four basic amounts, ao3 those "
                       "of O3; refcol ln of the CO2 column between two levels, co2inta, co2intb coefficients per mixing ratio (ln "
                       "where the four signs agree), NaN where ICON sets nothing; co2col* CO2 columns above x = 9.25 to 16.5 "
                       "[molecules/cm2]; uco2ro, alo, cor* escape function and its corrections; nir_refcol, nir_heat slant CO2 "
                       "column [molecules/cm2] and near-infrared heating per mixing ratio [K/s]",
        "precision": "most values are single-precision literals of the source, widened to double as ICON does",
        "icon_commit": manifest["icon_sha"],
        "source_sha256": {"src/upatmo/physics/mo_upatmo_phy_nlte.f90": manifest["scheme_sha256"]},
        "extracted_by": ".physics-validator/icon_oracle/upatmo_nlte_co2_o3_ir/port/extract_tables.py",
        "license": "BSD-3-Clause (ICON: DWD, MPI-M, DKRZ, KIT, ETH, MeteoSwiss)",
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype),
                       "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()} for k, v in arrays.items()},
    }
    (out / "icon_upatmo_nlte.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"RESULT extract: {len(arrays)} arrays, {sum(v.size for v in arrays.values())} values written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

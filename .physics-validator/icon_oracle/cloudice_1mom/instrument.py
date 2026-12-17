"""Trace the active cloudice IF chains with the graupel source instrumenter."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "graupel_1mom" / "instrument.py"
    instrument = runpy.run_path(str(script))["instrument"]
    src = "physics_granules/microphys_1mom/gscp_cloudice.f90"
    instrument.__globals__.update(
        FILES={src: ("cloudice", (632, 1316, "iv", "k",
                                 "DO iv = iv_start, iv_end  !loop over horizontal domain")),
               "physics_granules/microphys_1mom/gscp_data.f90": ("gscp_set_coefficients", None)},
        MODULE_OF={src: "gscp_cloudice", "physics_granules/microphys_1mom/gscp_data.f90": "gscp_data"},
        SNAPS=[],
    )
    instrument(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

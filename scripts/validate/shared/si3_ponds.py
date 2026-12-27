"""Independent SI3 pond deck and reference constants."""
import re

from scripts.validate.shared.si3_columns import DATA

# Independent oracle physical constants transcribed directly from the NEMO 5.0.2
# record build (ORCA2_SAS_ICE_O7_REF/BLD/ppsrc/nemo/phycst.f90:49-50,68-75,
# eosbn2.f90:1945, par_ice.f90:134-135) — NEVER imported from legoesm.constants
# or NEMO_SI3_CONSTANTS_CONFIG.
_ORACLE_RT0 = 273.15  # const-ok: independent oracle transcribes the record build's phycst.f90:50 literal, never the model's constants
_ORACLE_GRAV = 9.80665  # phycst.f90:49 grav
_ORACLE_RHOW = 1000.0  # phycst.f90:68 rhow
_ORACLE_RHO0 = 1026.0  # eosbn2.f90:1945 rn_rho0
_ORACLE_RHOI = 917.0  # phycst.f90:70 rhoi
_ORACLE_RHOS = 330.0  # phycst.f90:71 rhos
_ORACLE_RLFUS = 0.3333601e6  # const-ok: independent oracle transcribes the record build's phycst.f90:75 literal, never the model's constants
_ORACLE_RCND_I = 2.034396  # par_ice.f90:135 rcnd_i

RDT = 10800.0
R1_RDT = 1.0 / RDT
R1_NLAY_I = 1.0 / 10.0
R1_NLAY_S = 1.0 / 5.0
RHO_I = _ORACLE_RHOI
RHO_S = _ORACLE_RHOS
RHO_W = _ORACLE_RHOW
RHO_0 = _ORACLE_RHO0
GRAVITY = _ORACLE_GRAV


def _parse_independent_pnd_namelist() -> dict[str, float | bool]:
    """Parse &namthd and &namthd_pnd directly from the committed NEMO namelist files."""
    data_dir = DATA
    values: dict[str, float | bool] = {}
    keys = {
        "ln_icedH",
        "rn_himin",
        "ln_pnd",
        "ln_pnd_LEV",
        "rn_apnd_min",
        "rn_apnd_max",
        "rn_pnd_flush",
        "ln_pnd_lids",
        "ln_pnd_rain",
        "ln_pnd_CST",
        "rn_apnd",
        "rn_hpnd",
        "ln_pnd_TOPO",
        "ln_pnd_alb",
        "rn_pnd_hl_min",
        "rn_pnd_hl_max",
        "ln_icediachk",
    }
    for fname in ("namelist_ice_ref", "namelist_ice_cfg"):
        for raw_line in (data_dir / fname).read_text().splitlines():
            code = raw_line.split("!", 1)[0].strip()
            m = re.match(r"^([A-Za-z0-9_]+)\s*=\s*(\S+)", code)
            if not m or m.group(1) not in keys:
                continue
            key, tok = m.group(1), m.group(2).rstrip(",")
            if tok.lower() in (".true.", ".false."):
                values[key] = tok.lower() == ".true."
            else:
                values[key] = float(tok.replace("d", "e").replace("D", "E"))
    return values


DECK_PND_NML = _parse_independent_pnd_namelist()

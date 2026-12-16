"""ICON COSMO turbulence (inwp_turb=icosmo; Raschendorfer), port of ICON
release-2026.10-public 7de853356c ``turb_utilities.f90`` / ``turb_transfer.f90`` /
``turb_diffusion.f90`` / ``turb_vertdiff.f90`` under the ForTress strategy (CLAUDE.md
RULE 6).  Oracle: the compiled Fortran in ``.physics-validator/icon_oracle/turbdiff``;
decisions and translation rules in its ``RULES.md``.

Stage 2a (this file so far): three pure helpers of ``turb_utilities`` (zbnd_val, zexner,
zpsat_w); ``zqvap``/``zdqsdt`` follow with ``turb_cloud``, their caller.
Bitwise scope: identical bytes to the gfortran 10.2 -O0 -ffp-contract=off oracle with
glibc exp/log and XLA capped at SSE4_2 with algsimp off; the default jnp.exp/log path
is not bitwise (observed once on Ginsburg, not a bound: zexner 1.1e-16, zpsat_w
9.1e-13 Pa on the banked inputs).
They contain no traced-state switch, so RULE 5 adds nothing here.  ``_exp``/``_log``
are module hooks so the bitwise test can swap in glibc's ``exp``/``log``.
"""
import jax.numpy as jnp

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON COSMO turbulence (turbtran/turbdiff/vertdiff, inwp_turb=icosmo), stage 2a: "
        "the public pure helpers of turb_utilities (Exner function, saturation vapour "
        "pressure over water, boundary-level interpolation)."
    ),
    "inputs": {"ztemp": "K", "zpres": "Pa", "val1/val2": "any", "dep1/dep2": "m"},
    "outputs": {"zexner": "1", "zpsat_w": "Pa", "zbnd_val": "units of val"},
    "sign_convention": "No fluxes or tendencies yet.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c turb_utilities.f90:3370-3392",
    "idealized_test": (
        "tests/atmosphere/turbulence/unit/test_icon_turbdiff.py -- bitwise vs the "
        "compiled oracle (gfortran 10.2 -O0) on banked inputs, glibc exp/log hooks, "
        "XLA ISA capped at SSE4_2, algsimp off."
    ),
}

# --- ICON physical constants (mo_granules_phys.f90, mo_physical_constants.f90) ---
_RD = constants.R_d_icon
_CPD = constants.c_pd
_TMELT = constants.T_freeze
_P0REF = constants.p0ref_icon
_RDOCP = _RD / _CPD             # rd_o_cpd

# --- saturation vapour pressure over water, itype_satpres_coeffs=1 (COSMO/DWD) ---
# --- init_satpres_coeffs, mo_granules_phys.f90:96-120 ---
_B1 = 610.78                    # c1es [Pa]
_B2W = 17.269                   # c3les
_B4W = 35.86                    # c4les [K]

_exp = jnp.exp
_log = jnp.log


def zbnd_val(val1, val2, dep1, dep2):
    """turb_utilities.f90 zbnd_val: depth-weighted boundary value."""
    return (val1 * dep2 + val2 * dep1) / (dep1 + dep2)


def zexner(zpres):
    """turb_utilities.f90 zexner: EXP(rdocp*LOG(zpres/p0ref))."""
    return _exp(_RDOCP * _log(zpres / _P0REF))


def zpsat_w(ztemp):
    """turb_utilities.f90 zpsat_w: saturation vapour pressure over water [Pa]."""
    return _B1 * _exp(_B2W * (ztemp - _TMELT) / (ztemp - _B4W))

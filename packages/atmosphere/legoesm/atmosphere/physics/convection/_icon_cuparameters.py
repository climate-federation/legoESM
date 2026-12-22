"""Static ICON 2026.10 setup values from mo_cuparameters.f90.

SUVDF and SUPHLI preserve assignment order and return only module variables.
The setup routines consume Python scalars and run outside the JAX model step.
"""
from __future__ import annotations

import math

from legoesm import constants

from .._ifs_thermo import IFSThermo

__physics_contract__ = {
    "summary": "ICON setup of vertical diffusion and linearized-physics parameters.",
    "inputs": {"th": "IFSThermo (mixed-phase temperatures in K, SUPHLI)"},
    "outputs": {"setup": "ICON module variables with native Fortran units"},
    "sign_convention": "Static ICON signs and logical defaults.",
    "conserves": ["none"],
    "differentiable": False,
    "reference": "ICON 2026.10 mo_cuparameters.f90:1661–1875",
    "idealized_test": "tests/atmosphere/test_icon_tb_remaining.py",
}

# mo_cuparameters.f90:1835–1870, SUVDF assignments in order.
_ZNU = 1.5e-5
_SUVDF = dict(
    rlam=150.0,
    rkap=constants.kappa_von_karman,
    rchar=0.018,
    rvdifts=1.5,
    rz0ice=0.001,
    repdu2=0.1 ** 2,
    repust=0.0001,
    rsez0h=1.4e-5,
    rsez0q=1.3e-4,
    rnum=0.11 * _ZNU,
    rnuh=0.40 * _ZNU,
    rnuq=0.62 * _ZNU,
    rentr=0.20,
    rpar=2.0,
    rpar1=0.6,
    rparsrf=0.1,
    rparzi=1000.0,
    rlamsk=15.0,
    lelwdd=True,
)

# mo_cuparameters.f90:1725–1773, SUPHLI assignments following RLPTRC.
_RLPAL1 = 0.15
_SUPHLI_FIXED = dict(
    rlpal2=20.0,
    rlpbb=5.0,
    rlpcc=5.0,
    rlpdd=5.0,
    rlpmixl=4000.0,
    rlpbeta=0.2,
    rlpdrag=0.0,
    rlpevap=0.0,
    rlpp00=30000.0,
    lraisanen=False,
)


def icon_suvdf() -> dict[str, float | bool]:
    """Initialize ICON's YOEVDF module variables."""
    return _SUVDF.copy()


def icon_suphli(th: IFSThermo) -> dict[str, float | bool]:
    """Initialize ICON's YOEPHLI using the caller's thermodynamic bundle."""
    rtice, rtwat = float(th.RTICE), float(th.RTWAT)
    return dict(
        lphylin=False,
        lenopert=True,
        rlptrc=rtice + (rtwat - rtice) / math.sqrt(2.0),
        rlpal1=_RLPAL1,
        **_SUPHLI_FIXED,
    )

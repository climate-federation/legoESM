"""Bitwise check of ``icon_tmx.evaporation_energy_flux`` against ICON's compiled ``compute_energy_fluxes``.

    python compare_energy_fluxes.py <icon_src_dir> <gfortran>     # legoesm on PYTHONPATH, JAX_ENABLE_X64=1

The routine is copied byte for byte out of the pinned mo_tmx_surface.f90 (extract.py's ``span``) into a
module with stubs for its two framework names, compiled with the oracle's flags and called on random columns.
"""
import ctypes
import hashlib
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from extract import span  # noqa: E402

REL = "atm_phy_aes/tmx/mo_tmx_surface.f90"
SPAN_SHA256 = "be63e17408902f7acd8a31a2aedf32087cb19971e176e334c3e8faa02273b585"
HEAD = """\
MODULE x
  USE, INTRINSIC :: iso_c_binding, ONLY: wp => c_double, c_int
  IMPLICIT NONE
  CHARACTER(len=*), PARAMETER :: modname = 'mo_tmx_surface'
  TYPE t_domain
    INTEGER :: i_startblk_c = 1, i_endblk_c = 1, i_startidx_c(1) = 1, i_endidx_c(1)
  END TYPE t_domain
CONTAINS
  SUBROUTINE init(a, lacc)
    REAL(wp), INTENT(out) :: a(:,:)
    LOGICAL, INTENT(in) :: lacc
    a = 0._wp
  END SUBROUTINE init
"""
TAIL = """
  SUBROUTINE run(n, cvv, cvd, shfl, evapotrans, ta, rho, ufts, ufvs) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(wp), VALUE :: cvv, cvd
    REAL(wp) :: shfl(n,1), evapotrans(n,1), ta(n,1), rho(n,1), ufts(n,1), ufvs(n,1)
    TYPE(t_domain), TARGET :: d
    TYPE(t_domain), POINTER :: domain
    d%i_endidx_c = n
    domain => d
    CALL compute_energy_fluxes(domain, cvv, cvd, shfl, evapotrans, ta, rho, ufts, ufvs)
  END SUBROUTINE run
END MODULE x
"""


def main(src, fc):
    from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_graupel_constants
    from legoesm.atmosphere.physics.turbulence.icon_tmx import evaporation_energy_flux
    lines = (pathlib.Path(src) / REL).read_text().splitlines(keepends=True)
    b, e = span(lines, "compute_energy_fluxes")
    text = "".join(lines[b:e + 1])
    sha = hashlib.sha256(text.encode()).hexdigest()
    if sha != SPAN_SHA256:
        raise SystemExit(f"{REL}:{b + 1}-{e + 1} sha256 {sha} != pinned {SPAN_SHA256}")
    n, rng = 1000, np.random.default_rng(0)
    shfl, evap, ta, rho = (rng.uniform(lo, hi, n) for lo, hi in ((-400, 50), (-3e-4, 1e-4), (200, 320), (0.8, 1.4)))
    ufts, ufvs = np.zeros(n), np.zeros(n)
    c = icon_aes_graupel_constants()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "x.f90").write_text(HEAD + text + TAIL)
        subprocess.run([fc, "-O0", "-ffp-contract=off", "-cpp", "-shared", "-fPIC", "-J", tmp, "-o", tmp / "x.so",
                        tmp / "x.f90"], check=True)
        ctypes.CDLL(str(tmp / "x.so")).run(n, *(ctypes.c_double(c[k]) for k in ("cvv", "cvd")), *(
            a.ctypes.data_as(ctypes.c_void_p) for a in (shfl, evap, ta, rho, ufts, ufvs)))
    port = np.asarray(evaporation_energy_flux(evap, ta))
    bad = int((port != ufvs).sum()) + int((shfl != ufts).sum())
    print(f"{REL}:{b + 1}-{e + 1}: {n} columns, |ufvs| up to {np.abs(ufvs).max():.4g} W/m2, {bad} differ")
    if bad or not np.abs(ufvs).max() > 1.0:
        raise SystemExit("FAILED")
    print("BITWISE")


if __name__ == "__main__":
    main(*sys.argv[1:3])

! Array buffers are caller-owned. Only convert the C flag representation.
MODULE icon_kessler_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE microphysics_1mom_schemes, ONLY: kessler_run
  IMPLICIT NONE
CONTAINS
  SUBROUTINE oracle_kessler(nvec, ke, ivstart, ivend, kstart, idbg, zdt, qc0, &
       l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend, dz, t, p, rho, qv, qc, qr, &
       prr_gsp, qrsflux, ddt_tend_t, ddt_tend_qv, ddt_tend_qc, ddt_tend_qr) &
       BIND(C, name='oracle_kessler')
    INTEGER(c_int), VALUE :: nvec, ke, ivstart, ivend, kstart, idbg
    INTEGER(c_int), VALUE :: l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend
    REAL(c_double), VALUE :: zdt, qc0
    REAL(c_double), INTENT(IN) :: dz(nvec,ke), p(nvec,ke), rho(nvec,ke)
    REAL(c_double), INTENT(INOUT) :: t(nvec,ke), qv(nvec,ke), qc(nvec,ke), qr(nvec,ke)
    REAL(c_double), INTENT(INOUT) :: prr_gsp(nvec), qrsflux(nvec,ke)
    REAL(c_double), INTENT(INOUT) :: ddt_tend_t(nvec,ke), ddt_tend_qv(nvec,ke)
    REAL(c_double), INTENT(INOUT) :: ddt_tend_qc(nvec,ke), ddt_tend_qr(nvec,ke)
    CALL kessler_run(nvec, ke, ivstart, ivend, kstart, idbg, zdt, dz, t, p, rho, qv, qc, qr, &
         qc0, prr_gsp, qrsflux, l_cv /= 0, ldass_lhn /= 0, ldiag_ttend /= 0, ldiag_qtend /= 0, &
         ddt_tend_t, ddt_tend_qv, ddt_tend_qc, ddt_tend_qr)
  END SUBROUTINE oracle_kessler
END MODULE icon_kessler_oracle

! Stage 2 wrapper linked beside the stage 1 initialization and getters.
MODULE icon_cloudice2mom_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE microphysics_1mom_schemes, ONLY: cloudice2mom_run
  USE gscp_data, ONLY: ice_coeffs, ice2mom
  IMPLICIT NONE
CONTAINS
  SUBROUTINE oracle_ice_coefficients(c) BIND(C)
    REAL(c_double), INTENT(OUT) :: c(7)
    c = [ice_coeffs%sc_delta_q, ice_coeffs%sc_theta_q, ice_coeffs%sc_delta_n, &
         ice_coeffs%sc_theta_n, ice2mom%a_vel, ice2mom%b_vel, ice2mom%s_vel]
  END SUBROUTINE

  SUBROUTINE oracle_cloudice2mom(nvec, ke, ivstart, ivend, kstart, idbg, zdt, qi0, qc0, &
      l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend, ithermo_water, dz, t, p, rho, qv, qc, qi, qr, qs, &
      qnc, qni, ninact, w, tropicsmask, prr, prs, pri, qrsflux, dt, dqv, dqc, dqi, dqr, dqs) BIND(C)
    INTEGER(c_int), VALUE :: nvec, ke, ivstart, ivend, kstart, idbg
    INTEGER(c_int), VALUE :: l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend, ithermo_water
    REAL(c_double), VALUE :: zdt, qi0, qc0
    REAL(c_double) :: dz(nvec,ke), t(nvec,ke), p(nvec,ke), rho(nvec,ke), qv(nvec,ke), qc(nvec,ke)
    REAL(c_double) :: qi(nvec,ke), qr(nvec,ke), qs(nvec,ke), qni(nvec,ke), ninact(nvec,ke), w(nvec,ke)
    REAL(c_double) :: qnc(nvec), tropicsmask(nvec), prr(nvec), prs(nvec), pri(nvec), qrsflux(nvec,ke)
    REAL(c_double) :: dt(nvec,ke), dqv(nvec,ke), dqc(nvec,ke), dqi(nvec,ke), dqr(nvec,ke), dqs(nvec,ke)
    ! dustnum and dustsfc deliberately omitted.
    CALL cloudice2mom_run(nvec, ke, ivstart, ivend, kstart, idbg, zdt, dz, w, t, p, rho, qv, qc, qi, qr, qs, &
        qnc, tropicsmask, qi0, qc0, qni, ninact, prr_gsp=prr, prs_gsp=prs, pri_gsp=pri, qrsflux=qrsflux, &
        l_cv=l_cv /= 0, ithermo_water=ithermo_water, ice_nucleation=1, ldass_lhn=ldass_lhn /= 0, &
        ldiag_ttend=ldiag_ttend /= 0, ldiag_qtend=ldiag_qtend /= 0, &
        ddt_tend_t=dt, ddt_tend_qv=dqv, ddt_tend_qc=dqc, ddt_tend_qi=dqi, ddt_tend_qr=dqr, ddt_tend_qs=dqs)
  END SUBROUTINE
END MODULE

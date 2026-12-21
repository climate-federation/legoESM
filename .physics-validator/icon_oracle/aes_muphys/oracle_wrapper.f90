! BIND(C) entry points for the compiled ICON AES muphys graupel oracle (called via ctypes).
!
! Scalars by VALUE, arrays as explicit-shape (nvec, ke) column-major buffers owned
! by the caller. The wrapper forwards to ICON's own routines in mo_aes_graupel,
! mo_aes_thermo and mo_cloud_mig.
MODULE icon_aes_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp, i4
  USE mo_aes_graupel, ONLY: graupel_run
  ! The build-local visibility patch exposes dqsatdT and dqsatdT_ice.
  USE mo_aes_thermo, ONLY: saturation_adjustment, potential_temperature, dewpoint_temperature, &
       specific_humidity, dqsatdT, dqsatdT_ice, vaporization_energy, sublimation_energy, sat_pres_water, sat_pres_ice
  USE mo_cloud_mig, ONLY: cloud_mig
  IMPLICIT NONE
  PRIVATE

CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  ! graupel_run with every argument explicit (1-based ivstart/ivend/kstart as ICON).
  SUBROUTINE oracle_graupel(nvec, ke, ivstart, ivend, kstart, dt, cia, dz, t, p, rho, qv, qc, &
       qi, qr, qs, qg, qnc, prr_gsp, pri_gsp, prs_gsp, prg_gsp, pflx, pre_gsp) &
       BIND(C, name='oracle_graupel')
    INTEGER(c_int), VALUE :: nvec, ke, ivstart, ivend, kstart
    REAL(c_double), VALUE :: dt, cia
    REAL(c_double), INTENT(IN) :: dz(nvec, ke), p(nvec, ke), rho(nvec, ke), qnc(nvec)
    REAL(c_double), INTENT(INOUT) :: t(nvec, ke), qv(nvec, ke), qc(nvec, ke), qi(nvec, ke), &
         qr(nvec, ke), qs(nvec, ke), qg(nvec, ke)
    REAL(c_double), INTENT(INOUT) :: pflx(nvec, ke), prr_gsp(nvec), pri_gsp(nvec), &
         prs_gsp(nvec), prg_gsp(nvec), pre_gsp(nvec)
    CALL graupel_run(nvec, ke, ivstart, ivend, kstart, dt, cia, dz, t, p, rho, qv, qc, qi, qr, &
         qs, qg, qnc, prr_gsp, pri_gsp, prs_gsp, prg_gsp, pflx, pre_gsp)
  END SUBROUTINE oracle_graupel

  ! ICON AES saturation adjustment (measurement only: the port uses the repo's).
  SUBROUTINE oracle_satad(nvec, ke, ilo, iup, klo, kup, te, qve, qce, qre, qti, rho) &
       BIND(C, name='oracle_satad')
    INTEGER(c_int), VALUE :: nvec, ke, ilo, iup, klo, kup
    REAL(c_double), INTENT(INOUT) :: te(nvec, ke), qve(nvec, ke), qce(nvec, ke)
    REAL(c_double), INTENT(IN) :: qre(nvec, ke), qti(nvec, ke), rho(nvec, ke)
    CALL saturation_adjustment(INT(ilo, i4), INT(iup, i4), INT(klo, i4), INT(kup, i4), &
         te, qve, qce, qre, qti, rho)
  END SUBROUTINE oracle_satad

  ! The full AES call: satad -> graupel_run -> satad -> tendencies (measurement only).
  SUBROUTINE oracle_cloud_mig(nvec, ke, jcs, jce, pdtime, cia, dz, rho, pf, ta, qv, qc, qi, qr, &
       qs, qg, tend_ta, tend_qv, tend_qc, tend_qi, tend_qr, tend_qs, tend_qg, pr_rain, pr_ice, &
       pr_snow, pr_grpl, pr_eflx) BIND(C, name='oracle_cloud_mig')
    INTEGER(c_int), VALUE :: nvec, ke, jcs, jce
    REAL(c_double), VALUE :: pdtime, cia
    REAL(c_double), INTENT(IN) :: dz(nvec, ke), rho(nvec, ke), pf(nvec, ke), ta(nvec, ke), &
         qv(nvec, ke), qc(nvec, ke), qi(nvec, ke), qr(nvec, ke), qs(nvec, ke), qg(nvec, ke)
    REAL(c_double), INTENT(INOUT) :: tend_ta(nvec, ke), tend_qv(nvec, ke), tend_qc(nvec, ke), &
         tend_qi(nvec, ke), tend_qr(nvec, ke), tend_qs(nvec, ke), tend_qg(nvec, ke), &
         pr_rain(nvec), pr_ice(nvec), pr_snow(nvec), pr_grpl(nvec), pr_eflx(nvec)
    CALL cloud_mig(jcs, jce, pdtime, cia, dz, rho, pf, ta, qv, qc, qi, qr, qs, qg, tend_ta, &
         tend_qv, tend_qc, tend_qi, tend_qr, tend_qs, tend_qg, pr_rain, pr_ice, pr_snow, &
         pr_grpl, pr_eflx)
  END SUBROUTINE oracle_cloud_mig

  SUBROUTINE oracle_potential_temperature(n, t, p, theta) BIND(C, name='oracle_potential_temperature')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n), p(n)
    REAL(c_double), INTENT(OUT) :: theta(n)
    INTEGER :: i
    DO i = 1, n
      theta(i) = potential_temperature(t(i), p(i))
    END DO
  END SUBROUTINE oracle_potential_temperature

  SUBROUTINE oracle_dewpoint_temperature(n, t, qv, p, td) BIND(C, name='oracle_dewpoint_temperature')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n), qv(n), p(n)
    REAL(c_double), INTENT(OUT) :: td(n)
    INTEGER :: i
    DO i = 1, n
      td(i) = dewpoint_temperature(t(i), qv(i), p(i))
    END DO
  END SUBROUTINE oracle_dewpoint_temperature

  SUBROUTINE oracle_specific_humidity(n, pvapor, p, qv) BIND(C, name='oracle_specific_humidity')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: pvapor(n), p(n)
    REAL(c_double), INTENT(OUT) :: qv(n)
    INTEGER :: i
    DO i = 1, n
      qv(i) = specific_humidity(pvapor(i), p(i))
    END DO
  END SUBROUTINE oracle_specific_humidity

  SUBROUTINE oracle_dqsatdT(n, qs, t, slope) BIND(C, name='oracle_dqsatdT')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: qs(n), t(n)
    REAL(c_double), INTENT(OUT) :: slope(n)
    INTEGER :: i
    DO i = 1, n
      slope(i) = dqsatdT(qs(i), t(i))
    END DO
  END SUBROUTINE oracle_dqsatdT

  SUBROUTINE oracle_dqsatdT_ice(n, qs, t, slope) BIND(C, name='oracle_dqsatdT_ice')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: qs(n), t(n)
    REAL(c_double), INTENT(OUT) :: slope(n)
    INTEGER :: i
    DO i = 1, n
      slope(i) = dqsatdT_ice(qs(i), t(i))
    END DO
  END SUBROUTINE oracle_dqsatdT_ice

  SUBROUTINE oracle_vaporization_energy(n, t, energy) BIND(C, name='oracle_vaporization_energy')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(OUT) :: energy(n)
    INTEGER :: i
    DO i = 1, n
      energy(i) = vaporization_energy(t(i))
    END DO
  END SUBROUTINE oracle_vaporization_energy

  SUBROUTINE oracle_sublimation_energy(n, t, energy) BIND(C, name='oracle_sublimation_energy')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(OUT) :: energy(n)
    INTEGER :: i
    DO i = 1, n
      energy(i) = sublimation_energy(t(i))
    END DO
  END SUBROUTINE oracle_sublimation_energy

  ! Compiled saturation pressures for the pressure-based saturation humidity inputs.
  SUBROUTINE oracle_saturation_pressures(n, t, water, ice) BIND(C, name='oracle_saturation_pressures')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(OUT) :: water(n), ice(n)
    INTEGER :: i
    DO i = 1, n
      water(i) = sat_pres_water(t(i))
      ice(i) = sat_pres_ice(t(i))
    END DO
  END SUBROUTINE oracle_saturation_pressures

END MODULE icon_aes_oracle

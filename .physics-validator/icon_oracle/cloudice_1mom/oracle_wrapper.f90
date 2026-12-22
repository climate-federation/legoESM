! BIND(C) entry points for the compiled ICON cloudice oracle (called via ctypes).
!
! Every argument is explicit: scalars by VALUE, arrays as explicit-shape
! (nvec, ke) column-major buffers owned by the caller.  The wrapper only
! converts integer flags to LOGICAL and forwards to ICON's own public API
! (microphysics_1mom_schemes / mo_granules_phys), exactly as
! ICON's standalone driver test/microphysics_1mom_schemes does.
MODULE icon_cloudice_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE, INTRINSIC :: iso_fortran_env, ONLY: error_unit
  USE mo_kind, ONLY: wp
  USE mo_exception, ONLY: init_logger
  USE mo_granules_phys, ONLY: init_satpres_coeffs, c1es, c3les, c3ies, c4les, c4ies
  USE microphysics_1mom_schemes, ONLY: microphysics_1mom_init, cloudice_run
  USE microphysics_1mom_schemes, ONLY: get_cloud_number
  USE microphysics_1mom_schemes, ONLY: get_mean_crystal_mass
  USE microphysics_1mom_schemes, ONLY: get_mean_snowdrift_mass
  USE microphysics_1mom_schemes, ONLY: get_params_for_reff_coefficients
  USE microphysics_1mom_schemes, ONLY: get_params_for_reff_coefficients_gscp3
  USE microphysics_1mom_schemes, ONLY: get_params_for_ncn_calculation
  USE microphysics_1mom_schemes, ONLY: get_params_for_dbz_calculation
  USE microphysics_1mom_schemes, ONLY: get_terminal_fall_velocity_ice
  USE microphysics_1mom_schemes, ONLY: get_snow_temperature
  USE microphysics_1mom_schemes, ONLY: set_terminal_fall_velocity_ice
  USE gscp_data, ONLY: ccsrim, ccsagg, ccsdep, ccsvel, ccsvxp, ccslam, ccslxp, ccswxp, ccsaxp, &
       ccsdxp, ccshi1, ccdvtp, ccidep, zconst, zcev0, zbev0, zcevxp, zbevxp, zvzxp, zvz0r0, &
       zn0r, zar, zceff_min, v0snow, zcsg, zvz0i, icesedi_exp, rain_n0_factor, mu_rain, &
       zxiconv, ageo_snow, lvariable_rain_n0
  IMPLICIT NONE
  PRIVATE

  INTEGER, PARAMETER :: n_coef = 37

CONTAINS

  SUBROUTINE oracle_abort()
    ERROR STOP 'icon_cloudice_oracle: ICON called finish()'
  END SUBROUTINE oracle_abort

  ! Returns 0 on success; nonzero = init_satpres_coeffs error code, or -1 if wp /= c_double.
  INTEGER(c_int) FUNCTION oracle_init(igscp, itype_satpres, tune_zceff_min, tune_v0snow, &
       tune_zcsg, tune_zvz0i, tune_mu_rain, tune_dice_conv, tune_icesedi_exp, &
       tune_rain_n0_factor, lvariable_rain_n0_in) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: igscp, itype_satpres, lvariable_rain_n0_in
    REAL(c_double), VALUE :: tune_zceff_min, tune_v0snow, tune_zcsg, tune_zvz0i, tune_mu_rain, &
         tune_dice_conv, tune_icesedi_exp, tune_rain_n0_factor
    IF (wp /= c_double) THEN
      oracle_init = -1
      RETURN
    END IF
    CALL init_logger(0, .TRUE., error_unit, callback_abort=oracle_abort)
    oracle_init = init_satpres_coeffs(itype_satpres)
    IF (oracle_init /= 0) RETURN
    CALL microphysics_1mom_init(igscp=igscp, tune_zceff_min=tune_zceff_min, &
         tune_v0snow=tune_v0snow, tune_zcsg=tune_zcsg, tune_zvz0i=tune_zvz0i, &
         tune_mu_rain=tune_mu_rain, tune_dice_conv=tune_dice_conv, &
         tune_icesedi_exp=tune_icesedi_exp, tune_rain_n0_factor=tune_rain_n0_factor, &
         lvariable_rain_n0=(lvariable_rain_n0_in /= 0))
  END FUNCTION oracle_init

  ! Module coefficients set by oracle_init (order = COEF_NAMES in oracle.py).
  SUBROUTINE oracle_coefficients(c) BIND(C, name='oracle_coefficients')
    REAL(c_double), INTENT(OUT) :: c(n_coef)
    c = [ccsrim, ccsagg, ccsdep, ccsvel, ccsvxp, ccslam, ccslxp, ccswxp, ccsaxp, ccsdxp, &
         ccshi1, ccdvtp, ccidep, zconst, zcev0, zbev0, zcevxp, zbevxp, zvzxp, zvz0r0, &
         zn0r, zar, zceff_min, v0snow, zcsg, zvz0i, icesedi_exp, rain_n0_factor, mu_rain, &
         zxiconv, ageo_snow, MERGE(1.0_wp, 0.0_wp, lvariable_rain_n0), &
         c1es, c3les, c3ies, c4les, c4ies]
  END SUBROUTINE oracle_coefficients

  SUBROUTINE oracle_cloudice(nvec, ke, ivstart, ivend, kstart, idbg, zdt, qi0, qc0, &
       l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend, ithermo_water, &
       dz, t, p, rho, qv, qc, qi, qr, qs, qnc, zninc, &
       prr_gsp, prs_gsp, pri_gsp, qrsflux, &
       ddt_tend_t, ddt_tend_qv, ddt_tend_qc, ddt_tend_qi, ddt_tend_qr, ddt_tend_qs) &
       BIND(C, name='oracle_cloudice')
    INTEGER(c_int), VALUE :: nvec, ke, ivstart, ivend, kstart, idbg, ithermo_water
    INTEGER(c_int), VALUE :: l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend
    REAL(c_double), VALUE :: zdt, qi0, qc0
    REAL(c_double), INTENT(IN) :: dz(nvec, ke), p(nvec, ke), rho(nvec, ke)
    REAL(c_double), INTENT(INOUT) :: t(nvec, ke), qv(nvec, ke), qc(nvec, ke), qi(nvec, ke), &
         qr(nvec, ke), qs(nvec, ke), zninc(nvec, ke), qrsflux(nvec, ke)
    REAL(c_double), INTENT(INOUT) :: qnc(nvec), prr_gsp(nvec), prs_gsp(nvec), pri_gsp(nvec)
    REAL(c_double), INTENT(INOUT) :: ddt_tend_t(nvec, ke), ddt_tend_qv(nvec, ke), ddt_tend_qc(nvec, ke), &
         ddt_tend_qi(nvec, ke), ddt_tend_qr(nvec, ke), ddt_tend_qs(nvec, ke)

    CALL cloudice_run(nvec=nvec, ke=ke, ivstart=ivstart, ivend=ivend, kstart=kstart, &
         zdt=zdt, qi0=qi0, qc0=qc0, dz=dz, &
         t=t, p=p, rho=rho, qv=qv, qc=qc, qi=qi, qr=qr, qs=qs, &
         qnc=qnc, zninc=zninc, &
         prr_gsp=prr_gsp, prs_gsp=prs_gsp, pri_gsp=pri_gsp, qrsflux=qrsflux, &
         ldiag_ttend=(ldiag_ttend /= 0), ldiag_qtend=(ldiag_qtend /= 0), &
         ddt_tend_t=ddt_tend_t, ddt_tend_qv=ddt_tend_qv, ddt_tend_qc=ddt_tend_qc, &
         ddt_tend_qi=ddt_tend_qi, ddt_tend_qr=ddt_tend_qr, ddt_tend_qs=ddt_tend_qs, &
         idbg=idbg, l_cv=(l_cv /= 0), ldass_lhn=(ldass_lhn /= 0), ithermo_water=ithermo_water)
  END SUBROUTINE oracle_cloudice

  SUBROUTINE oracle_get_cloud_number(cloud_num) &
       BIND(C, name='oracle_get_cloud_number')
    REAL(c_double), INTENT(OUT) :: cloud_num
    CALL get_cloud_number(cloud_num)
  END SUBROUTINE oracle_get_cloud_number

  SUBROUTINE oracle_get_mean_crystal_mass(zxiconv) &
       BIND(C, name='oracle_get_mean_crystal_mass')
    REAL(c_double), INTENT(OUT) :: zxiconv
    CALL get_mean_crystal_mass(zxiconv)
  END SUBROUTINE oracle_get_mean_crystal_mass

  SUBROUTINE oracle_get_mean_snowdrift_mass(zxidrift) &
       BIND(C, name='oracle_get_mean_snowdrift_mass')
    REAL(c_double), INTENT(OUT) :: zxidrift
    CALL get_mean_snowdrift_mass(zxidrift)
  END SUBROUTINE oracle_get_mean_snowdrift_mass

  SUBROUTINE oracle_get_params_for_reff_coefficients(zami, zmi0, zmimax, zn0r, mu_rain, ageo_snow, zbms, zmsmin) &
       BIND(C, name='oracle_get_params_for_reff_coefficients')
    REAL(c_double), INTENT(OUT) :: zami
    REAL(c_double), INTENT(OUT) :: zmi0
    REAL(c_double), INTENT(OUT) :: zmimax
    REAL(c_double), INTENT(OUT) :: zn0r
    REAL(c_double), INTENT(OUT) :: mu_rain
    REAL(c_double), INTENT(OUT) :: ageo_snow
    REAL(c_double), INTENT(OUT) :: zbms
    REAL(c_double), INTENT(OUT) :: zmsmin
    CALL get_params_for_reff_coefficients(zami, zmi0, zmimax, zn0r, mu_rain, ageo_snow, zbms, zmsmin)
  END SUBROUTINE oracle_get_params_for_reff_coefficients

  SUBROUTINE oracle_get_params_for_reff_coefficients_gscp3(zami, zmi0) &
       BIND(C, name='oracle_get_params_for_reff_coefficients_gscp3')
    REAL(c_double), INTENT(OUT) :: zami
    REAL(c_double), INTENT(OUT) :: zmi0
    CALL get_params_for_reff_coefficients_gscp3(zami, zmi0)
  END SUBROUTINE oracle_get_params_for_reff_coefficients_gscp3

  SUBROUTINE oracle_get_params_for_ncn_calculation(isnow_n0temp, ageo_snow, zn0s1, zn0s2, znimax, mma, mmb) &
       BIND(C, name='oracle_get_params_for_ncn_calculation')
    INTEGER(c_int), INTENT(OUT) :: isnow_n0temp
    REAL(c_double), INTENT(OUT) :: ageo_snow
    REAL(c_double), INTENT(OUT) :: zn0s1
    REAL(c_double), INTENT(OUT) :: zn0s2
    REAL(c_double), INTENT(OUT) :: znimax
    REAL(c_double), INTENT(OUT) :: mma(10)
    REAL(c_double), INTENT(OUT) :: mmb(10)
    CALL get_params_for_ncn_calculation(isnow_n0temp, ageo_snow, zn0s1, zn0s2, znimax, mma, mmb)
  END SUBROUTINE oracle_get_params_for_ncn_calculation

  SUBROUTINE oracle_get_params_for_dbz_calculation( &
       isnow_n0temp, zami, mu_rain, zams_ci, zams_gr, zbms, znimax, zthn, mma, mmb, zcnue) &
       BIND(C, name='oracle_get_params_for_dbz_calculation')
    INTEGER(c_int), INTENT(OUT) :: isnow_n0temp
    REAL(c_double), INTENT(OUT) :: zami
    REAL(c_double), INTENT(OUT) :: mu_rain
    REAL(c_double), INTENT(OUT) :: zams_ci
    REAL(c_double), INTENT(OUT) :: zams_gr
    REAL(c_double), INTENT(OUT) :: zbms
    REAL(c_double), INTENT(OUT) :: znimax
    REAL(c_double), INTENT(OUT) :: zthn
    REAL(c_double), INTENT(OUT) :: mma(10)
    REAL(c_double), INTENT(OUT) :: mmb(10)
    REAL(c_double), INTENT(OUT) :: zcnue
    CALL get_params_for_dbz_calculation(isnow_n0temp, zami, mu_rain, zams_ci, zams_gr, zbms, znimax, zthn, mma, mmb, zcnue)
  END SUBROUTINE oracle_get_params_for_dbz_calculation

  SUBROUTINE oracle_get_terminal_fall_velocity_ice(zvz0i) &
       BIND(C, name='oracle_get_terminal_fall_velocity_ice')
    REAL(c_double), INTENT(OUT) :: zvz0i
    CALL get_terminal_fall_velocity_ice(zvz0i)
  END SUBROUTINE oracle_get_terminal_fall_velocity_ice

  SUBROUTINE oracle_get_snow_temperature(isnow_n0temp) &
       BIND(C, name='oracle_get_snow_temperature')
    INTEGER(c_int), INTENT(OUT) :: isnow_n0temp
    CALL get_snow_temperature(isnow_n0temp)
  END SUBROUTINE oracle_get_snow_temperature

  SUBROUTINE oracle_set_terminal_fall_velocity_ice(zvz0i) &
       BIND(C, name='oracle_set_terminal_fall_velocity_ice')
    REAL(c_double), INTENT(IN) :: zvz0i
    CALL set_terminal_fall_velocity_ice(zvz0i)
  END SUBROUTINE oracle_set_terminal_fall_velocity_ice

END MODULE icon_cloudice_oracle

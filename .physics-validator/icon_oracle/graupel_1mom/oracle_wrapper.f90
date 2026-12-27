! BIND(C) entry points for the compiled ICON graupel oracle (called via ctypes).
!
! Every argument is explicit: scalars by VALUE, arrays as explicit-shape
! (nvec, ke) column-major buffers owned by the caller.  The wrapper only
! converts integer flags to LOGICAL and forwards to ICON's own public API
! (microphysics_1mom_schemes / mo_granules_phys / mo_satad), exactly as
! ICON's standalone driver test/microphysics_1mom_schemes does.
! Module state that ICON reads but never initialises in a standalone call
! (mo_nwp_tuning_config::tune_supsat_limfac) is set explicitly from an
! argument, never left to uninitialised memory.
MODULE icon_graupel_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE, INTRINSIC :: iso_fortran_env, ONLY: error_unit
  USE mo_kind, ONLY: wp
  USE mo_exception, ONLY: init_logger
  USE mo_granules_phys, ONLY: init_satpres_coeffs, c1es, c3les, c3ies, c4les, c4ies
  USE microphysics_1mom_schemes, ONLY: microphysics_1mom_init, graupel_run
  USE gscp_data, ONLY: ccsrim, ccsagg, ccsdep, ccsvel, ccsvxp, ccslam, ccslxp, ccswxp, ccsaxp, &
       ccsdxp, ccshi1, ccdvtp, ccidep, zconst, zcev0, zbev0, zcevxp, zbevxp, zvzxp, zvz0r0, &
       zn0r, zar, zceff_min, v0snow, zcsg, zvz0i, icesedi_exp, rain_n0_factor, mu_rain, &
       zxiconv, ageo_snow, lvariable_rain_n0
  USE mo_nwp_tuning_config, ONLY: tune_supsat_limfac
  USE mo_satad, ONLY: satad_v_3d
  IMPLICIT NONE
  PRIVATE

  INTEGER, PARAMETER :: n_coef = 37

CONTAINS

  SUBROUTINE oracle_abort()
    ERROR STOP 'icon_graupel_oracle: ICON called finish()'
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

  SUBROUTINE oracle_graupel(nvec, ke, ivstart, ivend, kstart, idbg, zdt, qi0, qc0, &
       use3dcdnc, l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend, ithermo_water, &
       dz, t, p, rho, qv, qc, qi, qr, qs, qg, qnc, qnc3d, zninc, &
       prr_gsp, prs_gsp, pri_gsp, prg_gsp, qrsflux, &
       ddt_tend_t, ddt_tend_qv, ddt_tend_qc, ddt_tend_qi, ddt_tend_qr, ddt_tend_qs) &
       BIND(C, name='oracle_graupel')
    INTEGER(c_int), VALUE :: nvec, ke, ivstart, ivend, kstart, idbg, ithermo_water
    INTEGER(c_int), VALUE :: use3dcdnc, l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend
    REAL(c_double), VALUE :: zdt, qi0, qc0
    REAL(c_double), INTENT(IN) :: dz(nvec, ke), p(nvec, ke), rho(nvec, ke), qnc3d(nvec, ke)
    REAL(c_double), INTENT(INOUT) :: t(nvec, ke), qv(nvec, ke), qc(nvec, ke), qi(nvec, ke), &
         qr(nvec, ke), qs(nvec, ke), qg(nvec, ke), zninc(nvec, ke), qrsflux(nvec, ke)
    REAL(c_double), INTENT(INOUT) :: qnc(nvec), prr_gsp(nvec), prs_gsp(nvec), pri_gsp(nvec), prg_gsp(nvec)
    REAL(c_double), INTENT(INOUT) :: ddt_tend_t(nvec, ke), ddt_tend_qv(nvec, ke), ddt_tend_qc(nvec, ke), &
         ddt_tend_qi(nvec, ke), ddt_tend_qr(nvec, ke), ddt_tend_qs(nvec, ke)

    CALL graupel_run(nvec=nvec, ke=ke, ivstart=ivstart, ivend=ivend, kstart=kstart, &
         zdt=zdt, qi0=qi0, qc0=qc0, use3Dcdnc=(use3dcdnc /= 0), dz=dz, &
         t=t, p=p, rho=rho, qv=qv, qc=qc, qi=qi, qr=qr, qs=qs, qg=qg, &
         qnc=qnc, qnc3d=qnc3d, zninc=zninc, &
         prr_gsp=prr_gsp, prs_gsp=prs_gsp, pri_gsp=pri_gsp, prg_gsp=prg_gsp, qrsflux=qrsflux, &
         ldiag_ttend=(ldiag_ttend /= 0), ldiag_qtend=(ldiag_qtend /= 0), &
         ddt_tend_t=ddt_tend_t, ddt_tend_qv=ddt_tend_qv, ddt_tend_qc=ddt_tend_qc, &
         ddt_tend_qi=ddt_tend_qi, ddt_tend_qr=ddt_tend_qr, ddt_tend_qs=ddt_tend_qs, &
         idbg=idbg, l_cv=(l_cv /= 0), ldass_lhn=(ldass_lhn /= 0), ithermo_water=ithermo_water)
  END SUBROUTINE oracle_graupel

  ! w has ke+1 half levels, as satad_v_3D declares.
  SUBROUTINE oracle_satad(maxiter, tol, supsat_limfac, idim, kdim, ilo, iup, klo, kup, &
       te, qve, qce, rhotot, w) BIND(C, name='oracle_satad')
    INTEGER(c_int), VALUE :: maxiter, idim, kdim, ilo, iup, klo, kup
    REAL(c_double), VALUE :: tol, supsat_limfac
    REAL(c_double), INTENT(INOUT) :: te(idim, kdim), qve(idim, kdim), qce(idim, kdim)
    REAL(c_double), INTENT(IN) :: rhotot(idim, kdim), w(idim, kdim + 1)
    tune_supsat_limfac = supsat_limfac
    CALL satad_v_3d(maxiter=maxiter, tol=tol, te=te, qve=qve, qce=qce, rhotot=rhotot, w=w, &
         idim=idim, kdim=kdim, ilo=ilo, iup=iup, klo=klo, kup=kup)
  END SUBROUTINE oracle_satad

END MODULE icon_graupel_oracle

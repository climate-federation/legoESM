! BIND(C) entry points for the compiled ICON effective-radius oracle (via ctypes).
!
! Scalars by VALUE (logicals as c_int 0/1), arrays as explicit-shape column-major
! buffers owned by the caller.  The wrapper forwards to ICON's mo_reff_main in the
! order ICON's driver (atm_phy_nwp/mo_nwp_reff_interface.f90 init_reff / set_reff /
! combine_phases_radiation_reff) calls it: init_reff_calc, then per block
! mapping_indices (or mapping_indices_gscp3), calculate_ncn, calculate_reff;
! combine_reff and set_max_reff separately.
! Optional arguments ICON's driver omits are passed as disassociated pointers /
! unallocated allocatables (absent, Fortran 2008).
! Pinned memory (vote E10): reff_coeff, ncn_coeff and ncn_param_incloud are set to 0
! before init_reff_calc (ICON allocates them uninitialised; the driver's
! reff_calc_dom is a module variable).
MODULE icon_reff_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE, INTRINSIC :: iso_fortran_env, ONLY: error_unit
  USE mo_kind, ONLY: wp, i4
  USE mo_exception, ONLY: init_logger
  USE microphysics_1mom_schemes, ONLY: microphysics_1mom_init
  USE mo_radiation_config, ONLY: irad_aero
  USE mo_reff_types, ONLY: t_reff_calc
  USE mo_reff_main, ONLY: init_reff_calc, mapping_indices, mapping_indices_gscp3, &
       calculate_ncn, calculate_reff, combine_reff, set_max_reff
  IMPLICIT NONE
  PRIVATE

CONTAINS

  SUBROUTINE oracle_abort()
    ERROR STOP 'icon_reff_oracle: ICON called finish()'
  END SUBROUTINE oracle_abort

  ! 0 on success, -1 if wp /= c_double.  The one-moment parameters mo_reff_main
  ! reads (get_params_for_*) are module variables set by microphysics_1mom_init.
  INTEGER(c_int) FUNCTION oracle_init(igscp, tune_zceff_min, tune_v0snow, tune_zcsg, &
       tune_zvz0i, tune_mu_rain, tune_dice_conv, tune_icesedi_exp, tune_rain_n0_factor, &
       lvariable_rain_n0_in) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: igscp, lvariable_rain_n0_in
    REAL(c_double), VALUE :: tune_zceff_min, tune_v0snow, tune_zcsg, tune_zvz0i, tune_mu_rain, &
         tune_dice_conv, tune_icesedi_exp, tune_rain_n0_factor
    IF (wp /= c_double) THEN
      oracle_init = -1
      RETURN
    END IF
    CALL init_logger(0, .TRUE., error_unit, callback_abort=oracle_abort)
    CALL microphysics_1mom_init(igscp=igscp, tune_zceff_min=tune_zceff_min, &
         tune_v0snow=tune_v0snow, tune_zcsg=tune_zcsg, tune_zvz0i=tune_zvz0i, &
         tune_mu_rain=tune_mu_rain, tune_dice_conv=tune_dice_conv, &
         tune_icesedi_exp=tune_icesedi_exp, tune_rain_n0_factor=tune_rain_n0_factor, &
         lvariable_rain_n0=(lvariable_rain_n0_in /= 0))
    oracle_init = 0
  END FUNCTION oracle_init

  ! iopt(20): hydrometeor, grid_scope, microph_param, has_qtot, has_ncn3d, has_ncn2d,
  !   has_ncn_param, ncn_param, has_dsd_type, dsd_type, has_reff_param, reff_param,
  !   has_reff_fac, has_x_min, has_x_max, has_mu, has_nu, has_r_max, has_r_min, gscp3
  ! ropt(7): reff_fac, x_min, x_max, mu, nu, r_max, r_min
  ! iaer(2): icpl_aero_ice, irad_aero
  ! coef(14): reff_coeff(1:4), ncn_coeff(1:3), x_min, x_max, r_min, r_max, mu, nu, reff_fac
  ! icoef(7): hydrometeor, microph_param, reff_param, dsd_type, ncn_param, grid_scope,
  !   ncn_param_incloud
  ! rc(4): return_fct after init_reff_calc, mapping, calculate_ncn, calculate_reff (1 = .true.)
  SUBROUTINE oracle_reff(klon, klev, is, ie, k_start, iopt, ropt, iaer, q, qtot, ncn3d, &
       ncn2d, rho, t, z_ifc, cams5, cams6, aer_dust, clc, fr_gl, fr_land, mask, ncn, reff, &
       coef, icoef, rc) BIND(C, name='oracle_reff')
    INTEGER(c_int), VALUE :: klon, klev, is, ie, k_start
    INTEGER(c_int), INTENT(IN) :: iopt(20), iaer(2)
    REAL(c_double), INTENT(IN) :: ropt(7)
    REAL(c_double), INTENT(IN), TARGET :: q(klon, klev, 1), qtot(klon, klev, 1), &
         ncn3d(klon, klev, 1), ncn2d(klon, 1), rho(klon, klev), t(klon, klev), &
         z_ifc(klon, klev+1), cams5(klon, klev), cams6(klon, klev), aer_dust(klon), &
         clc(klon, klev), fr_gl(klon), fr_land(klon)
    REAL(c_double), INTENT(INOUT) :: mask(klon, klev), ncn(klon, klev)
    REAL(c_double), INTENT(INOUT), TARGET :: reff(klon, klev, 1)
    REAL(c_double), INTENT(OUT) :: coef(14)
    INTEGER(c_int), INTENT(OUT) :: icoef(7), rc(4)

    TYPE(t_reff_calc) :: rcalc
    REAL(wp), POINTER :: pqtot(:,:,:), pncn3d(:,:,:), pncn2d(:,:)
    REAL(wp), POINTER :: pcams5(:,:), pcams6(:,:), pdust(:)
    INTEGER, ALLOCATABLE :: a_ncn, a_dsd, a_reffp
    REAL(wp), ALLOCATABLE :: a_fac, a_xmin, a_xmax, a_mu, a_nu, a_rmax, a_rmin
    INTEGER(i4) :: indices(klon, klev), n_ind(klev)
    LOGICAL :: rf
    INTEGER :: k, ic
    REAL(wp), TARGET :: qv(klon, klev, 1), qtv(klon, klev, 1), n3v(klon, klev, 1), n2v(klon, 1)

    ! local TARGET copies: INTENT(IN) dummies are not pointer targets ICON may keep
    qv = q; qtv = qtot; n3v = ncn3d; n2v = ncn2d
    NULLIFY(pqtot, pncn3d, pncn2d, pcams5, pcams6, pdust)
    IF (iopt(4) /= 0) pqtot => qtv
    IF (iopt(5) /= 0) pncn3d => n3v
    IF (iopt(6) /= 0) pncn2d => n2v
    IF (iopt(7) /= 0) a_ncn = iopt(8)
    IF (iopt(9) /= 0) a_dsd = iopt(10)
    IF (iopt(11) /= 0) a_reffp = iopt(12)
    IF (iopt(13) /= 0) a_fac = ropt(1)
    IF (iopt(14) /= 0) a_xmin = ropt(2)
    IF (iopt(15) /= 0) a_xmax = ropt(3)
    IF (iopt(16) /= 0) a_mu = ropt(4)
    IF (iopt(17) /= 0) a_nu = ropt(5)
    IF (iopt(18) /= 0) a_rmax = ropt(6)
    IF (iopt(19) /= 0) a_rmin = ropt(7)
    irad_aero = iaer(2)
    IF (iaer(1) == 1) THEN
      SELECT CASE (iaer(2))
      CASE (7, 8)
        pcams5 => cams5; pcams6 => cams6
      CASE (6)
        pdust => aer_dust
      END SELECT
    END IF

    ALLOCATE(rcalc%reff_coeff(4), rcalc%ncn_coeff(3))
    rcalc%reff_coeff = 0.0_wp; rcalc%ncn_coeff = 0.0_wp; rcalc%ncn_param_incloud = 0
    rc = 0; coef = 0.0_wp; icoef = 0
    rf = .TRUE.
    CALL init_reff_calc(rcalc, hydrometeor=iopt(1), grid_scope=iopt(2), microph_param=iopt(3), &
         p_q=qv, p_reff=reff, return_fct=rf, p_qtot=pqtot, p_ncn3D=pncn3d, p_ncn2D=pncn2d, &
         ncn_param=a_ncn, dsd_type=a_dsd, reff_param=a_reffp, reff_fac=a_fac, &
         x_min=a_xmin, x_max=a_xmax, mu=a_mu, nu=a_nu, r_max=a_rmax, r_min=a_rmin)
    rc(1) = MERGE(1, 0, rf)
    coef = [rcalc%reff_coeff(1:4), rcalc%ncn_coeff(1:3), rcalc%x_min, rcalc%x_max, &
            rcalc%r_min, rcalc%r_max, rcalc%mu, rcalc%nu, rcalc%reff_fac]
    icoef = [rcalc%hydrometeor, rcalc%microph_param, rcalc%reff_param, rcalc%dsd_type, &
             rcalc%ncn_param, rcalc%grid_scope, rcalc%ncn_param_incloud]
    IF (.NOT. rf) RETURN

    IF (iopt(20) /= 0) THEN
      CALL mapping_indices_gscp3(indices, n_ind, rcalc, k_start, klev, is, ie, 1, rf)
    ELSE
      CALL mapping_indices(indices, n_ind, rcalc, k_start, klev, is, ie, 1, rf)
    END IF
    rc(2) = MERGE(1, 0, rf)
    IF (.NOT. rf) RETURN
    mask = 0.0_wp
    DO k = 1, klev
      DO ic = 1, n_ind(k)
        mask(indices(ic, k), k) = 1.0_wp
      END DO
    END DO

    CALL calculate_ncn(ncn, rcalc, indices, n_ind, k_start, klev, 1, rho, t, iaer(1), z_ifc, &
         pcams5, pcams6, pdust, rf)
    rc(3) = MERGE(1, 0, rf)
    IF (.NOT. rf) RETURN
    CALL calculate_reff(rcalc, indices, n_ind, rho, k_start, klev, 1, rf, ncn=ncn, clc=clc, &
         fr_gl=fr_gl, fr_land=fr_land)
    rc(4) = MERGE(1, 0, rf)
  END SUBROUTINE oracle_reff

  SUBROUTINE oracle_combine(klon, klev, k_start, k_end, is, ie, q1, reff1, q2, reff2, clc) &
       BIND(C, name='oracle_combine')
    INTEGER(c_int), VALUE :: klon, klev, k_start, k_end, is, ie
    REAL(c_double), INTENT(INOUT) :: q1(klon, klev), reff1(klon, klev), clc(klon, klev)
    REAL(c_double), INTENT(IN) :: q2(klon, klev), reff2(klon, klev)
    CALL combine_reff(q1, reff1, q2, reff2, clc, k_start, k_end, is, ie)
  END SUBROUTINE oracle_combine

  SUBROUTINE oracle_set_max(klon, klev, k_start, k_end, is, ie, q, reff, reff_max) &
       BIND(C, name='oracle_set_max')
    INTEGER(c_int), VALUE :: klon, klev, k_start, k_end, is, ie
    REAL(c_double), VALUE :: reff_max
    REAL(c_double), INTENT(INOUT) :: q(klon, klev), reff(klon, klev)
    CALL set_max_reff(q, reff, reff_max, k_start, k_end, is, ie)
  END SUBROUTINE oracle_set_max

END MODULE icon_reff_oracle

! BIND(C) entry points for the compiled ICON radar reflectivity oracle (called through ctypes).
!
! Every entry only forwards to ICON routines of the pinned commit (compiled from the unmodified files, see the
! job file) or copies ICON module data out.  No real arithmetic is done here (one integer sum, as ICON's driver).
! Scalars are passed by VALUE, arrays are explicit-shape column-major buffers owned by the caller.
! ICON's OPTIONAL dummies are made absent by passing a disassociated pointer (Fortran 2008).
! z_radar holds the caller's pre-call content in cells ICON does not write.
!
! Both ICON routines keep coefficients in SAVE variables from their first call, so a process may call
! oracle_init_1mom or oracle_init_2mom once, for one coefficient set only (run_oracle.py enforces it).
MODULE icon_reflectivity_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_char
  USE mo_kind, ONLY: wp
  USE mo_exception, ONLY: init_logger
  USE mo_physical_constants, ONLY: rhoh2o, rhoice, K_w_0, K_i_0, tmelt
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE gscp_data, ONLY: gscp_set_coefficients
  USE microphysics_1mom_schemes, ONLY: get_params_for_dbz_calculation
  USE mo_atm_phy_nwp_config, ONLY: atm_phy_nwp_config
  USE mo_2mom_mcrph_types, ONLY: particle, aerosol_ccn
  USE mo_2mom_mcrph_config, ONLY: t_cfg_2mom
  USE mo_2mom_mcrph_config_default, ONLY: cfg_2mom_default
  USE mo_2mom_mcrph_setup, ONLY: cfg_params, set_ccn_cloud_type, moment_gamma, rain_mue_dm_relation
  USE mo_2mom_mcrph_main, ONLY: init_2mom_scheme_once, init_2mom_scheme, rain_coeffs
  USE mo_opt_nwp_reflectivity, ONLY: compute_field_dbz_1mom, compute_field_dbz_2mom
  IMPLICIT NONE
  PRIVATE

CONTAINS

  SUBROUTINE oracle_abort()   ! what mo_exception:finish calls after printing its message
    ERROR STOP 7
  END SUBROUTINE oracle_abort

  ! c = the constants compute_field_dbz3d_lin passes: rho_w, rho_ice, K_w, K_ice, T_melt
  SUBROUTINE oracle_info(ok, c) BIND(C, name='oracle_info')
    INTEGER(c_int), INTENT(OUT) :: ok(1)
    REAL(c_double), INTENT(OUT) :: c(5)
    CALL init_logger(0, .TRUE., 0, oracle_abort)
    ok(1) = MERGE(1, 0, wp == c_double)
    c = [rhoh2o, rhoice, K_w_0, K_i_0, tmelt]
  END SUBROUTINE oracle_info

  ! -------------------------------------------------------------------------------- one-moment schemes
  SUBROUTINE oracle_init_1mom(igscp, mu_rain) BIND(C, name='oracle_init_1mom')
    INTEGER(c_int), VALUE :: igscp
    REAL(c_double), VALUE :: mu_rain
    CALL gscp_set_coefficients(igscp=igscp, tune_mu_rain=mu_rain)
  END SUBROUTINE oracle_init_1mom

  ! p = zami, mu_rain, zams_ci, zams_gr, zbms, znimax_Thom, zthn, zcnue
  SUBROUTINE oracle_params_1mom(isnow, p, mma, mmb) BIND(C, name='oracle_params_1mom')
    INTEGER(c_int), INTENT(OUT) :: isnow(1)
    REAL(c_double), INTENT(OUT) :: p(8), mma(10), mmb(10)
    CALL get_params_for_dbz_calculation(isnow(1), p(1), p(2), p(3), p(4), p(5), p(6), p(7), mma, mmb, p(8))
  END SUBROUTINE oracle_params_1mom

  SUBROUTINE oracle_dbz_1mom(npr, nlev, nblks, startblk, endblk, jk_start, startidx1, endidx2, light, full, &
       igscp, igscpaer, has_aer, has_qg, has_ncs, has_nc3, rho_w, rho_ice, k_w, k_ice, t_melt, q_crit,      &
       t, rho, qc, qr, qi, qs, qg, ncs, nc3, z) BIND(C, name='oracle_dbz_1mom')
    INTEGER(c_int), VALUE :: npr, nlev, nblks, startblk, endblk, jk_start, startidx1, endidx2, light, full, &
         igscp, igscpaer, has_aer, has_qg, has_ncs, has_nc3
    REAL(c_double), VALUE :: rho_w, rho_ice, k_w, k_ice, t_melt, q_crit
    REAL(c_double), INTENT(IN), DIMENSION(npr,nlev,nblks) :: t, rho, qc, qr, qi, qs
    REAL(c_double), INTENT(IN), TARGET :: qg(npr,nlev,nblks), ncs(npr,nblks), nc3(npr,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: z(npr,nlev,nblks)
    INTEGER, TARGET :: iaer
    INTEGER, POINTER :: p_aer
    REAL(c_double), POINTER :: p_qg(:,:,:), p_ncs(:,:), p_nc3(:,:,:)
    NULLIFY(p_aer, p_qg, p_ncs, p_nc3)
    iaer = igscpaer
    IF (has_aer /= 0) p_aer => iaer
    IF (has_qg  /= 0) p_qg  => qg
    IF (has_ncs /= 0) p_ncs => ncs
    IF (has_nc3 /= 0) p_nc3 => nc3
    CALL compute_field_dbz_1mom(npr=npr, nlev=nlev, nblks=nblks, startblk=startblk, endblk=endblk,        &
         jk_start=jk_start, startidx1=startidx1, endidx2=endidx2, lmessage_light=light /= 0,              &
         lmessage_full=full /= 0, my_id_for_message=0, rho_w=rho_w, rho_ice=rho_ice, K_w=k_w,             &
         K_ice=k_ice, T_melt=t_melt, igscp=igscp, igscpaer=p_aer, q_crit_radar=q_crit, T=t, rho=rho,      &
         q_cloud=qc, q_rain=qr, q_ice=qi, q_snow=qs, z_radar=z, q_graupel=p_qg, n_cloud_s=p_ncs,          &
         n_cloud=p_nc3, lacc=.FALSE.)
  END SUBROUTINE oracle_dbz_1mom

  ! -------------------------------------------------------------------------------- two-moment scheme
  ! txt = a namelist group "&cfg_nml cfg%nu_r = ... /" with overrides of ICON's defaults (cfg_2mom_default).
  ! The statements are those of two_moment_mcrph_init (mo_2mom_mcrph_driver.f90:1301-1331) up to and including
  ! init_2mom_scheme_once; its rest (wet-growth diameter tables, CCN and IN profiles) is not read here.
  SUBROUTINE oracle_init_2mom(gscp, n, txt) BIND(C, name='oracle_init_2mom')
    INTEGER(c_int), VALUE :: gscp, n
    CHARACTER(KIND=c_char), INTENT(IN) :: txt(n)
    TYPE(t_cfg_2mom) :: cfg
    TYPE(aerosol_ccn) :: ccn
    TYPE(particle) :: p(6)
    INTEGER :: ccn_type, cloud_type, i
    CHARACTER(len=n) :: line
    NAMELIST /cfg_nml/ cfg
    DO i = 1, n
      line(i:i) = txt(i)
    END DO
    cfg = cfg_2mom_default
    READ (line, NML=cfg_nml)
    IF (init_satpres_coeffs(1) /= 0) ERROR STOP 'init_satpres_coeffs'
    atm_phy_nwp_config(1)%inwp_gscp = gscp
    cfg_params = cfg
    CALL set_ccn_cloud_type(ccn_type, cloud_type, ccn, zcfg_2mom=cfg)
    cloud_type = cloud_type + cfg_params%iwarmrain
    CALL init_2mom_scheme_once(p(1), p(2), p(3), p(4), p(5), p(6), cloud_type, 0)
  END SUBROUTINE oracle_init_2mom

  ! part(:,k) = nu, mu, x_min, x_max, moment_gamma(p,2) for k = cloud, rain, ice, snow, graupel, hail;
  ! geo = rain a_geo, b_geo;  cmu = rain_coeffs cmu0..cmu4;  cmu5 = its exponent (not used by the relation)
  SUBROUTINE oracle_params_2mom(part, geo, cmu, cmu5) BIND(C, name='oracle_params_2mom')
    REAL(c_double), INTENT(OUT) :: part(5,6), geo(2), cmu(5)
    INTEGER(c_int), INTENT(OUT) :: cmu5(1)
    TYPE(particle) :: p(6)
    INTEGER :: k
    CALL init_2mom_scheme(p(1), p(2), p(3), p(4), p(5), p(6))
    DO k = 1, 6
      part(:,k) = [p(k)%nu, p(k)%mu, p(k)%x_min, p(k)%x_max, moment_gamma(p(k), 2)]
    END DO
    geo = [p(2)%a_geo, p(2)%b_geo]
    cmu = [rain_coeffs%cmu0, rain_coeffs%cmu1, rain_coeffs%cmu2, rain_coeffs%cmu3, rain_coeffs%cmu4]
    cmu5(1) = rain_coeffs%cmu5
  END SUBROUTINE oracle_params_2mom

  SUBROUTINE oracle_mue(n, d, mue) BIND(C, name='oracle_mue')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: d(n)
    REAL(c_double), INTENT(OUT) :: mue(n)
    INTEGER :: i
    DO i = 1, n
      mue(i) = rain_mue_dm_relation(rain_coeffs, d(i))
    END DO
  END SUBROUTINE oracle_mue

  SUBROUTINE oracle_dbz_2mom(npr, nlev, nblks, startblk, endblk, jk_start, startidx1, endidx2, light, full, &
       mu_dm, has_lg, has_lh, rho_w, rho_ice, k_w, k_ice, t_melt, q_crit, t, rho, qc, qr, qi, qs, qg, qh,   &
       nc, nr, ni, ns, ng, nh, qlg, qlh, z) BIND(C, name='oracle_dbz_2mom')
    INTEGER(c_int), VALUE :: npr, nlev, nblks, startblk, endblk, jk_start, startidx1, endidx2, light, full, &
         mu_dm, has_lg, has_lh
    REAL(c_double), VALUE :: rho_w, rho_ice, k_w, k_ice, t_melt, q_crit
    REAL(c_double), INTENT(IN), DIMENSION(npr,nlev,nblks) :: t, rho, qc, qr, qi, qs, qg, qh, &
         nc, nr, ni, ns, ng, nh
    REAL(c_double), INTENT(IN), TARGET :: qlg(npr,nlev,nblks), qlh(npr,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: z(npr,nlev,nblks)
    REAL(c_double), POINTER :: p_lg(:,:,:), p_lh(:,:,:)
    NULLIFY(p_lg, p_lh)
    IF (has_lg /= 0) p_lg => qlg
    IF (has_lh /= 0) p_lh => qlh
    CALL compute_field_dbz_2mom(npr=npr, nlev=nlev, nblks=nblks, startblk=startblk, endblk=endblk,        &
         jk_start=jk_start, startidx1=startidx1, endidx2=endidx2, lmessage_light=light /= 0,              &
         lmessage_full=full /= 0, my_id_for_message=0, rho_w=rho_w, rho_ice=rho_ice, K_w=k_w,             &
         K_ice=k_ice, T_melt=t_melt, q_crit_radar=q_crit, luse_mu_Dm_rain=mu_dm /= 0, T=t, rho=rho,       &
         q_cloud=qc, q_rain=qr, q_ice=qi, q_snow=qs, q_graupel=qg, q_hail=qh, n_cloud=nc, n_rain=nr,      &
         n_ice=ni, n_snow=ns, n_graupel=ng, n_hail=nh, ql_graupel=p_lg, ql_hail=p_lh, z_radar=z,          &
         lacc=.FALSE.)
  END SUBROUTINE oracle_dbz_2mom

END MODULE icon_reflectivity_oracle

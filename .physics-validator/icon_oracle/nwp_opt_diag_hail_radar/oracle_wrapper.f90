! BIND(C) entry points for the compiled ICON hydrometeor, hail and radar diagnostics (called through ctypes).
!
! opt_diag_hail_radar_x holds ICON's own routines (extract.py).  They read ICON's patch, state and configuration:
! oracle_state points those structures at buffers the caller owns, and every other entry forwards to one routine with
! the arguments of ICON's callers (mo_nwp_diagnosis.f90:2277-2503, mo_pp_tasks.f90:1348-1377).  No real
! arithmetic is done here (one integer sum, as in ICON's two_moment_mcrph_init).
! Two time levels are kept apart as in ICON: rho and w exist only in prog, the tracers only in prog_rcf.
! The reflectivity routines keep coefficients in SAVE variables from their first call, so a process may call
! oracle_init once (run_oracle.py enforces it).
MODULE icon_hail_radar_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_char, c_ptr, c_f_pointer
  USE mo_kind,                  ONLY: wp
  USE mo_exception,             ONLY: init_logger
  USE mo_impl_constants,        ONLY: min_rlcell, max_rlcell, min_rlcell_int, grf_bdywidth_c, max_echotop
  USE mo_granules_phys,         ONLY: init_satpres_coeffs
  USE gscp_data,                ONLY: gscp_set_coefficients
  USE microphysics_1mom_schemes,ONLY: get_cloud_number
  USE mo_atm_phy_nwp_config,    ONLY: atm_phy_nwp_config
  USE mo_2mom_mcrph_types,      ONLY: particle, aerosol_ccn, t_diag_coeffs_2mom
  USE mo_2mom_mcrph_config,     ONLY: t_cfg_2mom
  USE mo_2mom_mcrph_config_default, ONLY: cfg_2mom_default
  USE mo_2mom_mcrph_setup,      ONLY: cfg_params, set_ccn_cloud_type
  USE mo_2mom_mcrph_main,       ONLY: init_2mom_scheme_once, init_2mom_scheme, get_diag_coeffs_2mom
  USE mo_parallel_config,       ONLY: nproma
  USE mo_model_domain,          ONLY: t_patch
  USE mo_nonhydro_types,        ONLY: t_nh_prog, t_nh_diag, t_nh_metrics
  USE mo_nwp_phy_types,         ONLY: t_nwp_phy_diag
  USE mo_nonhydrostatic_config, ONLY: kstart_moist
  USE mo_io_config,             ONLY: echotop_meta
  USE mo_run_config,            ONLY: iqi, iqs
  USE opt_diag_hail_radar_x
  IMPLICIT NONE
  PRIVATE
  TYPE(t_patch)        :: patch
  TYPE(t_nh_prog)      :: prog, prog_rcf
  TYPE(t_nh_diag)      :: diag
  TYPE(t_nh_metrics)   :: metrics
  TYPE(t_nwp_phy_diag) :: phy

CONTAINS

  SUBROUTINE oracle_abort()   ! what mo_exception:finish calls after printing its message
    ERROR STOP 7
  END SUBROUTINE oracle_abort

  ! txt = a namelist group "&cfg_nml cfg%nu_h = ... /" with overrides of ICON's defaults (cfg_2mom_default).  The
  ! two-moment statements are those of two_moment_mcrph_init (mo_2mom_mcrph_driver.f90:1301-1331) up to and
  ! including init_2mom_scheme_once; its rest (wet-growth tables, CCN and IN profiles) is not read here.
  ! ok = 1 if wp is a C double; num = ICON's constant cloud droplet number (0 for the two-moment schemes).
  SUBROUTINE oracle_init(gscp, n, txt, ok, num) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: gscp, n
    CHARACTER(KIND=c_char), INTENT(IN) :: txt(n)
    INTEGER(c_int), INTENT(OUT) :: ok
    REAL(c_double), INTENT(OUT) :: num
    TYPE(t_cfg_2mom) :: cfg
    TYPE(aerosol_ccn) :: ccn
    TYPE(particle) :: p(6)
    INTEGER :: ccn_type, cloud_type, i
    CHARACTER(len=n) :: line
    NAMELIST /cfg_nml/ cfg
    CALL init_logger(0, .TRUE., 0, oracle_abort)
    ok = MERGE(1, 0, wp == c_double)
    num = 0.0_wp
    atm_phy_nwp_config(1)%inwp_gscp = gscp
    IF (gscp <= 3) THEN
      CALL gscp_set_coefficients(igscp=gscp, tune_mu_rain=0.0_wp)
      CALL get_cloud_number(num)
      RETURN
    END IF
    DO i = 1, n
      line(i:i) = txt(i)
    END DO
    cfg = cfg_2mom_default
    READ (line, NML=cfg_nml)
    IF (init_satpres_coeffs(1) /= 0) ERROR STOP 'init_satpres_coeffs'
    cfg_params = cfg
    atm_phy_nwp_config(1)%cfg_2mom = cfg
    CALL set_ccn_cloud_type(ccn_type, cloud_type, ccn, zcfg_2mom=cfg)
    cloud_type = cloud_type + cfg_params%iwarmrain
    CALL init_2mom_scheme_once(p(1), p(2), p(3), p(4), p(5), p(6), cloud_type, 0)
  END SUBROUTINE oracle_init

  ! part(:,k) = nu, mu, x_min, x_max, a_geo, b_geo, a_vel, b_vel for k = cloud, rain, ice, snow, graupel, hail;
  ! kef = the coefficients of v**3, v**2, v**1 of the hail kinetic energy flux
  SUBROUTINE oracle_params_2mom(part, kef) BIND(C, name='oracle_params_2mom')
    REAL(c_double), INTENT(OUT) :: part(8,6), kef(3)
    TYPE(particle) :: p(6)
    TYPE(t_diag_coeffs_2mom) :: c
    INTEGER :: k
    CALL init_2mom_scheme(p(1), p(2), p(3), p(4), p(5), p(6))
    DO k = 1, 6
      part(:,k) = [p(k)%nu, p(k)%mu, p(k)%x_min, p(k)%x_max, p(k)%a_geo, p(k)%b_geo, p(k)%a_vel, p(k)%b_vel]
    END DO
    c = get_diag_coeffs_2mom()
    kef = [c%coeff_v3_kef_hail, c%coeff_v2_kef_hail, c%coeff_v1_kef_hail]
  END SUBROUTINE oracle_params_2mom

  ! The domain, the switches and the state.  Computed cells: block sb from column si, block eb up to column ei, all
  ! columns of the blocks between.  f = the buffers in the order of run_oracle.FIELDS.
  SUBROUTINE oracle_state(np, nlev, nblks, nt, sb, eb, si, ei, kmoist, graupel, twomom, icpl, mu_dm, has_qi, has_qs, &
       &                  necho, thresh, f) BIND(C, name='oracle_state')
    INTEGER(c_int), VALUE :: np, nlev, nblks, nt, sb, eb, si, ei, kmoist, graupel, twomom, icpl, mu_dm, has_qi, has_qs, necho
    REAL(c_double), INTENT(IN) :: thresh(max_echotop)
    TYPE(c_ptr), INTENT(IN) :: f(16)
    nproma = np
    patch%nlev = nlev
    patch%nblks_c = nblks
    IF (.NOT. ALLOCATED(patch%cells%start_index)) THEN
      ALLOCATE(patch%cells%start_index(min_rlcell:max_rlcell), patch%cells%end_index(min_rlcell:max_rlcell), &
           &   patch%cells%start_block(min_rlcell:max_rlcell), patch%cells%end_block(min_rlcell:max_rlcell))
      patch%cells%start_index = -HUGE(1)
      patch%cells%end_index   = -HUGE(1)
      patch%cells%start_block = -HUGE(1)
      patch%cells%end_block   = -HUGE(1)
      ALLOCATE(prog_rcf%tracer_ptr(nt))
    END IF
    patch%cells%start_index(grf_bdywidth_c+1) = si
    patch%cells%end_index  (min_rlcell_int)   = ei
    patch%cells%start_block(grf_bdywidth_c+1) = sb
    patch%cells%end_block  (min_rlcell_int)   = eb
    kstart_moist(1) = kmoist
    atm_phy_nwp_config(1)%lhave_graupel  = graupel /= 0
    atm_phy_nwp_config(1)%l2moment       = twomom /= 0
    atm_phy_nwp_config(1)%icpl_aero_gscp = icpl
    atm_phy_nwp_config(1)%cfg_2mom%luse_mu_Dm_rain = mu_dm /= 0
    echotop_meta(1)%nechotop  = necho
    echotop_meta(1)%dbzthresh = thresh
    CALL c_f_pointer(f(1),  prog_rcf%tracer,     [np, nlev, nblks, nt])
    CALL c_f_pointer(f(2),  prog%rho,            [np, nlev, nblks])
    CALL c_f_pointer(f(3),  prog%w,              [np, nlev+1, nblks])
    CALL c_f_pointer(f(4),  diag%temp,           [np, nlev, nblks])
    CALL c_f_pointer(f(5),  diag%pres,           [np, nlev, nblks])
    CALL c_f_pointer(f(6),  diag%u,              [np, nlev, nblks])
    CALL c_f_pointer(f(7),  diag%v,              [np, nlev, nblks])
    CALL c_f_pointer(f(8),  metrics%ddqz_z_full, [np, nlev, nblks])
    CALL c_f_pointer(f(9),  metrics%z_mc,        [np, nlev, nblks])
    CALL c_f_pointer(f(10), metrics%z_ifc,       [np, nlev+1, nblks])
    CALL c_f_pointer(f(11), phy%acdnc,           [np, nlev, nblks])
    CALL c_f_pointer(f(12), phy%cloud_num,       [np, nblks])
    CALL c_f_pointer(f(13), phy%hail_gsp_rate,   [np, nblks])
    CALL c_f_pointer(f(14), phy%kef_hail_s,      [np, nblks])
    CALL c_f_pointer(f(15), phy%wdur,            [np, nblks])
    CALL c_f_pointer(f(16), phy%dhail,           [np, 5, nblks])
    NULLIFY(prog_rcf%tracer_ptr(iqi)%p_3d, prog_rcf%tracer_ptr(iqs)%p_3d)
    IF (has_qi /= 0) prog_rcf%tracer_ptr(iqi)%p_3d => prog_rcf%tracer(:,:,:,iqi)
    IF (has_qs /= 0) prog_rcf%tracer_ptr(iqs)%p_3d => prog_rcf%tracer(:,:,:,iqs)
  END SUBROUTINE oracle_state

  ! slev = 0: the optional argument opt_slev is absent
  SUBROUTINE oracle_twater(np, nblks, nlist, list, slev, twater) BIND(C, name='oracle_twater')
    INTEGER(c_int), VALUE :: np, nblks, nlist, slev
    INTEGER(c_int), INTENT(IN) :: list(nlist)
    REAL(c_double), INTENT(INOUT) :: twater(np,nblks)
    IF (slev == 0) THEN
      CALL compute_field_twater(patch, metrics%ddqz_z_full, prog%rho, prog_rcf%tracer, list, twater, lacc=.FALSE.)
    ELSE
      CALL compute_field_twater(patch, metrics%ddqz_z_full, prog%rho, prog_rcf%tracer, list, twater, opt_slev=slev, lacc=.FALSE.)
    END IF
  END SUBROUTINE oracle_twater

  SUBROUTINE oracle_q_sedim(np, nlev, nblks, q_sedim) BIND(C, name='oracle_q_sedim')
    INTEGER(c_int), VALUE :: np, nlev, nblks
    REAL(c_double), INTENT(INOUT) :: q_sedim(np,nlev,nblks)
    CALL compute_field_q_sedim(patch, 1, prog_rcf, q_sedim, lacc=.FALSE.)
  END SUBROUTINE oracle_q_sedim

  SUBROUTINE oracle_tcond_max(np, nblks, want, want10, tcond_max, tcond10_max) BIND(C, name='oracle_tcond_max')
    INTEGER(c_int), VALUE :: np, nblks, want, want10
    REAL(c_double), INTENT(INOUT) :: tcond_max(np,nblks), tcond10_max(np,nblks)
    CALL compute_field_tcond_max(patch, 1, metrics, prog, prog_rcf, diag, want /= 0, want10 /= 0, tcond_max, tcond10_max, &
         &                       lacc=.FALSE.)
  END SUBROUTINE oracle_tcond_max

  SUBROUTINE oracle_dmean(np, nlev, nblks, n, name, dm) BIND(C, name='oracle_dmean')
    INTEGER(c_int), VALUE :: np, nlev, nblks, n
    CHARACTER(KIND=c_char), INTENT(IN) :: name(n)
    REAL(c_double), INTENT(INOUT) :: dm(np,nlev,nblks)
    CHARACTER(len=n) :: hydrotype
    INTEGER :: i
    DO i = 1, n
      hydrotype(i:i) = name(i)
    END DO
    CALL compute_field_dmean_2mom(hydrotype, patch, prog_rcf, dm, lacc=.FALSE.)
  END SUBROUTINE oracle_dmean

  SUBROUTINE oracle_dmhail(np, nblks, dmean) BIND(C, name='oracle_dmhail')
    INTEGER(c_int), VALUE :: np, nblks
    REAL(c_double), INTENT(INOUT) :: dmean(np,nblks)
    CALL compute_field_dmhail_2mom_surf(patch, prog, prog_rcf, dmean, lacc=.FALSE.)
  END SUBROUTINE oracle_dmhail

  SUBROUTINE oracle_demaxhail(np, nblks, tune_fac, prhthresh, kefthresh, qnhthresh, demax) BIND(C, name='oracle_demaxhail')
    INTEGER(c_int), VALUE :: np, nblks
    REAL(c_double), VALUE :: tune_fac, prhthresh, kefthresh, qnhthresh
    REAL(c_double), INTENT(INOUT) :: demax(np,nblks)
    CALL compute_field_demaxhail_2mom_surf(patch, prog, prog_rcf, phy, tune_fac, prhthresh, kefthresh, qnhthresh, demax, &
         &                                 lacc=.FALSE.)
  END SUBROUTINE oracle_demaxhail

  SUBROUTINE oracle_kef(np, nblks, lwindeffect, kef) BIND(C, name='oracle_kef')
    INTEGER(c_int), VALUE :: np, nblks, lwindeffect
    REAL(c_double), INTENT(INOUT) :: kef(np,nblks)
    CALL compute_field_kef_2mom_surf(patch, prog, prog_rcf, diag, phy, lwindeffect /= 0, kef, lacc=.FALSE.)
  END SUBROUTINE oracle_kef

  SUBROUTINE oracle_hailstats(np, nblks, topo, mx, av, sd) BIND(C, name='oracle_hailstats')
    INTEGER(c_int), VALUE :: np, nblks
    REAL(c_double), INTENT(IN) :: topo(np,nblks)
    REAL(c_double), INTENT(INOUT), TARGET :: mx(np,nblks), av(np,nblks), sd(np,nblks)
    phy%dhail_mx => mx
    phy%dhail_av => av
    phy%dhail_sd => sd
    CALL compute_hail_statistics(patch, metrics, prog, prog_rcf, diag, phy, topo)
    NULLIFY(phy%dhail_mx, phy%dhail_av, phy%dhail_sd)
  END SUBROUTINE oracle_hailstats

  SUBROUTINE oracle_dbz3d(np, nlev, nblks, z) BIND(C, name='oracle_dbz3d')
    INTEGER(c_int), VALUE :: np, nlev, nblks
    REAL(c_double), INTENT(INOUT) :: z(np,nlev,nblks)
    CALL compute_field_dbz3d_lin(1, patch, prog, prog_rcf, diag, phy, z, lacc=.FALSE.)
  END SUBROUTINE oracle_dbz3d

  SUBROUTINE oracle_dbzcmax(np, nlev, nblks, z, dbz_cmax) BIND(C, name='oracle_dbzcmax')
    INTEGER(c_int), VALUE :: np, nlev, nblks
    REAL(c_double), INTENT(IN) :: z(np,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: dbz_cmax(np,nblks)
    CALL compute_field_dbzcmax(patch, 1, z, dbz_cmax, lacc=.FALSE.)
  END SUBROUTINE oracle_dbzcmax

  SUBROUTINE oracle_dbz850(np, nlev, nblks, k850, z, dbz_850) BIND(C, name='oracle_dbz850')
    INTEGER(c_int), VALUE :: np, nlev, nblks
    INTEGER(c_int), INTENT(IN) :: k850(np,nblks)
    REAL(c_double), INTENT(IN) :: z(np,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: dbz_850(np,nblks)
    CALL compute_field_dbz850(patch, k850, z, dbz_850, lacc=.FALSE.)
  END SUBROUTINE oracle_dbz850

  SUBROUTINE oracle_dbzlmx(np, nlev, nblks, z_low, z_up, z, dbzlmx) BIND(C, name='oracle_dbzlmx')
    INTEGER(c_int), VALUE :: np, nlev, nblks
    REAL(c_double), VALUE :: z_low, z_up
    REAL(c_double), INTENT(IN) :: z(np,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: dbzlmx(np,nblks)
    CALL compute_field_dbzlmx(patch, 1, z_low, z_up, metrics, z, dbzlmx, lacc=.FALSE.)
  END SUBROUTINE oracle_dbzlmx

  SUBROUTINE oracle_echotop(np, nlev, nblks, necho, z, echotop_p) BIND(C, name='oracle_echotop')
    INTEGER(c_int), VALUE :: np, nlev, nblks, necho
    REAL(c_double), INTENT(IN) :: z(np,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: echotop_p(np,necho,nblks)
    CALL compute_field_echotop(patch, 1, diag, z, echotop_p, lacc=.FALSE.)
  END SUBROUTINE oracle_echotop

  SUBROUTINE oracle_echotopinm(np, nlev, nblks, necho, z, echotop_z) BIND(C, name='oracle_echotopinm')
    INTEGER(c_int), VALUE :: np, nlev, nblks, necho
    REAL(c_double), INTENT(IN) :: z(np,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: echotop_z(np,necho,nblks)
    CALL compute_field_echotopinm(patch, 1, metrics, z, echotop_z, lacc=.FALSE.)
  END SUBROUTINE oracle_echotopinm

END MODULE icon_hail_radar_oracle

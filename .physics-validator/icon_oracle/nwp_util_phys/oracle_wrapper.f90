! Thin BIND(C) entries to ICON 2026.10 src/atm_phy_nwp/mo_util_phys.f90 (compiled whole from the
! pinned tree) and to the four set_qn* callees (byte-for-byte spans, extract.py).
! NO ARITHMETIC here: each entry copies its arguments into the storage the ICON routine expects
! (framework types of stubs.f90), sets the configuration variables the routine reads, and calls.
! Arrays are (ncol, nlev[, ...]) in Fortran order; every index is ICON's 1-based value.
MODULE oracle_wrapper
  USE iso_c_binding,             ONLY: c_int, c_double
  USE mo_kind,                   ONLY: wp
  USE mo_parallel_config,        ONLY: nproma
  USE mo_granules_phys,          ONLY: init_satpres_coeffs
  USE mo_model_domain,           ONLY: t_patch
  USE mo_nonhydro_types,         ONLY: t_nh_prog, t_nh_diag, t_nh_metrics
  USE mo_nwp_phy_types,          ONLY: t_nwp_phy_diag, t_nwp_phy_tend
  USE mo_run_config,             ONLY: iqv, iqc, iqi, iqr, iqs, iqni, ininact, iqm_max, nqtendphy, lart, &
    &                                  iqnc, iqnr, iqns, iqbin
  USE mo_atm_phy_nwp_config,     ONLY: atm_phy_nwp_config
  USE mo_nwp_tuning_config,      ONLY: tune_gust_factor, itune_gust_diag, tune_gustsso_lim
  USE mo_art_config,             ONLY: art_config
  USE mo_nonhydrostatic_config,  ONLY: kstart_moist
  USE microphysics_1mom_schemes, ONLY: stub_zxiconv
  USE mo_2mom_mcrph_util,        ONLY: set_qnc, set_qni, set_qnr, set_qns
  USE mo_util_phys,              ONLY: nwp_dyn_gust, calc_ustar, nwp_con_gust, virtual_temp, vap_pres, swdir_s, &
    &                                  rel_hum, compute_field_rel_hum_wmo, compute_field_rel_hum_ifs, &
    &                                  tracer_add_phytend, inversion_height_index
  IMPLICIT NONE
  PRIVATE
CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1_c_int, 0_c_int, wp == c_double)
  END FUNCTION oracle_wp_ok

  ! ICON's start-up call (mo_atmo_nonhydrostatic.f90:331): sets the saturation-pressure coefficients that
  ! sat_pres_water / sat_pres_ice read (module variables, zero before).  itype = itype_satpres_coeffs
  ! (1 = DWD, the namelist default; 2 = IFS).  Returns ICON's error code (0 = ok).
  INTEGER(c_int) FUNCTION oracle_init_satpres(itype) BIND(C, name='oracle_init_satpres')
    INTEGER(c_int), VALUE, INTENT(IN) :: itype
    oracle_init_satpres = init_satpres_coeffs(itype)
  END FUNCTION oracle_init_satpres

  ! nwp_dyn_gust (elemental) with the three tuning variables it reads from mo_nwp_tuning_config
  SUBROUTINE oracle_dyn_gust(n, itune, gust_factor, gustsso_lim, u_10m, v_10m, tcm, u1, v1, u_env, v_env, &
    &                        fr_oce, mtnmask, vgust_dyn) BIND(C, name='oracle_dyn_gust')
    INTEGER(c_int), VALUE, INTENT(IN) :: n, itune
    REAL(c_double), VALUE, INTENT(IN) :: gust_factor, gustsso_lim
    REAL(c_double), INTENT(IN)  :: u_10m(n), v_10m(n), tcm(n), u1(n), v1(n), u_env(n), v_env(n), fr_oce(n), mtnmask(n)
    REAL(c_double), INTENT(OUT) :: vgust_dyn(n)
    itune_gust_diag  = itune
    tune_gust_factor = gust_factor
    tune_gustsso_lim = gustsso_lim
    vgust_dyn = nwp_dyn_gust(u_10m, v_10m, tcm, u1, v1, u_env, v_env, fr_oce, mtnmask)
  END SUBROUTINE oracle_dyn_gust

  SUBROUTINE oracle_ustar(n, tcm, u1, v1, ustar) BIND(C, name='oracle_ustar')
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    REAL(c_double), INTENT(IN)  :: tcm(n), u1(n), v1(n)
    REAL(c_double), INTENT(OUT) :: ustar(n)
    ustar = calc_ustar(tcm, u1, v1)
  END SUBROUTINE oracle_ustar

  SUBROUTINE oracle_con_gust(n, u_850, u_950, v_850, v_950, vgust_con) BIND(C, name='oracle_con_gust')
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    REAL(c_double), INTENT(IN)  :: u_850(n), u_950(n), v_850(n), v_950(n)
    REAL(c_double), INTENT(OUT) :: vgust_con(n)
    vgust_con = nwp_con_gust(u_850, u_950, v_850, v_950)
  END SUBROUTINE oracle_con_gust

  SUBROUTINE oracle_swdir_s(n, albedo, swdifd_s, sobs, res) BIND(C, name='oracle_swdir_s')
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    REAL(c_double), INTENT(IN)  :: albedo(n), swdifd_s(n), sobs(n)
    REAL(c_double), INTENT(OUT) :: res(n)
    res = swdir_s(albedo, swdifd_s, sobs)
  END SUBROUTINE oracle_swdir_s

  SUBROUTINE oracle_vap_pres(n, qv, pres, res) BIND(C, name='oracle_vap_pres')
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    REAL(c_double), INTENT(IN)  :: qv(n), pres(n)
    REAL(c_double), INTENT(OUT) :: res(n)
    res = vap_pres(qv, pres)
  END SUBROUTINE oracle_vap_pres

  SUBROUTINE oracle_rel_hum(n, temp, qv, p_ex, res) BIND(C, name='oracle_rel_hum')
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    REAL(c_double), INTENT(IN)  :: temp(n), qv(n), p_ex(n)
    REAL(c_double), INTENT(OUT) :: res(n)
    res = rel_hum(temp, qv, p_ex)
  END SUBROUTINE oracle_rel_hum

  ! compute_field_rel_hum_wmo (variant 0) / compute_field_rel_hum_ifs (variant 1); rel_hum_ifs is PRIVATE
  ! and reached only this way.  lclip_mode: -1 = opt_lclip absent, 0 = .FALSE., 1 = .TRUE.;
  ! slev = 0: opt_slev and opt_elev absent.  istart/iend: the range the get_indices_c stub returns.
  ! An unallocated ALLOCATABLE actual is an absent OPTIONAL argument (Fortran 2008 12.5.2.12).
  SUBROUTINE oracle_rel_hum_field(ncol, nlev, variant, lclip_mode, slev, elev, istart, iend, temp, qv, exner, &
    &                             res) BIND(C, name='oracle_rel_hum_field')
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, variant, lclip_mode, slev, elev, istart, iend
    REAL(c_double), INTENT(IN)    :: temp(ncol,nlev), qv(ncol,nlev), exner(ncol,nlev)
    REAL(c_double), INTENT(INOUT) :: res(ncol,nlev)
    TYPE(t_patch), TARGET :: patch
    TYPE(t_nh_prog) :: prog
    TYPE(t_nh_diag) :: diag
    REAL(wp), TARGET :: out_var(ncol,nlev,1)
    INTEGER, ALLOCATABLE :: opt_slev, opt_elev
    LOGICAL, ALLOCATABLE :: opt_lclip

    nproma = ncol
    iqv = 1
    patch%nblks_c = 1
    patch%npromz_c = ncol
    patch%stub_startidx = istart
    patch%stub_endidx = iend
    ALLOCATE (diag%temp(ncol,nlev,1), prog%exner(ncol,nlev,1), prog%tracer_ptr(1))
    ALLOCATE (prog%tracer_ptr(iqv)%p_3d(ncol,nlev,1))
    diag%temp(:,:,1) = temp
    prog%exner(:,:,1) = exner
    prog%tracer_ptr(iqv)%p_3d(:,:,1) = qv
    out_var(:,:,1) = res
    IF (slev > 0) THEN
      ALLOCATE (opt_slev, opt_elev)
      opt_slev = slev
      opt_elev = elev
    END IF
    IF (lclip_mode >= 0) THEN
      ALLOCATE (opt_lclip)
      opt_lclip = lclip_mode == 1
    END IF
    IF (variant == 0) THEN
      CALL compute_field_rel_hum_wmo(patch, prog, diag, out_var, opt_slev=opt_slev, opt_elev=opt_elev)
    ELSE
      CALL compute_field_rel_hum_ifs(patch, prog, diag, out_var, opt_lclip=opt_lclip, opt_slev=opt_slev, &
        &                            opt_elev=opt_elev)
    END IF
    res = out_var(:,:,1)
    DEALLOCATE (prog%tracer_ptr(iqv)%p_3d, diag%temp, prog%exner)
  END SUBROUTINE oracle_rel_hum_field

  ! virtual_temp with any subset of its six OPTIONAL hydrometeors: present_mask(1:6) = qc, qi, qr, qs, qg, qh.
  ! A disassociated POINTER actual is an absent OPTIONAL argument (Fortran 2008 12.5.2.12).
  SUBROUTINE oracle_virtual_temp(ncol, nlev, nblks, npromz, present_mask, temp, qv, qc, qi, qr, qs, qg, qh, &
    &                            temp_v) BIND(C, name='oracle_virtual_temp')
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, nblks, npromz
    INTEGER(c_int), INTENT(IN) :: present_mask(6)
    REAL(c_double), INTENT(IN) :: temp(ncol,nlev,nblks), qv(ncol,nlev,nblks)
    REAL(c_double), INTENT(IN), TARGET :: qc(ncol,nlev,nblks), qi(ncol,nlev,nblks), qr(ncol,nlev,nblks), &
      &                                   qs(ncol,nlev,nblks), qg(ncol,nlev,nblks), qh(ncol,nlev,nblks)
    REAL(c_double), INTENT(INOUT) :: temp_v(ncol,nlev,nblks)
    TYPE(t_patch) :: patch
    REAL(wp), POINTER :: pqc(:,:,:), pqi(:,:,:), pqr(:,:,:), pqs(:,:,:), pqg(:,:,:), pqh(:,:,:)

    nproma = ncol
    patch%nblks_c = nblks
    patch%npromz_c = npromz
    NULLIFY (pqc, pqi, pqr, pqs, pqg, pqh)
    IF (present_mask(1) == 1) pqc => qc
    IF (present_mask(2) == 1) pqi => qi
    IF (present_mask(3) == 1) pqr => qr
    IF (present_mask(4) == 1) pqs => qs
    IF (present_mask(5) == 1) pqg => qg
    IF (present_mask(6) == 1) pqh => qh
    CALL virtual_temp(patch, temp, qv, qc=pqc, qi=pqi, qr=pqr, qs=pqs, qg=pqg, qh=pqh, temp_v=temp_v)
  END SUBROUTINE oracle_virtual_temp

  ! the four callees of tracer_add_phytend, called point by point (they are not ELEMENTAL)
  SUBROUTINE oracle_set_qn(n, x, qnc, qni, qnr, qns) BIND(C, name='oracle_set_qn')
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    REAL(c_double), INTENT(IN)  :: x(n)
    REAL(c_double), INTENT(OUT) :: qnc(n), qni(n), qnr(n), qns(n)
    INTEGER :: i
    DO i = 1, n
      qnc(i) = set_qnc(x(i))
      qni(i) = set_qni(x(i))
      qnr(i) = set_qnr(x(i))
      qns(i) = set_qns(x(i))
    END DO
  END SUBROUTINE oracle_set_qn

  ! tracer_add_phytend for one block (jg = 1, jb = 1).  icfg: see ICFG in run_oracle.py.
  SUBROUTINE oracle_phytend(ncol, nlev, ntracer, nconv, icfg, iqbin_in, pdtime, dt_loc, zxiconv, istart, iend, &
    &                       rho, ddqz_z_full, ddt_tracer_pconv, rain_con_rate, snow_con_rate, conv_tracer_tend, &
    &                       tracer, rain_con_rate_corr, snow_con_rate_corr, rain_con, snow_con, prec_con, &
    &                       prec_con_d, conv_tracer) BIND(C, name='oracle_phytend')
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, ntracer, nconv, istart, iend
    INTEGER(c_int), INTENT(IN) :: icfg(21), iqbin_in(132)
    REAL(c_double), VALUE, INTENT(IN) :: pdtime, dt_loc, zxiconv
    REAL(c_double), INTENT(IN) :: rho(ncol,nlev), ddqz_z_full(ncol,nlev), ddt_tracer_pconv(ncol,nlev,5), &
      &                           rain_con_rate(ncol), snow_con_rate(ncol), conv_tracer_tend(ncol,nlev,nconv)
    REAL(c_double), INTENT(INOUT) :: tracer(ncol,nlev,ntracer), rain_con_rate_corr(ncol), &
      &                              snow_con_rate_corr(ncol), rain_con(ncol), snow_con(ncol), prec_con(ncol), &
      &                              prec_con_d(ncol), conv_tracer(ncol,nlev,nconv)
    INTEGER, PARAMETER :: jg = 1, jb = 1
    TYPE(t_nwp_phy_tend) :: tend
    TYPE(t_nwp_phy_diag) :: diag
    TYPE(t_nh_prog)      :: prog
    TYPE(t_nh_metrics)   :: metrics
    INTEGER :: jt

    nproma = ncol
    atm_phy_nwp_config(jg)%inwp_gscp          = icfg(1)
    atm_phy_nwp_config(jg)%inwp_convection    = icfg(2)
    atm_phy_nwp_config(jg)%ldetrain_conv_prec = icfg(3) /= 0
    atm_phy_nwp_config(jg)%l2moment           = icfg(4) /= 0
    atm_phy_nwp_config(jg)%lcalc_acc_avg      = icfg(5) /= 0
    lart                                      = icfg(6) /= 0
    art_config(jg)%lart_conv                  = icfg(7) /= 0
    art_config(jg)%nconv_tracer               = icfg(8)
    kstart_moist(jg)                          = icfg(9)
    iqv = icfg(10)
    iqc = icfg(11)
    iqi = icfg(12)
    iqr = icfg(13)
    iqs = icfg(14)
    iqni = icfg(15)
    ininact = icfg(16)
    iqm_max = icfg(17)
    iqnc = icfg(18)
    iqnr = icfg(19)
    iqns = icfg(20)
    nqtendphy = icfg(21)
    iqbin(:) = iqbin_in(:)
    stub_zxiconv = zxiconv

    ALLOCATE (prog%tracer(ncol,nlev,1,ntracer), tend%ddt_tracer_pconv(ncol,nlev,1,5), &
      &       metrics%ddqz_z_full(ncol,nlev,1))
    ALLOCATE (diag%rain_con_rate_corr(ncol,1), diag%rain_con_rate(ncol,1), diag%snow_con_rate_corr(ncol,1), &
      &       diag%snow_con_rate(ncol,1), diag%rain_con(ncol,1), diag%snow_con(ncol,1), diag%prec_con(ncol,1), &
      &       diag%prec_con_d(ncol,1))
    ALLOCATE (prog%conv_tracer(1,nconv), tend%conv_tracer_tend(1,nconv))
    DO jt = 1, nconv
      ALLOCATE (prog%conv_tracer(jb,jt)%ptr(ncol,nlev), tend%conv_tracer_tend(jb,jt)%ptr(ncol,nlev))
      prog%conv_tracer(jb,jt)%ptr(:,:) = conv_tracer(:,:,jt)
      tend%conv_tracer_tend(jb,jt)%ptr(:,:) = conv_tracer_tend(:,:,jt)
    END DO
    prog%tracer(:,:,jb,:) = tracer
    tend%ddt_tracer_pconv(:,:,jb,:) = ddt_tracer_pconv
    metrics%ddqz_z_full(:,:,jb) = ddqz_z_full
    diag%rain_con_rate(:,jb) = rain_con_rate
    diag%snow_con_rate(:,jb) = snow_con_rate
    diag%rain_con_rate_corr(:,jb) = rain_con_rate_corr
    diag%snow_con_rate_corr(:,jb) = snow_con_rate_corr
    diag%rain_con(:,jb) = rain_con
    diag%snow_con(:,jb) = snow_con
    diag%prec_con(:,jb) = prec_con
    diag%prec_con_d(:,jb) = prec_con_d

    CALL tracer_add_phytend(p_rho_now=rho, prm_nwp_tend=tend, pdtime=pdtime, prm_diag=diag, pt_prog_rcf=prog, &
      &                     p_metrics=metrics, dt_loc=dt_loc, jg=jg, jb=jb, i_startidx=istart, i_endidx=iend, &
      &                     kend=nlev)

    tracer = prog%tracer(:,:,jb,:)
    rain_con_rate_corr = diag%rain_con_rate_corr(:,jb)
    snow_con_rate_corr = diag%snow_con_rate_corr(:,jb)
    rain_con = diag%rain_con(:,jb)
    snow_con = diag%snow_con(:,jb)
    prec_con = diag%prec_con(:,jb)
    prec_con_d = diag%prec_con_d(:,jb)
    DO jt = 1, nconv
      conv_tracer(:,:,jt) = prog%conv_tracer(jb,jt)%ptr(:,:)
      DEALLOCATE (prog%conv_tracer(jb,jt)%ptr, tend%conv_tracer_tend(jb,jt)%ptr)
    END DO
    DEALLOCATE (prog%tracer, tend%ddt_tracer_pconv, metrics%ddqz_z_full, diag%rain_con_rate_corr, &
      &         diag%rain_con_rate, diag%snow_con_rate_corr, diag%snow_con_rate, diag%rain_con, diag%snow_con, &
      &         diag%prec_con, diag%prec_con_d)
  END SUBROUTINE oracle_phytend

  ! inversion_height_index; k_inversion / k_ent_zone come pre-filled so unwritten columns stay visible
  SUBROUTINE oracle_inversion(ncol, nlev, istart, iend, jktop, jkbot, z, zsurf, qc, te, exner, k_inversion, &
    &                         k_ent_zone) BIND(C, name='oracle_inversion')
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, istart, iend, jktop, jkbot
    REAL(c_double), INTENT(IN) :: z(ncol,nlev), zsurf(ncol), qc(ncol,nlev), te(ncol,nlev), exner(ncol,nlev)
    INTEGER(c_int), INTENT(INOUT) :: k_inversion(ncol), k_ent_zone(ncol)
    nproma = ncol
    CALL inversion_height_index(z, zsurf, qc, te, exner, istart, iend, jktop, jkbot, nlev, k_inversion, k_ent_zone)
  END SUBROUTINE oracle_inversion

END MODULE oracle_wrapper

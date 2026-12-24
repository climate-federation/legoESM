! BIND(C) entry points for the compiled ICON 2-D aerosol source oracle (via ctypes).
!
! Arrays are explicit-shape column-major buffers owned by the caller, ICON's dimensions: (nproma, nlev, nblks), 2-D
! fields (nproma, nblks), tiled fields (nproma, nblks, ntiles), aerosol (nproma, 5, nblks) with ICON's species order
! 1 = sea salt, 2 = organics, 3 = black carbon, 4 = sulphate, 5 = dust (mo_impl_constants.f90:316-320).
! Level 1 = model top.  Columns: index istart of block 1 to index iend of block nblks.
! Every entry forwards to the ICON routine with the arguments of ICON's caller; the wrapper contains no
! arithmetic.  Outputs are INTENT(INOUT) so that the caller's pre-fill shows every slot ICON leaves unwritten.
MODULE icon_2d_aerosol_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE, INTRINSIC :: iso_fortran_env, ONLY: error_unit
  USE mo_kind, ONLY: wp
  USE mo_physical_constants, ONLY: rd, grav, cpd, rdv, o_m_rdv, p0ref, tmelt
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_lookup_tables_constants, ONLY: c1es, c3les, c4les
  USE mo_impl_constants, ONLY: iss, iorg, ibc, iso4, idu, nclass_aero, min_rlcell_int
  USE mo_impl_constants_grf, ONLY: grf_bdywidth_c
  USE mo_exception, ONLY: init_logger
  USE mo_parallel_config, ONLY: nproma
  USE mo_model_domain, ONLY: t_patch
  USE mo_intp_data_strc, ONLY: t_int_state
  USE mo_lnd_nwp_config, ONLY: ntiles_lnd, dzsoil, isub_water
  USE mo_advection_config, ONLY: advection_config
  USE mo_nwp_phy_state, ONLY: phy_params
  USE mo_math_laplace, ONLY: nabla2_scalar
  USE mo_util_phys, ONLY: calc_ustar, rel_hum
  USE mo_aerosol_sources_types, ONLY: p_dust_source_const
  USE mo_aerosol_sources, ONLY: aerosol_dust_aod_source, aerosol_ssa_aod_source, calc_anthro_aod, calc_so4_nucleation, &
    & get_time_weights, calc_regression
  USE mo_aerosol_util, ONLY: prog_aerosol_2D_anthro, prog_aerosol_2D_dust, prog_aerosol_2D_seas, aerosol_2D_diffusion
  USE mtime, ONLY: datetime, newDatetime, deallocateDatetime, setCalendar, resetCalendar
  IMPLICIT NONE
  PRIVATE

  ! ICON's PRIVATE functions of mo_aerosol_sources, called in the very object ICON's routines use: the build makes their
  ! local symbols global with objcopy (vote Q2).  Arguments by reference, result by value, as gfortran compiles them.
  INTERFACE
    REAL(c_double) FUNCTION icon_wgrav(w_so, w_so_ice, dzsoil) &
        BIND(C, name='__mo_aerosol_sources_MOD_calc_wgrav')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: w_so, w_so_ice, dzsoil
    END FUNCTION icon_wgrav
    REAL(c_double) FUNCTION icon_hsnow_fac(h_snow) BIND(C, name='__mo_aerosol_sources_MOD_calc_hsnow_fac')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: h_snow
    END FUNCTION icon_hsnow_fac
    REAL(c_double) FUNCTION icon_f_eta(wgrav, f_clay) &
        BIND(C, name='__mo_aerosol_sources_MOD_calc_aerosol_dust_correta_fecan1998')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: wgrav, f_clay
    END FUNCTION icon_f_eta
    REAL(c_double) FUNCTION icon_f_z0(plcov) BIND(C, name='__mo_aerosol_sources_MOD_calc_aerosol_dust_corrz0_raupach1993')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: plcov
    END FUNCTION icon_f_z0
    REAL(c_double) FUNCTION icon_ustart(f_eta, f_z0, rho_a) &
        BIND(C, name='__mo_aerosol_sources_MOD_calc_aerosol_dust_ustart_shaolu2000')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: f_eta, f_z0, rho_a
    END FUNCTION icon_ustart
    REAL(c_double) FUNCTION icon_mflux(ustar, ustart, f_bare, f_clay, rho_a) &
        BIND(C, name='__mo_aerosol_sources_MOD_calc_aerosol_dust_mflux_kok2014')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: ustar, ustart, f_bare, f_clay, rho_a
    END FUNCTION icon_mflux
    REAL(c_double) FUNCTION icon_dust_aod(dust_flux) BIND(C, name='__mo_aerosol_sources_MOD_calc_dust_aod')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: dust_flux
    END FUNCTION icon_dust_aod
    REAL(c_double) FUNCTION icon_sst_weighting(sst) BIND(C, name='__mo_aerosol_sources_MOD_calc_ssa_sst_weighting')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: sst
    END FUNCTION icon_sst_weighting
    REAL(c_double) FUNCTION icon_ssa_aod(u10m) BIND(C, name='__mo_aerosol_sources_MOD_calc_ssa_aod')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: u10m
    END FUNCTION icon_ssa_aod
    REAL(c_double) FUNCTION icon_ccrit(temp, relhum) BIND(C, name='__mo_aerosol_sources_MOD_calc_ccrit')
      IMPORT :: c_double
      REAL(c_double), INTENT(IN) :: temp, relhum
    END FUNCTION icon_ccrit
  END INTERFACE

CONTAINS

  SUBROUTINE oracle_abort()
    ERROR STOP 'icon_2d_aerosol_oracle: ICON called finish()'
  END SUBROUTINE oracle_abort

  ! 0 on success.  Registers the abort callback of ICON's finish(); checks the kinds and the index order this file
  ! documents; initialises ICON's saturation coefficients (mo_atmo_nonhydrostatic.f90:331; itype = 1 DWD, 2 IFS).
  INTEGER(c_int) FUNCTION oracle_init(itype_satpres) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: itype_satpres
    oracle_init = -1
    IF (wp /= c_double .OR. nclass_aero /= 5) RETURN
    IF (iss /= 1 .OR. iorg /= 2 .OR. ibc /= 3 .OR. iso4 /= 4 .OR. idu /= 5) RETURN
    CALL init_logger(0, .TRUE., error_unit, callback_abort=oracle_abort)
    oracle_init = init_satpres_coeffs(itype_satpres)
  END FUNCTION oracle_init

  SUBROUTINE oracle_constants(c) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(OUT) :: c(10)
    c = [rd, grav, cpd, rdv, o_m_rdv, p0ref, tmelt, c1es, c3les, c4les]
  END SUBROUTINE oracle_constants

  ! The part of t_patch the column loops read: every refin_ctrl range is the whole column range.
  SUBROUTINE set_patch(p, np, nlev, nblks, istart, iend)
    TYPE(t_patch), INTENT(INOUT) :: p
    INTEGER(c_int), INTENT(IN) :: np, nlev, nblks, istart, iend
    nproma = np
    p%nlev = nlev
    p%nblks_c = nblks
    p%cells%start_block = 1
    p%cells%start_index = istart
    p%cells%end_block = nblks
    p%cells%end_index = iend
  END SUBROUTINE set_patch

  ! mo_initicon_utils.f90:172-181: 23 land-use classes, soil types 0..9.  i_lc = ICON's class indices of
  ! evergreen shrub, shrub, grass, bare soil, sparse vegetation (mo_ext_data_init.f90:589-593, 620-624).
  SUBROUTINE set_dust_tables(i_lc)
    INTEGER(c_int), INTENT(IN) :: i_lc(5)
    IF (p_dust_source_const(1)%is_initialized) CALL p_dust_source_const(1)%finalize()
    CALL p_dust_source_const(1)%init(i_lc(1), i_lc(2), i_lc(3), i_lc(4), i_lc(5), i_st_sand=3, i_st_sandyloam=4, &
      & i_st_loam=5, i_st_clayloam=6, i_st_clay=7, nlu_classes=23, soiltype_sidx=0, soiltype_eidx=9)
  END SUBROUTINE set_dust_tables

  SUBROUTINE oracle_dust_tables(i_lc, f_bare, f_clay) BIND(C, name='oracle_dust_tables')
    INTEGER(c_int), INTENT(IN) :: i_lc(5)
    REAL(c_double), INTENT(INOUT) :: f_bare(23), f_clay(10)
    CALL set_dust_tables(i_lc)
    f_bare = p_dust_source_const(1)%f_bare
    f_clay = p_dust_source_const(1)%f_clay
  END SUBROUTINE oracle_dust_tables

  ! ICON's finish() path: a second init without finalize.
  SUBROUTINE oracle_dust_tables_twice(i_lc, finalize) BIND(C, name='oracle_dust_tables_twice')
    INTEGER(c_int), INTENT(IN) :: i_lc(5)
    INTEGER(c_int), VALUE :: finalize
    CALL set_dust_tables(i_lc)
    IF (finalize /= 0) CALL p_dust_source_const(1)%finalize()
    CALL p_dust_source_const(1)%init(i_lc(1), i_lc(2), i_lc(3), i_lc(4), i_lc(5), 3, 4, 5, 6, 7, 23, 0, 9)
  END SUBROUTINE oracle_dust_tables_twice

  ! aerosol_dust_aod_source (mo_aerosol_sources.f90:85) point by point, with and without the optional flux, and the
  ! functions it calls, in its order and with its arguments.
  SUBROUTINE oracle_dust_point(n, i_lc, soiltyp, lc_class, dzsoil1, w_so, w_so_ice, h_snow, plcov, rho_a, tcm, u, v, &
      aod_flux, dust_flux, aod_flux_alone, wgrav, h_snow_fac, f_eta, f_z0, ustar, ustart, mflux, aod_mflux) &
      BIND(C, name='oracle_dust_point')
    INTEGER(c_int), VALUE :: n
    INTEGER(c_int), INTENT(IN) :: i_lc(5), soiltyp(n), lc_class(n)
    REAL(c_double), INTENT(IN) :: dzsoil1(n), w_so(n), w_so_ice(n), h_snow(n), plcov(n), rho_a(n), tcm(n), u(n), v(n)
    REAL(c_double), INTENT(INOUT) :: aod_flux(n), dust_flux(n), aod_flux_alone(n), wgrav(n), h_snow_fac(n), f_eta(n), &
      f_z0(n), ustar(n), ustart(n), mflux(n), aod_mflux(n)
    INTEGER :: i
    CALL set_dust_tables(i_lc)
    DO i = 1, n
      ASSOCIATE (f_clay => p_dust_source_const(1)%f_clay(soiltyp(i)), f_bare => p_dust_source_const(1)%f_bare(lc_class(i)))
        CALL aerosol_dust_aod_source(p_dust_source_const(1), dzsoil1(i), w_so(i), h_snow(i), w_so_ice(i), soiltyp(i), &
          & plcov(i), lc_class(i), rho_a(i), tcm(i), u(i), v(i), aod_flux(i), dust_flux(i))
        CALL aerosol_dust_aod_source(p_dust_source_const(1), dzsoil1(i), w_so(i), h_snow(i), w_so_ice(i), soiltyp(i), &
          & plcov(i), lc_class(i), rho_a(i), tcm(i), u(i), v(i), aod_flux_alone(i))
        wgrav(i) = icon_wgrav(w_so(i), w_so_ice(i), dzsoil1(i))
        h_snow_fac(i) = icon_hsnow_fac(h_snow(i))
        f_eta(i) = icon_f_eta(wgrav(i), f_clay)
        f_z0(i) = icon_f_z0(plcov(i))
        ustar(i) = calc_ustar(tcm(i), u(i), v(i))
        ustart(i) = icon_ustart(f_eta(i), f_z0(i), rho_a(i))
        mflux(i) = icon_mflux(ustar(i), ustart(i), f_bare, f_clay, rho_a(i))
        aod_mflux(i) = icon_dust_aod(mflux(i))
      END ASSOCIATE
    END DO
  END SUBROUTINE oracle_dust_point

  ! aerosol_ssa_aod_source (:362) and its two functions; sst_degc is supplied by the caller for calc_ssa_sst_weighting.
  SUBROUTINE oracle_ssa_point(n, sst, sst_degc, sp_10m, aod_flux, temp_wgt, ssa_aod) BIND(C, name='oracle_ssa_point')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: sst(n), sst_degc(n), sp_10m(n)
    REAL(c_double), INTENT(INOUT) :: aod_flux(n), temp_wgt(n), ssa_aod(n)
    INTEGER :: i
    DO i = 1, n
      CALL aerosol_ssa_aod_source(sst(i), sp_10m(i), aod_flux(i))
      temp_wgt(i) = icon_sst_weighting(sst_degc(i))
      ssa_aod(i) = icon_ssa_aod(sp_10m(i))
    END DO
  END SUBROUTINE oracle_ssa_point

  ! calc_so4_nucleation (:639) for one block, and calc_ccrit for every level.
  SUBROUTINE oracle_so4(np, nlev, istart, iend, kstart, kend, temp, relhum, cosmu0, aod_so4, ccrit) BIND(C, name='oracle_so4')
    INTEGER(c_int), VALUE :: np, nlev, istart, iend, kstart, kend
    REAL(c_double), INTENT(IN) :: temp(np, nlev), relhum(np, nlev), cosmu0(np)
    REAL(c_double), INTENT(INOUT) :: aod_so4(np), ccrit(np, nlev)
    INTEGER :: jc, jk
    CALL calc_so4_nucleation(istart, iend, np, kstart, kend, temp, relhum, cosmu0, aod_so4)
    DO jk = 1, nlev
      DO jc = istart, iend
        ccrit(jc, jk) = icon_ccrit(temp(jc, jk), relhum(jc, jk))
      END DO
    END DO
  END SUBROUTINE oracle_so4

  ! calc_regression (:565), calc_anthro_aod (:619)
  SUBROUTINE oracle_scalars(n, x, val_pre, val_cur, val_post, scale_fac, val_now, aod_flux) BIND(C, name='oracle_scalars')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: x(n), val_pre(n), val_cur(n), val_post(n)
    REAL(c_double), INTENT(INOUT) :: scale_fac(n), val_now(n), aod_flux(n)
    INTEGER :: i
    DO i = 1, n
      val_now(i) = calc_regression(x(i), val_pre(i), val_cur(i), val_post(i))
      aod_flux(i) = calc_anthro_aod(val_cur(i), scale_fac(i))
    END DO
  END SUBROUTINE oracle_scalars

  SUBROUTINE oracle_rel_hum(n, temp, qv, exner, rh) BIND(C, name='oracle_rel_hum')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: temp(n), qv(n), exner(n)
    REAL(c_double), INTENT(INOUT) :: rh(n)
    rh = rel_hum(temp, qv, exner)
  END SUBROUTINE oracle_rel_hum

  FUNCTION new_date(calendar, date) RESULT(dt)
    INTEGER(c_int), INTENT(IN) :: calendar, date(7)     ! mtime's calendar id; year, month, day, hour, minute, second, ms
    TYPE(datetime), POINTER :: dt
    CALL resetCalendar()
    CALL setCalendar(calendar)
    dt => newDatetime(date(1), date(2), date(3), date(4), date(5), date(6), date(7))
    IF (.NOT. ASSOCIATED(dt)) ERROR STOP 'icon_2d_aerosol_oracle: mtime refuses the date'
  END FUNCTION new_date

  ! get_time_weights (:529); idx = previous, current, next season
  SUBROUTINE oracle_time_weights(n, calendar, date, idx, time_weight) BIND(C, name='oracle_time_weights')
    INTEGER(c_int), VALUE :: n
    INTEGER(c_int), INTENT(IN) :: calendar(n), date(7, n)
    INTEGER(c_int), INTENT(INOUT) :: idx(3, n)
    REAL(c_double), INTENT(INOUT) :: time_weight(n)
    TYPE(datetime), POINTER :: dt
    INTEGER :: i
    DO i = 1, n
      dt => new_date(calendar(i), date(:, i))
      CALL get_time_weights(dt, idx(1, i), idx(2, i), idx(3, i), time_weight(i))
      CALL deallocateDatetime(dt)
    END DO
  END SUBROUTINE oracle_time_weights

  ! prog_aerosol_2D_anthro as called at mo_nh_interface_nwp.f90:1416-1428
  SUBROUTINE oracle_anthro(np, nlev, nblks, istart, iend, i2daero_anthro, i2daero_fire, calendar, date, kstart, kend, &
      dtime, rcucov, exner, temp, qv, cosmu0, rr_gsp, sr_gsp, rr_con, sr_con, aercl_or, aercl_bc, aercl_su, emi_bc, &
      emi_oc, emi_so2, emi_nh3, emi_nox, bcfire, ocfire, so2fire, bcfire_clim, ocfire_clim, so2fire_clim, llsm, aerosol) &
      BIND(C, name='oracle_anthro')
    INTEGER(c_int), VALUE :: np, nlev, nblks, istart, iend, i2daero_anthro, i2daero_fire, calendar, kstart, kend
    INTEGER(c_int), INTENT(IN) :: date(7), llsm(np, nblks)
    REAL(c_double), VALUE :: dtime, rcucov
    REAL(c_double), INTENT(IN) :: exner(np, nlev, nblks), temp(np, nlev, nblks), qv(np, nlev, nblks)
    REAL(c_double), INTENT(IN), DIMENSION(np, nblks) :: cosmu0, rr_gsp, sr_gsp, rr_con, sr_con, aercl_or, aercl_bc, &
      aercl_su, emi_bc, emi_oc, emi_so2, emi_nh3, emi_nox, bcfire, ocfire, so2fire
    REAL(c_double), INTENT(IN), DIMENSION(np, nblks, 4) :: bcfire_clim, ocfire_clim, so2fire_clim
    REAL(c_double), INTENT(INOUT) :: aerosol(np, 5, nblks)
    TYPE(t_patch) :: patch
    TYPE(datetime), POINTER :: dt
    CALL set_patch(patch, np, nlev, nblks, istart, iend)
    advection_config(1)%kstart_aero(1) = kstart
    advection_config(1)%kend_aero(1) = kend
    phy_params(1)%rcucov = rcucov
    dt => new_date(calendar, date)
    CALL prog_aerosol_2D_anthro(patch, dt, np, nlev, i2daero_anthro, i2daero_fire, dtime, exner, temp, qv, cosmu0, &
      & rr_gsp, sr_gsp, rr_con, sr_con, aercl_or, aercl_bc, aercl_su, emi_bc, emi_oc, emi_so2, emi_nh3, emi_nox, &
      & bcfire, ocfire, so2fire, bcfire_clim, ocfire_clim, so2fire_clim, llsm /= 0, aerosol)
    CALL deallocateDatetime(dt)
  END SUBROUTINE oracle_anthro

  ! prog_aerosol_2D_dust as called at mo_nh_interface_nwp.f90:1392-1402
  SUBROUTINE oracle_dust2d(np, nlev, nblks, istart, iend, ntiles, nsoil, i_lc, dtime, rcucov, dzsoil_in, u, v, rho, rr_gsp, &
      sr_gsp, rr_con, sr_con, aercl_du, plcov_t, frac_t, w_so_t, w_so_ice_t, h_snow_t, tcm_t, soiltype, lc_class_t, &
      idx_lst_t, gp_count_t, aerosol) BIND(C, name='oracle_dust2d')
    INTEGER(c_int), VALUE :: np, nlev, nblks, istart, iend, ntiles, nsoil
    INTEGER(c_int), INTENT(IN) :: i_lc(5), soiltype(np, nblks), lc_class_t(np, nblks, ntiles), &
      idx_lst_t(np, nblks, ntiles), gp_count_t(nblks, ntiles)
    REAL(c_double), VALUE :: dtime, rcucov
    REAL(c_double), INTENT(IN) :: dzsoil_in(nsoil), u(np, nlev, nblks), v(np, nlev, nblks), rho(np, nlev, nblks), &
      w_so_t(np, nsoil, nblks, ntiles), w_so_ice_t(np, nsoil, nblks, ntiles)
    REAL(c_double), INTENT(IN), DIMENSION(np, nblks) :: rr_gsp, sr_gsp, rr_con, sr_con, aercl_du
    REAL(c_double), INTENT(IN), DIMENSION(np, nblks, ntiles) :: plcov_t, frac_t, h_snow_t, tcm_t
    REAL(c_double), INTENT(INOUT) :: aerosol(np, 5, nblks)
    TYPE(t_patch) :: patch
    CALL set_patch(patch, np, nlev, nblks, istart, iend)
    CALL set_dust_tables(i_lc)
    ntiles_lnd = ntiles
    dzsoil = dzsoil_in
    phy_params(1)%rcucov = rcucov
    CALL prog_aerosol_2D_dust(patch, dtime, u, v, rho, rr_gsp, sr_gsp, rr_con, sr_con, aercl_du, plcov_t, frac_t, w_so_t, &
      & w_so_ice_t, h_snow_t, tcm_t, soiltype, lc_class_t, idx_lst_t, gp_count_t, aerosol)
  END SUBROUTINE oracle_dust2d

  ! prog_aerosol_2D_seas as called at mo_nh_interface_nwp.f90:1405-1412
  SUBROUTINE oracle_seas(np, nblks, istart, iend, ntiles, isub, dtime, rcucov, sp_10m, t_seasfc, rr_gsp, sr_gsp, rr_con, &
      sr_con, aercl_ss, frac_t, llsm, i_count_sea, idx_sea, aerosol) BIND(C, name='oracle_seas')
    INTEGER(c_int), VALUE :: np, nblks, istart, iend, ntiles, isub
    INTEGER(c_int), INTENT(IN) :: llsm(np, nblks), i_count_sea(nblks), idx_sea(np, nblks)
    REAL(c_double), VALUE :: dtime, rcucov
    REAL(c_double), INTENT(IN), DIMENSION(np, nblks) :: sp_10m, t_seasfc, rr_gsp, sr_gsp, rr_con, sr_con, aercl_ss
    REAL(c_double), INTENT(IN) :: frac_t(np, nblks, ntiles)
    REAL(c_double), INTENT(INOUT) :: aerosol(np, 5, nblks)
    TYPE(t_patch) :: patch
    CALL set_patch(patch, np, 1, nblks, istart, iend)
    isub_water = isub
    phy_params(1)%rcucov = rcucov
    CALL prog_aerosol_2D_seas(patch, np, dtime, sp_10m, t_seasfc, rr_gsp, sr_gsp, rr_con, sr_con, aercl_ss, frac_t, &
      & llsm /= 0, i_count_sea, idx_sea, aerosol)
  END SUBROUTINE oracle_seas

  ! aerosol_2D_diffusion as called at mo_nh_stepping.f90:2420, and nabla2_scalar with the arguments it passes.
  ! The edge arrays belong to ICON's hexagonal arm (cell_type = 6), which is not taken; they hold no data.
  SUBROUTINE oracle_diffusion(np, nlev, nblks, istart, iend, i2daero_dust, i2daero_seas, i2daero_anthro, area, &
      neighbor_idx, neighbor_blk, geofac_n2s, nabla2, aerosol) BIND(C, name='oracle_diffusion')
    INTEGER(c_int), VALUE :: np, nlev, nblks, istart, iend, i2daero_dust, i2daero_seas, i2daero_anthro
    INTEGER(c_int), INTENT(IN) :: neighbor_idx(np, nblks, 3), neighbor_blk(np, nblks, 3)
    REAL(c_double), INTENT(IN) :: area(np, nblks), geofac_n2s(np, 4, nblks)
    REAL(c_double), INTENT(INOUT) :: nabla2(np, 5, nblks), aerosol(np, 5, nblks)
    TYPE(t_patch) :: patch
    TYPE(t_int_state) :: int_state
    CALL set_patch(patch, np, nlev, nblks, istart, iend)
    patch%cells%area = area
    patch%cells%neighbor_idx = neighbor_idx
    patch%cells%neighbor_blk = neighbor_blk
    ALLOCATE(patch%cells%edge_idx(0,0,0), patch%cells%edge_blk(0,0,0), patch%edges%cell_idx(0,0,0), &
      & patch%edges%cell_blk(0,0,0), patch%edges%inv_dual_edge_length(0,0), int_state%geofac_div(0,0,0))
    int_state%geofac_n2s = geofac_n2s
    CALL nabla2_scalar(aerosol, patch, int_state, nabla2, lacc=.FALSE., slev=iss, elev=idu, &
      & rl_start=grf_bdywidth_c+1, rl_end=min_rlcell_int)
    CALL aerosol_2D_diffusion(patch, int_state, np, aerosol, i2daero_dust, i2daero_seas, i2daero_anthro)
  END SUBROUTINE oracle_diffusion

END MODULE icon_2d_aerosol_oracle

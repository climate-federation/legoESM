! ICON release-2026.10 (7de853356c): BIND(C) entry points around the unmodified
! mo_o3_util / mo_o3_gems_data / mo_o3_macc_data (RULES.md O1-O4).
! The wrapper fills ICON's framework types from plain arrays, sets ICON's module
! switches and calls ICON. It contains no ozone arithmetic: the two INCLUDE files are
! byte-for-byte line spans of the pinned ICON sources written by extract_tables.py.
MODULE oracle_wrapper
  USE ISO_C_BINDING,             ONLY: c_int, c_double
  USE mo_kind,                   ONLY: wp
  USE mo_exception,              ONLY: n_finish, message
  USE mo_parallel_config,        ONLY: nproma
  USE mo_model_domain,           ONLY: t_patch
  USE mo_nonhydro_types,         ONLY: t_nh_diag
  USE mo_nwp_phy_types,          ONLY: t_nwp_phy_diag
  USE mo_radiation_config,       ONLY: irad_o3
  USE mo_nwp_tuning_config,      ONLY: itune_o3
  USE mo_atm_phy_nwp_config,     ONLY: atm_phy_nwp_config, icpl_o3_tp
  USE mo_grid_config,            ONLY: l_scm_mode
  USE mo_scm_nml,                ONLY: lat_scm, lon_scm
  USE mo_math_constants,         ONLY: pi_2, deg2rad
  USE mo_o3_gems_data,           ONLY: rghg7
  USE mo_o3_macc_data,           ONLY: rghg7_macc
  USE mo_o3_util,                ONLY: calc_o3_gems, o3_timeint, o3_pl2ml
  USE mo_bcs_time_interpolation, ONLY: t_time_interpolation_weights, calculate_time_interpolation_weights
  USE mtime,                     ONLY: datetime, newDatetime, deallocateDatetime, setCalendar, resetCalendar
  IMPLICIT NONE
  PRIVATE
CONTAINS

  ! 1 when ICON's working precision is C double.
  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name="oracle_wp_ok")
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  ! mtime calendar: 1 proleptic Gregorian (ICON default, mo_master_nml.f90:213), 2 365-day, 3 360-day.
  SUBROUTINE oracle_set_calendar(ical) BIND(C, name="oracle_set_calendar")
    INTEGER(c_int), VALUE, INTENT(IN) :: ical
    CALL resetCalendar()
    CALL setCalendar(ical)
  END SUBROUTINE oracle_set_calendar

  ! The compiled tables: module variables of mo_o3_gems_data / mo_o3_macc_data, and the three
  ! PARAMETER arrays local to calc_o3_gems (INCLUDE = mo_o3_util.f90:1112-1148 verbatim).
  SUBROUTINE oracle_tables(gems, macc, zrefp_out, zmday_out, zytime_out) BIND(C, name="oracle_tables")
    REAL(c_double), INTENT(OUT) :: gems(64,91,12), macc(64,91,12), zrefp_out(91), zmday_out(12), zytime_out(12)
    INCLUDE 'gems_params.inc'
    gems = rghg7
    macc = rghg7_macc
    zrefp_out = zrefp
    zmday_out = zmday
    zytime_out = zytime
  END SUBROUTINE oracle_tables

  ! Ozone tuning set-up of configure_atm_phy_nwp (INCLUDE = mo_atm_phy_nwp_config.f90:588-699
  ! verbatim; locals carry ICON's names, :259-265 and :283-287). ICON resets itune_o3 to 0 there
  ! unless irad_o3 is 7, 79 or 97, so itune is INOUT.
  SUBROUTINE oracle_tune_setup(ncol, nlev, irad, itune, vct_a, lat, fac_ozone, shapefunc_ozone, ozone_maxinc) &
      BIND(C, name="oracle_tune_setup")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, irad
    INTEGER(c_int), INTENT(INOUT) :: itune
    REAL(c_double), INTENT(IN) :: vct_a(nlev+1), lat(ncol)
    REAL(c_double), INTENT(OUT) :: fac_ozone(nlev), shapefunc_ozone(ncol), ozone_maxinc
    REAL(wp) :: tune_ozone_ztop
    REAL(wp) :: tune_ozone_zmid, tune_ozone_zmid2
    REAL(wp) :: tune_ozone_zbot
    REAL(wp) :: tune_ozone_fac
    REAL(wp) :: tune_ozone_lat
    REAL(wp) :: tune_ozone_maxinc
    INTEGER  :: ozone_shapemode
    INTEGER :: jg, jk, jk_shift, jb, jc
    REAL(wp) :: z_mc_ref
    INTEGER :: n_dom
    CHARACTER(len=*), PARAMETER :: routine = 'oracle_tune_setup'
    TYPE(t_patch), TARGET :: p_patch(1)

    n_dom = 1
    nproma = ncol
    p_patch(1)%nlev = nlev
    p_patch(1)%nblks_c = 1
    p_patch(1)%nshift_total = 0
    ALLOCATE(p_patch(1)%cells%center(ncol,1))
    p_patch(1)%cells%center(:,1)%lat = lat
    p_patch(1)%cells%center(:,1)%lon = 0._wp
    irad_o3 = irad
    itune_o3 = itune
    IF (ALLOCATED(atm_phy_nwp_config(1)%fac_ozone)) DEALLOCATE(atm_phy_nwp_config(1)%fac_ozone)
    IF (ALLOCATED(atm_phy_nwp_config(1)%shapefunc_ozone)) DEALLOCATE(atm_phy_nwp_config(1)%shapefunc_ozone)
    INCLUDE 'tune_ozone.inc'
    itune = itune_o3
    fac_ozone = atm_phy_nwp_config(1)%fac_ozone
    shapefunc_ozone = atm_phy_nwp_config(1)%shapefunc_ozone(:,1)
    ozone_maxinc = atm_phy_nwp_config(1)%ozone_maxinc
  END SUBROUTINE oracle_tune_setup

  ! calc_o3_gems (mo_o3_util.f90:1097). date = year, month, day, hour, minute, second.
  SUBROUTINE oracle_calc_o3_gems(ncol, nlev, irad, itune, icpl, date, scm, lat_scm_deg, lon_scm_deg, lat, lon, &
      pres_ifc, pres, temp, dpres_mc, k850, ozone_maxinc, fac_ozone, shapefunc_ozone, o3, nfinish) &
      BIND(C, name="oracle_calc_o3_gems")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, irad, itune, icpl, scm
    INTEGER(c_int), INTENT(IN) :: date(6)
    REAL(c_double), VALUE, INTENT(IN) :: lat_scm_deg, lon_scm_deg, ozone_maxinc
    REAL(c_double), INTENT(IN) :: lat(ncol), lon(ncol), fac_ozone(nlev), shapefunc_ozone(ncol)
    REAL(c_double), TARGET, INTENT(INOUT) :: pres_ifc(ncol,nlev+1,1), pres(ncol,nlev,1), temp(ncol,nlev,1), &
      dpres_mc(ncol,nlev,1)
    INTEGER(c_int), TARGET, INTENT(INOUT) :: k850(ncol,1)
    REAL(c_double), INTENT(INOUT) :: o3(ncol,nlev,1)
    INTEGER(c_int), INTENT(OUT) :: nfinish
    TYPE(t_patch), TARGET :: patch
    TYPE(t_nh_diag) :: diag
    TYPE(t_nwp_phy_diag) :: prm
    TYPE(datetime), POINTER :: dt

    nfinish = -1
    dt => newDatetime(date(1), date(2), date(3), date(4), date(5), date(6), 0_c_int)
    IF (.NOT. ASSOCIATED(dt)) RETURN
    nproma = ncol
    patch%id = 1
    patch%nlev = nlev
    patch%nblks_c = 1
    patch%npromz_c = ncol
    patch%n_childdom = 0
    ALLOCATE(patch%cells%center(ncol,1))
    patch%cells%center(:,1)%lat = lat
    patch%cells%center(:,1)%lon = lon
    diag%pres_ifc => pres_ifc
    diag%pres => pres
    diag%temp => temp
    diag%dpres_mc => dpres_mc
    prm%k850 => k850
    irad_o3 = irad
    itune_o3 = itune
    icpl_o3_tp = icpl
    l_scm_mode = scm /= 0
    lat_scm = lat_scm_deg
    lon_scm = lon_scm_deg
    IF (ALLOCATED(atm_phy_nwp_config(1)%fac_ozone)) DEALLOCATE(atm_phy_nwp_config(1)%fac_ozone)
    IF (ALLOCATED(atm_phy_nwp_config(1)%shapefunc_ozone)) DEALLOCATE(atm_phy_nwp_config(1)%shapefunc_ozone)
    ALLOCATE(atm_phy_nwp_config(1)%fac_ozone(nlev), atm_phy_nwp_config(1)%shapefunc_ozone(ncol,1))
    atm_phy_nwp_config(1)%fac_ozone = fac_ozone
    atm_phy_nwp_config(1)%shapefunc_ozone(:,1) = shapefunc_ozone
    atm_phy_nwp_config(1)%ozone_maxinc = ozone_maxinc
    n_finish = 0
    CALL calc_o3_gems(patch, dt, diag, prm, o3)
    nfinish = n_finish
    l_scm_mode = .FALSE.
    CALL deallocateDatetime(dt)
  END SUBROUTINE oracle_calc_o3_gems

  ! o3_timeint (mo_o3_util.f90:258) and the weights it gets from calculate_time_interpolation_weights
  ! (src/shared/mo_bcs_time_interpolation.f90:44). date = year, month, day, hour, minute, second, ms.
  ! midx = month1_index, month2_index (0..13), month1, month2 (1..12), year1, year2. ierr = 1: invalid date.
  SUBROUTINE oracle_o3_timeint(ncol, nlev_pres, date, ext_o3, o3_time_int, weights, midx, ierr) &
      BIND(C, name="oracle_o3_timeint")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev_pres
    INTEGER(c_int), INTENT(IN) :: date(7)
    REAL(c_double), INTENT(IN) :: ext_o3(ncol,nlev_pres,14)
    REAL(c_double), INTENT(INOUT) :: o3_time_int(ncol,nlev_pres)
    REAL(c_double), INTENT(OUT) :: weights(2)
    INTEGER(c_int), INTENT(OUT) :: midx(6), ierr
    TYPE(datetime), POINTER :: dt
    TYPE(t_time_interpolation_weights) :: tiw

    ierr = 1
    dt => newDatetime(date(1), date(2), date(3), date(4), date(5), date(6), date(7))
    IF (.NOT. ASSOCIATED(dt)) RETURN
    ierr = 0
    tiw = calculate_time_interpolation_weights(dt)
    weights(1) = tiw%weight1
    weights(2) = tiw%weight2
    midx(1) = tiw%month1_index
    midx(2) = tiw%month2_index
    midx(3) = tiw%month1
    midx(4) = tiw%month2
    midx(5) = INT(tiw%year1, c_int)
    midx(6) = INT(tiw%year2, c_int)
    CALL o3_timeint(jcs=1, jce=ncol, kbdim=ncol, nlev_pres=nlev_pres, ext_o3=ext_o3, current_date=dt, &
      &             o3_time_int=o3_time_int)
    CALL deallocateDatetime(dt)
  END SUBROUTINE oracle_o3_timeint

  ! o3_pl2ml (mo_o3_util.f90:294).
  SUBROUTINE oracle_o3_pl2ml(ncol, jcs, jce, nlev_pres, klev, pfoz, phoz, ppf, pph, o3_time_int, use_initval, &
      initval, o3_clim) BIND(C, name="oracle_o3_pl2ml")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, jcs, jce, nlev_pres, klev, use_initval
    REAL(c_double), VALUE, INTENT(IN) :: initval
    REAL(c_double), INTENT(IN) :: pfoz(nlev_pres), phoz(nlev_pres+1), ppf(ncol,klev), pph(ncol,klev+1), &
      o3_time_int(ncol,nlev_pres)
    REAL(c_double), INTENT(INOUT) :: o3_clim(ncol,klev)

    IF (use_initval /= 0) THEN
      CALL o3_pl2ml(jcs=jcs, jce=jce, kbdim=ncol, nlev_pres=nlev_pres, klev=klev, pfoz=pfoz, phoz=phoz, &
        &           ppf=ppf, pph=pph, o3_time_int=o3_time_int, o3_clim=o3_clim, opt_o3_initval=initval)
    ELSE
      CALL o3_pl2ml(jcs=jcs, jce=jce, kbdim=ncol, nlev_pres=nlev_pres, klev=klev, pfoz=pfoz, phoz=phoz, &
        &           ppf=ppf, pph=pph, o3_time_int=o3_time_int, o3_clim=o3_clim)
    END IF
  END SUBROUTINE oracle_o3_pl2ml
END MODULE oracle_wrapper

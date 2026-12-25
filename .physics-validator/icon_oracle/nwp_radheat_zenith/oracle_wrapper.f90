! Thin BIND(C) entries for the compiled ICON oracle of mo_radiation.f90 (radheat,
! pre_radiation_nwp_steps, pre_radiation_nwp; RULES.md).  NO ARITHMETIC of the scheme
! is typed here: the entries copy the fixture settings into ICON's configuration
! variables, build the storage-only patch, and call the extracted routines by keyword.
! An absent OPTIONAL of an entry (a NULL pointer from Python) is passed on as actual
! argument and is therefore absent in ICON's routine too (Fortran 2018 15.5.2.12).
MODULE oracle_wrapper
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_char, c_null_char
  USE mo_kind,               ONLY: wp, i8
  USE mo_math_constants,     ONLY: pi, rpi, rad2deg
  USE mo_physical_constants, ONLY: grav, stbo, cvd, cvv
  USE mo_radiation_config,   ONLY: tsi_radt, isolrad, izenith, cos_zenith_fixed, islope_rad, cosmu0_dark
  USE mo_lnd_nwp_config,     ONLY: isub_seaice, isub_lake, isub_water
  USE mo_extpar_config,      ONLY: ext_atm_attr
  USE mo_nh_testcases_nml,   ONLY: zenithang
  USE mo_grid_config,        ONLY: l_scm_mode
  USE mo_scm_nml,            ONLY: lon_scm, lat_scm
  USE mo_time_config,        ONLY: time_config
  USE mo_model_domain,       ONLY: t_patch
  USE mtime,                 ONLY: datetime, newDatetime, timedelta, newTimedelta, &
       &                           getPTStringFromMS, OPERATOR(+),                 &
       &                           NO_OF_MS_IN_A_MINUTE, NO_OF_MS_IN_A_HOUR,       &
       &                           getDayOfYearFromDatetime, MAX_TIMEDELTA_STR_LEN,&
       &                           deallocateTimedelta, deallocateDatetime,        &
       &                           NO_OF_MS_IN_A_SECOND, setCalendar, proleptic_gregorian
  USE radheat_zenith_x,      ONLY: radheat, pre_radiation_nwp, pre_radiation_nwp_steps
  IMPLICIT NONE
  PUBLIC
  LOGICAL, PRIVATE :: calendar_set = .FALSE.
CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  ! ICON's own constants, read back so that the fixtures and the port use the compiled values.
  SUBROUTINE oracle_constants(c) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(OUT) :: c(8)
    c(1) = pi
    c(2) = rpi
    c(3) = rad2deg
    c(4) = grav
    c(5) = stbo
    c(6) = cvd
    c(7) = cvv
    c(8) = cosmu0_dark
  END SUBROUTINE oracle_constants

  ! Namelist / configuration state the routines read from modules (jg = 1 everywhere).
  SUBROUTINE oracle_set_config(k_izenith, k_islope_rad, k_isolrad, p_tsi_radt, p_cos_zenith_fixed, &
       p_zenithang, k_scm, p_lat_scm, p_lon_scm, k_isub_water, k_isub_lake, k_isub_seaice, k_nhori) &
       BIND(C, name='oracle_set_config')
    INTEGER(c_int), VALUE :: k_izenith, k_islope_rad, k_isolrad, k_scm, k_isub_water, k_isub_lake, &
      k_isub_seaice, k_nhori
    REAL(c_double), VALUE :: p_tsi_radt, p_cos_zenith_fixed, p_zenithang, p_lat_scm, p_lon_scm
    izenith = k_izenith
    islope_rad(:) = k_islope_rad
    isolrad = k_isolrad
    tsi_radt = p_tsi_radt
    cos_zenith_fixed = p_cos_zenith_fixed
    zenithang = p_zenithang
    l_scm_mode = k_scm /= 0
    lat_scm = p_lat_scm
    lon_scm = p_lon_scm
    isub_water = k_isub_water
    isub_lake = k_isub_lake
    isub_seaice = k_isub_seaice
    ext_atm_attr(:)%nhori = k_nhori
  END SUBROUTINE oracle_set_config

  ! mo_time_config.f90:293 set_tc_exp_startdate; calendar = ICON's default (mo_master_nml.f90:218).
  SUBROUTINE oracle_set_startdate(iso) BIND(C, name='oracle_set_startdate')
    CHARACTER(kind=c_char), INTENT(IN) :: iso(*)
    CHARACTER(len=64) :: s
    INTEGER :: i
    s = ' '
    DO i = 1, LEN(s)
      IF (iso(i) == c_null_char) EXIT
      s(i:i) = iso(i)
    END DO
    IF (.NOT. calendar_set) THEN
      CALL setCalendar(proleptic_gregorian)
      calendar_set = .TRUE.
    END IF
    IF (ASSOCIATED(time_config%tc_exp_startdate)) CALL deallocateDatetime(time_config%tc_exp_startdate)
    time_config%tc_exp_startdate => newDatetime(TRIM(s))
    IF (.NOT. ASSOCIATED(time_config%tc_exp_startdate)) ERROR STOP 'oracle_set_startdate: bad date string'
  END SUBROUTINE oracle_set_startdate

  SUBROUTINE make_patch(patch, ncol, lat, lon)      ! one block: nblks_c = 1, npromz_c = kbdim = ncol
    TYPE(t_patch), INTENT(INOUT) :: patch
    INTEGER, INTENT(IN) :: ncol
    REAL(wp), INTENT(IN) :: lat(ncol), lon(ncol)
    patch%id = 1
    patch%nblks_c = 1
    patch%npromz_c = ncol
    ALLOCATE (patch%cells%center(ncol, 1))
    patch%cells%center(:, 1)%lat = lat
    patch%cells%center(:, 1)%lon = lon
  END SUBROUTINE make_patch

  SUBROUTINE oracle_zenith_steps(ncol, p_cosmu0_dark, p_inc_rad, p_inc_radheat, p_sim_time, lat, lon, &
       zsmu0, zsct) BIND(C, name='oracle_zenith_steps')
    INTEGER(c_int), VALUE :: ncol
    REAL(c_double), VALUE :: p_cosmu0_dark, p_inc_rad, p_inc_radheat, p_sim_time
    REAL(c_double), INTENT(IN) :: lat(ncol), lon(ncol)
    REAL(c_double), INTENT(INOUT) :: zsmu0(ncol, 1)
    REAL(c_double), INTENT(INOUT), OPTIONAL :: zsct
    TYPE(t_patch), TARGET :: patch
    CALL make_patch(patch, ncol, lat, lon)
    CALL pre_radiation_nwp_steps(kbdim=ncol, cosmu0_dark=p_cosmu0_dark, p_inc_rad=p_inc_rad, &
      &                          p_inc_radheat=p_inc_radheat, p_sim_time=p_sim_time, pt_patch=patch, &
      &                          zsmu0=zsmu0, zsct=zsct, lacc=.FALSE.)
  END SUBROUTINE oracle_zenith_steps

  SUBROUTINE oracle_zenith_heat(ncol, nhori, p_inc_rad, p_sim_time, lat, lon, slope_ang, slope_azi, &
       horizon, zsmu0, cosmu0_slp, shading_mask, zsct) BIND(C, name='oracle_zenith_heat')
    INTEGER(c_int), VALUE :: ncol, nhori
    REAL(c_double), VALUE :: p_inc_rad, p_sim_time
    REAL(c_double), INTENT(IN) :: lat(ncol), lon(ncol), slope_ang(ncol, 1), slope_azi(ncol, 1), &
      horizon(ncol, 1, nhori)
    REAL(c_double), INTENT(INOUT) :: zsmu0(ncol, 1), cosmu0_slp(ncol, 1), shading_mask(ncol, 1)
    REAL(c_double), INTENT(INOUT), OPTIONAL :: zsct
    TYPE(t_patch), TARGET :: patch
    IF (nhori /= ext_atm_attr(1)%nhori) ERROR STOP 'oracle_zenith_heat: nhori differs from oracle_set_config'
    CALL make_patch(patch, ncol, lat, lon)
    CALL pre_radiation_nwp(kbdim=ncol, p_inc_rad=p_inc_rad, p_sim_time=p_sim_time, pt_patch=patch, &
      &                    zsmu0=zsmu0, zsct=zsct, slope_ang=slope_ang, slope_azi=slope_azi, &
      &                    horizon=horizon, cosmu0_slp=cosmu0_slp, shading_mask=shading_mask, lacc=.FALSE.)
  END SUBROUTINE oracle_zenith_heat

  ! Date decoding of sub-step jmu0 of pre_radiation_nwp_steps: mo_radiation.f90:326-339, included
  ! byte for byte (extract.py, time_steps.inc; the izenith = 3 copy at :245-258 is identical).
  SUBROUTINE oracle_time_steps(p_sim_time, p_inc_radheat, jmu0, p_sim_time_rad, jj, itaja, zstunde) &
       BIND(C, name='oracle_time_steps')
    REAL(c_double), VALUE :: p_sim_time, p_inc_radheat
    INTEGER(c_int), VALUE :: jmu0
    REAL(c_double), INTENT(OUT) :: p_sim_time_rad, zstunde
    INTEGER(c_int), INTENT(OUT) :: jj, itaja
    TYPE(datetime), POINTER :: current
    TYPE(timedelta), POINTER :: td
    CHARACTER(len=MAX_TIMEDELTA_STR_LEN) :: td_string
#include "time_steps.inc"
  END SUBROUTINE oracle_time_steps

  ! Number of sub-steps of pre_radiation_nwp_steps: mo_radiation.f90:322 (identical to :241), nsteps.inc.
  INTEGER(c_int) FUNCTION oracle_nsteps(p_inc_rad, p_inc_radheat) BIND(C, name='oracle_nsteps')
    REAL(c_double), VALUE :: p_inc_rad, p_inc_radheat
    INTEGER :: nsteps
#include "nsteps.inc"
    oracle_nsteps = nsteps
  END FUNCTION oracle_nsteps

  ! Date decoding of pre_radiation_nwp: mo_radiation.f90:608-621 (time_heat.inc).
  SUBROUTINE oracle_time_heat(p_sim_time, p_inc_rad, p_sim_time_rad, jj, itaja, zstunde) &
       BIND(C, name='oracle_time_heat')
    REAL(c_double), VALUE :: p_sim_time, p_inc_rad
    REAL(c_double), INTENT(OUT) :: p_sim_time_rad, zstunde
    INTEGER(c_int), INTENT(OUT) :: jj, itaja
    TYPE(datetime), POINTER :: current
    TYPE(timedelta), POINTER :: td
    CHARACTER(len=MAX_TIMEDELTA_STR_LEN) :: td_string
#include "time_heat.inc"
  END SUBROUTINE oracle_time_heat

  ! radheat, every argument of mo_radiation.f90:1726-1790 in ICON's order.  nt = ntiles + ntiles_wtr
  ! is the second extent of the tile fields.  swflxall is a POINTER in ICON: associated iff present.
  SUBROUTINE oracle_radheat(jcs, jce, kbdim, klev, klevp1, ntiles, ntiles_wtr, nt, &
       pmair, pqv, pcd, pcv, pi0, pemiss, ptsfc, ptsfc_t, ptsfctrad, pqc, pqi, ppres_ifc, albedo, albedo_t, &
       lwflx_up_sfc_rs, trsol_up_toa, trsol_up_sfc, trsol_nir_sfc, trsol_vis_sfc, trsol_par_sfc, &
       trsol_dn_sfc_diff, trsol_clr_sfc, list_land_count, list_land_idx, list_seawtr_count, list_seawtr_idx, &
       list_seaice_count, list_seaice_idx, list_lake_count, list_lake_idx, gp_count_t, idx_lst_t, &
       cosmu0, cosmu0_slp, shading_mask, opt_nh_corr, use_trsolclr_sfc, ptrmsw, pflxlw, &
       pdtdtradsw, pdtdtradlw, pflxsfcsw, pflxsfcsw_os, pflxsfcsw_tan_os, pflxsfclw, pflxsfcsw_t, pflxsfclw_t, &
       pflxtoasw, pflxtoalw, lwflx_up_sfc, swflx_up_toa, swflx_up_sfc, swflx_up_sfc_os, swflx_up_sfc_tan_os, &
       swflx_nir_sfc, swflx_vis_sfc, swflx_par_sfc, swflx_par_sfc_tan_os, swflx_clr_sfc, swflx_dn_sfc_diff, &
       swflxall) BIND(C, name='oracle_radheat')
    INTEGER(c_int), VALUE :: jcs, jce, kbdim, klev, klevp1, ntiles, ntiles_wtr, nt
    REAL(c_double), VALUE :: pcd, pcv
    REAL(c_double), INTENT(IN) :: pmair(kbdim, klev), pqv(kbdim, klev), pi0(kbdim), pemiss(kbdim), &
      ptsfc(kbdim), ptsfctrad(kbdim), ptrmsw(kbdim, klevp1), pflxlw(kbdim, klevp1)
    REAL(c_double), INTENT(IN), OPTIONAL :: pqc(kbdim, klev), pqi(kbdim, klev), ppres_ifc(kbdim, klevp1), &
      ptsfc_t(kbdim, nt), cosmu0(kbdim), cosmu0_slp(kbdim), shading_mask(kbdim), albedo(kbdim), &
      albedo_t(kbdim, nt), lwflx_up_sfc_rs(kbdim), trsol_up_toa(kbdim), trsol_up_sfc(kbdim), &
      trsol_nir_sfc(kbdim), trsol_vis_sfc(kbdim), trsol_par_sfc(kbdim), trsol_clr_sfc(kbdim), &
      trsol_dn_sfc_diff(kbdim)
    INTEGER(c_int), INTENT(IN), OPTIONAL :: list_land_count, list_land_idx(kbdim), list_seawtr_count, &
      list_seawtr_idx(kbdim), list_lake_count, list_lake_idx(kbdim), list_seaice_count, &
      list_seaice_idx(kbdim), gp_count_t(ntiles), idx_lst_t(kbdim, ntiles)
    LOGICAL(c_int), INTENT(IN), OPTIONAL :: opt_nh_corr, use_trsolclr_sfc
    REAL(c_double), INTENT(INOUT) :: pdtdtradsw(kbdim, klev), pdtdtradlw(kbdim, klev)
    REAL(c_double), INTENT(INOUT), OPTIONAL :: pflxsfcsw(kbdim), pflxsfcsw_os(kbdim), &
      pflxsfcsw_tan_os(kbdim), pflxsfclw(kbdim), pflxsfcsw_t(kbdim, nt), pflxsfclw_t(kbdim, nt), &
      pflxtoasw(kbdim), pflxtoalw(kbdim), lwflx_up_sfc(kbdim), swflx_up_toa(kbdim), swflx_up_sfc(kbdim), &
      swflx_up_sfc_os(kbdim), swflx_up_sfc_tan_os(kbdim), swflx_nir_sfc(kbdim), swflx_vis_sfc(kbdim), &
      swflx_par_sfc(kbdim), swflx_par_sfc_tan_os(kbdim), swflx_clr_sfc(kbdim), swflx_dn_sfc_diff(kbdim)
    REAL(c_double), INTENT(INOUT), OPTIONAL, TARGET :: swflxall(kbdim, klevp1)
    REAL(wp), POINTER :: p_swflxall(:, :)
    p_swflxall => NULL()
    IF (PRESENT(swflxall)) p_swflxall => swflxall
    CALL radheat(jcs=jcs, jce=jce, jg=1, kbdim=kbdim, klev=klev, klevp1=klevp1, ntiles=ntiles, &
      & ntiles_wtr=ntiles_wtr, pmair=pmair, pqv=pqv, pcd=pcd, pcv=pcv, pi0=pi0, pemiss=pemiss, ptsfc=ptsfc, &
      & ptsfc_t=ptsfc_t, ptsfctrad=ptsfctrad, pqc=pqc, pqi=pqi, ppres_ifc=ppres_ifc, albedo=albedo, &
      & albedo_t=albedo_t, lwflx_up_sfc_rs=lwflx_up_sfc_rs, trsol_up_toa=trsol_up_toa, &
      & trsol_up_sfc=trsol_up_sfc, trsol_nir_sfc=trsol_nir_sfc, trsol_vis_sfc=trsol_vis_sfc, &
      & trsol_par_sfc=trsol_par_sfc, trsol_dn_sfc_diff=trsol_dn_sfc_diff, trsol_clr_sfc=trsol_clr_sfc, &
      & list_land_count=list_land_count, list_land_idx=list_land_idx, &
      & list_seawtr_count=list_seawtr_count, list_seawtr_idx=list_seawtr_idx, &
      & list_seaice_count=list_seaice_count, list_seaice_idx=list_seaice_idx, &
      & list_lake_count=list_lake_count, list_lake_idx=list_lake_idx, gp_count_t=gp_count_t, &
      & idx_lst_t=idx_lst_t, cosmu0=cosmu0, cosmu0_slp=cosmu0_slp, shading_mask=shading_mask, &
      & opt_nh_corr=opt_nh_corr, use_trsolclr_sfc=use_trsolclr_sfc, ptrmsw=ptrmsw, pflxlw=pflxlw, &
      & pdtdtradsw=pdtdtradsw, pdtdtradlw=pdtdtradlw, pflxsfcsw=pflxsfcsw, pflxsfcsw_os=pflxsfcsw_os, &
      & pflxsfcsw_tan_os=pflxsfcsw_tan_os, pflxsfclw=pflxsfclw, pflxsfcsw_t=pflxsfcsw_t, &
      & pflxsfclw_t=pflxsfclw_t, pflxtoasw=pflxtoasw, pflxtoalw=pflxtoalw, lwflx_up_sfc=lwflx_up_sfc, &
      & swflx_up_toa=swflx_up_toa, swflx_up_sfc=swflx_up_sfc, swflx_up_sfc_os=swflx_up_sfc_os, &
      & swflx_up_sfc_tan_os=swflx_up_sfc_tan_os, swflx_nir_sfc=swflx_nir_sfc, swflx_vis_sfc=swflx_vis_sfc, &
      & swflx_par_sfc=swflx_par_sfc, swflx_par_sfc_tan_os=swflx_par_sfc_tan_os, &
      & swflx_clr_sfc=swflx_clr_sfc, swflx_dn_sfc_diff=swflx_dn_sfc_diff, swflxall=p_swflxall, lacc=.FALSE.)
  END SUBROUTINE oracle_radheat

END MODULE oracle_wrapper

! BIND(C) entry points for the compiled ICON upper-atmosphere heating oracle (called through ctypes).
!
! Every entry only forwards to ICON routines of the pinned commit, compiled from the unmodified files, or copies ICON
! constants out.  No arithmetic is done here.  Two things come from mo_upatmo_phy_euv_x, a copy of
! mo_upatmo_phy_euv.f90 whose module name is changed and whose PRIVATE statement is commented out (vote A2; the job
! checks the diff): the band tables and the private function euv_flux.  euv_heating itself is the unmodified one.
! Scalars are passed by VALUE, arrays are explicit-shape column-major buffers owned by the caller.
! ICON's OPTIONAL dummies are made absent by passing a disassociated pointer (Fortran 2008).
MODULE icon_upatmo_rad_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_exception, ONLY: init_logger
  USE mo_impl_constants, ONLY: SUCCESS
  USE mo_physical_constants, ONLY: avo, ak, argas
  USE mo_upatmo_impl_const, ONLY: isolvar, isolvardat, iorbit, icycle
  USE mo_orbit, ONLY: orbit_kepler, orbit_vsop87, get_orbit_times
  USE mtime, ONLY: datetime, timedelta, newDateTime, deallocateDatetime, OPERATOR(-), getTotalSecondsTimeDelta, &
       &           setCalendar, proleptic_gregorian
  USE mo_upatmo_phy_srbc, ONLY: srbc_heating
  USE mo_upatmo_phy_euv, ONLY: euv_heating, euv_flux_sq
  USE mo_upatmo_phy_euv_x, ONLY: euv_flux, neuv, nsqeuv, al, so2, sn2, so, f74113, ai
  USE mo_upatmo_phy_no, ONLY: no_heating
  IMPLICIT NONE
  PRIVATE

CONTAINS

  SUBROUTINE oracle_abort()   ! what mo_exception:finish calls after printing its message
    ERROR STOP 7
  END SUBROUTINE oracle_abort

  ! id = isolvar norm, low, high, transient; isolvardat rottman, lean; iorbit vsop87, kepler; icycle std, day27;
  !      neuv, nsqeuv, SUCCESS
  SUBROUTINE oracle_info(ok, id, c) BIND(C, name='oracle_info')
    INTEGER(c_int), INTENT(OUT) :: ok(1), id(13)
    REAL(c_double), INTENT(OUT) :: c(3)
    CALL init_logger(0, .FALSE., 0, oracle_abort)
    CALL setCalendar(proleptic_gregorian)
    ok(1) = MERGE(1, 0, wp == c_double)
    id = [isolvar%norm, isolvar%low, isolvar%high, isolvar%transient, isolvardat%rottman, isolvardat%lean, &
      &   iorbit%vsop87, iorbit%kepler, icycle%std, icycle%day27, neuv, nsqeuv, SUCCESS]
    c = [avo, ak, argas]
  END SUBROUTINE oracle_info

  SUBROUTINE oracle_tables(t_al, t_so2, t_sn2, t_so, t_f74113, t_ai) BIND(C, name='oracle_tables')
    REAL(c_double), INTENT(OUT), DIMENSION(neuv) :: t_al, t_so2, t_sn2, t_so, t_f74113, t_ai
    t_al = al
    t_so2 = so2
    t_sn2 = sn2
    t_so = so
    t_f74113 = f74113
    t_ai = ai
  END SUBROUTINE oracle_tables

  ! The Sun-Earth distance as euv_heating obtains it and the seconds since 1990-01-01 as euv_flux obtains them
  SUBROUTINE oracle_sun(idate, orbit_type, lyr_perp, yr_perp, cecc, cobld, clonp, dist_sun, seconds) &
       BIND(C, name='oracle_sun')
    INTEGER(c_int), INTENT(IN) :: idate(7)
    INTEGER(c_int), VALUE :: orbit_type, lyr_perp, yr_perp
    REAL(c_double), VALUE :: cecc, cobld, clonp
    REAL(c_double), INTENT(OUT) :: dist_sun(1), seconds(1)
    TYPE(datetime), POINTER :: this_datetime
    TYPE(datetime), TARGET :: date900101
    TYPE(timedelta), TARGET :: dt
    REAL(wp) :: time_of_day, orbit_date, rasc_sun, decl_sun
    this_datetime => newDateTime(idate(1), idate(2), idate(3), idate(4), idate(5), idate(6), idate(7))
    CALL get_orbit_times(orbit_type == iorbit%vsop87, this_datetime, lyr_perp /= 0, yr_perp, time_of_day, orbit_date)
    IF (orbit_type == iorbit%vsop87) THEN
      CALL orbit_vsop87(orbit_date, rasc_sun, decl_sun, dist_sun(1))
    ELSE
      CALL orbit_kepler(cecc, cobld, clonp, orbit_date, rasc_sun, decl_sun, dist_sun(1))
    END IF
    date900101 = newDateTime(1990, 1, 1, 0, 0, 0, 0)
    dt = this_datetime - date900101
    seconds(1) = REAL(getTotalSecondsTimeDelta(dt, date900101), wp)
    CALL deallocateDatetime(this_datetime)
  END SUBROUTINE oracle_sun

  SUBROUTINE oracle_srbc(kbdim, klev, jcs, jce, nidx, has_idx, has_nsun, nsun, has_start, istart, has_end, iend, &
       has_err, solvar_type, solvar_data, ppf, prmu0, am, cp, zo2, tto2, idx, heat, ierr) BIND(C, name='oracle_srbc')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, nidx, has_idx, has_nsun, nsun, has_start, istart, has_end, iend, &
         has_err, solvar_type, solvar_data
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: ppf, am, cp, zo2, tto2
    REAL(c_double), INTENT(IN) :: prmu0(kbdim)
    INTEGER(c_int), INTENT(IN), TARGET :: idx(nidx)
    REAL(c_double), INTENT(INOUT) :: heat(kbdim,klev)
    INTEGER(c_int), INTENT(INOUT), TARGET :: ierr(1)
    INTEGER(c_int), TARGET :: t_nsun, t_start, t_end
    INTEGER(c_int), POINTER :: p_idx(:), p_nsun, p_start, p_end, p_err
    NULLIFY(p_idx, p_nsun, p_start, p_end, p_err)
    t_nsun = nsun; t_start = istart; t_end = iend
    IF (has_idx   /= 0) p_idx => idx
    IF (has_nsun  /= 0) p_nsun => t_nsun
    IF (has_start /= 0) p_start => t_start
    IF (has_end   /= 0) p_end => t_end
    IF (has_err   /= 0) p_err => ierr(1)
    CALL srbc_heating(jcs=jcs, jce=jce, kbdim=kbdim, klev=klev, ppf=ppf, prmu0=prmu0, am=am, cp=cp, zo2=zo2,       &
         tto2=tto2, heato2=heat, solvar_type=solvar_type, solvar_data=solvar_data, opt_sunlit_idx=p_idx,           &
         opt_nsunlit=p_nsun, opt_istartlev=p_start, opt_iendlev=p_end, opt_error=p_err)
  END SUBROUTINE oracle_srbc

  SUBROUTINE oracle_euv(kbdim, klev, jcs, jce, nidx, has_idx, has_nsun, nsun, has_start, istart, has_end, iend,   &
       has_err, orbit_type, solvar_type, solcyc_type, lyr_perp, yr_perp, cecc, cobld, clonp, idate, prmu0, zo2,    &
       zn2, zo, tto2, ttn2, ttox, amu, cp, idx, heat, ierr) BIND(C, name='oracle_euv')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, nidx, has_idx, has_nsun, nsun, has_start, istart, has_end, iend, &
         has_err, orbit_type, solvar_type, solcyc_type, lyr_perp, yr_perp
    REAL(c_double), VALUE :: cecc, cobld, clonp
    INTEGER(c_int), INTENT(IN) :: idate(7)
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: zo2, zn2, zo, tto2, ttn2, ttox, amu, cp
    REAL(c_double), INTENT(IN) :: prmu0(kbdim)
    INTEGER(c_int), INTENT(IN), TARGET :: idx(nidx)
    REAL(c_double), INTENT(INOUT) :: heat(kbdim,klev)
    INTEGER(c_int), INTENT(INOUT), TARGET :: ierr(1)
    INTEGER(c_int), TARGET :: t_nsun, t_start, t_end
    INTEGER(c_int), POINTER :: p_idx(:), p_nsun, p_start, p_end, p_err
    TYPE(datetime), POINTER :: this_datetime
    NULLIFY(p_idx, p_nsun, p_start, p_end, p_err)
    t_nsun = nsun; t_start = istart; t_end = iend
    IF (has_idx   /= 0) p_idx => idx
    IF (has_nsun  /= 0) p_nsun => t_nsun
    IF (has_start /= 0) p_start => t_start
    IF (has_end   /= 0) p_end => t_end
    IF (has_err   /= 0) p_err => ierr(1)
    this_datetime => newDateTime(idate(1), idate(2), idate(3), idate(4), idate(5), idate(6), idate(7))
    CALL euv_heating(jcs=jcs, jce=jce, kbdim=kbdim, klev=klev, prmu0=prmu0, zo2=zo2, zn2=zn2, zo=zo, tto2=tto2,    &
         ttn2=ttn2, ttox=ttox, amu=amu, cp=cp, ptte=heat, this_datetime=this_datetime, orbit_type=orbit_type,      &
         solvar_type=solvar_type, solcyc_type=solcyc_type, cecc=cecc, cobld=cobld, clonp=clonp,                    &
         lyr_perp=lyr_perp /= 0, yr_perp=yr_perp, opt_sunlit_idx=p_idx, opt_nsunlit=p_nsun, opt_istartlev=p_start, &
         opt_iendlev=p_end, opt_error=p_err)
    CALL deallocateDatetime(this_datetime)
  END SUBROUTINE oracle_euv

  SUBROUTINE oracle_euv_flux(solvar_type, solcyc_type, idate, flux) BIND(C, name='oracle_euv_flux')
    INTEGER(c_int), VALUE :: solvar_type, solcyc_type
    INTEGER(c_int), INTENT(IN) :: idate(7)
    REAL(c_double), INTENT(INOUT) :: flux(neuv)
    TYPE(datetime), POINTER :: this_datetime
    this_datetime => newDateTime(idate(1), idate(2), idate(3), idate(4), idate(5), idate(6), idate(7))
    flux = euv_flux(this_datetime, solvar_type, solcyc_type)
    CALL deallocateDatetime(this_datetime)
  END SUBROUTINE oracle_euv_flux

  ! With an invalid solvar_type ICON returns an unset function result: the caller must then use ierr only
  SUBROUTINE oracle_euv_flux_sq(solvar_type, has_err, flux, ierr) BIND(C, name='oracle_euv_flux_sq')
    INTEGER(c_int), VALUE :: solvar_type, has_err
    REAL(c_double), INTENT(INOUT) :: flux(nsqeuv)
    INTEGER(c_int), INTENT(INOUT), TARGET :: ierr(1)
    INTEGER(c_int), POINTER :: p_err
    NULLIFY(p_err)
    IF (has_err /= 0) p_err => ierr(1)
    flux = euv_flux_sq(solvar_type, p_err)
  END SUBROUTINE oracle_euv_flux_sq

  SUBROUTINE oracle_no(kbdim, klev, jcs, jce, has_start, istart, has_end, iend, zo, zno, cp, tm1, apm1, amu, heat) &
       BIND(C, name='oracle_no')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, has_start, istart, has_end, iend
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: zo, zno, cp, tm1, apm1, amu
    REAL(c_double), INTENT(INOUT) :: heat(kbdim,klev)
    INTEGER(c_int), TARGET :: t_start, t_end
    INTEGER(c_int), POINTER :: p_start, p_end
    NULLIFY(p_start, p_end)
    t_start = istart; t_end = iend
    IF (has_start /= 0) p_start => t_start
    IF (has_end   /= 0) p_end => t_end
    CALL no_heating(jcs=jcs, jce=jce, kbdim=kbdim, klev=klev, zo=zo, zno=zno, cp=cp, tm1=tm1, apm1=apm1, amu=amu,  &
         ptte=heat, opt_istartlev=p_start, opt_iendlev=p_end)
  END SUBROUTINE oracle_no

END MODULE icon_upatmo_rad_oracle

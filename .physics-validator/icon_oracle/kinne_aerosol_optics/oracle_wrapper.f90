! ICON release-2026.10 (7de853356c) Kinne aerosol optics: BIND(C) entries around ICON's own routines.
!   mo_bc_aeropt_kinne.f90        read_bc_aeropt_kinne, set_bc_aeropt_kinne (file compiled whole; the build
!                                 inserts one PUBLIC line so the tables can be copied out, RULES.md O3)
!   mo_bcs_time_interpolation.f90 calculate_time_interpolation_weights (unchanged)
!   mtime                         ICON's pinned libmtime 9e4c2bf28a (calendar, dates)
! No arithmetic is done here: arguments are passed through, dates are built with mtime's newDatetime, and
! ICON's module state is copied out.  Dates are seven integers: year, month, day, hour, minute, second, ms.
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_int64_t, c_double, c_char
  USE mo_kind,                        ONLY: wp
  USE mtime,                          ONLY: datetime, newDatetime, deallocateDatetime, setCalendar
  USE mo_model_domain,                ONLY: t_patch
  USE mo_grid_config,                 ONLY: n_dom
  USE mo_parallel_config,             ONLY: nproma
  USE mo_time_config,                 ONLY: time_config
  USE mo_read_interface,              ONLY: stub_add_file
  USE mo_atmo_aero_provider_coupling, ONLY: stub_set_coupler_fields
  USE mo_bcs_time_interpolation,      ONLY: t_time_interpolation_weights, calculate_time_interpolation_weights
  USE mo_bc_aeropt_kinne,             ONLY: read_bc_aeropt_kinne, set_bc_aeropt_kinne, ext_aeropt_kinne, &
    &                                       pre_year, is_transient, lev_clim, dz_clim, rdz_clim, &
    &                                       imonth_beg, imonth_end
  IMPLICIT NONE
  TYPE(t_patch), SAVE :: patch
CONTAINS
  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  FUNCTION new_date(d) RESULT(p)
    INTEGER(c_int), INTENT(IN) :: d(7)
    TYPE(datetime), POINTER :: p
    p => newDatetime(d(1), d(2), d(3), d(4), d(5), d(6), d(7))
    IF (.NOT. ASSOCIATED(p)) ERROR STOP 'oracle: mtime rejected the date'
  END FUNCTION new_date

  FUNCTION f_string(c, n) RESULT(s)
    INTEGER(c_int), INTENT(IN) :: n
    CHARACTER(kind=c_char), INTENT(IN) :: c(n)
    CHARACTER(len=n) :: s
    INTEGER :: i
    DO i = 1, n
      s(i:i) = c(i)
    END DO
  END FUNCTION f_string

  ! mtime calendars: 1 proleptic_gregorian, 2 year_of_365_days, 3 year_of_360_days (libmtime.f90:44-49)
  SUBROUTINE oracle_set_calendar(calendar) BIND(C, name='oracle_set_calendar')
    INTEGER(c_int), VALUE :: calendar
    CALL setCalendar(calendar)
  END SUBROUTINE oracle_set_calendar

  ! One domain; ncol = nproma columns per block, nblks blocks; experiment start and stop dates.
  SUBROUTINE oracle_kinne_run(ncol, nblks, start, stop) BIND(C, name='oracle_kinne_run')
    INTEGER(c_int), VALUE :: ncol, nblks
    INTEGER(c_int), INTENT(IN) :: start(7), stop(7)
    n_dom = 1
    nproma = ncol
    patch%id = 1
    patch%nblks_c = nblks
    time_config%tc_startdate => new_date(start)
    time_config%tc_stopdate  => new_date(stop)
  END SUBROUTINE oracle_kinne_run

  ! One in-memory "file": 12 monthly records of aod, ssa, asy (ncol, nband, nblks, 12), the height
  ! profile (ncol, nlevc, nblks, 12) under the variable name profile_name, and the scalar delta_z.
  SUBROUTINE oracle_kinne_add_file(name, nname, profile_name, nprofile_name, ncol, nband, nlevc, nblks, &
    &                              aod, ssa, asy, profile, delta_z) BIND(C, name='oracle_kinne_add_file')
    INTEGER(c_int), VALUE :: nname, nprofile_name, ncol, nband, nlevc, nblks
    CHARACTER(kind=c_char), INTENT(IN) :: name(nname), profile_name(nprofile_name)
    REAL(c_double), INTENT(IN) :: aod(ncol,nband,nblks,12), ssa(ncol,nband,nblks,12), asy(ncol,nband,nblks,12), &
      & profile(ncol,nlevc,nblks,12)
    REAL(c_double), VALUE :: delta_z
    CALL stub_add_file(f_string(name, nname), f_string(profile_name, nprofile_name), aod, ssa, asy, profile, delta_z)
  END SUBROUTINE oracle_kinne_add_file

  ! The ten fields the coupler would deliver (mo_atmo_aero_provider_coupling.f90:150-209).
  SUBROUTINE oracle_kinne_coupler_fields(ncol, nsw, nlw, nlevc, nblks, aod_f_s, ssa_f_s, asy_f_s, aod_c_s, &
    &                                    ssa_c_s, asy_c_s, aod_c_f, ssa_c_f, z_f, z_c) &
    &                                    BIND(C, name='oracle_kinne_coupler_fields')
    INTEGER(c_int), VALUE :: ncol, nsw, nlw, nlevc, nblks
    REAL(c_double), INTENT(IN) :: aod_f_s(ncol,nsw,nblks), ssa_f_s(ncol,nsw,nblks), asy_f_s(ncol,nsw,nblks), &
      & aod_c_s(ncol,nsw,nblks), ssa_c_s(ncol,nsw,nblks), asy_c_s(ncol,nsw,nblks), aod_c_f(ncol,nlw,nblks), &
      & ssa_c_f(ncol,nlw,nblks), z_f(ncol,nlevc,nblks), z_c(ncol,nlevc,nblks)
    CALL stub_set_coupler_fields(aod_f_s, ssa_f_s, asy_f_s, aod_c_s, ssa_c_s, asy_c_s, aod_c_f, ssa_c_f, z_f, z_c)
  END SUBROUTINE oracle_kinne_coupler_fields

  ! icoupler: -1 opt_from_coupler absent, 0 passed .FALSE., 1 passed .TRUE.
  SUBROUTINE oracle_kinne_read(date, lyear, nbndlw, nbndsw, icoupler) BIND(C, name='oracle_kinne_read')
    INTEGER(c_int), INTENT(IN) :: date(7)
    INTEGER(c_int), VALUE :: lyear, nbndlw, nbndsw, icoupler
    TYPE(datetime), POINTER :: d
    d => new_date(date)
    IF (icoupler < 0) THEN
      CALL read_bc_aeropt_kinne(d, patch, lyear /= 0, nbndlw, nbndsw)
    ELSE
      CALL read_bc_aeropt_kinne(d, patch, lyear /= 0, nbndlw, nbndsw, opt_from_coupler=(icoupler /= 0))
    END IF
    CALL deallocateDatetime(d)
  END SUBROUTINE oracle_kinne_read

  ! The kernel.  The four output arrays arrive pre-filled by the caller; ICON writes columns jcs:jce only.
  SUBROUTINE oracle_kinne_set(date, jcs, jce, ncol, klev, jb, nb_sw, nb_lw, icoupler, zf, dz, &
    &                         tau_sw, piz_sw, cg_sw, tau_lw) BIND(C, name='oracle_kinne_set')
    INTEGER(c_int), INTENT(IN) :: date(7)
    INTEGER(c_int), VALUE :: jcs, jce, ncol, klev, jb, nb_sw, nb_lw, icoupler
    REAL(c_double), INTENT(IN) :: zf(ncol,klev), dz(ncol,klev)
    REAL(c_double), INTENT(INOUT) :: tau_sw(ncol,klev,nb_sw), piz_sw(ncol,klev,nb_sw), cg_sw(ncol,klev,nb_sw), &
      & tau_lw(ncol,klev,nb_lw)
    TYPE(datetime), POINTER :: d
    d => new_date(date)
    IF (icoupler < 0) THEN
      CALL set_bc_aeropt_kinne(d, 1, jcs, jce, ncol, klev, jb, nb_sw, nb_lw, zf, dz, &
        &                      tau_sw, piz_sw, cg_sw, tau_lw)
    ELSE
      CALL set_bc_aeropt_kinne(d, 1, jcs, jce, ncol, klev, jb, nb_sw, nb_lw, zf, dz, &
        &                      tau_sw, piz_sw, cg_sw, tau_lw, lacc=.FALSE., opt_from_coupler=(icoupler /= 0))
    END IF
    CALL deallocateDatetime(d)
  END SUBROUTINE oracle_kinne_set

  ! ICON's month weights for one date.
  SUBROUTINE oracle_kinne_tiw(date, weight1, weight2, month1_index, month2_index, month1, month2, year1, year2) &
    &                         BIND(C, name='oracle_kinne_tiw')
    INTEGER(c_int), INTENT(IN) :: date(7)
    REAL(c_double), INTENT(OUT) :: weight1, weight2
    INTEGER(c_int), INTENT(OUT) :: month1_index, month2_index, month1, month2
    INTEGER(c_int64_t), INTENT(OUT) :: year1, year2
    TYPE(datetime), POINTER :: d
    TYPE(t_time_interpolation_weights) :: tiw
    d => new_date(date)
    tiw = calculate_time_interpolation_weights(d)
    weight1 = tiw%weight1
    weight2 = tiw%weight2
    month1_index = tiw%month1_index
    month2_index = tiw%month2_index
    month1 = tiw%month1
    month2 = tiw%month2
    year1 = tiw%year1
    year2 = tiw%year2
    CALL deallocateDatetime(d)
  END SUBROUTINE oracle_kinne_tiw

  ! ICON's module state after the read: month range of the tables, climatology levels, spacing and its
  ! reciprocal (mo_bc_aeropt_kinne.f90:134, :351), the year read and the transient flag.
  SUBROUTINE oracle_kinne_state_info(month_beg, month_end, levels, transient, year_read, dz, rdz) &
    &                                BIND(C, name='oracle_kinne_state_info')
    INTEGER(c_int), INTENT(OUT) :: month_beg, month_end, levels, transient
    INTEGER(c_int64_t), INTENT(OUT) :: year_read
    REAL(c_double), INTENT(OUT) :: dz, rdz
    month_beg = imonth_beg
    month_end = imonth_end
    levels = lev_clim
    transient = MERGE(1, 0, is_transient(1))
    year_read = pre_year(1)
    dz = dz_clim
    rdz = rdz_clim
  END SUBROUTINE oracle_kinne_state_info

  ! The tables exactly as the kernel indexes them: (ncol, band or level, nblks, month_beg:month_end).
  SUBROUTINE oracle_kinne_state_tables(ncol, nsw, nlw, nlevc, nblks, nmon, aod_c_s, ssa_c_s, asy_c_s, aod_f_s, &
    &                                  ssa_f_s, asy_f_s, aod_c_f, ssa_c_f, asy_c_f, z_c, z_f) &
    &                                  BIND(C, name='oracle_kinne_state_tables')
    INTEGER(c_int), VALUE :: ncol, nsw, nlw, nlevc, nblks, nmon
    REAL(c_double), INTENT(OUT) :: aod_c_s(ncol,nsw,nblks,nmon), ssa_c_s(ncol,nsw,nblks,nmon), &
      & asy_c_s(ncol,nsw,nblks,nmon), aod_f_s(ncol,nsw,nblks,nmon), ssa_f_s(ncol,nsw,nblks,nmon), &
      & asy_f_s(ncol,nsw,nblks,nmon), aod_c_f(ncol,nlw,nblks,nmon), ssa_c_f(ncol,nlw,nblks,nmon), &
      & asy_c_f(ncol,nlw,nblks,nmon), z_c(ncol,nlevc,nblks,nmon), z_f(ncol,nlevc,nblks,nmon)
    CALL take(aod_c_s, ext_aeropt_kinne(1)%aod_c_s)
    CALL take(ssa_c_s, ext_aeropt_kinne(1)%ssa_c_s)
    CALL take(asy_c_s, ext_aeropt_kinne(1)%asy_c_s)
    CALL take(aod_f_s, ext_aeropt_kinne(1)%aod_f_s)
    CALL take(ssa_f_s, ext_aeropt_kinne(1)%ssa_f_s)
    CALL take(asy_f_s, ext_aeropt_kinne(1)%asy_f_s)
    CALL take(aod_c_f, ext_aeropt_kinne(1)%aod_c_f)
    CALL take(ssa_c_f, ext_aeropt_kinne(1)%ssa_c_f)
    CALL take(asy_c_f, ext_aeropt_kinne(1)%asy_c_f)
    CALL take(z_c, ext_aeropt_kinne(1)%z_km_aer_c_mo)
    CALL take(z_f, ext_aeropt_kinne(1)%z_km_aer_f_mo)
  CONTAINS
    SUBROUTINE take(dst, src)
      REAL(c_double), INTENT(OUT) :: dst(:,:,:,:)
      REAL(wp), INTENT(IN) :: src(:,:,:,:)
      IF (ANY(SHAPE(dst) /= SHAPE(src))) ERROR STOP 'oracle: table shape differs from the requested one'
      dst = src
    END SUBROUTINE take
  END SUBROUTINE oracle_kinne_state_tables
END MODULE oracle_wrapper

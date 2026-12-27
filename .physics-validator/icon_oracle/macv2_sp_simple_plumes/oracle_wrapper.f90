! ICON release-2026.10-public (7de853356c).  Thin BIND(C) entries to the MACv2-SP simple-plume
! routines of mo_bc_aeropt_splumes.f90 (NWP) and mo_bc_aeropt_splumes_opt.f90 (AES).
! Arrays are handed over as they are; no arithmetic of the scheme is repeated here.
! Conventions of every entry: one domain (jg = 1), one block (jb = 1); nproma is the declared
! first dimension, jcs:jce the active columns; a date is (year, day of year, days in year,
! seconds elapsed in the day), see the mtime stub in shims.f90.
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_double, c_char
  USE mo_kind, ONLY: wp, rp
  USE mtime, ONLY: datetime
  USE mo_model_domain, ONLY: p_patch
  USE mo_read_interface, ONLY: shim_put_var, shim_dim_years
  USE mo_bc_aeropt_splumes, ONLY: setup_bc_aeropt_splumes, add_bc_aeropt_splumes, cloud_num_scaling_factor, &
    & nwp_set_time_weight => set_time_weight, sp_plume_profile_550, sp_aop_profile_wavelength, &
    & nwp_nyears => nyears
  USE mo_bc_aeropt_splumes_opt, ONLY: setup_bc_aeropt_splumes_opt, add_bc_aeropt_splumes_opt, &
    & aes_set_time_weight => set_time_weight, sp_aop_profile, precalc_sp_aop_profile, &
    & aes_time_weight => time_weight, aes_time_weight_bg => time_weight_bg
  USE mo_bc_aeropt_splumes_memory, ONLY: bc_spl_field, nplumes, nfeatures, ntimes, nyears
  IMPLICIT NONE
CONTAINS

  ! Bits of wp and rp in this build; the AES size PARAMETERs.
  SUBROUTINE oracle_info(info) BIND(C, name="oracle_info")
    INTEGER(c_int), INTENT(OUT) :: info(6)
    info = [STORAGE_SIZE(1._wp), STORAGE_SIZE(1._rp), nplumes, nfeatures, ntimes, nyears]
  END SUBROUTINE oracle_info

  ! One variable of the in-memory "MACv2.0-SP_v1.nc" (shims.f90).
  SUBROUTINE oracle_put_var(name, nlen, rank, dims, n, values) BIND(C, name="oracle_put_var")
    CHARACTER(KIND=c_char), INTENT(IN) :: name(*)
    INTEGER(c_int), VALUE :: nlen, rank, n
    INTEGER(c_int), INTENT(IN) :: dims(3)
    REAL(c_double), INTENT(IN) :: values(n)
    CHARACTER(LEN=32) :: fname
    INTEGER :: i
    IF (nlen > LEN(fname)) ERROR STOP 'wrapper: variable name too long'
    fname = ''
    DO i = 1, nlen
      fname(i:i) = name(i)
    END DO
    CALL shim_put_var(TRIM(fname), rank, dims, values)
  END SUBROUTINE oracle_put_var

  SUBROUTINE oracle_put_dim_years(n) BIND(C, name="oracle_put_dim_years")
    INTEGER(c_int), VALUE :: n
    shim_dim_years = n
  END SUBROUTINE oracle_put_dim_years

  ! which = 1: NWP setup (ICON calls it lazily from add_bc_aeropt_splumes / cloud_num_scaling_factor);
  ! which = 2: AES setup.
  SUBROUTINE oracle_setup(which) BIND(C, name="oracle_setup")
    INTEGER(c_int), VALUE :: which
    IF (which == 1) CALL setup_bc_aeropt_splumes
    IF (which == 2) CALL setup_bc_aeropt_splumes_opt
  END SUBROUTINE oracle_setup

  ! `years` dimension as the NWP module holds it after its setup.
  FUNCTION oracle_nwp_nyears() BIND(C, name="oracle_nwp_nyears") RESULT(n)
    INTEGER(c_int) :: n
    n = nwp_nyears
  END FUNCTION oracle_nwp_nyears

  FUNCTION new_dt(date) RESULT(dt)
    INTEGER(c_int), INTENT(IN) :: date(4)
    TYPE(datetime), POINTER :: dt
    ALLOCATE (dt)
    dt%date%year = date(1)
    dt%stub_day_of_year = date(2)
    dt%stub_days_in_year = date(3)
    dt%stub_seconds_in_day = date(4)
  END FUNCTION new_dt

  SUBROUTINE set_patch(nproma, lon_rad, lat_rad)
    INTEGER(c_int), INTENT(IN) :: nproma
    REAL(c_double), INTENT(IN) :: lon_rad(nproma), lat_rad(nproma)
    IF (ALLOCATED(p_patch(1)%cells%center)) DEALLOCATE (p_patch(1)%cells%center)
    ALLOCATE (p_patch(1)%cells%center(nproma, 1))
    p_patch(1)%cells%center(:, 1)%lon = lon_rad
    p_patch(1)%cells%center(:, 1)%lat = lat_rad
  END SUBROUTINE set_patch

  ! ---------------------------------------------------------------- NWP kernels (private in ICON)
  SUBROUTINE oracle_nwp_time_weight(date, tw, tw_bg) BIND(C, name="oracle_nwp_time_weight")
    INTEGER(c_int), INTENT(IN) :: date(4)
    REAL(c_double), INTENT(INOUT) :: tw(nfeatures, nplumes), tw_bg(nfeatures, nplumes)
    TYPE(datetime), POINTER :: dt
    dt => new_dt(date)
    CALL nwp_set_time_weight(dt, tw, tw_bg)
    DEALLOCATE (dt)
  END SUBROUTINE oracle_nwp_time_weight

  SUBROUTINE oracle_nwp_plume(nproma, nlev, jcs, jce, tw, tw_bg, z, dz, oro, lon, lat, with_dn, &
      & aod_550, dnovrn) BIND(C, name="oracle_nwp_plume")
    INTEGER(c_int), VALUE :: nproma, nlev, jcs, jce, with_dn
    REAL(c_double), INTENT(IN) :: tw(nfeatures, nplumes), tw_bg(nfeatures, nplumes)
    REAL(c_double), INTENT(IN) :: z(nproma, nlev), dz(nproma, nlev), oro(nproma), lon(nproma), lat(nproma)
    REAL(c_double), INTENT(INOUT) :: aod_550(nproma, nlev, nplumes), dnovrn(nproma)
    IF (with_dn /= 0) THEN
      CALL sp_plume_profile_550(nlev, jcs, jce, nproma, tw, tw_bg, z, dz, oro, lon, lat, aod_550, dnovrn)
    ELSE
      CALL sp_plume_profile_550(nlev, jcs, jce, nproma, tw, tw_bg, z, dz, oro, lon, lat, aod_550)
    END IF
  END SUBROUTINE oracle_nwp_plume

  SUBROUTINE oracle_nwp_wavelength(nproma, nlev, jcs, jce, lambda, aod_550, aod, ssa, asy) &
      & BIND(C, name="oracle_nwp_wavelength")
    INTEGER(c_int), VALUE :: nproma, nlev, jcs, jce
    REAL(c_double), VALUE :: lambda
    REAL(c_double), INTENT(IN) :: aod_550(nproma, nlev, nplumes)
    REAL(c_double), INTENT(INOUT) :: aod(nproma, nlev), ssa(nproma, nlev), asy(nproma, nlev)
    CALL sp_aop_profile_wavelength(nlev, jcs, jce, nproma, lambda, aod_550, aod, ssa, asy)
  END SUBROUTINE oracle_nwp_wavelength

  ! ---------------------------------------------------------------- NWP interfaces (public in ICON)
  SUBROUTINE oracle_nwp_add(nproma, nlev, jcs, jce, nb, date, lon_rad, lat_rad, zf, dz, z_sfc, wv1, wv2, &
      & aod, ssa, asy) BIND(C, name="oracle_nwp_add")
    INTEGER(c_int), VALUE :: nproma, nlev, jcs, jce, nb
    INTEGER(c_int), INTENT(IN) :: date(4)
    REAL(c_double), INTENT(IN) :: lon_rad(nproma), lat_rad(nproma), zf(nproma, nlev), dz(nproma, nlev), z_sfc(nproma)
    REAL(c_double), INTENT(IN) :: wv1(nb), wv2(nb)
    REAL(c_double), INTENT(INOUT) :: aod(nproma, nlev, nb), ssa(nproma, nlev, nb), asy(nproma, nlev, nb)
    REAL(rp) :: w1(nb), w2(nb)
    TYPE(datetime), POINTER :: dt
    CALL set_patch(nproma, lon_rad, lat_rad)
    w1 = wv1   ! kind of ICON's NWP radiation (rp; oracle_info reports its width)
    w2 = wv2
    dt => new_dt(date)
    CALL add_bc_aeropt_splumes(1, jcs, jce, nproma, nlev, 1, nb, dt, zf, dz, z_sfc, w1, w2, aod, ssa, asy)
    DEALLOCATE (dt)
  END SUBROUTINE oracle_nwp_add

  SUBROUTINE oracle_nwp_cloud_num(nproma, nlev, jcs, jce, date_ref, date_local, lon_rad, lat_rad, zf, dz, &
      & z_sfc, fac) BIND(C, name="oracle_nwp_cloud_num")
    INTEGER(c_int), VALUE :: nproma, nlev, jcs, jce
    INTEGER(c_int), INTENT(IN) :: date_ref(4), date_local(4)
    REAL(c_double), INTENT(IN) :: lon_rad(nproma), lat_rad(nproma), zf(nproma, nlev), dz(nproma, nlev), z_sfc(nproma)
    REAL(c_double), INTENT(INOUT) :: fac(nproma)
    TYPE(datetime), POINTER :: dref, dloc
    CALL set_patch(nproma, lon_rad, lat_rad)
    dref => new_dt(date_ref)
    dloc => new_dt(date_local)
    CALL cloud_num_scaling_factor(1, jcs, jce, nproma, nlev, 1, dref, dloc, zf, dz, z_sfc, fac)
    DEALLOCATE (dref, dloc)
  END SUBROUTINE oracle_nwp_cloud_num

  ! ---------------------------------------------------------------- AES kernels (private in ICON)
  SUBROUTINE oracle_aes_time_weight(year_fr, tw, tw_bg) BIND(C, name="oracle_aes_time_weight")
    REAL(c_double), VALUE :: year_fr
    REAL(c_double), INTENT(INOUT) :: tw(nfeatures, nplumes), tw_bg(nfeatures, nplumes)
    aes_time_weight = tw       ! the caller's prefill: a weight ICON does not assign stays recognisable
    aes_time_weight_bg = tw_bg
    CALL aes_set_time_weight(year_fr, opt_use_acc=.FALSE.)
    tw = aes_time_weight
    tw_bg = aes_time_weight_bg
  END SUBROUTINE oracle_aes_time_weight

  SUBROUTINE oracle_aes_precalc(nproma, jcs, jce, lon, lat, f1, f2, f3, f4) BIND(C, name="oracle_aes_precalc")
    INTEGER(c_int), VALUE :: nproma, jcs, jce
    REAL(c_double), INTENT(IN) :: lon(nproma), lat(nproma)
    REAL(c_double), INTENT(INOUT) :: f1(nproma, nplumes), f2(nproma, nplumes), f3(nproma, nplumes), f4(nproma, nplumes)
    CALL precalc_sp_aop_profile(jcs, jce, nproma, lon(1:jce), lat(1:jce), f1, f2, f3, f4, opt_use_acc=.FALSE.)
  END SUBROUTINE oracle_aes_precalc

  SUBROUTINE oracle_aes_profile(nproma, nlev, jcs, jce, lambda, oro, year_fr, f1, f2, f3, f4, z, dz, &
      & dnovrn, aod, ssa, asy) BIND(C, name="oracle_aes_profile")
    INTEGER(c_int), VALUE :: nproma, nlev, jcs, jce
    REAL(c_double), VALUE :: lambda, year_fr
    REAL(c_double), INTENT(IN) :: oro(nproma), z(nproma, nlev), dz(nproma, nlev)
    REAL(c_double), INTENT(IN) :: f1(nproma, nplumes), f2(nproma, nplumes), f3(nproma, nplumes), f4(nproma, nplumes)
    REAL(c_double), INTENT(INOUT) :: dnovrn(nproma), aod(nproma, nlev), ssa(nproma, nlev), asy(nproma, nlev)
    CALL sp_aop_profile(nlev, jcs, jce, nproma, lambda, oro(1:jce), year_fr, f1, f2, f3, f4, z, dz, &
      & dnovrn(1:jce), aod, ssa, asy, opt_use_acc=.FALSE.)
  END SUBROUTINE oracle_aes_profile

  ! ---------------------------------------------------------------- AES interface (public in ICON)
  ! f1..f4 stand for bc_spl_field(1)%aer_sp_f1..f4(:,:,1): the caller passes ICON's initial value
  ! (-99999, mo_bc_aeropt_splumes_memory.f90:151) or the arrays of an earlier call (the cache).
  ! tw, tw_bg: the module's time weights after the call.
  SUBROUTINE oracle_aes_add(nproma, nlev, jcs, jce, nb, date, lon_rad, lat_rad, zf, dz, z_sfc, wv1, wv2, &
      & aod, ssa, asy, with_x, x_cdnc, f1, f2, f3, f4, tw, tw_bg) BIND(C, name="oracle_aes_add")
    INTEGER(c_int), VALUE :: nproma, nlev, jcs, jce, nb, with_x
    INTEGER(c_int), INTENT(IN) :: date(4)
    REAL(c_double), INTENT(IN) :: lon_rad(nproma), lat_rad(nproma), zf(nproma, nlev), dz(nproma, nlev), z_sfc(nproma)
    REAL(c_double), INTENT(IN) :: wv1(nb), wv2(nb)
    REAL(c_double), INTENT(INOUT) :: aod(nproma, nlev, nb), ssa(nproma, nlev, nb), asy(nproma, nlev, nb), x_cdnc(nproma)
    REAL(c_double), INTENT(INOUT) :: f1(nproma, nplumes), f2(nproma, nplumes), f3(nproma, nplumes), f4(nproma, nplumes)
    REAL(c_double), INTENT(INOUT) :: tw(nfeatures, nplumes), tw_bg(nfeatures, nplumes)
    TYPE(datetime), POINTER :: dt
    CALL set_patch(nproma, lon_rad, lat_rad)
    IF (.NOT. ALLOCATED(bc_spl_field)) ALLOCATE (bc_spl_field(1))
    ALLOCATE (bc_spl_field(1)%aer_sp_f1(nproma, nplumes, 1), bc_spl_field(1)%aer_sp_f2(nproma, nplumes, 1), &
      &       bc_spl_field(1)%aer_sp_f3(nproma, nplumes, 1), bc_spl_field(1)%aer_sp_f4(nproma, nplumes, 1))
    bc_spl_field(1)%aer_sp_f1(:, :, 1) = f1
    bc_spl_field(1)%aer_sp_f2(:, :, 1) = f2
    bc_spl_field(1)%aer_sp_f3(:, :, 1) = f3
    bc_spl_field(1)%aer_sp_f4(:, :, 1) = f4
    aes_time_weight = tw       ! the caller's prefill, as in oracle_aes_time_weight
    aes_time_weight_bg = tw_bg
    dt => new_dt(date)
    IF (with_x /= 0) THEN
      CALL add_bc_aeropt_splumes_opt(1, jcs, jce, nproma, nlev, 1, nb, dt, zf, dz, z_sfc, wv1, wv2, aod, ssa, asy, &
        & x_cdnc)
    ELSE   ! as ICON's caller: no x_cdnc, opt_use_acc given (mo_rte_rrtmgp_interface.f90:320-325)
      CALL add_bc_aeropt_splumes_opt(1, jcs, jce, nproma, nlev, 1, nb, dt, zf, dz, z_sfc, wv1, wv2, aod, ssa, asy, &
        & opt_use_acc=.FALSE.)
    END IF
    DEALLOCATE (dt)
    f1 = bc_spl_field(1)%aer_sp_f1(:, :, 1)
    f2 = bc_spl_field(1)%aer_sp_f2(:, :, 1)
    f3 = bc_spl_field(1)%aer_sp_f3(:, :, 1)
    f4 = bc_spl_field(1)%aer_sp_f4(:, :, 1)
    DEALLOCATE (bc_spl_field(1)%aer_sp_f1, bc_spl_field(1)%aer_sp_f2, bc_spl_field(1)%aer_sp_f3, &
      &         bc_spl_field(1)%aer_sp_f4)
    tw = aes_time_weight
    tw_bg = aes_time_weight_bg
  END SUBROUTINE oracle_aes_add

END MODULE oracle_wrapper

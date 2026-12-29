! Thin BIND(C) entries for the compiled ICON oracle of mo_stoch_pattern_generator.f90 and mo_math_legendre.f90
! (RULES.md).  NO ARITHMETIC of the scheme is typed here: the entries copy the fixture settings into ICON's
! configuration variables, call ICON's routines and copy ICON's module state out.  Entries that need a PRIVATE
! name of ICON's module are compiled only with -DORACLE_STATE (the module is then compiled with -DPRIVATE=PUBLIC);
! the control build "plain" has neither and uses ICON's public routines only (vote D2).
MODULE oracle_wrapper
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_int64_t, c_double, c_float
  USE mo_kind,                    ONLY: wp, sp
  USE mo_math_constants,          ONLY: pi, rpi_2, pi_2
  USE mo_physical_constants,      ONLY: earth_radius
  USE mtime,                      ONLY: datetime
  USE mo_exception,               ONLY: n_messages, last_seed
  USE mo_gribout_config,          ONLY: gribout_config
  USE mo_run_config,              ONLY: msg_level
  USE mo_grid_config,             ONLY: l_limited_area
  USE mo_model_domain,            ONLY: t_patch
  USE mo_math_legendre,           ONLY: PlmON, PlmIndex
  USE mo_stoch_pattern_generator, ONLY: stochastic_pattern_init, stochastic_pattern_step, &
    &                                   stochastic_pattern_generator, stochastic_pattern_boundaries
#ifdef ORACLE_STATE
  USE mo_stoch_pattern_generator, ONLY: rcoeff, sigma, gcoeff, nstart, nend, nlen, tau_spg, nstep, nspg, nscales, &
    &                                   ntime, nmaxwave, smax, lfourier, lat_min, lat_max, lon_min, lon_max,       &
    &                                   lat_ctr, lon_ctr, lat_len, lon_len, random_initialize, random_normal_bm,  &
    &                                   get_complex_random_normals, itype_random_normals, itype_legendre_polys
#endif
  IMPLICIT NONE
  PUBLIC
CONTAINS

  INTEGER(c_int) FUNCTION oracle_kinds_ok() BIND(C, name='oracle_kinds_ok')
    oracle_kinds_ok = MERGE(1, 0, wp == c_double .AND. sp == c_float)
  END FUNCTION oracle_kinds_ok

  INTEGER(c_int) FUNCTION oracle_messages() BIND(C, name='oracle_messages')
    oracle_messages = n_messages
  END FUNCTION oracle_messages

  INTEGER(c_int) FUNCTION oracle_last_seed() BIND(C, name='oracle_last_seed')   ! as printed by ICON's init
    oracle_last_seed = last_seed
  END FUNCTION oracle_last_seed

  ! ICON's own constants, read back so that the port uses the compiled values.
  SUBROUTINE oracle_constants(c) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(OUT) :: c(4)
    c(1) = pi
    c(2) = rpi_2
    c(3) = pi_2
    c(4) = earth_radius
  END SUBROUTINE oracle_constants

  SUBROUTINE oracle_config(k_limited_area, k_msg_level, k_member) BIND(C, name='oracle_config')
    INTEGER(c_int), VALUE :: k_limited_area, k_msg_level, k_member
    l_limited_area = k_limited_area /= 0
    msg_level = k_msg_level
    gribout_config(1)%perturbationNumber = k_member
  END SUBROUTINE oracle_config

  ! ICON's own min/max search over a patch of ncorner cells (vote D5).
  SUBROUTINE oracle_box(ncorner, lat, lon) BIND(C, name='oracle_box')
    INTEGER(c_int), VALUE :: ncorner
    REAL(c_double), INTENT(IN) :: lat(ncorner), lon(ncorner)
    TYPE(t_patch) :: patch
    ALLOCATE (patch%cells%center(ncorner, 1))
    patch%cells%center(:, 1)%lat = lat
    patch%cells%center(:, 1)%lon = lon
    CALL stochastic_pattern_boundaries(patch)
  END SUBROUTINE oracle_box

  SUBROUTINE oracle_init(p_dtime, k_pspg, nsc, plength, ptime, pvar, pmodes, k_plam, k_date) BIND(C, name='oracle_init')
    REAL(c_double), VALUE :: p_dtime
    INTEGER(c_int), VALUE :: k_pspg, nsc, k_plam
    REAL(c_double), INTENT(IN) :: plength(nsc), ptime(nsc), pvar(nsc)
    INTEGER(c_int), INTENT(IN) :: pmodes(nsc), k_date(5)                 ! year, month, day, hour, minute
    TYPE(datetime) :: now
    now%date%year = INT(k_date(1), c_int64_t)
    now%date%month = k_date(2)
    now%date%day = k_date(3)
    now%time%hour = k_date(4)
    now%time%minute = k_date(5)
    CALL stochastic_pattern_init(dtime=p_dtime, mtime_current=now, pspg=k_pspg, plam=k_plam /= 0, plength=plength, &
      &                          ptime=ptime, pvar=pvar, pasl=.FALSE., pmodes=pmodes)
  END SUBROUTINE oracle_init

  SUBROUTINE oracle_step(p_dtime) BIND(C, name='oracle_step')
    REAL(c_double), VALUE :: p_dtime
    CALL stochastic_pattern_step(dtime=p_dtime)
  END SUBROUTINE oracle_step

  SUBROUTINE oracle_synthesis(nproma, istart, iend, npat, spg, clat, clon) BIND(C, name='oracle_synthesis')
    INTEGER(c_int), VALUE :: nproma, istart, iend, npat
    REAL(c_double), INTENT(INOUT) :: spg(nproma, npat)
    REAL(c_double), INTENT(IN) :: clat(nproma), clon(nproma)
    CALL stochastic_pattern_generator(nproma=nproma, istart=istart, iend=iend, spg=spg, clat=clat, clon=clon)
  END SUBROUTINE oracle_synthesis

  ! State of the compiler's random generator, and plain draws from it (vote D4).
  INTEGER(c_int) FUNCTION oracle_seed_size() BIND(C, name='oracle_seed_size')
    INTEGER :: k
    CALL random_seed(size=k)
    oracle_seed_size = k
  END FUNCTION oracle_seed_size

  SUBROUTINE oracle_seed_get(k, seed) BIND(C, name='oracle_seed_get')
    INTEGER(c_int), VALUE :: k
    INTEGER(c_int), INTENT(OUT) :: seed(k)
    CALL random_seed(get=seed)
  END SUBROUTINE oracle_seed_get

  SUBROUTINE oracle_seed_put(k, seed) BIND(C, name='oracle_seed_put')
    INTEGER(c_int), VALUE :: k
    INTEGER(c_int), INTENT(IN) :: seed(k)
    CALL random_seed(put=seed)
  END SUBROUTINE oracle_seed_put

  SUBROUTINE oracle_draw(n, u) BIND(C, name='oracle_draw')
    INTEGER(c_int), VALUE :: n
    REAL(c_float), INTENT(OUT) :: u(n)
    CALL random_number(u)
  END SUBROUTINE oracle_draw

  SUBROUTINE oracle_plmon(np, lmax, z, csphase, cnorm, p, ierr) BIND(C, name='oracle_plmon')
    INTEGER(c_int), VALUE :: np, lmax, csphase, cnorm
    REAL(c_double), VALUE :: z
    REAL(c_double), INTENT(INOUT) :: p(np)
    INTEGER(c_int), INTENT(OUT) :: ierr
    CALL PlmON(p, lmax, z, csphase, cnorm, ierr)
  END SUBROUTINE oracle_plmon

  INTEGER(c_int) FUNCTION oracle_plmindex(l, m) BIND(C, name='oracle_plmindex')
    INTEGER(c_int), VALUE :: l, m
    oracle_plmindex = PlmIndex(l, m)
  END FUNCTION oracle_plmindex

#ifdef ORACLE_STATE
  ! ntime is never initialised in ICON; the fixtures pin it to 0 (and record what the fresh library held).
  INTEGER(c_int) FUNCTION oracle_pin_ntime() BIND(C, name='oracle_pin_ntime')
    oracle_pin_ntime = ntime
    ntime = 0
  END FUNCTION oracle_pin_ntime

  SUBROUTINE oracle_reseed(k, iseed) BIND(C, name='oracle_reseed')
    INTEGER(c_int), VALUE :: k, iseed
    CALL random_initialize(k, iseed)
  END SUBROUTINE oracle_reseed

  SUBROUTINE oracle_scalars(i, box) BIND(C, name='oracle_scalars')
    INTEGER(c_int), INTENT(OUT) :: i(9)
    REAL(c_double), INTENT(OUT) :: box(8)
    i(1) = ntime
    i(2) = nstep
    i(3) = nspg
    i(4) = nscales
    i(5) = MERGE(1, 0, lfourier)
    i(6) = nmaxwave
    i(7) = smax
    i(8) = itype_random_normals
    i(9) = itype_legendre_polys
    box = (/ lat_min, lat_max, lon_min, lon_max, lat_ctr, lon_ctr, lat_len, lon_len /)
  END SUBROUTINE oracle_scalars

  SUBROUTINE oracle_bands(ns, i_nstart, i_nend, i_nlen, p_tau) BIND(C, name='oracle_bands')
    INTEGER(c_int), VALUE :: ns
    INTEGER(c_int), INTENT(OUT) :: i_nstart(ns), i_nend(ns), i_nlen(ns)
    REAL(c_float), INTENT(OUT) :: p_tau(ns)
    i_nstart = nstart(1:ns)
    i_nend = nend(1:ns)
    i_nlen = nlen(1:ns)
    p_tau = tau_spg(1:ns)
  END SUBROUTINE oracle_bands

  SUBROUTINE oracle_shapes(i) BIND(C, name='oracle_shapes')   ! lower and upper bounds of the three allocatable arrays
    INTEGER(c_int), INTENT(OUT) :: i(16)
    i = 0
    i(1:3) = LBOUND(rcoeff)
    i(4:6) = UBOUND(rcoeff)
    IF (ALLOCATED(sigma)) THEN
      i(7:8) = LBOUND(sigma)
      i(9:10) = UBOUND(sigma)
    END IF
    IF (ALLOCATED(gcoeff)) THEN
      i(11:13) = LBOUND(gcoeff)
      i(14:16) = UBOUND(gcoeff)
    END IF
  END SUBROUTINE oracle_shapes

  SUBROUTINE oracle_get_rcoeff(n1, n2, n3, re, im) BIND(C, name='oracle_get_rcoeff')
    INTEGER(c_int), VALUE :: n1, n2, n3
    REAL(c_float), INTENT(OUT) :: re(n1, n2, n3), im(n1, n2, n3)
    re = rcoeff%re
    im = rcoeff%im
  END SUBROUTINE oracle_get_rcoeff

  SUBROUTINE oracle_get_sigma(n1, n2, s) BIND(C, name='oracle_get_sigma')
    INTEGER(c_int), VALUE :: n1, n2
    REAL(c_float), INTENT(OUT) :: s(n1, n2)
    s = sigma
  END SUBROUTINE oracle_get_sigma

  SUBROUTINE oracle_get_gcoeff(n1, n2, n3, g) BIND(C, name='oracle_get_gcoeff')
    INTEGER(c_int), VALUE :: n1, n2, n3
    REAL(c_float), INTENT(OUT) :: g(n1, n2, n3)
    g = gcoeff
  END SUBROUTINE oracle_get_gcoeff

  SUBROUTINE oracle_box_muller(n, rnd) BIND(C, name='oracle_box_muller')   ! uniforms in, normals out
    INTEGER(c_int), VALUE :: n
    REAL(c_float), INTENT(INOUT) :: rnd(n)
    CALL random_normal_bm(rnd)
  END SUBROUTINE oracle_box_muller

  SUBROUTINE oracle_complex_normals(n, re, im) BIND(C, name='oracle_complex_normals')   ! draws 2n uniforms
    INTEGER(c_int), VALUE :: n
    REAL(c_float), INTENT(OUT) :: re(n), im(n)
    COMPLEX(sp) :: crnd(n)
    CALL get_complex_random_normals(n, crnd)
    re = crnd%re
    im = crnd%im
  END SUBROUTINE oracle_complex_normals
#endif
END MODULE oracle_wrapper

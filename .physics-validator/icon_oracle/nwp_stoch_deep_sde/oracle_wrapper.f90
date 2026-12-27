! Thin BIND(C) entries around ICON's UNCHANGED mo_stoch_deep.f90, cloud_random_numbers.f90 and mo_random_util.f90
! (RULES.md).  Scalars by value, arrays are column-major buffers of the caller.  No arithmetic is done here.
! With -DREPLAY the module cloud_random_numbers is replay_rng.f90, which hands out the caller's uniforms.
MODULE oracle_wrapper
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind,              ONLY: wp
  USE mo_nwp_parameters,    ONLY: t_phy_params
  USE mo_cuparameters,      ONLY: sucumf, deep_mean_mf, deep_mean_tau
  USE mo_random_util,       ONLY: poisson_distr
  USE mo_stoch_deep,        ONLY: deep_stoch_sde
#ifdef REPLAY
  USE cloud_random_numbers, ONLY: replay_u
#else
  USE cloud_random_numbers, ONLY: rng_type, IRngMinstdVector, NMaxStreams0, IMinstdA0, IMinstdA, IMinstdM, IMinstdScale
#endif
  IMPLICIT NONE
  TYPE(t_phy_params), SAVE :: phy
CONTAINS

  ! ICON's own setup of the two constants (mo_cuparameters.f90:1499-1500), called as mo_nwp_phy_init does with
  ! lstoch_deep = .TRUE.; rsltn, klev and pmean only reach parameters this scheme does not read.
  SUBROUTINE oracle_init(rsltn, klev, pmean, c) BIND(C, name='oracle_init')
    REAL(c_double), VALUE :: rsltn
    INTEGER(c_int), VALUE :: klev
    REAL(c_double), INTENT(in) :: pmean(klev)
    REAL(c_double), INTENT(out) :: c(2)
    IF (wp /= c_double) ERROR STOP 'wp is not a C double'
    CALL sucumf(rsltn, klev, phy, .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., &
      & .FALSE., .FALSE., .FALSE., .TRUE., .FALSE., .FALSE., 1, pmean)
    c(1) = deep_mean_mf
    c(2) = deep_mean_tau
  END SUBROUTINE oracle_init

  SUBROUTINE oracle_set_params(mean_mf, mean_tau) BIND(C, name='oracle_set_params')
    REAL(c_double), VALUE :: mean_mf, mean_tau
    deep_mean_mf = mean_mf
    deep_mean_tau = mean_tau
  END SUBROUTINE oracle_set_params

  ! x3d(:, 1:9, 3) holds ICON's extra diagnostics when lx3d = 1; lx3d = 0 is the call of mo_cumaster.f90:1471.
  ! u is read by the replay build only.
  SUBROUTINE oracle_deep(klon, kidia, kfdia, lx3d, nu, ptsphy, mfb, ktype, lseed, cell_area, u, &
    & pclnum, pclmf, mfp, clnum, x3d) BIND(C, name='oracle_deep')
    INTEGER(c_int), VALUE :: klon, kidia, kfdia, lx3d, nu
    REAL(c_double), VALUE :: ptsphy
    REAL(c_double), INTENT(in) :: mfb(klon), cell_area(klon)
    REAL(c_double), INTENT(in), TARGET :: u(klon, nu)
    INTEGER(c_int), INTENT(in) :: ktype(klon), lseed(klon)
    REAL(c_double), INTENT(inout) :: pclnum(klon), pclmf(klon), mfp(klon), clnum(klon), x3d(klon, 9, 3)
    INTEGER(c_int) :: seed(klon), i
    seed(:) = lseed(:)
#ifdef REPLAY
    replay_u => u
    DO i = 1, klon
      seed(i) = i
    END DO
#endif
    IF (lx3d == 1) THEN
      CALL deep_stoch_sde(i_startidx=kidia, i_endidx=kfdia, klon=klon, ptsphy=ptsphy, mfb=mfb, mfp=mfp, ktype=ktype, &
        & clnum=clnum, lseed=seed, luse3d=.TRUE., cell_area=cell_area, pclnum_d=pclnum, pclmf_d=pclmf, extra_3d=x3d)
    ELSE
      CALL deep_stoch_sde(i_startidx=kidia, i_endidx=kfdia, klon=klon, ptsphy=ptsphy, mfb=mfb, mfp=mfp, ktype=ktype, &
        & clnum=clnum, lseed=seed, luse3d=.FALSE., cell_area=cell_area, pclnum_d=pclnum, pclmf_d=pclmf)
    END IF
  END SUBROUTINE oracle_deep

  SUBROUTINE oracle_poisson_array(n, nu, mu, u, ival) BIND(C, name='oracle_poisson_array')
    INTEGER(c_int), VALUE :: n, nu
    REAL(c_double), INTENT(in) :: mu(n), u(nu, n)
    INTEGER(c_int), INTENT(inout) :: ival(nu, n)
    INTEGER :: j
    DO j = 1, n
      CALL poisson_distr(mu(j), u(:, j), ival(:, j))
    END DO
  END SUBROUTINE oracle_poisson_array

  SUBROUTINE oracle_poisson_scalar(n, mu, u, ival) BIND(C, name='oracle_poisson_scalar')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(in) :: mu(n), u(n)
    INTEGER(c_int), INTENT(inout) :: ival(n)
    INTEGER :: j
    DO j = 1, n
      CALL poisson_distr(mu(j), u(j), ival(j))
    END DO
  END SUBROUTINE oracle_poisson_scalar

#ifndef REPLAY
  SUBROUTINE oracle_rng_constants(n, c) BIND(C, name='oracle_rng_constants')
    INTEGER(c_int), INTENT(out) :: n(3)
    REAL(c_double), INTENT(out) :: c(2)
    n(1) = NMaxStreams0
    n(2) = IMinstdA0
    n(3) = IMinstdA
    c(1) = IMinstdM
    c(2) = IMinstdScale
  END SUBROUTINE oracle_rng_constants

  ! mode 1: n2 successive uniform_distribution_1d calls; 2: one _2d call; 3: one _2d_masked call.
  ! defaults = 1: initialize without iseed and nmaxstreams.  istate is preset by the caller (state0), returned after
  ! initialize (state0) and after the last call (state1).
  SUBROUTINE oracle_rng(mode, defaults, iseed, nmaxstreams, n1, n2, mask, state0, state1, u) BIND(C, name='oracle_rng')
    INTEGER(c_int), VALUE :: mode, defaults, iseed, nmaxstreams, n1, n2
    INTEGER(c_int), INTENT(in) :: mask(n2)
    REAL(c_double), INTENT(inout) :: state0(NMaxStreams0), state1(NMaxStreams0), u(n1, n2)
    TYPE(rng_type) :: rng
    INTEGER :: j
    rng%istate(:) = state0(:)
    IF (defaults == 1) THEN
      CALL rng%initialize(IRngMinstdVector)
    ELSE
      CALL rng%initialize(IRngMinstdVector, iseed=iseed, nmaxstreams=nmaxstreams)
    END IF
    state0(:) = rng%istate(:)
    SELECT CASE (mode)
    CASE (1)
      DO j = 1, n2
        CALL rng%uniform_distribution(u(:, j))
      END DO
    CASE (2)
      CALL rng%uniform_distribution(u)
    CASE (3)
      CALL rng%uniform_distribution(u, mask == 1)
    CASE DEFAULT
      ERROR STOP 'oracle_rng: mode'
    END SELECT
    state1(:) = rng%istate(:)
  END SUBROUTINE oracle_rng
#endif
END MODULE oracle_wrapper

! Thin BIND(C) entries around ICON's UNCHANGED mo_stoch_sde.f90, cloud_random_numbers.f90 and mo_random_util.f90
! (RULES.md).  Scalars by value, arrays are column-major buffers of the caller.  No arithmetic is done here.
! With -DREPLAY the module cloud_random_numbers is replay_rng.f90, which hands out the caller's uniforms.
MODULE oracle_wrapper
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind,               ONLY: wp
  USE mo_physical_constants, ONLY: alv, cpd
  USE mo_nwp_parameters,     ONLY: t_phy_params
  USE mo_cuparameters,       ONLY: sucumf, k_wei, kinv, alpha_mf, beta_mf, m0, C1, active_fraction, mavg1
  USE mo_random_util,        ONLY: poisson_distr
  USE mo_stoch_sde,          ONLY: shallow_stoch_sde
#ifdef REPLAY
  USE cloud_random_numbers,  ONLY: replay_u
#else
  USE cloud_random_numbers,  ONLY: rng_type, IRngMinstdVector, NMaxStreams0
#endif
  IMPLICIT NONE
  TYPE(t_phy_params), SAVE :: phy
CONTAINS

  ! ICON's own setup of the eight parameters (mo_cuparameters.f90:1482-1490), called as mo_nwp_phy_init does with
  ! lstoch_sde = .TRUE.; rsltn, klev and pmean only reach parameters this scheme does not read.
  SUBROUTINE oracle_init(rsltn, klev, pmean, p, c) BIND(C, name='oracle_init')
    REAL(c_double), VALUE :: rsltn
    INTEGER(c_int), VALUE :: klev
    REAL(c_double), INTENT(in) :: pmean(klev)
    REAL(c_double), INTENT(out) :: p(8), c(2)
    IF (wp /= c_double) ERROR STOP 'wp is not a C double'
    CALL sucumf(rsltn, klev, phy, .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., &
      & .FALSE., .FALSE., .TRUE., .FALSE., .FALSE., .FALSE., 1, pmean)
    p(:) = [k_wei, kinv, alpha_mf, beta_mf, m0, C1, active_fraction, mavg1]
    c(:) = [alv, cpd]
  END SUBROUTINE oracle_init

  SUBROUTINE oracle_set_params(p) BIND(C, name='oracle_set_params')
    REAL(c_double), INTENT(in) :: p(8)
    k_wei = p(1)
    kinv = p(2)
    alpha_mf = p(3)
    beta_mf = p(4)
    m0 = p(5)
    C1 = p(6)
    active_fraction = p(7)
    mavg1 = p(8)
  END SUBROUTINE oracle_set_params

  ! x3d(:, 1:20, 2) holds ICON's extra diagnostics when lx3d = 1; lx3d = 0 is the call of mo_cumaster.f90:1420.
  ! u is read by the replay build only.
  SUBROUTINE oracle_shallow(klon, klev, kidia, kfdia, lx3d, lspinup, lgrayzone, nu, ptsphy, pgeoh, mbas_con, mfb, shfl, lhfl, &
    & temp_s, dh, ktype, lseed, cell_area, u, pclnum_a, pclmf_a, pclnum_p, pclmf_p, mfp, clnum, x3d) BIND(C, name='oracle_shallow')
    INTEGER(c_int), VALUE :: klon, klev, kidia, kfdia, lx3d, lspinup, lgrayzone, nu
    REAL(c_double), VALUE :: ptsphy
    REAL(c_double), INTENT(in) :: pgeoh(klon, klev+1), mfb(klon), shfl(klon), lhfl(klon), temp_s(klon), dh(klon), cell_area(klon)
    REAL(c_double), INTENT(in), TARGET :: u(klon, nu)
    INTEGER(c_int), INTENT(in) :: mbas_con(klon), ktype(klon), lseed(klon)
    REAL(c_double), INTENT(inout) :: pclnum_a(klon), pclmf_a(klon), pclnum_p(klon), pclmf_p(klon), mfp(klon), clnum(klon)
    REAL(c_double), INTENT(inout) :: x3d(klon, 20, 3)
    INTEGER(c_int) :: seed(klon), i
    seed(:) = lseed(:)
#ifdef REPLAY
    replay_u => u
    DO i = 1, klon
      seed(i) = i
    END DO
#endif
    IF (lx3d == 1) THEN
      CALL shallow_stoch_sde(i_startidx=kidia, i_endidx=kfdia, klon=klon, klev=klev, ptsphy=ptsphy, pgeoh=pgeoh, &
        & mbas_con=mbas_con, mfb=mfb, shfl=shfl, lhfl=lhfl, temp_s=temp_s, mfp=mfp, dh=dh, ktype=ktype, clnum=clnum, &
        & lseed=seed, luse3d=.TRUE., cell_area=cell_area, pclnum_a=pclnum_a, pclmf_a=pclmf_a, pclnum_p=pclnum_p, &
        & pclmf_p=pclmf_p, lspinup=lspinup == 1, lgrayzone=lgrayzone == 1, extra_3d=x3d)
    ELSE
      CALL shallow_stoch_sde(i_startidx=kidia, i_endidx=kfdia, klon=klon, klev=klev, ptsphy=ptsphy, pgeoh=pgeoh, &
        & mbas_con=mbas_con, mfb=mfb, shfl=shfl, lhfl=lhfl, temp_s=temp_s, mfp=mfp, dh=dh, ktype=ktype, clnum=clnum, &
        & lseed=seed, luse3d=.FALSE., cell_area=cell_area, pclnum_a=pclnum_a, pclmf_a=pclmf_a, pclnum_p=pclnum_p, &
        & pclmf_p=pclmf_p, lspinup=lspinup == 1, lgrayzone=lgrayzone == 1)
    END IF
  END SUBROUTINE oracle_shallow

  ! The counts ICON draws for the means mu and uniforms u (the scheme's own calls use the same scalar routine).
  SUBROUTINE oracle_poisson(n, mu, u, ival) BIND(C, name='oracle_poisson')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(in) :: mu(n), u(n)
    INTEGER(c_int), INTENT(inout) :: ival(n)
    INTEGER :: j
    DO j = 1, n
      CALL poisson_distr(mu(j), u(j), ival(j))
    END DO
  END SUBROUTINE oracle_poisson

  ! gfortran's GAMMA (glibc tgamma), for the port's constants.
  SUBROUTINE oracle_gamma(n, x, g) BIND(C, name='oracle_gamma')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(in) :: x(n)
    REAL(c_double), INTENT(out) :: g(n)
    INTEGER :: j
    DO j = 1, n
      g(j) = GAMMA(x(j))
    END DO
  END SUBROUTINE oracle_gamma

#ifndef REPLAY
  ! The first nu uniforms of a seed: initialize and one uniform_distribution call, as mo_stoch_sde.f90:301-304 does.
  SUBROUTINE oracle_stream(iseed, nu, u, nmax) BIND(C, name='oracle_stream')
    INTEGER(c_int), VALUE :: iseed, nu
    REAL(c_double), INTENT(inout) :: u(nu)
    INTEGER(c_int), INTENT(out) :: nmax(1)
    TYPE(rng_type) :: rng
    nmax(1) = NMaxStreams0
    CALL rng%initialize(IRngMinstdVector, iseed=iseed, nmaxstreams=nu)
    CALL rng%uniform_distribution(u)
  END SUBROUTINE oracle_stream
#endif
END MODULE oracle_wrapper

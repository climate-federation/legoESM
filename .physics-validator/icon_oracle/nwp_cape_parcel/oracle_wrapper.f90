! BIND(C) entry points for the compiled ICON CAPE/CIN parcel oracle (via ctypes).
!
! Arrays are explicit-shape column-major buffers owned by the caller: full levels (np, nlev), half levels
! (np, nlev+1), per-column fields (np); level 1 = model top; the columns is..ie are computed.  Every entry
! forwards to ICON's own routine (cape_parcel_x: verbatim spans of mo_opt_nwp_diagnostics.f90, extract.py)
! with the arguments of ICON's callers (mo_nwp_diagnosis.f90:1711-1720, 1866-1941).  The wrapper contains no
! arithmetic.  Outputs are INTENT(INOUT) here so that the caller's pre-fill shows every slot ICON leaves
! unwritten.  With -DTRACE the module is the traced copy (extract.py) and oracle_trace_* return its arrays.
MODULE icon_cape_parcel_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_physical_constants, ONLY: o_m_rdv, rdv, vtmpc1, grav, tmelt, alvdcp, rd_o_cpd
  USE mo_lookup_tables_constants, ONLY: c1es, c3les, c4les
  USE cape_parcel_x
  IMPLICIT NONE
  PRIVATE

CONTAINS

  ! Selects ICON's saturation pressure coefficients (namelist itype_satpres_coeffs, 1 = DWD default, 2 = IFS)
  ! through ICON's own init_satpres_coeffs.  0 on success, -1 if wp /= c_double.
  INTEGER(c_int) FUNCTION oracle_init(itype_satpres) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: itype_satpres
    oracle_init = init_satpres_coeffs(itype_satpres)
    IF (wp /= c_double) oracle_init = -1
  END FUNCTION oracle_init

  ! ICON's constants, for the manifest and for the tie construction of the fixture generator.
  SUBROUTINE oracle_constants(c) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(OUT) :: c(10)
    c = (/ grav, rd_o_cpd, rdv, o_m_rdv, vtmpc1, alvdcp, tmelt, c1es, c3les, c4les /)
  END SUBROUTINE oracle_constants

  SUBROUTINE oracle_functions(n, t, e, p, q, esat, qvs, thetae, tdew) BIND(C, name='oracle_functions')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n), e(n), p(n), q(n)
    REAL(c_double), INTENT(INOUT) :: esat(n), qvs(n), thetae(n), tdew(n)
    esat = esat_water(t)
    qvs = fqvs(e, p)
    thetae = fthetae(t, p, q)
    tdew = dewpoint_water(q, p)
  END SUBROUTINE oracle_functions

  SUBROUTINE oracle_snowlmt(np, nlev, is, ie, wbl, temp, pres, qv, hhl, hhlr, snowlmt) BIND(C, name='oracle_snowlmt')
    INTEGER(c_int), VALUE :: np, nlev, is, ie
    REAL(c_double), VALUE :: wbl
    REAL(c_double), INTENT(IN) :: temp(np,nlev), pres(np,nlev), qv(np,nlev), hhl(np,nlev+1), hhlr(nlev+1)
    REAL(c_double), INTENT(INOUT) :: snowlmt(np)
    CALL calsnowlmt(snowlmt, temp, pres, qv, hhl, hhlr, is, ie, wbl, lacc=.FALSE.)
  END SUBROUTINE oracle_snowlmt

  ! the caller's form with all optional outputs (mo_nwp_diagnosis.f90:1866-1877)
  SUBROUTINE oracle_cape_cin(np, nlev, is, ie, kmoist, te, qve, prs, hhl, cape_ml, cin_ml, cape_3km, lcl_ml, lfc_ml) &
       BIND(C, name='oracle_cape_cin')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kmoist
    REAL(c_double), INTENT(IN) :: te(np,nlev), qve(np,nlev), prs(np,nlev), hhl(np,nlev+1)
    REAL(c_double), INTENT(INOUT) :: cape_ml(np), cin_ml(np), cape_3km(np), lcl_ml(np), lfc_ml(np)
    CALL cal_cape_cin(is, ie, kmoist, te, qve, prs, hhl, cape_ml, cin_ml, cape_3km, lcl_ml, lfc_ml, lacc=.FALSE.)
  END SUBROUTINE oracle_cape_cin

  ! the callers' form without them (mo_nwp_diagnosis.f90:1879-1887, mo_turbulent_diagnostic.f90:306-313)
  SUBROUTINE oracle_cape_cin_short(np, nlev, is, ie, kmoist, te, qve, prs, hhl, cape_ml, cin_ml) &
       BIND(C, name='oracle_cape_cin_short')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kmoist
    REAL(c_double), INTENT(IN) :: te(np,nlev), qve(np,nlev), prs(np,nlev), hhl(np,nlev+1)
    REAL(c_double), INTENT(INOUT) :: cape_ml(np), cin_ml(np)
    CALL cal_cape_cin(is, ie, kmoist, te, qve, prs, hhl, cape_ml, cin_ml)
  END SUBROUTINE oracle_cape_cin_short

  SUBROUTINE oracle_cape_cin_mu(np, nlev, is, ie, kmoist, z_limit, te, qve, prs, hhl, cape_mu, cin_mu) &
       BIND(C, name='oracle_cape_cin_mu')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kmoist
    REAL(c_double), VALUE :: z_limit
    REAL(c_double), INTENT(IN) :: te(np,nlev), qve(np,nlev), prs(np,nlev), hhl(np,nlev+1)
    REAL(c_double), INTENT(INOUT) :: cape_mu(np), cin_mu(np)
    CALL cal_cape_cin_mu(is, ie, kmoist, z_limit, te, qve, prs, hhl, cape_mu, cin_mu, lacc=.FALSE.)
  END SUBROUTINE oracle_cape_cin_mu

  SUBROUTINE oracle_cape_cin_mu_cosmo(np, nlev, is, ie, kmoist, te, qve, prs, hhl, cape_mu, cin_mu) &
       BIND(C, name='oracle_cape_cin_mu_cosmo')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kmoist
    REAL(c_double), INTENT(IN) :: te(np,nlev), qve(np,nlev), prs(np,nlev), hhl(np,nlev+1)
    REAL(c_double), INTENT(INOUT) :: cape_mu(np), cin_mu(np)
    CALL cal_cape_cin_mu_COSMO(is, ie, kmoist, te, qve, prs, hhl, cape_mu, cin_mu, lacc=.FALSE.)
  END SUBROUTINE oracle_cape_cin_mu_cosmo

  SUBROUTINE oracle_si_sli_swiss(np, nlev, is, ie, kmoist, te, qve, prs, hhl, u, v, si, sli, swiss12, swiss00) &
       BIND(C, name='oracle_si_sli_swiss')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kmoist
    REAL(c_double), INTENT(IN) :: te(np,nlev), qve(np,nlev), prs(np,nlev), hhl(np,nlev+1), u(np,nlev), v(np,nlev)
    REAL(c_double), INTENT(INOUT) :: si(np), sli(np), swiss12(np), swiss00(np)
    CALL cal_si_sli_swiss(is, ie, kmoist, te, qve, prs, hhl, u, v, si, sli, swiss12, swiss00, lacc=.FALSE.)
  END SUBROUTINE oracle_si_sli_swiss

  SUBROUTINE oracle_cloudtop(np, nlev, is, ie, kmoist, clc, h, cloudtop) BIND(C, name='oracle_cloudtop')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kmoist
    REAL(c_double), INTENT(IN) :: clc(np,nlev), h(np,nlev)
    REAL(c_double), INTENT(INOUT) :: cloudtop(np)
    CALL cal_cloudtop(is, ie, kmoist, clc, h, cloudtop, lacc=.FALSE.)
  END SUBROUTINE oracle_cloudtop

  ! ascent itself with a free start level, temperature and humidity and every optional output; asi is written by
  ! ICON only where the column crosses 500 hPa (its caller presets the missing value)
  SUBROUTINE oracle_ascent(np, nlev, is, ie, kmoist, te, qve, prs, hhl, kstart, qvp_start, te_start, acape, acape3km, &
       acin, alcl, alfc, asi) BIND(C, name='oracle_ascent')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kmoist
    REAL(c_double), INTENT(IN) :: te(np,nlev), qve(np,nlev), prs(np,nlev), hhl(np,nlev+1), qvp_start(np), te_start(np)
    INTEGER(c_int), INTENT(IN) :: kstart(np)
    REAL(c_double), INTENT(INOUT) :: acape(np), acape3km(np), acin(np), asi(np)
    INTEGER(c_int), INTENT(INOUT) :: alcl(np), alfc(np)
    CALL ascent(is, ie, kmoist, te, qve, prs, hhl, kstart, qvp_start, te_start, acape=acape, acape3km=acape3km, &
         acin=acin, alcl=alcl, alfc=alfc, asi=asi, lacc=.FALSE.)
  END SUBROUTINE oracle_ascent

  SUBROUTINE oracle_vert_integral(np, nlev, is, ie, kstart, hhl, f, zlow, zup, l_agl, l_mean, l_rescale, fint) &
       BIND(C, name='oracle_vert_integral')
    INTEGER(c_int), VALUE :: np, nlev, is, ie, kstart, l_agl, l_mean, l_rescale
    REAL(c_double), VALUE :: zlow, zup
    REAL(c_double), INTENT(IN) :: hhl(np,nlev+1), f(np,nlev)
    REAL(c_double), INTENT(INOUT) :: fint(np)
    CALL vert_integral_vec_1d(is, ie, kstart, hhl, f, zlow, zup, fint, l_agl /= 0, l_mean /= 0, l_rescale /= 0)
  END SUBROUTINE oracle_vert_integral

#ifdef TRACE
  SUBROUTINE oracle_trace_on(np, nlev) BIND(C, name='oracle_trace_on')
    INTEGER(c_int), VALUE :: np, nlev
    IF (ALLOCATED(tr_r)) DEALLOCATE(tr_r, tr_i)
    ALLOCATE(tr_r(np,nlev,6), tr_i(np,nlev,4))
    tr_r = 0.0_wp      ! levels the ascent does not visit (below the start level, above kmoist): 0 and -1
    tr_i = -1
  END SUBROUTINE oracle_trace_on

  SUBROUTINE oracle_trace_off(np, nlev, r, i) BIND(C, name='oracle_trace_off')
    INTEGER(c_int), VALUE :: np, nlev
    REAL(c_double), INTENT(OUT) :: r(np,nlev,6)
    INTEGER(c_int), INTENT(OUT) :: i(np,nlev,4)
    r = tr_r
    i = tr_i
    DEALLOCATE(tr_r, tr_i)
  END SUBROUTINE oracle_trace_off
#endif

END MODULE icon_cape_parcel_oracle

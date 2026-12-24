! BIND(C) entry points for the compiled ICON non-LTE CO2 / O3 infrared scheme (via ctypes).
!
! Every entry forwards to ICON's routine; the wrapper contains no arithmetic.  Outputs are INTENT(INOUT)
! on this side so that the caller's NaN pre-fill shows every slot ICON leaves unwritten.
! Two builds use this file.  NLTE_OPEN is defined when mo_upatmo_phy_nlte is the copy whose one PRIVATE
! statement reads PUBLIC (needed to reach the 8 private routines and the module arrays); without it the
! module is ICON's file, byte for byte, and only its public routines are reachable.
! Columns: nlte_heating takes ICON blocks (kbdim, klev), level 1 = model top; every other routine works on
! one column in "x order", x = log(1000 hPa / p), i.e. from the bottom up.
MODULE icon_nlte_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE, INTRINSIC :: ieee_arithmetic, ONLY: ieee_value, ieee_quiet_nan
  USE mo_kind, ONLY: wp
  USE mo_physical_constants, ONLY: avo, amco2, grav, argas
  USE mo_math_constants, ONLY: one_third
#ifdef NLTE_OPEN
  USE mo_upatmo_phy_nlte, ONLY: nlte_std_co2, nlte_set_co2, nlte_set_co2_pre, nlte_heating, &
    & nlte_matrix, nlte_recurrence, nlte_escape, nlte_nir, intp_spl, intp_lin, intp_coeffs, intp_with_coeffs, &
    & klmb, klm, klma, klrf, klco2, klm_full, klo3_full, klco2_full, knir, nir_ref, knir_below, klo3, &
    & xmb, xm, xco2, xma, xrf, xnir, ig, co2bas, uco2ro, alo, cor150, cor360, cor540, cor720, &
    & co2col360_full, co2col150, co2col360, co2col540, co2col720, xzerofir, xonefir, co2coltop, xzeronir, xonenir, &
    & a150_full, a360_full, a540_full, a720_full, b150_full, b360_full, b540_full, b720_full, ao3_full, &
    & a150, a360, a540, a720, b150, b360, b540, b720, ao3, nir_refcol, nir_heat, refcol, co2inta, co2intb, &
    & amat, bmat, al, co2x, co2colx
#else
  USE mo_upatmo_phy_nlte, ONLY: nlte_std_co2, nlte_set_co2, nlte_set_co2_pre, nlte_heating
#endif
  IMPLICIT NONE
  PRIVATE

CONTAINS

  ! mo_upatmo_phy_setup.f90:288-289, then the same two calls again: the second pair must return at once.
  INTEGER(c_int) FUNCTION oracle_init() BIND(C, name='oracle_init')
    oracle_init = -1
    IF (wp /= c_double) RETURN
#ifdef NLTE_OPEN
    IF (klmb /= 37 .OR. klm /= 14 .OR. klma /= 6 .OR. klrf /= 17 .OR. klco2 /= 30 .OR. knir /= 49) RETURN
    ! nlte_set_co2_pre skips some entries: NaN shows which, and that nothing reads them
    refcol  = ieee_value(1._wp, ieee_quiet_nan)
    co2inta = ieee_value(1._wp, ieee_quiet_nan)
    co2intb = ieee_value(1._wp, ieee_quiet_nan)
#endif
    CALL nlte_std_co2()
    CALL nlte_set_co2_pre()
    CALL nlte_std_co2()
    CALL nlte_set_co2_pre()
    oracle_init = 0
  END FUNCTION oracle_init

  ! mo_upatmo_phy_nlte.f90:1737.  have_idx = 0: opt_sunlit_idx absent; nsun < 0: opt_nsunlit absent;
  ! offline < 0: opt_loffline absent (a disassociated pointer is an absent optional argument).
  SUBROUTINE oracle_heating(jcs, jce, kbdim, klev, ppf, ptf, pco2, pco2col, po3, po2, po, pn2, pam, pcp, prmu0, &
       have_idx, nidx, idx, nsun, offline, phnlte, sclrlw) BIND(C, name='oracle_heating')
    INTEGER(c_int), VALUE :: jcs, jce, kbdim, klev, have_idx, nidx, nsun, offline
    REAL(c_double), DIMENSION(kbdim,klev), INTENT(IN) :: ppf, ptf, pco2, pco2col, po3, po2, po, pn2, pam, pcp
    REAL(c_double), INTENT(IN) :: prmu0(kbdim)
    INTEGER(c_int), INTENT(IN), TARGET :: idx(nidx)
    REAL(c_double), INTENT(INOUT) :: phnlte(kbdim,klev), sclrlw(kbdim,klev)
    INTEGER, POINTER :: p_idx(:), p_nsun
    LOGICAL, POINTER :: p_offline
    INTEGER, TARGET :: t_nsun
    LOGICAL, TARGET :: t_offline
    p_idx => NULL()
    p_nsun => NULL()
    p_offline => NULL()
    t_nsun = nsun
    t_offline = offline == 1
    IF (have_idx == 1) p_idx => idx
    IF (nsun >= 0) p_nsun => t_nsun
    IF (offline >= 0) p_offline => t_offline
    CALL nlte_heating(jcs=jcs, jce=jce, kbdim=kbdim, klev=klev, ppf=ppf, ptf=ptf, pco2=pco2, pco2col=pco2col, &
         po3=po3, po2=po2, po=po, pn2=pn2, pam=pam, pcp=pcp, prmu0=prmu0, phnlte=phnlte, sclrlw=sclrlw, &
         opt_sunlit_idx=p_idx, opt_nsunlit=p_nsun, opt_loffline=p_offline)
  END SUBROUTINE oracle_heating

#ifdef NLTE_OPEN
  ! Module arrays and constants by number (run_oracle.py, TABLES), in Fortran element order.
  INTEGER(c_int) FUNCTION oracle_table(id, n, buf) BIND(C, name='oracle_table')
    INTEGER(c_int), VALUE :: id, n
    REAL(c_double), INTENT(INOUT) :: buf(n)
    oracle_table = n
    SELECT CASE (id)
    CASE (1);  CALL put(xmb, SIZE(xmb))
    CASE (2);  CALL put(xm, SIZE(xm))
    CASE (3);  CALL put(xco2, SIZE(xco2))
    CASE (4);  CALL put(xma, SIZE(xma))
    CASE (5);  CALL put(xrf, SIZE(xrf))
    CASE (6);  CALL put(xnir, SIZE(xnir))
    CASE (7);  CALL put(REAL(ig, wp), SIZE(ig))
    CASE (8);  CALL put(co2bas, SIZE(co2bas))
    CASE (9);  CALL put(uco2ro, SIZE(uco2ro))
    CASE (10); CALL put(alo, SIZE(alo))
    CASE (11); CALL put(cor150, SIZE(cor150))
    CASE (12); CALL put(cor360, SIZE(cor360))
    CASE (13); CALL put(cor540, SIZE(cor540))
    CASE (14); CALL put(cor720, SIZE(cor720))
    CASE (15); CALL put(co2col360_full, SIZE(co2col360_full))
    CASE (16); CALL put(a150_full, SIZE(a150_full))
    CASE (17); CALL put(a360_full, SIZE(a360_full))
    CASE (18); CALL put(a540_full, SIZE(a540_full))
    CASE (19); CALL put(a720_full, SIZE(a720_full))
    CASE (20); CALL put(b150_full, SIZE(b150_full))
    CASE (21); CALL put(b360_full, SIZE(b360_full))
    CASE (22); CALL put(b540_full, SIZE(b540_full))
    CASE (23); CALL put(b720_full, SIZE(b720_full))
    CASE (24); CALL put(ao3_full, SIZE(ao3_full))
    CASE (25); CALL put(nir_refcol, SIZE(nir_refcol))
    CASE (26); CALL put(nir_heat, SIZE(nir_heat))
    CASE (27); CALL put(refcol, SIZE(refcol))
    CASE (28); CALL put(co2inta, SIZE(co2inta))
    CASE (29); CALL put(co2intb, SIZE(co2intb))
    CASE (30); CALL put(co2col150, SIZE(co2col150))
    CASE (31); CALL put(co2col360, SIZE(co2col360))
    CASE (32); CALL put(co2col540, SIZE(co2col540))
    CASE (33); CALL put(co2col720, SIZE(co2col720))
    CASE (34); CALL put(a150, SIZE(a150))
    CASE (35); CALL put(a360, SIZE(a360))
    CASE (36); CALL put(a540, SIZE(a540))
    CASE (37); CALL put(a720, SIZE(a720))
    CASE (38); CALL put(b150, SIZE(b150))
    CASE (39); CALL put(b360, SIZE(b360))
    CASE (40); CALL put(b540, SIZE(b540))
    CASE (41); CALL put(b720, SIZE(b720))
    CASE (42); CALL put(ao3, SIZE(ao3))
    CASE (43); CALL put([xzerofir, xonefir, co2coltop, xzeronir, xonenir, one_third, avo, amco2, grav, argas], 10)
    CASE DEFAULT; oracle_table = -1
    END SELECT
  CONTAINS
    SUBROUTINE put(a, m)
      INTEGER, INTENT(IN) :: m
      REAL(wp), INTENT(IN) :: a(m)                          ! sequence association: any rank
      IF (m /= n) THEN
        oracle_table = -1
      ELSE
        buf = a
      END IF
    END SUBROUTINE put
  END FUNCTION oracle_table

  ! :1328.  opt = 1: with the two optional outputs, 0: without; the module arrays are returned in both cases.
  ! They are NaN before the call, so nothing can be left over from the column before.
  SUBROUTINE oracle_set_co2(klev, x, logco2, logco2col, opt, oco2x, oco2colx, mco2x, mco2colx, oamat, obmat, oal) &
       BIND(C, name='oracle_set_co2')
    INTEGER(c_int), VALUE :: klev, opt
    REAL(c_double), INTENT(IN) :: x(klev), logco2(klev), logco2col(klev)
    REAL(c_double), DIMENSION(klco2), INTENT(INOUT) :: oco2x, oco2colx, mco2x, mco2colx
    REAL(c_double), INTENT(INOUT) :: oamat(klm,9), obmat(klm,9), oal(klrf)
    co2x    = ieee_value(1._wp, ieee_quiet_nan)
    co2colx = ieee_value(1._wp, ieee_quiet_nan)
    amat    = ieee_value(1._wp, ieee_quiet_nan)
    bmat    = ieee_value(1._wp, ieee_quiet_nan)
    al      = ieee_value(1._wp, ieee_quiet_nan)
    IF (opt == 1) THEN
      CALL nlte_set_co2(klev, x, logco2, logco2col, opt_co2x=oco2x, opt_co2colx=oco2colx)
    ELSE
      CALL nlte_set_co2(klev, x, logco2, logco2col)
    END IF
    mco2x = co2x
    mco2colx = co2colx
    oamat = amat
    obmat = bmat
    oal = al
  END SUBROUTINE oracle_set_co2

  ! :1487; the coefficients ICON holds in the module arrays amat, bmat come in as arguments
  SUBROUTINE oracle_matrix(iamat, ibmat, tb, t, ta, o3, h) BIND(C, name='oracle_matrix')
    REAL(c_double), INTENT(IN) :: iamat(klm,9), ibmat(klm,9), tb(klmb), t(klm), ta(klma), o3(klm)
    REAL(c_double), INTENT(INOUT) :: h(klm)
    amat = iamat
    bmat = ibmat
    CALL nlte_matrix(tb, t, ta, o3, h)
  END SUBROUTINE oracle_matrix

  ! :1565; al is a module array in ICON
  SUBROUTINE oracle_recurrence(ial, hb, x, t, am, o2, o, co2, n2, h, flux) BIND(C, name='oracle_recurrence')
    REAL(c_double), VALUE :: hb
    REAL(c_double), DIMENSION(klrf), INTENT(IN) :: ial, x, t, am, o2, o, co2, n2
    REAL(c_double), INTENT(INOUT) :: h(klrf), flux
    al = ial
    CALL nlte_recurrence(hb, x, t, am, o2, o, co2, n2, h, flux)
  END SUBROUTINE oracle_recurrence

  ! :1665
  SUBROUTINE oracle_escape(klev, flux, x, t, am, o2, o, co2, n2, h) BIND(C, name='oracle_escape')
    INTEGER(c_int), VALUE :: klev
    REAL(c_double), VALUE :: flux
    REAL(c_double), DIMENSION(klev), INTENT(IN) :: x, t, am, o2, o, co2, n2
    REAL(c_double), INTENT(INOUT) :: h(klev)
    CALL nlte_escape(klev, flux, x, t, am, o2, o, co2, n2, h)
  END SUBROUTINE oracle_escape

  ! :2040.  opt = 1: CO2 on the x grid as arguments (as nlte_heating does), 0: through the module arrays
  SUBROUTINE oracle_nir(klev, prmu0, x, logco2, logco2col, opt, ico2x, ico2colx, hnir) BIND(C, name='oracle_nir')
    INTEGER(c_int), VALUE :: klev, opt
    REAL(c_double), VALUE :: prmu0
    REAL(c_double), INTENT(IN) :: x(klev), logco2(klev), logco2col(klev)
    REAL(c_double), INTENT(IN), TARGET :: ico2x(klco2), ico2colx(klco2)
    REAL(c_double), INTENT(INOUT) :: hnir(klev)
    IF (opt == 1) THEN
      CALL nlte_nir(klev, prmu0, x, logco2, logco2col, hnir, opt_co2x=ico2x, opt_co2colx=ico2colx)
    ELSE
      co2x = ico2x
      co2colx = ico2colx
      CALL nlte_nir(klev, prmu0, x, logco2, logco2col, hnir)
    END IF
  END SUBROUTINE oracle_nir

  ! :2125
  SUBROUTINE oracle_intp_spl(m, n, x1, y1, x2, y2) BIND(C, name='oracle_intp_spl')
    INTEGER(c_int), VALUE :: m, n
    REAL(c_double), INTENT(IN) :: x1(n,m), y1(n,m), x2(m)
    REAL(c_double), INTENT(INOUT) :: y2(m)
    INTEGER :: i
    DO i = 1, m
      y2(i) = intp_spl(x1(:,i), y1(:,i), x2(i), n)
    END DO
  END SUBROUTINE oracle_intp_spl

  ! :2222.  bounds: 0 neither optional argument, 1 below, 2 above, 3 both
  SUBROUTINE oracle_intp_lin(m, n, x, xn, yn, bounds, below, above, y) BIND(C, name='oracle_intp_lin')
    INTEGER(c_int), VALUE :: m, n
    REAL(c_double), INTENT(IN) :: x(m), xn(n,m), yn(n,m), below(m), above(m)
    INTEGER(c_int), INTENT(IN) :: bounds(m)
    REAL(c_double), INTENT(INOUT) :: y(m)
    INTEGER :: i
    DO i = 1, m
      SELECT CASE (bounds(i))
      CASE (0); y(i) = intp_lin(n, x(i), xn(:,i), yn(:,i))
      CASE (1); y(i) = intp_lin(n, x(i), xn(:,i), yn(:,i), below=below(i))
      CASE (2); y(i) = intp_lin(n, x(i), xn(:,i), yn(:,i), above=above(i))
      CASE (3); y(i) = intp_lin(n, x(i), xn(:,i), yn(:,i), below=below(i), above=above(i))
      END SELECT
    END DO
  END SUBROUTINE oracle_intp_lin

  ! :2286 followed by :2343, as nlte_heating calls them (first index m = 1)
  SUBROUTINE oracle_intp_coeffs(m, n, x, xn, yn, f, k, y) BIND(C, name='oracle_intp_coeffs')
    INTEGER(c_int), VALUE :: m, n
    REAL(c_double), INTENT(IN) :: x(m), xn(n,m), yn(n,m)
    REAL(c_double), INTENT(INOUT) :: f(m), y(m)
    INTEGER(c_int), INTENT(INOUT) :: k(m)
    INTEGER :: i
    DO i = 1, m
      CALL intp_coeffs(x(i), xn(:,i), 1, n, f(i), k(i))
      y(i) = intp_with_coeffs(x(i), xn(:,i), yn(:,i), 1, n, f(i), k(i))
    END DO
  END SUBROUTINE oracle_intp_coeffs
#endif

END MODULE icon_nlte_oracle

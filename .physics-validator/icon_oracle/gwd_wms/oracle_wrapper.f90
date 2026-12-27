! BIND(C) entry for the ICON 2026.10 non-orographic GWD oracle (ForTress, CLAUDE.md RULE 6).
! oracle_gwd = mo_nwp_phy_init's sugwwms call (launch level from pref) + mo_nwp_gw_interface's
! gwdrag_wms call and its post-processing (top layer x 0.125, |tendency| <= 0.05), verbatim.
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp, vp
  USE mo_physical_constants, ONLY: grav, rd, cpd
  USE mo_math_constants, ONLY: pi
  USE mo_nwp_tuning_config, ONLY: tune_gfluxlaun, tune_gcstar
  USE data_gwd, ONLY: sugwwms
  USE mo_gwd_wms, ONLY: gwdrag_wms
  IMPLICIT NONE
CONTAINS
  SUBROUTINE oracle_constants(c) BIND(C, name="oracle_constants")
    REAL(c_double), INTENT(OUT) :: c(4)
    c = (/ grav, rd, cpd, pi /)
  END SUBROUTINE oracle_constants

  SUBROUTINE oracle_gwd(klon, klev, ptstep, fluxlaun, gcstar_in, pref, ptm1, pum1, pvm1, papm1, &
      &                 paphm1, pgeo1, pgelat, pprecip, klaunch, ptenu, ptenv, pfluxu, pfluxv, &
      &                 ptenu_post, ptenv_post) BIND(C, name="oracle_gwd")
    INTEGER(c_int), VALUE, INTENT(IN) :: klon, klev
    REAL(c_double), VALUE, INTENT(IN) :: ptstep, fluxlaun, gcstar_in
    REAL(c_double), INTENT(IN) :: pref(klev)
    REAL(c_double), INTENT(IN) :: ptm1(klon, klev), pum1(klon, klev), pvm1(klon, klev), &
      &                           papm1(klon, klev), paphm1(klon, klev+1), pgeo1(klon, klev), &
      &                           pgelat(klon), pprecip(klon)
    INTEGER(c_int), INTENT(OUT) :: klaunch
    REAL(c_double), INTENT(OUT) :: ptenu(klon, klev), ptenv(klon, klev), pfluxu(klon, klev+1), &
      &                            pfluxv(klon, klev+1), ptenu_post(klon, klev), ptenv_post(klon, klev)
    INTEGER :: kl, jc, jk
    REAL(vp) :: tu(klon, klev), tv(klon, klev)
    tune_gfluxlaun = fluxlaun
    tune_gcstar = gcstar_in
    CALL sugwwms(nflevg=klev, ppref=pref, klaunch=kl)
    klaunch = kl
    CALL gwdrag_wms(kidia=1, kfdia=klon, klon=klon, klev=klev, klaunch=kl, ptstep=ptstep, &
      &             ptm1=ptm1, pum1=pum1, pvm1=pvm1, papm1=papm1, paphm1=paphm1, pgeo1=pgeo1, &
      &             pgelat=pgelat, pprecip=pprecip, ptenu=tu, ptenv=tv, pfluxu=pfluxu, &
      &             pfluxv=pfluxv, lacc=.FALSE.)
    ptenu = tu
    ptenv = tv
    ! mo_nwp_gw_interface.f90:260-275, verbatim
    DO jc = 1, klon
      tu(jc,1) = 0.125_vp*tu(jc,1)
      tv(jc,1) = 0.125_vp*tv(jc,1)
    ENDDO
    DO jk = 1, klev
      DO jc = 1, klon
        tu(jc,jk) = SIGN(MIN(0.05_vp,ABS(tu(jc,jk))),tu(jc,jk))
        tv(jc,jk) = SIGN(MIN(0.05_vp,ABS(tv(jc,jk))),tv(jc,jk))
      ENDDO
    ENDDO
    ptenu_post = tu
    ptenv_post = tv
  END SUBROUTINE oracle_gwd
END MODULE oracle_wrapper

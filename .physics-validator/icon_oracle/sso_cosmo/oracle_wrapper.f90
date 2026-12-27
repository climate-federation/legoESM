! BIND(C) entry for the ICON 2026.10 sub-grid orography oracle (mo_sso_cosmo; ForTress,
! CLAUDE.md RULE 6).  oracle_sso calls ICON's sso once per column (ie = 1, vote D2: mi3h
! is then the column's own MIN(ke-2, kknu)), with phy_params filled as mo_cuparameters
! does (sso tuning fields only) and the optional surface-stress / dissipation outputs.
! oracle_lat_mask is mo_nwp_phy_init.f90:439-450 verbatim (sso_lat_mask).
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp, vp
  USE mo_physical_constants, ONLY: grav, rd, cpd
  USE mo_math_constants, ONLY: rad2deg
  USE mo_nwp_parameters, ONLY: t_phy_params
  USE mo_sso_cosmo, ONLY: sso
  IMPLICIT NONE
CONTAINS
  SUBROUTINE oracle_constants(c) BIND(C, name="oracle_constants")
    REAL(c_double), INTENT(OUT) :: c(3)
    c = (/ grav, rd, cpd /)
  END SUBROUTINE oracle_constants

  SUBROUTINE oracle_lat_mask(n, lat, mask) BIND(C, name="oracle_lat_mask")
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    REAL(c_double), INTENT(IN) :: lat(n)
    REAL(c_double), INTENT(OUT) :: mask(n)
    INTEGER :: jc
    REAL(wp) :: zlat
    DO jc = 1, n
      zlat = lat(jc)*rad2deg
      IF (zlat > 60._wp) THEN
        mask(jc) = 0._wp
      ELSE IF (zlat > 30._wp) THEN
        mask(jc) = COS(3._wp*(zlat-30._wp)/rad2deg)
      ELSE IF (zlat > 0._wp) THEN
        mask(jc) = 1._wp
      ELSE IF (zlat > -30._wp) THEN
        mask(jc) = COS(3._wp*zlat/rad2deg)
      ELSE
        mask(jc) = 0._wp
      ENDIF
    ENDDO
  END SUBROUTINE oracle_lat_mask

  ! prm = (gkdrag, gkdrag_enh, gkwake, grcrit, grcrit_enh, gfrcrit, minsso, minsso_gwd, blockred)
  SUBROUTINE oracle_sso(ncol, ke, prm, pdt, ppf, pph, pfif, pt, pu, pv, pfis, stdh, gam, theta, &
      &                 sigma, latmask, sfcfric, mkenvh, pdu, pdv, pustr, pvstr, pvdis) &
      &                 BIND(C, name="oracle_sso")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, ke
    REAL(c_double), INTENT(IN) :: prm(9)
    REAL(c_double), VALUE, INTENT(IN) :: pdt
    REAL(c_double), INTENT(IN) :: ppf(ncol, ke), pph(ncol, ke+1), pfif(ncol, ke), pt(ncol, ke), &
      &                           pu(ncol, ke), pv(ncol, ke), pfis(ncol), stdh(ncol), theta(ncol), &
      &                           sigma(ncol), latmask(ncol), sfcfric(ncol)
    REAL(c_double), INTENT(INOUT) :: gam(ncol)
    INTEGER(c_int), INTENT(OUT) :: mkenvh(ncol)
    REAL(c_double), INTENT(OUT) :: pdu(ncol, ke), pdv(ncol, ke), pustr(ncol), pvstr(ncol), pvdis(ncol)
    TYPE(t_phy_params) :: params
    INTEGER :: jc, mk(1)
    REAL(wp) :: c_ppf(1, ke), c_pph(1, ke+1), c_pfif(1, ke), c_pt(1, ke), c_pu(1, ke), c_pv(1, ke)
    REAL(wp) :: c_pfis(1), c_stdh(1), c_gam(1), c_theta(1), c_sigma(1), c_lat(1), c_fric(1)
    REAL(wp) :: c_ustr(1), c_vstr(1), c_vdis(1), zdt
    REAL(vp) :: c_du(1, ke), c_dv(1, ke)
    params%gkdrag = prm(1)
    params%gkdrag_enh = prm(2)
    params%gkwake = prm(3)
    params%grcrit = prm(4)
    params%grcrit_enh = prm(5)
    params%gfrcrit = prm(6)
    params%minsso = prm(7)
    params%minsso_gwd = prm(8)
    params%blockred = prm(9)
    zdt = pdt
    DO jc = 1, ncol
      c_ppf(1,:) = ppf(jc,:);  c_pph(1,:) = pph(jc,:);  c_pfif(1,:) = pfif(jc,:)
      c_pt(1,:) = pt(jc,:);    c_pu(1,:) = pu(jc,:);    c_pv(1,:) = pv(jc,:)
      c_pfis(1) = pfis(jc);    c_stdh(1) = stdh(jc);    c_gam(1) = gam(jc)
      c_theta(1) = theta(jc);  c_sigma(1) = sigma(jc);  c_lat(1) = latmask(jc)
      c_fric(1) = sfcfric(jc)
      c_du = HUGE(1._vp); c_dv = HUGE(1._vp); c_ustr = HUGE(1._wp); c_vstr = HUGE(1._wp)
      c_vdis = HUGE(1._wp); mk = -1
      CALL sso(ie=1, ke=ke, ke1=ke+1, istart=1, iend=1, ppf=c_ppf, pph=c_pph, pfif=c_pfif, &
        &      pt=c_pt, pu=c_pu, pv=c_pv, pfis=c_pfis, psso_stdh=c_stdh, psso_gamma=c_gam, &
        &      psso_theta=c_theta, psso_sigma=c_sigma, sfcfric_fac=c_fric, pdt=zdt, mkenvh=mk, &
        &      params=params, sso_lat_mask=c_lat, ldebug=.FALSE., pdu_sso=c_du, pdv_sso=c_dv, &
        &      pustr_sso=c_ustr, pvstr_sso=c_vstr, pvdis_sso=c_vdis, lacc=.FALSE.)
      pdu(jc,:) = c_du(1,:);  pdv(jc,:) = c_dv(1,:)
      pustr(jc) = c_ustr(1);  pvstr(jc) = c_vstr(1);  pvdis(jc) = c_vdis(1)
      mkenvh(jc) = mk(1);     gam(jc) = c_gam(1)
    ENDDO
  END SUBROUTINE oracle_sso
END MODULE oracle_wrapper

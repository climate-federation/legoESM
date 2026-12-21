! BIND(C) entry points for the compiled ICON cloud-cover oracle (called via ctypes).
!
! Scalars by VALUE (logicals as c_int 0/1), arrays as explicit-shape column-major
! buffers owned by the caller.  The wrapper only forwards to ICON's own routines as
! ICON calls them: cldcov_koe through the granule's public interface
! (mo_cldcov_koe_public, as mo_nwp_cldcov_koe_driver does), cover_cosmo with the
! arguments mo_nwp_cldcov_interface passes (icldm_rad = 3, itype_wcld = 2,
! lprog_qi = .TRUE., p0 = 0), cloud_cover_simple directly.
MODULE icon_cloud_cover_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp, i4
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_cldcov_koe_public, ONLY: t_cldcov_koe_input, t_cldcov_koe_variables, &
       cldcov_koe_public_init, cldcov_koe_public
  USE mo_cover_cosmo, ONLY: cover_cosmo
  USE mo_cloud_cover, ONLY: cloud_cover_simple
  IMPLICIT NONE
  PRIVATE

CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  INTEGER(c_int) FUNCTION oracle_satpres(itype) BIND(C, name='oracle_satpres')
    INTEGER(c_int), VALUE :: itype
    oracle_satpres = init_satpres_coeffs(INT(itype))
  END FUNCTION oracle_satpres

  ! cfg(22) reals in this order: tune_box_liq, tune_box_liq_asy, tune_thicklayfac,
  ! tune_sgsclifac, allow_overcast, tune_sc_eis, tune_sc_invmin, tune_sc_invmax,
  ! tune_box_ice, tune_cu_alfa, tune_cu_cdnc, tune_tau_shallow, tune_tau_mid,
  ! tune_tau_deep, tune_box_liq_sfc_fac, zcldlim, box_liq_sv, thicklayfac_sv,
  ! box_liq_asy_sv, then (reinit /= 0 only) re-init tune_box_liq, tune_box_liq_asy,
  ! tune_thicklayfac.  icfg(6): lsgs_cond, l_addsnow, icpl_turb_clc,
  ! itype_icecloud_diag, loutput_strato, loutput_qnx.
  SUBROUTINE oracle_koe(klon, klev, kidia, kfdia, kstart, linit, reinit, dtime, cfg, icfg, &
       tt, pp, pgeo, deltaz, rho, rcld, cloud_num, ktype, fac_ccqc, pmfude_rate, plu, pcore, &
       peis, rhoc_tend, kcinv, tfac, qv, qc, qi, qs, qni, qc_sgs, ttend_clcov, cc_tot, qv_tot, &
       qc_tot, qi_tot, qx_conv, lstrato) BIND(C, name='oracle_koe')
    INTEGER(c_int), VALUE :: klon, klev, kidia, kfdia, kstart, linit, reinit
    REAL(c_double), VALUE :: dtime
    REAL(c_double), INTENT(IN) :: cfg(22)
    INTEGER(c_int), INTENT(IN) :: icfg(6)
    REAL(c_double), INTENT(IN), TARGET :: tt(klon, klev), pp(klon, klev), pgeo(klon, klev), &
         deltaz(klon, klev), rho(klon, klev), rcld(klon, klev+1), cloud_num(klon), &
         fac_ccqc(klon), pmfude_rate(klon, klev), plu(klon, klev), pcore(klon, klev), &
         peis(klon), rhoc_tend(klon, klev), tfac(klon, klev), qv(klon, klev), qc(klon, klev), &
         qi(klon, klev), qs(klon, klev), qni(klon, klev)
    INTEGER(c_int), INTENT(IN), TARGET :: ktype(klon), kcinv(klon)
    REAL(c_double), INTENT(INOUT), TARGET :: qc_sgs(klon, klev), ttend_clcov(klon, klev), &
         cc_tot(klon, klev), qv_tot(klon, klev), qc_tot(klon, klev), qi_tot(klon, klev), &
         qx_conv(klon, klev)
    INTEGER(c_int), INTENT(INOUT) :: lstrato(klon)
    TYPE(t_cldcov_koe_input) :: kin, kintern
    TYPE(t_cldcov_koe_variables) :: kv
    LOGICAL, TARGET :: lstr(klon)
    INTEGER, TARGET :: ikt(klon), ikc(klon)

    kin%tune_box_liq = cfg(1); kin%tune_box_liq_asy = cfg(2); kin%tune_thicklayfac = cfg(3)
    kin%tune_sgsclifac = cfg(4); kin%allow_overcast = cfg(5); kin%tune_sc_eis = cfg(6)
    kin%tune_sc_invmin = cfg(7); kin%tune_sc_invmax = cfg(8); kin%tune_box_ice = cfg(9)
    kin%tune_cu_alfa = cfg(10); kin%tune_cu_cdnc = cfg(11); kin%tune_tau_shallow = cfg(12)
    kin%tune_tau_mid = cfg(13); kin%tune_tau_deep = cfg(14); kin%tune_box_liq_sfc_fac = cfg(15)
    kin%zcldlim = cfg(16); kin%box_liq_sv = cfg(17); kin%thicklayfac_sv = cfg(18)
    kin%box_liq_asy_sv = cfg(19)
    kin%lsgs_cond = icfg(1) /= 0; kin%l_addsnow = icfg(2) /= 0; kin%icpl_turb_clc = icfg(3)
    kin%itype_icecloud_diag = icfg(4); kin%loutput_strato = icfg(5) /= 0
    kin%loutput_qnx = icfg(6) /= 0
    CALL cldcov_koe_public_init(kin, kintern, .TRUE.)
    IF (reinit /= 0) THEN   ! ensemble-perturbation re-init (first_init = .FALSE.)
      kin%tune_box_liq = cfg(20); kin%tune_box_liq_asy = cfg(21); kin%tune_thicklayfac = cfg(22)
      kin%tune_sgsclifac = -1.0_wp   ! must NOT be copied by the re-init
      CALL cldcov_koe_public_init(kin, kintern, .FALSE.)
    END IF

    ikt(:) = ktype(:); ikc(:) = kcinv(:); lstr(:) = lstrato(:) /= 0
    kv%kidia = kidia; kv%kfdia = kfdia; kv%klon = klon; kv%kstart = kstart; kv%klev = klev
    kv%linit = linit /= 0; kv%dtime = dtime; kv%lacc = .FALSE.
    kv%tt => tt; kv%pp => pp; kv%pgeo => pgeo; kv%deltaz => deltaz; kv%rho => rho
    kv%rcld => rcld; kv%cloud_num => cloud_num; kv%ktype => ikt; kv%kcinv => ikc
    kv%peis => peis; kv%fac_ccqc => fac_ccqc; kv%pmfude_rate => pmfude_rate; kv%plu => plu
    kv%pcore => pcore; kv%rhoc_tend => rhoc_tend; kv%qv => qv; kv%qc => qc; kv%qi => qi
    kv%qni => qni; kv%qs => qs; kv%ttend_clcov => ttend_clcov; kv%tfac => tfac
    kv%cc_tot => cc_tot; kv%qv_tot => qv_tot; kv%qc_tot => qc_tot; kv%qc_sgs => qc_sgs
    kv%qi_tot => qi_tot; kv%lstratocumulus => lstr; kv%qx_conv => qx_conv
    CALL cldcov_koe_public(kintern, kv)
    lstrato(:) = MERGE(1, 0, lstr(:))
  END SUBROUTINE oracle_koe

  SUBROUTINE oracle_cover_cosmo(ie, ke, istartrad, iendparrad, kstart, t, ps, pp, pgeo, qv, &
       qc, qi, rcld, t_g, llandmask, ldcum, kcbot, kctop, clc_diag, q_crit, clc_sgs, clc_con, &
       zwv, zclc, zclwc, zciwc) BIND(C, name='oracle_cover_cosmo')
    INTEGER(c_int), VALUE :: ie, ke, istartrad, iendparrad, kstart
    REAL(c_double), VALUE :: clc_diag, q_crit
    REAL(c_double), INTENT(IN) :: t(ie, ke), ps(ie), pp(ie, ke), pgeo(ie, ke), qv(ie, ke), &
         qc(ie, ke), qi(ie, ke), rcld(ie, ke+1), t_g(ie)
    INTEGER(c_int), INTENT(IN) :: llandmask(ie), ldcum(ie), kcbot(ie), kctop(ie)
    REAL(c_double), INTENT(INOUT) :: clc_sgs(ie, ke), clc_con(ie, ke), zwv(ie, ke), &
         zclc(ie, ke), zclwc(ie, ke), zciwc(ie, ke)
    REAL(wp) :: p0(ie, ke)
    LOGICAL :: lland(ie), lcum(ie)
    INTEGER(i4) :: kb(ie), kt(ie)
    p0 = 0.0_wp
    lland = llandmask /= 0; lcum = ldcum /= 0; kb = kcbot; kt = kctop
    CALL cover_cosmo(ie, ke, istartrad, iendparrad, kstart, t, ps, p0, pp, pgeo, qv, qc, qi, &
         rcld, t_g, clc_sgs, clc_con, clc_diag, q_crit, 3, 2, .TRUE., lland, lcum, kb, kt, &
         zwv, zclc, zclwc, zciwc)
  END SUBROUTINE oracle_cover_cosmo

  SUBROUTINE oracle_cloud_cover_simple(nproma, klev, inwp_cldcover, kidia, kfdia, kstart, &
       zcldlim, qv, qc, qi, cc_tot, qv_tot, qc_tot, qi_tot) BIND(C, name='oracle_cloud_cover_simple')
    INTEGER(c_int), VALUE :: nproma, klev, inwp_cldcover, kidia, kfdia, kstart
    REAL(c_double), VALUE :: zcldlim
    REAL(c_double), INTENT(IN) :: qv(nproma, klev), qc(nproma, klev), qi(nproma, klev)
    REAL(c_double), INTENT(INOUT) :: cc_tot(nproma, klev), qv_tot(nproma, klev), &
         qc_tot(nproma, klev), qi_tot(nproma, klev)
    CALL cloud_cover_simple(INT(inwp_cldcover, i4), INT(kidia, i4), INT(kfdia, i4), &
         INT(kstart, i4), INT(klev, i4), zcldlim, qv, qc, qi, .FALSE., cc_tot, qv_tot, qc_tot, qi_tot)
  END SUBROUTINE oracle_cloud_cover_simple

END MODULE icon_cloud_cover_oracle

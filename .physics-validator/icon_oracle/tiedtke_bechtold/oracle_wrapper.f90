! BIND(C) entry points for the compiled ICON Tiedtke-Bechtold convection oracle
! (ICON release-2026.10-public 7de853356c, src/atm_phy_schemes/mo_cu*.f90 + mo_adjust.f90),
! called via ctypes.  Scalars by VALUE, arrays explicit-shape column-major buffers owned by
! the caller; LOGICAL arrays cross as INTEGER (0/1).  The wrapper only sets the module state
! ICON's mo_nwp_phy_init sets (sucst, su_yoethf, sucumf, suphli, suvdf, suvdfs, sucldp,
! tuning-namelist defaults) and forwards to ICON's own public routines.
MODULE icon_tb_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_nwp_parameters, ONLY: t_phy_params
  USE mo_fortran_tools, ONLY: t_ptr_tracer
  USE mo_nwp_phy_types, ONLY: t_ptr_cloud_ensemble
  USE mo_nwp_tuning_config
  USE mo_cuparameters, ONLY: sucst, su_yoethf, sucumf, suphli, suvdf, suvdfs, sucldp, &
       & icapdcycl, rg, rd, rv, rcpd, retv, rkappa, rlvtt, rlstt, rlmlt, rtt, &
       & r2es, r3les, r3ies, r4les, r4ies, r5les, r5ies, r5alvcp, r5alscp, ralvdcp, ralsdcp, &
       & ralfdcp, rtwat, rtber, rtbercu, rtice, rticecu, rtwat_rtice_r, rtwat_rticecu_r, &
       & rmfdeps, rmfdeps_ocean, rmfcmax, rmfcmin, rmflic, rmflia, rmflmax, rmfdef, rcpecons, &
       & rtaumel, entshalp, ruvper
  USE mo_cufunctions, ONLY: foealfa, foeewm, foedem, foeldcpm, foealfcu, foeewmcu, foedemcu, &
       & foeldcpmcu, foelhmcu, foedelta, foeldcp, foeewl, foeewi, foeles_v, foeies_v, foeewm_v, foeewmcu_v
  USE mo_adjust, ONLY: satur, cuadjtq
  USE mo_cumaster, ONLY: cumastrn
  USE mo_cucalclpi, ONLY: cucalclpi, cucalcmlpi
  USE mo_cucalclfd, ONLY: cucalclfd
  USE mo_cuinit, ONLY: cuinin, cubasen
  IMPLICIT NONE
  PRIVATE
  TYPE(t_phy_params), SAVE :: phy

CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  ! mo_nwp_tuning_nml.f90 read_nwp_tuning_namelist defaults (:482-537, :591) for every
  ! tune_* the convection reads; tune_lowcapefac / limit_negpblcape keep their
  ! mo_nwp_tuning_config initialisers.
  SUBROUTINE set_tuning_defaults()
    tune_entrorg = 1.95e-3_wp
    tune_rprcon = 1.4e-3_wp
    tune_rdepths = 2.e4_wp
    tune_capdcfac_et = 0.5_wp
    tune_capdcfac_tr = 0.5_wp
    tune_capethresh = 7000._wp
    tune_grzdc_offset = 0._wp
    tune_rhebc_land = 0.75_wp
    tune_rhebc_ocean = 0.85_wp
    tune_rmfdeps_land = 0.25_wp
    tune_rmfdeps_ocean = 0.15_wp
    tune_detrainment_profile(:) = (/1._wp, 0._wp/)
    tune_entrainment_profile(:) = (/1.3_wp, 1._wp/)
    tune_rcucov = 0.05_wp
    tune_texc = 0.125_wp
    tune_qexc = 1.25e-2_wp
    tune_rcapqadv = 0.0_wp
    tune_rhebc_land_trop = 0.70_wp
    tune_rhebc_ocean_trop = 0.76_wp
    tune_rcucov_trop = 0.03_wp
    tune_eiscrit = 1000.0_wp
  END SUBROUTINE set_tuning_defaults

  ! mode 1: ICON native constants (sucst + su_yoethf).  mode 2: legoESM constants
  ! c = (rg, rd, rv, rcpd, rlvtt, rlmlt, rtt, r2es, r3les, r4les) overwrite the base
  ! constants after su_yoethf; every quantity su_yoethf / sucst derives from them is
  ! recomputed with the same formulas (rlstt = rlvtt + rlmlt as legoESM's bundle).
  ! Then sucumf / suphli / suvdf / suvdfs / sucldp as mo_nwp_phy_init.f90:1272-1316,
  ! with the mo_nwp_phy_nml defaults (all sucumf flags .FALSE., itype_parcel_ascent 1,
  ! icapdcycl 0).
  SUBROUTINE oracle_init(mode, rsltn, klev, pmean, c) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: mode, klev
    REAL(c_double), VALUE :: rsltn
    REAL(c_double), INTENT(IN) :: pmean(klev), c(10)
    CALL set_tuning_defaults()
    icapdcycl = 0
    CALL sucst(54, 20020211, 0, 0)
    CALL su_yoethf
    IF (mode == 2) THEN
      rg = c(1); rd = c(2); rv = c(3); rcpd = c(4); rlvtt = c(5); rlmlt = c(6); rtt = c(7)
      rlstt = rlvtt + rlmlt
      rkappa = rd/rcpd
      retv = rv/rd - 1._wp
      r2es = c(8); r3les = c(9); r4les = c(10)
      r5les = r3les*(rtt - r4les)
      r5ies = r3ies*(rtt - r4ies)
      r5alvcp = r5les*rlvtt/rcpd
      r5alscp = r5ies*rlstt/rcpd
      ralvdcp = rlvtt/rcpd
      ralsdcp = rlstt/rcpd
      ralfdcp = rlmlt/rcpd
      rtwat = rtt
      rtber = rtt - 5._wp
      rtbercu = rtt - 5.0_wp
      rtice = rtt - 23._wp
      rticecu = rtt - 38._wp
      rtwat_rtice_r = 1._wp/(rtwat - rtice)
      rtwat_rticecu_r = 1._wp/(rtwat - rticecu)
    ELSE IF (mode /= 1) THEN
      ERROR STOP 'oracle_init: mode must be 1 or 2'
    END IF
    CALL sucumf(rsltn, klev, phy, .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., &
         & .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., .FALSE., 1, pmean)
    CALL suphli
    CALL suvdf
    CALL suvdfs
    CALL sucldp
  END SUBROUTINE oracle_init

  ! the constants and phy_params the port must reproduce (order: see oracle.py)
  SUBROUTINE oracle_get_state(r, ii) BIND(C, name='oracle_get_state')
    REAL(c_double), INTENT(OUT) :: r(64)
    INTEGER(c_int), INTENT(OUT) :: ii(8)
    r = 0._wp
    r(1:27) = (/ rg, rd, rv, rcpd, retv, rkappa, rlvtt, rlstt, rlmlt, rtt, r2es, r3les, r3ies, &
         & r4les, r4ies, r5les, r5ies, r5alvcp, r5alscp, ralvdcp, ralsdcp, ralfdcp, rtwat, rtice, &
         & rticecu, rtwat_rtice_r, rtwat_rticecu_r /)
    r(28:40) = (/ phy%tau, phy%mfcfl, phy%tau0, phy%rhebc_land, phy%rhebc_ocean, &
         & phy%rhebc_land_trop, phy%rhebc_ocean_trop, phy%texc, phy%qexc, phy%rcucov, &
         & phy%rcucov_trop, phy%entrorg, phy%detrpen /)
    r(41:59) = (/ phy%entstpc1, phy%entstpc2, phy%rdepths, phy%eiscrit, phy%rprcon, phy%entrdd, &
         & rmfdeps, rmfdeps_ocean, rmfcmax, rmfcmin, rmflic, rmflia, rmflmax, rmfdef, rcpecons, &
         & rtaumel, entshalp, ruvper, phy%tune_grzdc_offset /)
    ii = 0
    ii(1:2) = (/ phy%kcon1, phy%kcon2 /)
  END SUBROUTINE oracle_get_state

  ! the fcttre-style statement functions of mo_cufunctions, elementwise
  SUBROUTINE oracle_foe(n, t, out) BIND(C, name='oracle_foe')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(OUT) :: out(n, 13)
    out(:, 1) = foealfa(t);   out(:, 2) = foeewm(t);     out(:, 3) = foedem(t)
    out(:, 4) = foeldcpm(t);  out(:, 5) = foealfcu(t);   out(:, 6) = foeewmcu(t)
    out(:, 7) = foedemcu(t);  out(:, 8) = foeldcpmcu(t); out(:, 9) = foelhmcu(t)
    out(:, 10) = foedelta(t); out(:, 11) = foeldcp(t);   out(:, 12) = foeewl(t)
    out(:, 13) = foeewi(t)
  END SUBROUTINE oracle_foe

  SUBROUTINE oracle_foe_v(n, t, out) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(OUT) :: out(n, 6)
    REAL(wp) :: exp1(n), exp2(n)
    out(:, 1) = foedelta(t)
    out(:, 2) = foeldcp(t)
    out(:, 3) = foeles_v(t)
    out(:, 4) = foeies_v(t)
    exp1 = EXP(out(:, 3))
    exp2 = EXP(out(:, 4))
    out(:, 5) = foeewm_v(t, exp1, exp2)
    out(:, 6) = foeewmcu_v(t, exp1, exp2)
  END SUBROUTINE oracle_foe_v

  SUBROUTINE oracle_lpi(n, k, ktype, ztu, zlu, zkineu, zmflxs, zten, pap, zdgeoh, land, lpi) BIND(C)
    INTEGER(c_int), VALUE :: n, k
    INTEGER(c_int), INTENT(IN) :: ktype(n), land(n)
    REAL(c_double), INTENT(IN) :: ztu(n,k), zlu(n,k), zkineu(n,k), zmflxs(n,k+1), zten(n,k), pap(n,k), zdgeoh(n,k)
    REAL(c_double), INTENT(OUT) :: lpi(n)
    CALL cucalclpi(n, k, ktype, ztu, zlu, zkineu, zmflxs, zten, pap, zdgeoh, land /= 0, lpi, .FALSE.)
  END SUBROUTINE oracle_lpi

  SUBROUTINE oracle_mlpi(n, k, lpi, zten, zqen, pap, paph, koi, mlpi) BIND(C)
    INTEGER(c_int), VALUE :: n, k
    REAL(c_double), INTENT(IN) :: lpi(n), zten(n,k), zqen(n,k), pap(n,k), paph(n,k+1)
    REAL(c_double), INTENT(OUT) :: koi(n), mlpi(n)
    CALL cucalcmlpi(n, k, lpi, zten, zqen, pap, paph, koi, mlpi, .FALSE.)
  END SUBROUTINE oracle_mlpi

  SUBROUTINE oracle_lfd(n, k, ktype, ztu, zlu, kcbot, zcape, zmflxs, zten, pap, zdgeoh, zgeoh, land, lfd) BIND(C)
    INTEGER(c_int), VALUE :: n, k
    INTEGER(c_int), INTENT(IN) :: ktype(n), kcbot(n), land(n)
    REAL(c_double), INTENT(IN) :: ztu(n,k), zlu(n,k), zcape(n), zmflxs(n,k+1), zten(n,k), pap(n,k), zdgeoh(n,k), zgeoh(n,k+1)
    REAL(c_double), INTENT(OUT) :: lfd(n)
    CALL cucalclfd(n, k, ktype, ztu, zlu, kcbot, zcape, zmflxs, zten, pap, zdgeoh, zgeoh, land /= 0, lfd, .FALSE.)
  END SUBROUTINE oracle_lfd

  SUBROUTINE oracle_satur(klon, klev, ktdia, kflag, p, t, q, qsat) BIND(C, name='oracle_satur')
    INTEGER(c_int), VALUE :: klon, klev, ktdia, kflag
    REAL(c_double), INTENT(IN) :: p(klon, klev), t(klon, klev), q(klon, klev)
    REAL(c_double), INTENT(INOUT) :: qsat(klon, klev)
    CALL satur(1, klon, klon, ktdia, klev, p, t, q, qsat, kflag)
  END SUBROUTINE oracle_satur

  SUBROUTINE oracle_cuadjtq(klon, klev, kk, kcall, psp, t, q, iflag) BIND(C, name='oracle_cuadjtq')
    INTEGER(c_int), VALUE :: klon, klev, kk, kcall
    REAL(c_double), INTENT(IN) :: psp(klon)
    REAL(c_double), INTENT(INOUT) :: t(klon, klev), q(klon, klev)
    INTEGER(c_int), INTENT(IN) :: iflag(klon)
    CALL cuadjtq(1, klon, klon, klev, kk, psp, t, q, iflag /= 0, kcall)
  END SUBROUTINE oracle_cuadjtq

  ! cumastrn as mo_nwp_conv_interface.f90:565 calls it (no tracers, no SPP, no stochastic
  ! ensemble, no MS-GWaM; paer_ss absent).  Logical inputs/outputs as INTEGER 0/1.
  SUBROUTINE oracle_cumastrn(klon, klev, ktdia, ptsphy, l_lpi_i, l_lfd_i, ltke_i, &
       & ildland, ildlake, k950, k650, k700, trop_mask, mtnmask, &
       & pten, pqen, puen, pven, plitot, pvervel, plen, pien, shfl_s, qhfl_s, pqhfl, pahfs, &
       & pap, paph, pgeo, pgeoh, zdph, zdgeoh, pcloudnum, ptenta, ptenqa, ildshcv, &
       & fac_entrorg, fac_rmfdeps, temp_s, cell_area, iseed, &
       & ptent, ptenq, ptenu, ptenv, ptenrhoq, ptenrhol, ptenrhoi, ptenrhor, ptenrhos, &
       & ildcum, ktype, kcbot, kctop, pmfu, pmfd, pmfude_rate, pmfdde_rate, ptu, pqu, plu, pcore, &
       & pmflxr, pmflxs, prain, pdtke_con, pcape, pvddraf, lpi, mlpi, koi, lfd, peis, &
       & mf_bulk, mf_perturb, mf_num) BIND(C, name='oracle_cumastrn')
    INTEGER(c_int), VALUE :: klon, klev, ktdia, l_lpi_i, l_lfd_i, ltke_i
    REAL(c_double), VALUE :: ptsphy
    INTEGER(c_int), INTENT(IN) :: ildland(klon), ildlake(klon), k950(klon), k650(klon), k700(klon), &
         & ildshcv(klon), iseed(klon)
    REAL(c_double), INTENT(IN) :: trop_mask(klon), mtnmask(klon), shfl_s(klon), qhfl_s(klon), &
         & pcloudnum(klon), fac_entrorg(klon), fac_rmfdeps(klon), temp_s(klon), cell_area(klon)
    REAL(c_double), INTENT(INOUT) :: pten(klon, klev), pqen(klon, klev)
    REAL(c_double), INTENT(IN) :: puen(klon, klev), pven(klon, klev), plitot(klon, klev), &
         & pvervel(klon, klev), plen(klon, klev), pien(klon, klev), pqhfl(klon, klev+1), &
         & pahfs(klon, klev+1), pap(klon, klev), paph(klon, klev+1), pgeo(klon, klev), &
         & pgeoh(klon, klev+1), zdph(klon, klev), zdgeoh(klon, klev), ptenta(klon, klev), &
         & ptenqa(klon, klev)
    REAL(c_double), INTENT(INOUT) :: ptent(klon, klev), ptenq(klon, klev), ptenu(klon, klev), &
         & ptenv(klon, klev), ptenrhoq(klon, klev), ptenrhol(klon, klev), ptenrhoi(klon, klev), &
         & ptenrhor(klon, klev), ptenrhos(klon, klev), pmfu(klon, klev), pmfd(klon, klev), &
         & pmfude_rate(klon, klev), pmfdde_rate(klon, klev), ptu(klon, klev), pqu(klon, klev), &
         & plu(klon, klev), pcore(klon, klev), pmflxr(klon, klev+1), pmflxs(klon, klev+1), &
         & pdtke_con(klon, klev+1), prain(klon), pcape(klon), pvddraf(klon), lpi(klon), &
         & mlpi(klon), koi(klon), lfd(klon), peis(klon), mf_bulk(klon), mf_perturb(klon), mf_num(klon)
    INTEGER(c_int), INTENT(INOUT) :: ildcum(klon), ktype(klon), kcbot(klon), kctop(klon)
    LOGICAL :: ldland(klon), ldlake(klon), ldshcv(klon), ldcum(klon)
    REAL(wp), POINTER :: pertb(:)
    TYPE(t_ptr_tracer), POINTER :: pcen(:), ptenrhoc(:)
    TYPE(t_ptr_cloud_ensemble) :: ens
    REAL(wp) :: cl(klon, 6)
    INTEGER :: ik950(klon), ik650(klon), ik700(klon), iiseed(klon), iktype(klon), ikcbot(klon), &
         & ikctop(klon)
    NULLIFY(pertb, pcen, ptenrhoc)
    ldland = ildland /= 0; ldlake = ildlake /= 0; ldshcv = ildshcv /= 0; ldcum = ildcum /= 0
    ik950 = k950; ik650 = k650; ik700 = k700; iiseed = iseed
    iktype = ktype; ikcbot = kcbot; ikctop = kctop
    cl = 0._wp
    CALL cumastrn(kidia=1, kfdia=klon, klon=klon, ktdia=ktdia, klev=klev, &
         & ldland=ldland, ldlake=ldlake, ptsphy=ptsphy, phy_params=phy, k950=ik950, &
         & trop_mask=trop_mask, mtnmask=mtnmask, &
         & pten=pten, pqen=pqen, puen=puen, pven=pven, plitot=plitot, pvervel=pvervel, &
         & plen=plen, pien=pien, shfl_s=shfl_s, qhfl_s=qhfl_s, pqhfl=pqhfl, pahfs=pahfs, &
         & pap=pap, paph=paph, pgeo=pgeo, pgeoh=pgeoh, zdph=zdph, zdgeoh=zdgeoh, &
         & pcloudnum=pcloudnum, ptent=ptent, ptenu=ptenu, ptenv=ptenv, ptenta=ptenta, &
         & ptenqa=ptenqa, ptenq=ptenq, ptenrhoq=ptenrhoq, ptenrhol=ptenrhol, ptenrhoi=ptenrhoi, &
         & ptenrhor=ptenrhor, ptenrhos=ptenrhos, ldcum=ldcum, ktype=iktype, kcbot=ikcbot, &
         & kctop=ikctop, LDSHCV=ldshcv, fac_entrorg=fac_entrorg, fac_rmfdeps=fac_rmfdeps, &
         & pmfu=pmfu, pmfd=pmfd, pmfude_rate=pmfude_rate, pmfdde_rate=pmfdde_rate, &
         & ptu=ptu, pqu=pqu, plu=plu, pcore=pcore, pmflxr=pmflxr, pmflxs=pmflxs, prain=prain, &
         & pdtke_con=pdtke_con, pcape=pcape, pvddraf=pvddraf, pcen=pcen, ptenrhoc=ptenrhoc, &
         & l_lpi=(l_lpi_i /= 0), l_lfd=(l_lfd_i /= 0), lpi=lpi, mlpi=mlpi, koi=koi, lfd=lfd, &
         & peis=peis, pertb=pertb, lspinup=.FALSE., k650=ik650, k700=ik700, temp_s=temp_s, &
         & cell_area=cell_area, iseed=iiseed, mf_bulk=mf_bulk, mf_perturb=mf_perturb, &
         & mf_num=mf_num, p_cloud_ensemble=ens, pclnum_a=cl(:, 1), pclmf_a=cl(:, 2), &
         & pclnum_p=cl(:, 3), pclmf_p=cl(:, 4), pclnum_d=cl(:, 5), pclmf_d=cl(:, 6), &
         & ltkecon_cmp=(ltke_i /= 0), lacc=.FALSE.)
    ildcum = MERGE(1, 0, ldcum)
    ktype = iktype; kcbot = ikcbot; kctop = ikctop
  END SUBROUTINE oracle_cumastrn

  ! CUININ then CUBASEN, called as mo_cumaster.f90:710-751 calls them (njkt1/2 = kcon1/2,
  ! the phy_params of oracle_init).  Every argument array is the caller's; the INOUT ones
  ! carry CUMASTRN's initial values in (zeros, ictop0 = klev; set by oracle.py).  The
  ! cuinin outputs are returned separately (copied before CUBASEN overwrites them).
  SUBROUTINE oracle_cuinin_cubasen(klon, klev, ktdia, ildland, ildlake, mtnmask, fac_entrorg, &
       & pten, pqen, pqsen, puen, pven, pvervel, pgeo, paph, pgeoh, pqhfl, pahfs, &
       & klwmin, klab0, ptenh, pqenh, pqsenh, ptu0, pqu0, ptd, pqd, puu0, pvu0, pud, pvd, plu0, &
       & ptu, pqu, plu, puu, pvu, pwubase, klab, ildcum, kcbot, kctop, kdpl, pcape) &
       & BIND(C, name='oracle_cuinin_cubasen')
    INTEGER(c_int), VALUE :: klon, klev, ktdia
    INTEGER(c_int), INTENT(IN) :: ildland(klon), ildlake(klon)
    REAL(c_double), INTENT(IN) :: mtnmask(klon), fac_entrorg(klon)
    REAL(c_double), INTENT(IN) :: pten(klon, klev), pqen(klon, klev), pqsen(klon, klev), &
         & puen(klon, klev), pven(klon, klev), pvervel(klon, klev), pgeo(klon, klev), &
         & paph(klon, klev+1), pgeoh(klon, klev+1), pqhfl(klon, klev+1), pahfs(klon, klev+1)
    INTEGER(c_int), INTENT(INOUT) :: klwmin(klon), klab0(klon, klev), klab(klon, klev), &
         & ildcum(klon), kcbot(klon), kctop(klon), kdpl(klon)
    REAL(c_double), INTENT(INOUT) :: ptenh(klon, klev), pqenh(klon, klev), pqsenh(klon, klev), &
         & ptu0(klon, klev), pqu0(klon, klev), ptd(klon, klev), pqd(klon, klev), &
         & puu0(klon, klev), pvu0(klon, klev), pud(klon, klev), pvd(klon, klev), plu0(klon, klev), &
         & ptu(klon, klev), pqu(klon, klev), plu(klon, klev), puu(klon, klev), pvu(klon, klev), &
         & pwubase(klon), pcape(klon)
    LOGICAL :: ldland(klon), ldlake(klon), ldcum(klon)
    INTEGER :: iklwmin(klon), iklab(klon, klev), ikcbot(klon), ikctop(klon), ikdpl(klon)
    REAL(wp) :: vv650(klon)
    ldland = ildland /= 0; ldlake = ildlake /= 0; ldcum = ildcum /= 0
    iklwmin = klwmin; iklab = klab0; ikcbot = kcbot; ikctop = kctop; ikdpl = kdpl
    vv650 = 0._wp
    CALL cuinin(1, klon, klon, ktdia, klev, phy%kcon2, pten, pqen, pqsen, puen, pven, &
         & pvervel, pgeo, paph, iklwmin, iklab, ptenh, pqenh, pqsenh, pgeoh, &
         & ptu0, pqu0, ptd, pqd, puu0, pvu0, pud, pvd, plu0, .FALSE.)
    klwmin = iklwmin; klab0 = iklab
    ptu = ptu0; pqu = pqu0; plu = plu0; puu = puu0; pvu = pvu0
    CALL cubasen(1, klon, klon, ktdia, klev, phy%kcon1, phy%kcon2, &
         & phy%entrorg, fac_entrorg, phy%entstpc1, phy%entstpc2, phy%rdepths, &
         & phy%texc, phy%qexc, phy%lgrayzone_deepconv, phy%itype_parcel_ascent, mtnmask, &
         & ldland, ldlake, ptenh, pqenh, pgeoh, paph, pqhfl, pahfs, pten, pqen, pqsen, pgeo, &
         & puen, pven, ptu, pqu, plu, puu, pvu, pwubase, iklab, ldcum, ikcbot, ikctop, ikdpl, &
         & pcape, vv650, phy%lvv_shallow_deep, .FALSE.)
    klab = iklab; ildcum = MERGE(1, 0, ldcum); kcbot = ikcbot; kctop = ikctop; kdpl = ikdpl
  END SUBROUTINE oracle_cuinin_cubasen

END MODULE icon_tb_oracle

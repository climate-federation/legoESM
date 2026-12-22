! BIND(C) entry points for the compiled ICON COSMO turbulence oracle (inwp_turb=icosmo),
! called via ctypes.  Scalars by VALUE, arrays as explicit-shape column-major buffers owned
! by the caller.  Each entry forwards to ICON's own routine with the arguments (present
! optionals included) of the ICON 2026.10 call site it names, except the OpenACC ones: this
! is a CPU build, so lacc=.FALSE. is passed and opt_acc_async_queue is omitted.  Logical
! arrays and flags travel as integers (nonzero = .TRUE.).
MODULE icon_turb_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_turbdiff_config, ONLY: t_turbdiff_config, turbdiff_config, load_turbdiff_config, &
       modvar, ndim
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE turb_transfer, ONLY: turbtran
  USE turb_diffusion, ONLY: turbdiff
  USE turb_vertdiff, ONLY: vertdiff
  USE turb_utilities, ONLY: zbnd_val, zexner, zpsat_w, vert_smooth
  IMPLICIT NONE
  PRIVATE

  TYPE(t_turbdiff_config), POINTER :: tdc => NULL()

CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  INTEGER(c_int) FUNCTION oracle_ndim() BIND(C, name='oracle_ndim')
    oracle_ndim = ndim
  END FUNCTION oracle_ndim

  ! mo_turbdiff_nml (defaults, no namelist read) + mo_nwp_phy_init.f90:1537-1554 (impl_weight).
  SUBROUTINE oracle_setup(ke, k1500m) BIND(C, name='oracle_setup')
    INTEGER(c_int), VALUE :: ke, k1500m
    INTEGER :: jk
    ! mo_atmo_nonhydrostatic.f90:331, itype_satpres_coeffs=1 (mo_nwp_phy_nml.f90:252 default)
    IF (init_satpres_coeffs(1) /= 0) ERROR STOP 'init_satpres_coeffs'
    CALL load_turbdiff_config(1)
    tdc => turbdiff_config(1)
    IF (ASSOCIATED(tdc%impl_weight)) DEALLOCATE(tdc%impl_weight)
    ALLOCATE(tdc%impl_weight(ke+1))
    DO jk = 1, k1500m
      tdc%impl_weight(jk) = tdc%impl_t
    END DO
    DO jk = k1500m+1, ke
      tdc%impl_weight(jk) = tdc%impl_t + (tdc%impl_s-tdc%impl_t)*(jk-k1500m)/REAL(ke-k1500m, wp)
    END DO
    tdc%impl_weight(ke+1) = tdc%impl_s
  END SUBROUTINE oracle_setup

  ! Read back scalar config values the port must use (index list in oracle.py CFG_NAMES).
  SUBROUTINE oracle_cfg(vals) BIND(C, name='oracle_cfg')
    REAL(c_double), INTENT(OUT) :: vals(80)
    vals(1) = tdc%rsur_sher
    vals(2) = MERGE(1._wp, 0._wp, tdc%lsflcnd)
    vals(3) = REAL(tdc%ilow_def_cond, wp)
    vals(4) = tdc%z0_ice
    ! the turbtran port's IconTurbConfig fields, then the selectors it fixes (oracle.py TURB_CFG)
    vals(5) = tdc%akt
    vals(6) = tdc%a_heat
    vals(7) = tdc%a_mom
    vals(8) = tdc%d_heat
    vals(9) = tdc%d_mom
    vals(10) = tdc%epsi
    vals(11) = tdc%frcsecu
    vals(12) = tdc%tkesecu
    vals(13) = tdc%stbsecu
    vals(14) = tdc%prfsecu
    vals(15) = tdc%tkesmot
    vals(16) = tdc%vel_min
    vals(17) = tdc%len_min
    vals(18) = tdc%tur_len
    vals(19) = tdc%rlam_heat
    vals(20) = tdc%rat_lam
    vals(21) = tdc%rat_sea
    vals(22) = tdc%rat_glac
    vals(23) = tdc%alpha0
    vals(24) = tdc%alpha0_max
    vals(25) = tdc%alpha0_pert
    vals(26) = tdc%alpha1
    vals(27) = tdc%z0_ice
    vals(28) = tdc%z0m_dia
    vals(29) = tdc%clc_diag
    vals(30) = tdc%q_crit
    vals(31) = tdc%c_scld
    vals(32) = REAL(tdc%icldm_tran, wp)
    vals(33) = REAL(tdc%ilow_def_cond, wp)
    vals(34) = REAL(tdc%imode_charpar, wp)
    vals(35) = REAL(tdc%imode_lamdiff, wp)
    vals(36) = REAL(tdc%imode_suradap, wp)
    vals(37) = REAL(tdc%imode_tkemini, wp)
    vals(38) = REAL(tdc%imode_tran, wp)
    vals(39) = REAL(tdc%imode_trancnf, wp)
    vals(40) = REAL(tdc%imode_vel_min, wp)
    vals(41) = REAL(tdc%it_end, wp)
    vals(42) = REAL(tdc%itype_2m_diag, wp)
    vals(43) = REAL(tdc%itype_sher, wp)
    vals(44) = REAL(tdc%itype_wcld, wp)
    vals(45) = REAL(tdc%imode_stadlim, wp)
    vals(46) = REAL(tdc%imode_stbcalc, wp)
    vals(47) = REAL(tdc%imode_nsf_wind, wp)
    vals(48) = tdc%rsur_sher
    vals(49) = tdc%rlam_mom
    vals(50) = tdc%ditsmot
    vals(51) = tdc%a_stab
    vals(52) = MERGE(1._wp, 0._wp, tdc%lcpfluc)
    vals(53) = MERGE(1._wp, 0._wp, tdc%lexpcor)
    vals(54) = MERGE(1._wp, 0._wp, tdc%ltmpcor)
    vals(55) = MERGE(1._wp, 0._wp, tdc%lfreeslip)
    ! the turbdiff port's IconTurbConfig fields and path selectors (votes T1, T4)
    vals(56) = tdc%pat_len
    vals(57) = tdc%a_hshr
    vals(58) = tdc%c_diff
    vals(59) = tdc%tkhmin
    vals(60) = tdc%tkmmin
    vals(61) = tdc%tkhmin_strat
    vals(62) = tdc%tkmmin_strat
    vals(63) = tdc%impl_s
    vals(64) = tdc%impl_t
    vals(65) = tdc%vel_max
    vals(66) = tdc%frcsmot
    vals(67) = REAL(tdc%imode_tkesso, wp)
    vals(68) = REAL(tdc%imode_shshear, wp)
    vals(69) = REAL(tdc%imode_tkediff, wp)
    vals(70) = REAL(tdc%imode_tkvmini, wp)
    vals(71) = REAL(tdc%imode_adshear, wp)
    vals(72) = REAL(tdc%imode_turb, wp)
    vals(73) = REAL(tdc%icldm_turb, wp)
    vals(74) = MERGE(1._wp, 0._wp, tdc%ltkesso)
    vals(75) = MERGE(1._wp, 0._wp, tdc%ltkecon)
    vals(76) = MERGE(1._wp, 0._wp, tdc%ltkeshs)
    vals(77) = MERGE(1._wp, 0._wp, tdc%ltkenst)
    vals(78) = MERGE(1._wp, 0._wp, tdc%loutshs)
    vals(79) = MERGE(1._wp, 0._wp, tdc%lcirflx)
    vals(80) = REAL(tdc%imode_frcsmot, wp)
  END SUBROUTINE oracle_cfg

  SUBROUTINE oracle_forcing_smoothing(factor, mode) BIND(C, name='oracle_forcing_smoothing')
    REAL(c_double), VALUE :: factor
    INTEGER(c_int), VALUE :: mode
    tdc%frcsmot = factor
    tdc%imode_frcsmot = mode
  END SUBROUTINE oracle_forcing_smoothing

  SUBROUTINE oracle_vert_smooth(nvec, nlev, i_st, i_en, k_tp, k_sf, factor, has_mask, use_mask, &
       cur_tend, disc_mom, smotfac) BIND(C, name='oracle_vert_smooth')
    INTEGER(c_int), VALUE :: nvec, nlev, i_st, i_en, k_tp, k_sf, has_mask, use_mask
    REAL(c_double), VALUE :: factor
    REAL(c_double), INTENT(INOUT) :: cur_tend(nvec,nlev)
    REAL(c_double), INTENT(IN) :: disc_mom(nvec,nlev)
    REAL(c_double), INTENT(IN), TARGET :: smotfac(nvec)
    REAL(wp), POINTER :: mask(:)
    LOGICAL, TARGET :: apply_mask
    LOGICAL, POINTER :: apply_mask_arg
    ! Fortran treats disassociated pointers passed to nonpointer optionals as absent.
    NULLIFY(mask, apply_mask_arg)
    IF (has_mask /= 0) mask => smotfac
    IF (use_mask >= 0) THEN
      apply_mask = use_mask /= 0
      apply_mask_arg => apply_mask
    END IF
    CALL vert_smooth(i_st, i_en, k_tp, k_sf, cur_tend, disc_mom, factor, mask, apply_mask_arg, .FALSE.)
  END SUBROUTINE oracle_vert_smooth

  ! turbtran as mo_nwp_turbtrans_interface.f90:548 (ntiles_total==1) when linit=0, and as
  ! mo_nwp_phy_init.f90:1663 when iini=1 (that call passes ladsshr=.FALSE.; the caller passes
  ! z0_waves=gz0 there, as ICON does).
  ! hhl(:,1:3), u..epr(:,1:2), tke/tkvm/tkvh/rcld(:,1:3) are the lowest-level slices.
  SUBROUTINE oracle_turbtran(nvec, ivstart, ivend, iini, ltkeinp, igz0inp, dt_tke, &
       l_pat, l_hori, hhl, fr_land, l_lake_i, l_sice_i, rlamh_fac, gz0, z0_waves, sai, urb_isa, &
       t_g, qv_s, ps, u, v, t, qv, qc, epr, tcm, tch, tvm, tvh, tfm, tfh, tfv, tkr, &
       tke, tkvm, tkvh, rcld, tketens, t_2m, qv_2m, td_2m, rh_2m, u_10m, v_10m, &
       shfl_s, qvfl_s, umfl_s, vmfl_s) BIND(C, name='oracle_turbtran')
    INTEGER(c_int), VALUE :: nvec, ivstart, ivend, iini, ltkeinp, igz0inp
    REAL(c_double), VALUE :: dt_tke
    REAL(c_double), INTENT(IN) :: l_pat(nvec), l_hori(nvec), hhl(nvec,3), fr_land(nvec), &
         rlamh_fac(nvec), z0_waves(nvec), sai(nvec), urb_isa(nvec), t_g(nvec), qv_s(nvec), &
         ps(nvec), u(nvec,2), v(nvec,2), t(nvec,2), qv(nvec,2), qc(nvec,2), epr(nvec,2), &
         tketens(nvec,1)
    INTEGER(c_int), INTENT(IN) :: l_lake_i(nvec), l_sice_i(nvec)
    REAL(c_double), INTENT(INOUT) :: gz0(nvec), tcm(nvec), tch(nvec), tvm(nvec), tvh(nvec), &
         tfm(nvec), tfh(nvec), tfv(nvec), tkr(nvec), tke(nvec,3), tkvm(nvec,3), tkvh(nvec,3), &
         rcld(nvec,3), t_2m(nvec), qv_2m(nvec), td_2m(nvec), rh_2m(nvec), u_10m(nvec), &
         v_10m(nvec), shfl_s(nvec), qvfl_s(nvec), umfl_s(nvec), vmfl_s(nvec)
    LOGICAL :: l_lake(nvec), l_sice(nvec)
    l_lake = l_lake_i /= 0
    l_sice = l_sice_i /= 0
    CALL turbtran(tdc=tdc, iini=iini, ltkeinp=(ltkeinp /= 0), igz0inp=igz0inp, &
         lsrflux=.TRUE., lnsfdia=.TRUE., lrunscm=.FALSE., &
         ladsshr=(tdc%rsur_sher > 0._wp .AND. iini /= 1), &
         dt_tke=dt_tke, nprv=1, ntur=1, ntim=1, nvec=nvec, ke=2, ke1=3, kcm=3, iblock=1, &
         ivstart=ivstart, ivend=ivend, l_pat=l_pat, l_hori=l_hori, hhl=hhl, fr_land=fr_land, &
         l_lake=l_lake, l_sice=l_sice, rlamh_fac=rlamh_fac, gz0=gz0, z0_waves=z0_waves, &
         sai=sai, urb_isa=urb_isa, t_g=t_g, qv_s=qv_s, ps=ps, u=u, v=v, t=t, qv=qv, qc=qc, &
         epr=epr, tcm=tcm, tch=tch, tvm=tvm, tvh=tvh, tfm=tfm, tfh=tfh, tfv=tfv, tkr=tkr, &
         tke=tke, tkvm=tkvm, tkvh=tkvh, rcld=rcld, tketens=tketens, t_2m=t_2m, qv_2m=qv_2m, &
         td_2m=td_2m, rh_2m=rh_2m, u_10m=u_10m, v_10m=v_10m, shfl_s=shfl_s, qvfl_s=qvfl_s, &
         umfl_s=umfl_s, vmfl_s=vmfl_s, lacc=.FALSE.)
  END SUBROUTINE oracle_turbtran

  ! turbdiff as mo_nwp_turbdiff_interface.f90:578 (runtime, iini=0) when linit=0, and as
  ! mo_nwp_phy_init.f90 'initialize COSMO turbulence scheme' (iini=1) when linit=1: the
  ! init call omits tkred_sfc*, hdef2/hdiv/dwdx/dwdy, ut_sso/vt_sso, tket_conv, tket_hshr,
  ! u/v/t_tens and the ldoexpcor/ldocirflx outputs, so they are not passed then.
  SUBROUTINE oracle_turbdiff(nvec, ke, ivstart, ivend, linit, ltkeinp, lrunsso, lruncnv, &
       dt_var, l_hori, hhl, dp0, gz0, l_pat, t_g, qv_s, ps, u, v, w, t, qv, qc, prs, rhoh, &
       rhon, epr, tvm, tvh, tfm, tfh, tfv, tkred_sfc, tkred_sfc_h, tke, tkvm, tkvh, tprn, rcld, &
       hdef2, hdiv, dwdx, dwdy, trop_mask, innertrop_mask, ut_sso, vt_sso, tket_conv, tket_hshr, &
       tketens, u_tens, v_tens, t_tens, zvari, edr_a, len_a, iflags) BIND(C, name='oracle_turbdiff')
    INTEGER(c_int), VALUE :: nvec, ke, ivstart, ivend, linit, ltkeinp, lrunsso, lruncnv
    REAL(c_double), VALUE :: dt_var
    REAL(c_double), INTENT(IN) :: l_hori(nvec), hhl(nvec,ke+1), dp0(nvec,ke), gz0(nvec), &
         l_pat(nvec), t_g(nvec), qv_s(nvec), ps(nvec), w(nvec,ke+1), qv(nvec,ke), qc(nvec,ke), &
         prs(nvec,ke), tvm(nvec), tvh(nvec), tkred_sfc(nvec), tkred_sfc_h(nvec), &
         hdef2(nvec,ke+1), hdiv(nvec,ke+1), dwdx(nvec,ke+1), dwdy(nvec,ke+1), trop_mask(nvec), &
         innertrop_mask(nvec), ut_sso(nvec,ke), vt_sso(nvec,ke), tket_conv(nvec,ke+1)
    REAL(c_double), INTENT(INOUT) :: u(nvec,ke), v(nvec,ke), t(nvec,ke), rhoh(nvec,ke), &
         epr(nvec,ke), rhon(nvec,ke+1), tfm(nvec), tfh(nvec), tfv(nvec), tke(nvec,ke+1), &
         tkvm(nvec,ke+1), tkvh(nvec,ke+1), tprn(nvec,ke+1), rcld(nvec,ke+1), &
         tket_hshr(nvec,ke+1), tketens(nvec,ke+1), u_tens(nvec,ke), v_tens(nvec,ke), &
         t_tens(nvec,ke), zvari(nvec,ke+1,0:ndim)
    ! associated as mo_nwp_turbdiff_interface.f90:367-372 does when ldiagnose_tke (vote T5b)
    REAL(c_double), INTENT(INOUT), TARGET :: edr_a(nvec,ke+1), len_a(nvec,ke+1)
    INTEGER(c_int), INTENT(OUT) :: iflags(2)
    REAL(wp), POINTER :: edr(:,:), len_scale(:,:)
    LOGICAL :: ldoexpcor, ldocirflx
    edr => edr_a
    len_scale => len_a
    ldoexpcor = .FALSE.
    ldocirflx = .FALSE.
    IF (linit /= 0) THEN
      CALL turbdiff(tdc=tdc, iini=1, ltkeinp=(ltkeinp /= 0), l3dturb=.FALSE., &
           lrunsso=(lrunsso /= 0), lruncnv=(lruncnv /= 0), lrunscm=.FALSE., &
           dt_var=dt_var, dt_tke=dt_var, nprv=1, ntur=1, ntim=1, nvec=nvec, ke=ke, ke1=ke+1, &
           kcm=ke+1, iblock=1, ivstart=ivstart, ivend=ivend, l_hori=l_hori, hhl=hhl, dp0=dp0, &
           gz0=gz0, l_pat=l_pat, t_g=t_g, qv_s=qv_s, ps=ps, u=u, v=v, w=w, t=t, qv=qv, qc=qc, &
           prs=prs, rhoh=rhoh, rhon=rhon, epr=epr, tvm=tvm, tvh=tvh, tfm=tfm, tfh=tfh, tfv=tfv, &
           tke=tke, tkvm=tkvm, tkvh=tkvh, tprn=tprn, rcld=rcld, trop_mask=trop_mask, &
           innertrop_mask=innertrop_mask, tketens=tketens, zvari=zvari, edr=edr, &
           tur_len_scale=len_scale)
    ELSE
      CALL turbdiff(tdc=tdc, iini=0, ltkeinp=.FALSE., l3dturb=.FALSE., &
           lrunsso=(lrunsso /= 0), lruncnv=(lruncnv /= 0), lrunscm=.FALSE., &
           ldoexpcor=ldoexpcor, ldocirflx=ldocirflx, &
           dt_var=dt_var, dt_tke=dt_var, nprv=1, ntur=1, ntim=1, nvec=nvec, ke=ke, ke1=ke+1, &
           kcm=ke+1, iblock=1, ivstart=ivstart, ivend=ivend, l_hori=l_hori, hhl=hhl, dp0=dp0, &
           gz0=gz0, l_pat=l_pat, t_g=t_g, qv_s=qv_s, ps=ps, u=u, v=v, w=w, t=t, qv=qv, qc=qc, &
           prs=prs, rhoh=rhoh, rhon=rhon, epr=epr, tvm=tvm, tvh=tvh, tfm=tfm, tfh=tfh, tfv=tfv, &
           tkred_sfc=tkred_sfc, tkred_sfc_h=tkred_sfc_h, tke=tke, tkvm=tkvm, tkvh=tkvh, &
           tprn=tprn, rcld=rcld, hdef2=hdef2, hdiv=hdiv, dwdx=dwdx, dwdy=dwdy, &
           trop_mask=trop_mask, innertrop_mask=innertrop_mask, ut_sso=ut_sso, vt_sso=vt_sso, &
           tket_conv=tket_conv, tket_hshr=tket_hshr, tketens=tketens, u_tens=u_tens, &
           v_tens=v_tens, t_tens=t_tens, zvari=zvari, edr=edr, tur_len_scale=len_scale)
    END IF
    iflags(1) = MERGE(1, 0, ldoexpcor)
    iflags(2) = MERGE(1, 0, ldocirflx)
  END SUBROUTINE oracle_turbdiff

  ! vertdiff as mo_nwp_turbdiff_interface.f90:673 (no extra tracers: ndtr=0).
  SUBROUTINE oracle_vertdiff(nvec, ke, ivstart, ivend, kstart_cloud, ldoexpcor, ldocirflx, &
       dt_var, hhl, t_g, qv_s, ps, u, v, t, qv, qc, prs, rhoh, rhon, epr, tvm, tvh, tkvm, tkvh, &
       u_tens, v_tens, t_tens, qv_tens, qc_tens, shfl_s, qvfl_s, zvari) &
       BIND(C, name='oracle_vertdiff')
    INTEGER(c_int), VALUE :: nvec, ke, ivstart, ivend, kstart_cloud, ldoexpcor, ldocirflx
    REAL(c_double), VALUE :: dt_var
    REAL(c_double), INTENT(IN) :: hhl(nvec,ke+1), t_g(nvec), qv_s(nvec), ps(nvec), &
         prs(nvec,ke), rhoh(nvec,ke), epr(nvec,ke)
    REAL(c_double), INTENT(INOUT) :: u(nvec,ke), v(nvec,ke), t(nvec,ke), qv(nvec,ke), &
         qc(nvec,ke), rhon(nvec,ke+1), tvm(nvec), tvh(nvec), tkvm(nvec,ke+1), tkvh(nvec,ke+1), &
         u_tens(nvec,ke), v_tens(nvec,ke), t_tens(nvec,ke), qv_tens(nvec,ke), qc_tens(nvec,ke), &
         shfl_s(nvec), qvfl_s(nvec), zvari(nvec,ke+1,0:ndim)
    TYPE(modvar) :: ptr(1)
    CALL vertdiff(tdc=tdc, itndcon=0, lentire=.TRUE., lsfluse=tdc%lsflcnd, lqvcrst=.FALSE., &
         lrunscm=.FALSE., ldoexpcor=(ldoexpcor /= 0), ldocirflx=(ldocirflx /= 0), &
         l3dflxout=.FALSE., dt_var=dt_var, nvec=nvec, ke=ke, ke1=ke+1, kcm=ke+1, &
         kstart_cloud=kstart_cloud, iblock=1, ivstart=ivstart, ivend=ivend, hhl=hhl, &
         t_g=t_g, qv_s=qv_s, ps=ps, u=u, v=v, t=t, qv=qv, qc=qc, prs=prs, rhoh=rhoh, &
         rhon=rhon, epr=epr, ptr=ptr, ndtr=0, tvm=tvm, tvh=tvh, tkvm=tkvm, tkvh=tkvh, &
         u_tens=u_tens, v_tens=v_tens, t_tens=t_tens, qv_tens=qv_tens, qc_tens=qc_tens, &
         shfl_s=shfl_s, qvfl_s=qvfl_s, zvari=zvari)
  END SUBROUTINE oracle_vertdiff

  ! The public PURE helpers of turb_utilities, elementwise.
  SUBROUTINE oracle_pure(nb, val1, val2, dep1, dep2, bnd, n, pres, temp, exner, psat) &
       BIND(C, name='oracle_pure')
    INTEGER(c_int), VALUE :: nb, n
    REAL(c_double), INTENT(IN) :: val1(nb), val2(nb), dep1(nb), dep2(nb), pres(n), temp(n)
    REAL(c_double), INTENT(OUT) :: bnd(nb), exner(n), psat(n)
    INTEGER :: i
    DO i = 1, nb
      bnd(i) = zbnd_val(val1(i), val2(i), dep1(i), dep2(i))
    END DO
    DO i = 1, n
      exner(i) = zexner(pres(i))
      psat(i) = zpsat_w(temp(i))
    END DO
  END SUBROUTINE oracle_pure

END MODULE icon_turb_oracle

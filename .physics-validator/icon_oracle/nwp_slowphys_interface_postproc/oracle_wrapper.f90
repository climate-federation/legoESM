! BIND(C) entries of the ICON 2026.10 slow-physics interface oracle (ForTress, CLAUDE.md RULE 6;
! .physics-validator/icon_oracle/nwp_slowphys_interface_postproc/RULES.md).
!
! NO ARITHMETIC IS TYPED HERE.  Every computing line is ICON's own, copied byte for byte by
! extract.py (sha256 per span in banked/extract_manifest.txt) and brought in with #include, or
! lives in the generated module slowphys_icon_x (nwp_cldcov_sanity_check, nwp_con_gust, zcldlim).
! This file only (1) declares local variables with the names and kinds ICON's routines give
! them, (2) copies the C arrays into the stub objects of stubs.f90 and back, (3) sets the loop
! bounds of one block (jb = 1, jg = 1, i_startidx = 1, i_endidx = nproma = ncol).
!
! Arrays are Fortran order (column, level); pure outputs arrive prefilled with NaN by the
! driver, so a cell ICON's lines never write stays NaN in the bank (RULES.md O6).
! Tracer slots: 1 qv, 2 qc, 3 qi, 4 qr, 5 qs.
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp, vp
  USE mo_physical_constants, ONLY: grav, alf, alv, als, cvd, cpd, tmelt, rd
  USE slowphys_stubs
  USE slowphys_icon_x, ONLY: zcldlim, nwp_con_gust, nwp_cldcov_sanity_check
  IMPLICIT NONE
CONTAINS

  ! ICON constants and the five scalars of mo_nwp_conv_interface.f90:188-192.
  SUBROUTINE oracle_constants(c) BIND(C, name="oracle_constants")
    REAL(c_double), INTENT(OUT) :: c(14)
    REAL(wp) :: ticeini, lfocvd, lvocvd, lsocvd, cpdocvd
#include "conv_const.inc"
    c = (/ grav, alf, alv, als, cvd, cpd, tmelt, rd, zcldlim, lfocvd, lvocvd, lsocvd, cpdocvd, ticeini /)
  END SUBROUTINE oracle_constants

  ! nwp_convection, inputs of cumastrn: mo_nwp_conv_interface.f90:284-347.
  SUBROUTINE oracle_conv_pre(ncol, nlev, kstart, inwp_turb, w, rho, tracer, ddt_tracer_adv, &
      & ddt_tracer_turb, ddt_temp_radsw, ddt_temp_radlw, ddt_temp_turb, ddt_temp_dyn, qhfl_s, shfl_s, &
      & z_omega_p, z_dtdqv, z_dtdt, z_dtdt_sv, z_plitot, z_qhfl, z_shfl) BIND(C, name="oracle_conv_pre")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, kstart, inwp_turb
    REAL(c_double), INTENT(IN) :: w(ncol,nlev+1), rho(ncol,nlev), tracer(ncol,nlev,5), &
      & ddt_tracer_adv(ncol,nlev,5), ddt_tracer_turb(ncol,nlev,5), ddt_temp_radsw(ncol,nlev), &
      & ddt_temp_radlw(ncol,nlev), ddt_temp_turb(ncol,nlev), ddt_temp_dyn(ncol,nlev), qhfl_s(ncol), shfl_s(ncol)
    REAL(c_double), INTENT(INOUT) :: z_omega_p(ncol,nlev), z_dtdqv(ncol,nlev), z_dtdt(ncol,nlev), &
      & z_dtdt_sv(ncol,nlev), z_plitot(ncol,nlev), z_qhfl(ncol,nlev+1), z_shfl(ncol,nlev+1)
    TYPE(t_nh_prog) :: p_prog, p_prog_rcf
    TYPE(t_nh_diag) :: p_diag
    TYPE(t_nwp_phy_diag) :: prm_diag
    TYPE(t_nwp_phy_tend) :: prm_nwp_tend
    INTEGER :: jk, jc, jb, jg, nlevp1, i_startidx, i_endidx
    jb = 1; jg = 1; nlevp1 = nlev + 1; i_startidx = 1; i_endidx = ncol; nproma = ncol
    kstart_moist(jg) = kstart
    atm_phy_nwp_config(jg)%inwp_turb = inwp_turb
    ALLOCATE(p_prog%w(ncol,nlevp1,1), p_prog%rho(ncol,nlev,1), p_prog_rcf%tracer(ncol,nlev,1,5), &
      & p_diag%ddt_tracer_adv(ncol,nlev,1,5), p_diag%ddt_temp_dyn(ncol,nlev,1), &
      & prm_nwp_tend%ddt_tracer_turb(ncol,nlev,1,5), prm_nwp_tend%ddt_temp_radsw(ncol,nlev,1), &
      & prm_nwp_tend%ddt_temp_radlw(ncol,nlev,1), prm_nwp_tend%ddt_temp_turb(ncol,nlev,1), &
      & prm_diag%qhfl_s(ncol,1), prm_diag%shfl_s(ncol,1))
    p_prog%w(:,:,1) = w; p_prog%rho(:,:,1) = rho; p_prog_rcf%tracer(:,:,1,:) = tracer
    p_diag%ddt_tracer_adv(:,:,1,:) = ddt_tracer_adv; p_diag%ddt_temp_dyn(:,:,1) = ddt_temp_dyn
    prm_nwp_tend%ddt_tracer_turb(:,:,1,:) = ddt_tracer_turb
    prm_nwp_tend%ddt_temp_radsw(:,:,1) = ddt_temp_radsw; prm_nwp_tend%ddt_temp_radlw(:,:,1) = ddt_temp_radlw
    prm_nwp_tend%ddt_temp_turb(:,:,1) = ddt_temp_turb
    prm_diag%qhfl_s(:,1) = qhfl_s; prm_diag%shfl_s(:,1) = shfl_s
#include "conv_pre.inc"
  END SUBROUTINE oracle_conv_pre

  ! nwp_convection, post-processing of cumastrn's output: mo_nwp_conv_interface.f90:654-814
  ! (constants :188-192).  lcompute_lpi / lcompute_lfd are ICON's SIZE() tests of the optional
  ! output fields (:256-260), passed in as flags.
  SUBROUTINE oracle_conv_post(ncol, nlev, kstart, inwp_gscp, ildetrain, ilpi, ilfd, z_dtdt, z_dtdt_sv, &
      & temp, rho, u, v, mtop_con, k850, k950, ktype, t_2m, rain_con_rate_3d, snow_con_rate_3d, &
      & z_ddspeed, lpi_con, mlpi_con, lfd_con, ddt_temp_pconv, ddt_tracer_pconv, lpi_con_max, &
      & mlpi_con_max, lfd_con_max, rain_con_rate, snow_con_rate, con_gust) BIND(C, name="oracle_conv_post")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, kstart, inwp_gscp, ildetrain, ilpi, ilfd
    REAL(c_double), INTENT(IN) :: z_dtdt(ncol,nlev), z_dtdt_sv(ncol,nlev), temp(ncol,nlev), rho(ncol,nlev), &
      & u(ncol,nlev), v(ncol,nlev), t_2m(ncol), rain_con_rate_3d(ncol,nlev+1), snow_con_rate_3d(ncol,nlev+1), &
      & z_ddspeed(ncol), lpi_con(ncol), mlpi_con(ncol), lfd_con(ncol)
    INTEGER(c_int), INTENT(IN) :: mtop_con(ncol), k850(ncol), k950(ncol), ktype(ncol)
    REAL(c_double), INTENT(INOUT) :: ddt_temp_pconv(ncol,nlev), ddt_tracer_pconv(ncol,nlev,5), &
      & lpi_con_max(ncol), mlpi_con_max(ncol), lfd_con_max(ncol), rain_con_rate(ncol), snow_con_rate(ncol), &
      & con_gust(ncol)
    TYPE(t_nh_prog) :: p_prog
    TYPE(t_nh_diag) :: p_diag
    TYPE(t_nwp_phy_diag) :: prm_diag
    TYPE(t_nwp_phy_tend) :: prm_nwp_tend
    INTEGER :: jk, jc, jb, jg, nlevp1, i_startidx, i_endidx
    INTEGER :: zk850, zk950
    REAL(wp) :: u850, u950, v850, v950
    REAL(wp) :: ticeini, lfocvd, lvocvd, lsocvd, wfac, cpdocvd
    LOGICAL :: lcompute_lpi, lcompute_lfd
    REAL(wp) :: convfac
    jb = 1; jg = 1; nlevp1 = nlev + 1; i_startidx = 1; i_endidx = ncol; nproma = ncol
    kstart_moist(jg) = kstart
    atm_phy_nwp_config(jg)%inwp_gscp = inwp_gscp
    atm_phy_nwp_config(jg)%ldetrain_conv_prec = (ildetrain /= 0)
    lcompute_lpi = (ilpi /= 0); lcompute_lfd = (ilfd /= 0)
    ALLOCATE(p_prog%rho(ncol,nlev,1), p_diag%temp(ncol,nlev,1), p_diag%u(ncol,nlev,1), p_diag%v(ncol,nlev,1), &
      & prm_nwp_tend%ddt_temp_pconv(ncol,nlev,1), prm_nwp_tend%ddt_tracer_pconv(ncol,nlev,1,5), &
      & prm_diag%mtop_con(ncol,1), prm_diag%k850(ncol,1), prm_diag%k950(ncol,1), prm_diag%ktype(ncol,1), &
      & prm_diag%t_2m(ncol,1), prm_diag%rain_con_rate_3d(ncol,nlevp1,1), prm_diag%snow_con_rate_3d(ncol,nlevp1,1), &
      & prm_diag%rain_con_rate(ncol,1), prm_diag%snow_con_rate(ncol,1), prm_diag%con_gust(ncol,1), &
      & prm_diag%lpi_con(ncol,1), prm_diag%mlpi_con(ncol,1), prm_diag%lfd_con(ncol,1), &
      & prm_diag%lpi_con_max(ncol,1), prm_diag%mlpi_con_max(ncol,1), prm_diag%lfd_con_max(ncol,1))
    p_prog%rho(:,:,1) = rho; p_diag%temp(:,:,1) = temp; p_diag%u(:,:,1) = u; p_diag%v(:,:,1) = v
    prm_nwp_tend%ddt_temp_pconv(:,:,1) = ddt_temp_pconv
    prm_nwp_tend%ddt_tracer_pconv(:,:,1,:) = ddt_tracer_pconv
    prm_diag%mtop_con(:,1) = mtop_con; prm_diag%k850(:,1) = k850; prm_diag%k950(:,1) = k950
    prm_diag%ktype(:,1) = ktype; prm_diag%t_2m(:,1) = t_2m
    prm_diag%rain_con_rate_3d(:,:,1) = rain_con_rate_3d; prm_diag%snow_con_rate_3d(:,:,1) = snow_con_rate_3d
    prm_diag%rain_con_rate(:,1) = rain_con_rate; prm_diag%snow_con_rate(:,1) = snow_con_rate
    prm_diag%con_gust(:,1) = con_gust
    prm_diag%lpi_con(:,1) = lpi_con; prm_diag%mlpi_con(:,1) = mlpi_con; prm_diag%lfd_con(:,1) = lfd_con
    prm_diag%lpi_con_max(:,1) = lpi_con_max; prm_diag%mlpi_con_max(:,1) = mlpi_con_max
    prm_diag%lfd_con_max(:,1) = lfd_con_max
#include "conv_const.inc"
#include "conv_post.inc"
    ddt_temp_pconv = prm_nwp_tend%ddt_temp_pconv(:,:,1)
    ddt_tracer_pconv = prm_nwp_tend%ddt_tracer_pconv(:,:,1,:)
    rain_con_rate = prm_diag%rain_con_rate(:,1); snow_con_rate = prm_diag%snow_con_rate(:,1)
    con_gust = prm_diag%con_gust(:,1)
    lpi_con_max = prm_diag%lpi_con_max(:,1); mlpi_con_max = prm_diag%mlpi_con_max(:,1)
    lfd_con_max = prm_diag%lfd_con_max(:,1)
  END SUBROUTINE oracle_conv_post

  ! nwp_gwdrag, SSO part: limit profile mo_nwp_gw_interface.f90:117-129, then :180-205 on the
  ! tendencies sso returned.
  SUBROUTINE oracle_sso_post(ncol, nlev, nshift_total, nvct, vct_a_in, ddt_u_sso, ddt_v_sso, ssolim_out) &
      & BIND(C, name="oracle_sso_post")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, nshift_total, nvct
    REAL(c_double), INTENT(IN) :: vct_a_in(nvct)
    REAL(c_double), INTENT(INOUT) :: ddt_u_sso(ncol,nlev), ddt_v_sso(ncol,nlev), ssolim_out(nlev)
    TYPE(t_patch) :: p_patch
    TYPE(t_nwp_phy_tend) :: prm_nwp_tend
    REAL(vp) :: ssolim(nlev), zf
    INTEGER :: jk, jc, jb, jks, i_startidx, i_endidx
    jb = 1; i_startidx = 1; i_endidx = ncol; nproma = ncol
    p_patch%nlev = nlev; p_patch%nlevp1 = nlev + 1; p_patch%nshift_total = nshift_total
    IF (ALLOCATED(vct_a)) DEALLOCATE(vct_a)
    ALLOCATE(vct_a(nvct), prm_nwp_tend%ddt_u_sso(ncol,nlev,1), prm_nwp_tend%ddt_v_sso(ncol,nlev,1))
    vct_a = vct_a_in
    prm_nwp_tend%ddt_u_sso(:,:,1) = ddt_u_sso; prm_nwp_tend%ddt_v_sso(:,:,1) = ddt_v_sso
#include "gw_ssolim.inc"
#include "gw_sso_post.inc"
    ssolim_out = ssolim
    ddt_u_sso = prm_nwp_tend%ddt_u_sso(:,:,1); ddt_v_sso = prm_nwp_tend%ddt_v_sso(:,:,1)
  END SUBROUTINE oracle_sso_post

  ! nwp_gwdrag, non-orographic part: mo_nwp_gw_interface.f90:255-277 on the tendencies
  ! gwdrag_wms returned.
  SUBROUTINE oracle_gwd_post(ncol, nlev, ddt_u_gwd, ddt_v_gwd) BIND(C, name="oracle_gwd_post")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev
    REAL(c_double), INTENT(INOUT) :: ddt_u_gwd(ncol,nlev), ddt_v_gwd(ncol,nlev)
    TYPE(t_nwp_phy_tend) :: prm_nwp_tend
    INTEGER :: jk, jc, jb, i_startidx, i_endidx
    jb = 1; i_startidx = 1; i_endidx = ncol; nproma = ncol
    ALLOCATE(prm_nwp_tend%ddt_u_gwd(ncol,nlev,1), prm_nwp_tend%ddt_v_gwd(ncol,nlev,1))
    prm_nwp_tend%ddt_u_gwd(:,:,1) = ddt_u_gwd; prm_nwp_tend%ddt_v_gwd(:,:,1) = ddt_v_gwd
#include "gw_gwd_post.inc"
    ddt_u_gwd = prm_nwp_tend%ddt_u_gwd(:,:,1); ddt_v_gwd = prm_nwp_tend%ddt_v_gwd(:,:,1)
  END SUBROUTINE oracle_gwd_post

  ! nwp_cldcov: reset above kstart_moist (mo_nwp_cldcov_interface.f90:229-240), then the call of
  ! nwp_cldcov_sanity_check (:434-447).  clc / tot_cld arrive holding the cloud scheme's output
  ! at levels kstart..nlev.  The scheme dispatch between the two spans writes those levels; only
  ! CASE (4) also sets tot_cld(qi) = 0 on every level (:420), the value the reset has put above.
  SUBROUTINE oracle_cldcov(ncol, nlev, kstart, tracer, clc, tot_cld) BIND(C, name="oracle_cldcov")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, kstart
    REAL(c_double), INTENT(IN) :: tracer(ncol,nlev,5)
    REAL(c_double), INTENT(INOUT) :: clc(ncol,nlev), tot_cld(ncol,nlev,3)
    TYPE(t_patch) :: patch
    TYPE(t_nh_prog) :: prog_rcf
    TYPE(t_nwp_phy_diag) :: prm_diag
    LOGICAL :: lacc
    INTEGER :: jc, jk, jb, jg, i_startidx, i_endidx
    jb = 1; jg = 1; i_startidx = 1; i_endidx = ncol; nproma = ncol; lacc = .FALSE.
    patch%nlev = nlev; patch%nlevp1 = nlev + 1
    kstart_moist(jg) = kstart
    ALLOCATE(prog_rcf%tracer(ncol,nlev,1,5), prm_diag%clc(ncol,nlev,1), prm_diag%tot_cld(ncol,nlev,1,3))
    prog_rcf%tracer(:,:,1,:) = tracer; prm_diag%clc(:,:,1) = clc; prm_diag%tot_cld(:,:,1,:) = tot_cld
#include "cldcov_reset.inc"
#include "cldcov_call.inc"
    clc = prm_diag%clc(:,:,1); tot_cld = prm_diag%tot_cld(:,:,1,:)
  END SUBROUTINE oracle_cldcov
END MODULE oracle_wrapper

! BIND(C) entry points for the compiled ICON oracle of the TKESV turbulence scheme
! (mo_turb_tkesv.f90), called through ctypes by run_oracle.py.
!
! Scalars by VALUE, arrays as explicit-shape column-major buffers owned by the caller.
! No arithmetic here: the wrapper sets ICON's run-time configuration variables, converts
! integer flags to LOGICAL and forwards to ICON's own routines.  turb_tkesv and
! init_turb_tkesv are called with the arguments ICON passes
! (mo_nwp_turbdiff_interface.f90:888-955, mo_nwp_phy_init.f90:1770-1790).
! INTENT(OUT) buffers are pre-filled by the caller, so elements ICON does not write keep
! the caller's sentinel.
MODULE tkesv_local_const          ! PARAMETERs local to turb_tkesv (prepare.py: ICON lines 791-799)
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
#include "tkesv_local_const.inc"
END MODULE tkesv_local_const

MODULE icon_tkesv_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_char, c_null_char
  USE mo_kind, ONLY: wp, vp, i4
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_physical_constants, ONLY: grav, cpd, rd, vtmpc1, rd_o_cpd, alvdcp, p0ref, rdv, o_m_rdv, tmelt
  USE mo_lookup_tables_constants, ONLY: c1es, c3les, c4les, c5les
  USE mo_thdyn_functions, ONLY: sat_pres_water, spec_humi, dqsatdT
  USE mo_turbdiff_config, ONLY: tkhmin, tkmmin, tkhmin_strat, tkmmin_strat
  USE mo_data_tkesv
  USE mo_turb_tkesv, ONLY: turb_tkesv, init_turb_tkesv, stabfun_tkesv_light, tridiag, coef_tridiag, &
       sgscld_b95, Pstab2_5, Qstab2_5, Rvd, cpd_o_rd
  USE mo_tkesv_instr, ONLY: put, reg_clear, reg, nreg, cnt, max_sites
  IMPLICIT NONE
  PRIVATE

  CHARACTER(len=9), PARAMETER :: bc(2) = ['Dirichlet', 'Neumann  ']

CONTAINS

  INTEGER(c_int) FUNCTION oracle_kinds_ok() BIND(C, name='oracle_kinds_ok')
    oracle_kinds_ok = MERGE(1, 0, wp == c_double .AND. vp == c_double .AND. i4 == c_int)
  END FUNCTION oracle_kinds_ok

  ! c3les, c4les, c5les are run-time variables (mo_atmo_nonhydrostatic.f90:331)
  INTEGER(c_int) FUNCTION oracle_satpres(itype) BIND(C, name='oracle_satpres')
    INTEGER(c_int), VALUE :: itype
    oracle_satpres = init_satpres_coeffs(INT(itype))
  END FUNCTION oracle_satpres

  ! tk > -1: set; the values before the call are returned (mo_turbdiff_config defaults first)
  SUBROUTINE oracle_tkmin(tk, was) BIND(C, name='oracle_tkmin')
    REAL(c_double), INTENT(IN) :: tk(4)
    REAL(c_double), INTENT(OUT) :: was(4)
    was = [tkhmin, tkmmin, tkhmin_strat, tkmmin_strat]
    IF (tk(1) < 0.0_c_double) RETURN
    tkhmin = tk(1) ; tkmmin = tk(2) ; tkhmin_strat = tk(3) ; tkmmin_strat = tk(4)
  END SUBROUTINE oracle_tkmin

  ! omit = 0: every optional argument, as ICON's interface plus tket_hshr; 1: no optional OUTPUT;
  ! 2: edr and tket_hshr only, tet_flux without vap_flux and liq_flux (no flux diagnostics);
  ! 11..14: leave out one group of required optional INPUTs, one per consistency check (:831-869)
  SUBROUTINE oracle_step(ie, ke, i_start, i_end, kstart_moist, ltmpcor, omit, dt, &
       hhl, rdz_half, rdz_full, ps, rho, epr, gz0, t_g, qv_s, shfl_s, qvfl_s, umfl_s, vmfl_s, &
       lbc_tt, lbc_tq, lbc_qt, lbc_qq, u, v, t, qv, qc, tke, tt, qq, qt, hdef2, hdiv, l_hori, dp0, &
       trop_mask, innertrop_mask, l_pat, tkred_sfc, tkred_sfc_h, ut_sso, vt_sso, tvm, &
       tkvm, tkvh, rcld, u_tens, v_tens, t_tens, qv_tens, qc_tens, tke_tens, tke_new, tt_new, qq_new, &
       qt_new, edr, tket_hshr, tet_flux, vap_flux, liq_flux) BIND(C, name='oracle_step')
    INTEGER(c_int), VALUE :: ie, ke, i_start, i_end, kstart_moist, ltmpcor, omit
    REAL(c_double), VALUE :: dt
    REAL(c_double), DIMENSION(ie, ke + 1), INTENT(IN) :: hhl, rdz_half, tke, tt, qq, qt, hdef2, hdiv
    REAL(c_double), DIMENSION(ie, ke), INTENT(IN) :: rdz_full, rho, epr, u, v, t, qv, qc, dp0, ut_sso, vt_sso
    REAL(c_double), DIMENSION(ie), INTENT(IN) :: ps, gz0, t_g, qv_s, shfl_s, qvfl_s, umfl_s, vmfl_s, &
         lbc_tt, lbc_tq, lbc_qt, lbc_qq, l_hori, trop_mask, innertrop_mask, l_pat, tkred_sfc, tkred_sfc_h
    REAL(c_double), INTENT(INOUT) :: tvm(ie)
    REAL(c_double), DIMENSION(ie, ke + 1), INTENT(INOUT) :: tkvm, tkvh, rcld, tke_tens, tke_new, tt_new, &
         qq_new, qt_new, edr, tket_hshr, tet_flux, vap_flux, liq_flux
    REAL(c_double), DIMENSION(ie, ke), INTENT(INOUT) :: u_tens, v_tens, t_tens, qv_tens, qc_tens
    LOGICAL :: lc
    lc = ltmpcor /= 0
    CALL reg_clear()
#define REQ ie, ke, i_start, i_end, kstart_moist, dt, hhl, rdz_half, rdz_full, ps, rho, epr, gz0, t_g, qv_s, shfl_s, qvfl_s, umfl_s, vmfl_s, lbc_tt, lbc_tq, lbc_qt, lbc_qq, u, v, t, qv, qc, tke, tt, qq, qt, lc, tkvm, tkvh, rcld, u_tens, v_tens, t_tens, qv_tens, qc_tens, tke_tens, tke_new, tt_new, qq_new, qt_new, tvm
#define HSHR hdef2=hdef2, hdiv=hdiv, l_hori=l_hori
#define SSO dp0=dp0, ut_sso=ut_sso, vt_sso=vt_sso
#define TRO l_pat=l_pat, tkred_sfc=tkred_sfc, tkred_sfc_h=tkred_sfc_h
#define STR trop_mask=trop_mask, innertrop_mask=innertrop_mask
    SELECT CASE (omit)
    CASE (0)
      CALL turb_tkesv(REQ, HSHR, SSO, TRO, STR, edr=edr, tket_hshr=tket_hshr, tet_flux=tet_flux, &
           vap_flux=vap_flux, liq_flux=liq_flux)
    CASE (1)
      CALL turb_tkesv(REQ, HSHR, SSO, TRO, STR)
    CASE (2)
      CALL turb_tkesv(REQ, HSHR, SSO, TRO, STR, edr=edr, tket_hshr=tket_hshr, tet_flux=tet_flux)
    CASE (11)
      CALL turb_tkesv(REQ, SSO, TRO, STR)
    CASE (12)
      CALL turb_tkesv(REQ, HSHR, TRO, STR)
    CASE (13)
      CALL turb_tkesv(REQ, HSHR, SSO, STR)
    CASE (14)
      CALL turb_tkesv(REQ, HSHR, SSO, TRO)
    CASE DEFAULT
      ERROR STOP 3
    END SELECT
  END SUBROUTINE oracle_step

  ! omit = 0: rcld, tkvm, tkvh (as ICON); 1: none; 2: tkvh only (:3226-3265 test them separately)
  SUBROUTINE oracle_init(ie, ke, i_start, i_end, omit, gz0, hhl, rdz_half, epr, u, v, t, qv, qc, &
       tke, tt, qt, qq, rcld, tkvm, tkvh) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: ie, ke, i_start, i_end, omit
    REAL(c_double), INTENT(IN) :: gz0(ie), hhl(ie, ke + 1), rdz_half(ie, ke + 1)
    REAL(c_double), DIMENSION(ie, ke), INTENT(IN) :: epr, u, v, t, qv, qc
    REAL(c_double), DIMENSION(ie, ke + 1), INTENT(INOUT) :: tke, tt, qt, qq, rcld, tkvm, tkvh
    SELECT CASE (omit)
    CASE (0)
      CALL init_turb_tkesv(ie, ke, i_start, i_end, gz0, hhl, rdz_half, epr, u, v, t, qv, qc, &
           tke, tt, qt, qq, rcld=rcld, tkvm=tkvm, tkvh=tkvh)
    CASE (1)
      CALL init_turb_tkesv(ie, ke, i_start, i_end, gz0, hhl, rdz_half, epr, u, v, t, qv, qc, tke, tt, qt, qq)
    CASE (2)
      CALL init_turb_tkesv(ie, ke, i_start, i_end, gz0, hhl, rdz_half, epr, u, v, t, qv, qc, &
           tke, tt, qt, qq, tkvh=tkvh)
    CASE DEFAULT
      ERROR STOP 3
    END SELECT
  END SUBROUTINE oracle_init

  SUBROUTINE oracle_thermo(n, temp, pres, es, qs, dqs) BIND(C, name='oracle_thermo')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: temp(n), pres(n)
    REAL(c_double), INTENT(INOUT) :: es(n), qs(n), dqs(n)
    es = sat_pres_water(temp)
    qs = spec_humi(es, pres)
    dqs = dqsatdT(qs, temp)
  END SUBROUTINE oracle_thermo

  SUBROUTINE oracle_stabfun(ie, ke, kst, c_eps_v, tke, length, s2, bvf, pt, tke2, stab_mom, stab_sclr, &
       stab_sclr_ng) BIND(C, name='oracle_stabfun')
    INTEGER(c_int), VALUE :: ie, ke, kst
    REAL(c_double), DIMENSION(ie, ke + 1), INTENT(IN) :: c_eps_v, tke, length, s2, bvf, pt
    REAL(c_double), DIMENSION(ie, ke + 1), INTENT(INOUT) :: tke2, stab_mom, stab_sclr, stab_sclr_ng
    CALL stabfun_tkesv_light(ie, ke, kst, 1, ie, c_eps_v, tke, length, s2, bvf, pt, tke2, stab_mom, &
         stab_sclr, stab_sclr_ng)
  END SUBROUTINE oracle_stabfun

  SUBROUTINE oracle_cloud(ie, ke, k_st_cld, svar, rcld, q_t, cld, q_l) BIND(C, name='oracle_cloud')
    INTEGER(c_int), VALUE :: ie, ke, k_st_cld
    REAL(c_double), DIMENSION(ie, ke), INTENT(IN) :: svar, rcld, q_t
    REAL(c_double), DIMENSION(ie, ke), INTENT(INOUT) :: cld, q_l
    CALL sgscld_b95(k_st_cld, ke, 1, ie, svar, rcld, q_t, cld, q_l)
  END SUBROUTINE oracle_cloud

  ! coef_tridiag followed by tridiag, as turb_tkesv calls them (fnonsta = impl = 1, upper
  ! boundary 'Dirichlet'); low: 1 'Dirichlet', 2 'Neumann'; tvm is passed as in the wind call
  SUBROUTINE oracle_solve(ie, ke, kst, grid, low, dt, hhl, coef, field, source, lin_term, rho_fl, rho_hl, &
       low_bc, upp_bc, tvm, a, b, c, f, y) BIND(C, name='oracle_solve')
    INTEGER(c_int), VALUE :: ie, ke, kst, grid, low
    REAL(c_double), VALUE :: dt
    REAL(c_double), DIMENSION(ie, ke + 1), INTENT(IN) :: hhl, coef, rho_hl
    REAL(c_double), DIMENSION(ie, ke), INTENT(IN) :: field, source, lin_term, rho_fl
    REAL(c_double), DIMENSION(ie), INTENT(IN) :: low_bc, upp_bc, tvm
    REAL(c_double), DIMENSION(ie, ke), INTENT(INOUT) :: a, b, c, f, y
    CALL coef_tridiag(ie=ie, ke=ke, k_st=kst, i_start=1, i_end=ie, dt=dt, fnonsta=1._wp, hhl=hhl, coef=coef, &
         field=field, source=source, lin_term=lin_term, rho_fl=rho_fl, rho_hl=rho_hl, &
         low_bc_type=TRIM(bc(low)), upp_bc_type='Dirichlet', low_bc=low_bc, upp_bc=upp_bc, grid=grid, &
         impl=1._wp, a=a, b=b, c=c, f=f, tvm=tvm)
    CALL tridiag(ie, ke, kst, 1, ie, a, b, c, f, y)
  END SUBROUTINE oracle_solve

  SUBROUTINE oracle_stab2_5(n, x, y, p, q) BIND(C, name='oracle_stab2_5')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: x(n), y(n)
    REAL(c_double), INTENT(INOUT) :: p(n), q(n)
    p = Pstab2_5(x, y)
    q = Qstab2_5(x, y)
  END SUBROUTINE oracle_stab2_5

  ! every constant the reached routines read, as compiled (PARAMETERs folded by gfortran,
  ! including the real powers), into the registry
  SUBROUTINE oracle_consts() BIND(C, name='oracle_consts')
    USE tkesv_local_const
    CALL reg_clear()
    CALL put('grav', grav) ; CALL put('cpd', cpd) ; CALL put('rd', rd) ; CALL put('vtmpc1', vtmpc1)
    CALL put('rd_o_cpd', rd_o_cpd) ; CALL put('alvdcp', alvdcp) ; CALL put('p0ref', p0ref)
    CALL put('Rvd', Rvd) ; CALL put('cpd_o_rd', cpd_o_rd)
    CALL put('rdv', rdv) ; CALL put('o_m_rdv', o_m_rdv) ; CALL put('tmelt', tmelt)
    CALL put('c1es', c1es) ; CALL put('c3les', c3les) ; CALL put('c4les', c4les) ; CALL put('c5les', c5les)
    CALL put('impl_tke', impl_tke) ; CALL put('impl_sv', impl_sv)
    CALL put('impl_meansclr', impl_meansclr) ; CALL put('impl_meanwind', impl_meanwind)
    CALL put('ftimesmth_var', ftimesmth_var) ; CALL put('ckappa_ts', ckappa_ts)
    CALL put('ctkedif_ts', ctkedif_ts) ; CALL put('ctkediss_ts', ctkediss_ts)
    CALL put('ctkedissssl_ts', ctkedissssl_ts) ; CALL put('cttdif_ts', cttdif_ts) ; CALL put('crtau_ts', crtau_ts)
    CALL put('cptrio_ts', cptrio_ts) ; CALL put('cptbu_ts', cptbu_ts) ; CALL put('clbuo_ts', clbuo_ts)
    CALL put('linfty_ts', linfty_ts) ; CALL put('lz0flag', lz0flag) ; CALL put('clc_diag_ts', clc_diag_ts)
    CALL put('q_crit_ts', q_crit_ts) ; CALL put('q_max_ts', q_max_ts) ; CALL put('q_crit_exp_ts', q_crit_exp_ts)
    CALL put('csmall_ts', csmall_ts) ; CALL put('tkemin_ts', tkemin_ts) ; CALL put('tkemax_ts', tkemax_ts)
    CALL put('ttvarmax_ts', ttvarmax_ts) ; CALL put('tau_ri_ref', tau_ri_ref) ; CALL put('cn2o3', cn2o3)
    CALL put('cmsfs1_ts', cmsfs1_ts) ; CALL put('cssfngbu_ts', cssfngbu_ts)
    CALL put('Ct1_ts', Ct1_ts) ; CALL put('Ct2_ts', Ct2_ts) ; CALL put('Ft_ts', Ft_ts) ; CALL put('Fu_ts', Fu_ts)
    CALL put('C1_ts', C1_ts) ; CALL put('C2_ts', C2_ts) ; CALL put('D_ts', D_ts) ; CALL put('H1_ts', H1_ts)
    CALL put('c1_lt', c1_lt) ; CALL put('c2_lt', c2_lt) ; CALL put('cu_lt', cu_lt) ; CALL put('cb_lt', cb_lt)
    CALL put('cs1_lt', cs1_lt) ; CALL put('cs2_lt', cs2_lt) ; CALL put('cl4S2N2_lt', cl4S2N2_lt)
    CALL put('a_m', a_m) ; CALL put('d_h', d_h) ; CALL put('d_m', d_m) ; CALL put('c_tke', c_tke)
    CALL put('c_m', c_m) ; CALL put('b_m', b_m) ; CALL put('d_2', d_2) ; CALL put('d_4', d_4) ; CALL put('d_5', d_5)
    CALL put('i_k_st', REAL(k_st, wp)) ; CALL put('i_niter_tke2', REAL(niter_tke2, wp))
    CALL put('i_sgscld', REAL(i_sgscld, wp)) ; CALL put('i_lengthtype', REAL(i_lengthtype, wp))
    CALL put('l_tkesv', MERGE(1._wp, 0._wp, l_tkesv)) ; CALL put('l_timesmth_var', MERGE(1._wp, 0._wp, l_timesmth_var))
    CALL put('l_sflight', MERGE(1._wp, 0._wp, l_sflight)) ; CALL put('l_inilight', MERGE(1._wp, 0._wp, l_inilight))
    CALL put('l_qtprog', MERGE(1._wp, 0._wp, l_qtprog)) ; CALL put('l_tclsflx', MERGE(1._wp, 0._wp, l_tclsflx))
    CALL put('l_tkmintro', MERGE(1._wp, 0._wp, l_tkmintro)) ; CALL put('l_tkminstr', MERGE(1._wp, 0._wp, l_tkminstr))
    CALL put('l_tkeshshr', MERGE(1._wp, 0._wp, l_tkeshshr)) ; CALL put('l_tkessso', MERGE(1._wp, 0._wp, l_tkessso))
    CALL put('l_tvm_sfcflx', MERGE(1._wp, 0._wp, l_tvm_sfcflx))
  END SUBROUTINE oracle_consts

  INTEGER(c_int) FUNCTION oracle_reg_n() BIND(C, name='oracle_reg_n')
    oracle_reg_n = nreg
  END FUNCTION oracle_reg_n

  SUBROUTINE oracle_reg_info(n, name, dims) BIND(C, name='oracle_reg_info')
    INTEGER(c_int), VALUE :: n
    CHARACTER(kind=c_char), INTENT(OUT) :: name(25)
    INTEGER(c_int), INTENT(OUT) :: dims(3)
    INTEGER :: i
    name = c_null_char
    DO i = 1, LEN_TRIM(reg(n)%name)
      name(i) = reg(n)%name(i:i)
    END DO
    dims = [SIZE(reg(n)%x, 1), SIZE(reg(n)%x, 2), reg(n)%k1]
  END SUBROUTINE oracle_reg_info

  SUBROUTINE oracle_reg_get(n, n1, n2, x) BIND(C, name='oracle_reg_get')
    INTEGER(c_int), VALUE :: n, n1, n2
    REAL(c_double), INTENT(OUT) :: x(n1, n2)
    x = reg(n)%x
  END SUBROUTINE oracle_reg_get

  SUBROUTINE oracle_census(n, out) BIND(C, name='oracle_census')
    INTEGER(c_int), VALUE :: n
    INTEGER(c_int), INTENT(OUT) :: out(3, n)
    IF (n > max_sites) ERROR STOP 4
    out = cnt(:, 1:n)
  END SUBROUTINE oracle_census

END MODULE icon_tkesv_oracle

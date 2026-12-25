! BIND(C) entries of the ICON 2026.10 upper-atmosphere drag / diffusion / inputs oracle (ForTress, CLAUDE.md RULE 6;
! .physics-validator/icon_oracle/upatmo_drag_diffusion_inputs/RULES.md).
!
! NO ARITHMETIC IS TYPED HERE.  iondrag, vdf_mol and fric_heat are ICON's unmodified modules.  Every other computing line
! is copied byte for byte by extract.py and brought in with #include.  This file only gives ICON's names to the C
! arrays, sets the loop bounds of one block (jb = 1) and turns "has_x = 0" into an absent optional argument.
!
! Arrays are (column, level), level 1 = model top.  Outputs arrive filled with -999 by the driver.
MODULE icon_upatmo_drag_oracle
  USE ISO_C_BINDING, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_impl_constants, ONLY: SUCCESS
  USE mo_physical_constants, ONLY: argas, avo, tmelt, rd, rv, cpd, cpv, cvd, vtmpc1, vtmpc2, rd_o_cpd, grav, amd, &
    &                              amo3, amo2, amo, amco2, amno, amn2
  USE mo_math_constants, ONLY: dbl_eps
  USE mo_turb_vdiff_params, ONLY: cvdifts
  USE mo_upatmo_impl_const, ONLY: isolvar, iUpatmoGrpId, iUpatmoPrcId, iUpatmoTendId, iUpatmoGasId, iUpatmoTracerId, &
    &                             iUpatmoExtdatId, iUpatmoGasMode, iThermdynCoupling
  USE mo_upatmo_phy_iondrag, ONLY: iondrag
  USE mo_upatmo_phy_vdfmol, ONLY: vdf_mol
  USE mo_upatmo_phy_fric, ONLY: fric_heat
  USE upatmo_stubs
  IMPLICIT NONE
  CHARACTER(LEN=*), PARAMETER :: routine = 'oracle'
#include "chem_par.inc"
CONTAINS

  ! Conversion factors of the six gases, from ICON's own configuration lines
  SUBROUTINE set_gas_factors(upatmo_nwp_phy_config)
    TYPE(t_upatmo_nwp_phy), INTENT(INOUT) :: upatmo_nwp_phy_config
    INTEGER :: jgas
#include "config_gas.inc"
  END SUBROUTINE set_gas_factors

  SUBROUTINE set_coupling(icoupling, upatmo_nwp_phy_config)
    INTEGER, INTENT(IN) :: icoupling
    TYPE(t_upatmo_nwp_phy), INTENT(INOUT) :: upatmo_nwp_phy_config
    TYPE(t_upatmo_phy_config) :: upatmo_phy_config
    upatmo_phy_config%nwp_thermdyn_cpl = icoupling
#include "config_cpl.inc"
  END SUBROUTINE set_coupling

  ! What the compiled library uses: option numbers, constants, factors per gas, coupling factors
  SUBROUTINE oracle_info(ok, ids, c, factors, coupling, invalid) BIND(C, name='oracle_info')
    INTEGER(c_int), INTENT(INOUT) :: ok(1), ids(14), invalid(1)
    REAL(c_double), INTENT(INOUT) :: c(21), factors(6,3), coupling(3)
    TYPE(t_upatmo_nwp_phy) :: cfg
    INTEGER :: j
#include "diag_ids.inc"
#include "diag_par.inc"
#include "interface_par.inc"
#include "update_par.inc"
    ok(1) = MERGE(1, 0, wp == c_double)
    ids = (/ isolvar%norm, isolvar%low, isolvar%high, isolvar%transient, iUpatmoGasId%o3, iUpatmoGasId%o2, iUpatmoGasId%o, &
      & iUpatmoGasId%co2, iUpatmoGasId%no, iUpatmoGasId%n2, igasDiag, ngas, SUCCESS, iThermdynCoupling%nitem /)
    c = (/ argas, avo, tmelt, rd, rv, cpd, cpv, cvd, vtmpc1, vtmpc2, rd_o_cpd, grav, amd, dbl_eps, cvdifts, zeroz, onez, &
      & effrswmin, inv_vtmpc1, cvd_o_cpd, eps /)
    CALL set_gas_factors(cfg)
    DO j = 1, ngas
      factors(j,:) = (/ cfg%gas(j)%vmr2mmr, cfg%gas(j)%mmr2vmr, cfg%gas(j)%mass2mol /)
    END DO
    DO j = 1, iThermdynCoupling%nitem
      CALL set_coupling(j, cfg)
      coupling(j) = cfg%thermdyn_cpl_fac
    END DO
    finish_called = .FALSE.
    CALL set_coupling(0, cfg)
    invalid(1) = MERGE(1, 0, finish_called)
  END SUBROUTINE oracle_info

  SUBROUTINE oracle_iondrag(kbdim, klev, jcs, jce, has_start, istart, has_end, iend, has_err, solvar_type, psteplen, &
      & lat, pum1, pvm1, pqm1, grav, pgeom1, pcp, pvom, pvol, ptte, ierr) BIND(C, name='oracle_iondrag')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, has_start, istart, has_end, iend, has_err, solvar_type
    REAL(c_double), VALUE :: psteplen
    REAL(c_double), INTENT(IN) :: lat(kbdim)
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: pum1, pvm1, pqm1, grav, pgeom1, pcp
    REAL(c_double), INTENT(INOUT), DIMENSION(kbdim,klev) :: pvom, pvol, ptte
    INTEGER(c_int), INTENT(INOUT), TARGET :: ierr(1)
    INTEGER(c_int), TARGET :: t_start, t_end
    INTEGER(c_int), POINTER :: p_start, p_end, p_err
    NULLIFY(p_start, p_end, p_err)
    t_start = istart; t_end = iend
    IF (has_start /= 0) p_start => t_start
    IF (has_end   /= 0) p_end => t_end
    IF (has_err   /= 0) p_err => ierr(1)
    CALL iondrag(jcs=jcs, jce=jce, kbdim=kbdim, klev=klev, solvar_type=solvar_type, psteplen=psteplen, lat=lat, pum1=pum1, &
      & pvm1=pvm1, pqm1=pqm1, grav=grav, pgeom1=pgeom1, pcp=pcp, pvom=pvom, pvol=pvol, ptte=ptte, opt_istartlev=p_start, &
      & opt_iendlev=p_end, opt_error=p_err)
  END SUBROUTINE oracle_iondrag

  SUBROUTINE oracle_vdfmol(kbdim, klev, jcs, jce, ktracer, has_start, istart, has_end, iend, has_err, psteplen, ptvm1, &
      & ptm1, pqm1, pum1, pvm1, papm1, paphm1, grav, amu, ptte, pvom, pvol, pqte, ierr) BIND(C, name='oracle_vdfmol')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, ktracer, has_start, istart, has_end, iend, has_err
    REAL(c_double), VALUE :: psteplen
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: ptvm1, ptm1, pum1, pvm1, papm1, grav, amu
    REAL(c_double), INTENT(IN) :: pqm1(kbdim,klev,ktracer), paphm1(kbdim,klev+1)
    REAL(c_double), INTENT(INOUT), DIMENSION(kbdim,klev) :: ptte, pvom, pvol
    REAL(c_double), INTENT(INOUT) :: pqte(kbdim,klev,ktracer)
    INTEGER(c_int), INTENT(INOUT), TARGET :: ierr(1)
    INTEGER(c_int), TARGET :: t_start, t_end
    INTEGER(c_int), POINTER :: p_start, p_end, p_err
    NULLIFY(p_start, p_end, p_err)
    t_start = istart; t_end = iend
    IF (has_start /= 0) p_start => t_start
    IF (has_end   /= 0) p_end => t_end
    IF (has_err   /= 0) p_err => ierr(1)
    CALL vdf_mol(jcs=jcs, jce=jce, kbdim=kbdim, klev=klev, ktracer=ktracer, psteplen=psteplen, ptvm1=ptvm1, ptm1=ptm1, &
      & pqm1=pqm1, pum1=pum1, pvm1=pvm1, papm1=papm1, paphm1=paphm1, grav=grav, amu=amu, ptte=ptte, pvom=pvom, pvol=pvol, &
      & pqte=pqte, opt_istartlev=p_start, opt_iendlev=p_end, opt_error=p_err)
  END SUBROUTINE oracle_vdfmol

  SUBROUTINE oracle_fric(kbdim, klev, jcs, jce, has_start, istart, has_end, iend, has_heatdiff, heatdiff, ptm1, ptvm1, &
      & pum1, pvm1, papm1, paphm1, grav, amu, cp, ptte_fc) BIND(C, name='oracle_fric')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, has_start, istart, has_end, iend, has_heatdiff, heatdiff
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: ptm1, ptvm1, pum1, pvm1, papm1, grav, amu, cp
    REAL(c_double), INTENT(IN) :: paphm1(kbdim,klev+1)
    REAL(c_double), INTENT(INOUT) :: ptte_fc(kbdim,klev)
    INTEGER(c_int), TARGET :: t_start, t_end
    LOGICAL, TARGET :: t_heatdiff
    INTEGER(c_int), POINTER :: p_start, p_end
    LOGICAL, POINTER :: p_heatdiff
    NULLIFY(p_start, p_end, p_heatdiff)
    t_start = istart; t_end = iend; t_heatdiff = heatdiff /= 0
    IF (has_start    /= 0) p_start => t_start
    IF (has_end      /= 0) p_end => t_end
    IF (has_heatdiff /= 0) p_heatdiff => t_heatdiff
    CALL fric_heat(jcs=jcs, jce=jce, kbdim=kbdim, klev=klev, ptm1=ptm1, ptvm1=ptvm1, pum1=pum1, pvm1=pvm1, papm1=papm1, &
      & paphm1=paphm1, grav=grav, amu=amu, cp=cp, ptte_fc=ptte_fc, opt_istartlev=p_start, opt_iendlev=p_end, &
      & opt_ldiss_from_heatdiff=p_heatdiff)
  END SUBROUTINE oracle_fric

  ! update_diagnostic_variables: dry air mass and heat capacity (mo_upatmo_phy_diag.f90:288-338)
  SUBROUTINE oracle_air(kbdim, klev, jcs, jce, has_kstart, kstart, tracer, airmass, mdry, cpair) BIND(C, name='oracle_air')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, has_kstart, kstart
    REAL(c_double), INTENT(IN) :: tracer(kbdim,klev,3), airmass(kbdim,klev)
    REAL(c_double), INTENT(INOUT), DIMENSION(kbdim,klev) :: mdry, cpair
    INTEGER(c_int), TARGET :: t_kstart
    INTEGER(c_int), POINTER :: p_kstart
    NULLIFY(p_kstart)
    t_kstart = kstart
    IF (has_kstart /= 0) p_kstart => t_kstart
    CALL air(p_kstart)
  CONTAINS
    SUBROUTINE air(opt_kstart_moist)
      INTEGER, OPTIONAL, INTENT(IN) :: opt_kstart_moist
      TYPE(t_nh_prog) :: p_prog_rcf
      TYPE(t_nh_diag) :: p_diag
      TYPE(t_upatmo_diag) :: prm_upatmo_diag
      REAL(wp), POINTER :: qv(:,:,:), qc(:,:,:), qi(:,:,:)
      INTEGER :: jb, jk, jc, nlev, kstart_moist, i_startidx, i_endidx
#include "diag_par.inc"
      jb = 1; nlev = klev; i_startidx = jcs; i_endidx = jce
      ALLOCATE(p_prog_rcf%tracer(kbdim,klev,1,3), p_diag%airmass_new(kbdim,klev,1), prm_upatmo_diag%mdry(kbdim,klev,1), &
        & prm_upatmo_diag%cpair(kbdim,klev,1))
      p_prog_rcf%tracer(:,:,1,:) = tracer; p_diag%airmass_new(:,:,1) = airmass
      prm_upatmo_diag%mdry(:,:,1) = mdry; prm_upatmo_diag%cpair(:,:,1) = cpair
#include "air_prepare.inc"
#include "air.inc"
      mdry = prm_upatmo_diag%mdry(:,:,1); cpair = prm_upatmo_diag%cpair(:,:,1)
      DEALLOCATE(p_prog_rcf%tracer, p_diag%airmass_new, prm_upatmo_diag%mdry, prm_upatmo_diag%cpair)
    END SUBROUTINE air
  END SUBROUTINE oracle_air

  ! update_diagnostic_variables: N2 as the rest, volume mixing ratios, columns (mo_upatmo_phy_diag.f90:349-353, :457-469,
  ! :518-520, :537-562).  gas is in and out: the N2 slot is overwritten, the others are the input profiles.
  SUBROUTINE oracle_gas(kbdim, klev, jcs, jce, gas_in, mdry, gas, vmr, col, cumcol) BIND(C, name='oracle_gas')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce
    REAL(c_double), INTENT(IN) :: gas_in(kbdim,klev,6), mdry(kbdim,klev)
    REAL(c_double), INTENT(INOUT), DIMENSION(kbdim,klev,6) :: gas, vmr, col, cumcol
#include "diag_ids.inc"
    TYPE(t_upatmo_diag) :: prm_upatmo_diag
    TYPE(t_upatmo_nwp_phy), TARGET :: cfg
    TYPE(t_upatmo_nwp_phy), POINTER :: upatmo_nwp
    REAL(wp), ALLOCATABLE :: opt_gas_vmr(:,:,:,:), opt_gas_col(:,:,:,:), opt_gas_cumcol(:,:,:,:)
    REAL(wp) :: mmr2vmr, mass2mol
    INTEGER :: jb, jk, jc, jgas, nlev, i_startidx, i_endidx
    jb = 1; nlev = klev; i_startidx = jcs; i_endidx = jce
    CALL set_gas_factors(cfg)
    upatmo_nwp => cfg
    ALLOCATE(prm_upatmo_diag%gas(kbdim,klev,1,ngas), prm_upatmo_diag%mdry(kbdim,klev,1), opt_gas_vmr(kbdim,klev,1,ngas), &
      & opt_gas_col(kbdim,klev,1,ngas), opt_gas_cumcol(kbdim,klev,1,ngas))
    prm_upatmo_diag%gas(:,:,1,:) = gas_in; prm_upatmo_diag%gas(:,:,1,igasDiag) = gas(:,:,igasDiag)
    prm_upatmo_diag%mdry(:,:,1) = mdry
    opt_gas_vmr(:,:,1,:) = vmr; opt_gas_col(:,:,1,:) = col; opt_gas_cumcol(:,:,1,:) = cumcol
#include "gas_start.inc"
    DO jgas = 1, ngas
      IF (jgas /= igasDiag) THEN
#include "gas_minus.inc"
      END IF
    END DO
    DO jgas = 1, ngas
#include "gas_factors.inc"
#include "gas_derive.inc"
    END DO
    gas = prm_upatmo_diag%gas(:,:,1,:)
    vmr = opt_gas_vmr(:,:,1,:); col = opt_gas_col(:,:,1,:); cumcol = opt_gas_cumcol(:,:,1,:)
    DEALLOCATE(prm_upatmo_diag%gas, prm_upatmo_diag%mdry)
  END SUBROUTINE oracle_gas

  ! init_upatmo_phy_nwp: gravity, molar mass, initial long-wave factor, short-wave efficiency factor
  ! (mo_upatmo_phy_setup.f90:187-194, :208-220, :227-240)
  SUBROUTINE oracle_setup(kbdim, klev, jcs, jce, chemheat, gradh, z_mc, grav_out, amd_out, sclrlw, effrsw) &
      & BIND(C, name='oracle_setup')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, chemheat
    REAL(c_double), INTENT(IN) :: gradh(klev), z_mc(kbdim,klev)
    REAL(c_double), INTENT(INOUT), DIMENSION(kbdim,klev) :: grav_out, amd_out, sclrlw, effrsw
    TYPE(t_upatmo), TARGET :: state
    TYPE(t_upatmo), POINTER :: prm_upatmo
    TYPE(t_nh_metrics) :: p_metrics
    REAL(wp) :: scale4effrsw, fac4effrsw
    LOGICAL :: lchemheat
    INTEGER :: jb, jk, jc, nlev, i_startidx, i_endidx
    jb = 1; nlev = klev; i_startidx = jcs; i_endidx = jce
    lchemheat = chemheat /= 0
    prm_upatmo => state
    ALLOCATE(prm_upatmo%diag%grav(kbdim,klev,1), prm_upatmo%diag%amd(kbdim,klev,1), prm_upatmo%diag%sclrlw(kbdim,klev,1), &
      & prm_upatmo%diag%effrsw(kbdim,klev,1), p_metrics%z_mc(kbdim,klev,1), p_metrics%deepatmo_gradh_mc(klev))
    p_metrics%z_mc(:,:,1) = z_mc; p_metrics%deepatmo_gradh_mc = gradh
    prm_upatmo%diag%grav(:,:,1) = grav_out; prm_upatmo%diag%amd(:,:,1) = amd_out
    prm_upatmo%diag%sclrlw(:,:,1) = sclrlw; prm_upatmo%diag%effrsw(:,:,1) = effrsw
#include "setup_factors.inc"
#include "setup_grav.inc"
#include "setup_effrsw.inc"
    grav_out = prm_upatmo%diag%grav(:,:,1); amd_out = prm_upatmo%diag%amd(:,:,1)
    sclrlw = prm_upatmo%diag%sclrlw(:,:,1); effrsw = prm_upatmo%diag%effrsw(:,:,1)
    DEALLOCATE(prm_upatmo%diag%grav, prm_upatmo%diag%amd, prm_upatmo%diag%sclrlw, prm_upatmo%diag%effrsw, p_metrics%z_mc, &
      & p_metrics%deepatmo_gradh_mc)
  END SUBROUTINE oracle_setup

  ! nwp_upatmo_interface: total temperature tendency (mo_nwp_upatmo_interface.f90:963-1035)
  SUBROUTINE oracle_merge(kbdim, klev, jcs, jce, on_imf, start_imf, end_imf, on_rad, start_rad, end_rad, vdfmol, fric, joule, &
      & srbc, nlte, euv, no, chemheat, effrsw, sclrlw, radsw, radlw, total) BIND(C, name='oracle_merge')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, on_imf, start_imf, end_imf, on_rad, start_rad, end_rad
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: vdfmol, fric, joule, srbc, nlte, euv, no, chemheat, effrsw, sclrlw, &
      & radsw, radlw
    REAL(c_double), INTENT(INOUT) :: total(kbdim,klev)
#include "interface_ids.inc"
#include "interface_par.inc"
    TYPE(t_upatmo), TARGET :: state
    TYPE(t_upatmo), POINTER :: prm_upatmo
    TYPE(t_nwp_phy_tend) :: prm_nwp_tend
    REAL(wp), ALLOCATABLE :: ddt_temp_tot(:,:,:)
    LOGICAL :: lgrp_accumulate(ngrp)
    INTEGER :: iendlev_grp(ngrp), istartlev_grp(ngrp)
    INTEGER :: jb, jk, jc, nlev, i_startidx, i_endidx
    jb = 1; nlev = klev; i_startidx = jcs; i_endidx = jce
    lgrp_accumulate(igrpIMF) = on_imf /= 0; istartlev_grp(igrpIMF) = start_imf; iendlev_grp(igrpIMF) = end_imf
    lgrp_accumulate(igrpRAD) = on_rad /= 0; istartlev_grp(igrpRAD) = start_rad; iendlev_grp(igrpRAD) = end_rad
    prm_upatmo => state
    ALLOCATE(ddt_temp_tot(kbdim,klev,1), prm_nwp_tend%ddt_temp_radsw(kbdim,klev,1), prm_nwp_tend%ddt_temp_radlw(kbdim,klev,1), &
      & state%diag%effrsw(kbdim,klev,1), state%diag%sclrlw(kbdim,klev,1), state%tend%ddt_temp_vdfmol(kbdim,klev,1), &
      & state%tend%ddt_temp_fric(kbdim,klev,1), state%tend%ddt_temp_joule(kbdim,klev,1), state%tend%ddt_temp_srbc(kbdim,klev,1), &
      & state%tend%ddt_temp_nlte(kbdim,klev,1), state%tend%ddt_temp_euv(kbdim,klev,1), state%tend%ddt_temp_no(kbdim,klev,1), &
      & state%tend%ddt_temp_chemheat(kbdim,klev,1))
    ddt_temp_tot(:,:,1) = total
    prm_nwp_tend%ddt_temp_radsw(:,:,1) = radsw; prm_nwp_tend%ddt_temp_radlw(:,:,1) = radlw
    state%diag%effrsw(:,:,1) = effrsw; state%diag%sclrlw(:,:,1) = sclrlw
    state%tend%ddt_temp_vdfmol(:,:,1) = vdfmol; state%tend%ddt_temp_fric(:,:,1) = fric
    state%tend%ddt_temp_joule(:,:,1) = joule; state%tend%ddt_temp_srbc(:,:,1) = srbc
    state%tend%ddt_temp_nlte(:,:,1) = nlte; state%tend%ddt_temp_euv(:,:,1) = euv
    state%tend%ddt_temp_no(:,:,1) = no; state%tend%ddt_temp_chemheat(:,:,1) = chemheat
#include "merge.inc"
    total = ddt_temp_tot(:,:,1)
    DEALLOCATE(prm_nwp_tend%ddt_temp_radsw, prm_nwp_tend%ddt_temp_radlw, state%diag%effrsw, state%diag%sclrlw, &
      & state%tend%ddt_temp_vdfmol, state%tend%ddt_temp_fric, state%tend%ddt_temp_joule, state%tend%ddt_temp_srbc, &
      & state%tend%ddt_temp_nlte, state%tend%ddt_temp_euv, state%tend%ddt_temp_no, state%tend%ddt_temp_chemheat)
  END SUBROUTINE oracle_merge

  ! nwp_upatmo_interface: Exner pressure tendency (mo_nwp_upatmo_interface.f90:1153, :1161-1198)
  SUBROUTINE oracle_exner(kbdim, klev, jcs, jce, use_temp, use_qx, icoupling, istart, iend, exner, temp, qv, temp_tot, qx_tot, &
      & total) BIND(C, name='oracle_exner')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, use_temp, use_qx, icoupling, istart, iend
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: exner, temp, qv, temp_tot, qx_tot
    REAL(c_double), INTENT(INOUT) :: total(kbdim,klev)
#include "interface_ids.inc"
#include "interface_par.inc"
    TYPE(t_upatmo_nwp_phy), TARGET :: cfg
    TYPE(t_upatmo_nwp_phy), POINTER :: upatmo_nwp
    TYPE(t_nh_prog) :: p_prog, p_prog_rcf
    TYPE(t_nh_diag) :: p_diag
    REAL(wp), ALLOCATABLE :: ddt_exner_tot(:,:,:), ddt_temp_tot(:,:,:), ddt_qx_tot(:,:,:)
    REAL(wp) :: thermdyn_cpl_fac
    LOGICAL :: lddt_tot(ntnd_2)
    INTEGER :: jb, jk, jc, i_startidx, i_endidx, istartlev_exner, iendlev_exner
    jb = 1; i_startidx = jcs; i_endidx = jce; istartlev_exner = istart; iendlev_exner = iend
    lddt_tot = .FALSE.; lddt_tot(itendTemp) = use_temp /= 0; lddt_tot(itendQx) = use_qx /= 0
    CALL set_coupling(icoupling, cfg)
    upatmo_nwp => cfg
    ALLOCATE(ddt_exner_tot(kbdim,klev,1), ddt_temp_tot(kbdim,klev,1), ddt_qx_tot(kbdim,klev,1), p_prog%exner(kbdim,klev,1), &
      & p_diag%temp(kbdim,klev,1), p_prog_rcf%tracer(kbdim,klev,1,1))
    ddt_exner_tot(:,:,1) = total; ddt_temp_tot(:,:,1) = temp_tot; ddt_qx_tot(:,:,1) = qx_tot
    p_prog%exner(:,:,1) = exner; p_diag%temp(:,:,1) = temp; p_prog_rcf%tracer(:,:,1,iqv) = qv
#include "exner_factor.inc"
#include "exner.inc"
    total = ddt_exner_tot(:,:,1)
    DEALLOCATE(p_prog%exner, p_diag%temp, p_prog_rcf%tracer)
  END SUBROUTINE oracle_exner

  ! nwp_upatmo_update: water vapour update (mo_nwp_upatmo_interface.f90:1817-1851)
  SUBROUTINE oracle_qv_update(kbdim, klev, jcs, jce, istart, iend, dt_loc, ddt_qv, airmass, qv, constrained) &
      & BIND(C, name='oracle_qv_update')
    INTEGER(c_int), VALUE :: kbdim, klev, jcs, jce, istart, iend
    REAL(c_double), VALUE :: dt_loc
    REAL(c_double), INTENT(IN), DIMENSION(kbdim,klev) :: ddt_qv, airmass
    REAL(c_double), INTENT(INOUT) :: qv(kbdim,klev)
    INTEGER(c_int), INTENT(INOUT) :: constrained(1)
#include "interface_ids.inc"
#include "update_par.inc"
    TYPE(t_nh_prog) :: p_prog_rcf
    TYPE(t_nh_diag) :: p_diag
    REAL(wp), ALLOCATABLE :: ddt_qv_tot(:,:,:)
    REAL(wp) :: mv(kbdim,klev), dmv(kbdim,klev), sum_dmv(kbdim), mv_tot(kbdim)
    LOGICAL :: lqvconstrained(1)
    INTEGER :: istartlev(ntnd_2), iendlev(ntnd_2)
    INTEGER :: jb, jk, jc, i_startidx, i_endidx
    jb = 1; i_startidx = jcs; i_endidx = jce; istartlev(itendQx) = istart; iendlev(itendQx) = iend
    lqvconstrained(:) = .FALSE.
    ALLOCATE(ddt_qv_tot(kbdim,klev,1), p_diag%airmass_new(kbdim,klev,1), p_prog_rcf%tracer(kbdim,klev,1,1))
    ddt_qv_tot(:,:,1) = ddt_qv; p_diag%airmass_new(:,:,1) = airmass; p_prog_rcf%tracer(:,:,1,iqv) = qv
#include "update.inc"
    qv = p_prog_rcf%tracer(:,:,1,iqv)
    constrained(1) = MERGE(1, 0, lqvconstrained(1))
    DEALLOCATE(p_diag%airmass_new, p_prog_rcf%tracer)
  END SUBROUTINE oracle_qv_update

END MODULE icon_upatmo_drag_oracle

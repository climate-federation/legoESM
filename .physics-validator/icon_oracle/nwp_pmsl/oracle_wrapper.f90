! BIND(C) entry points for the compiled ICON mean-sea-level-pressure oracle (via ctypes).
!
! Arrays are explicit-shape column-major buffers owned by the caller, in ICON's block
! layout: full levels (nproma, nlev, nblks), half levels (nproma, nlev+1, nblks),
! 2-D fields (nproma, nblks); level 1 = model top; the last block holds npromz columns.
! Every entry forwards to ICON's own routine with the arguments of ICON's caller
! (src/atm_dyn_iconam/mo_pp_tasks.f90:1143-1195, including its lacc values); the wrapper
! contains no arithmetic.  mo_nh_diagnose_pmsl is the real ICON module compiled whole;
! prepare_extrap / prepare_extrap_ifspp are the verbatim extract of mo_nh_vert_interp.f90
! (extract.py).  Outputs are INTENT(INOUT) here so that the caller's pre-fill (NaN,
! or -huge for integers) shows every slot ICON leaves unwritten.
MODULE icon_pmsl_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE, INTRINSIC :: iso_fortran_env, ONLY: error_unit
  USE mo_kind, ONLY: wp
  USE mo_physical_constants, ONLY: grav, rd, dtdz_standardatm
  USE mo_exception, ONLY: init_logger
  USE mo_parallel_config, ONLY: nproma
  USE mo_initicon_config, ONLY: zpbl1, zpbl2
  USE mo_io_config, ONLY: itype_pres_msl
  USE mo_nh_diagnose_pmsl, ONLY: diagnose_pmsl, diagnose_pmsl_gme, diagnose_pmsl_ifs
  USE pmsl_vert_interp_x, ONLY: prepare_extrap, prepare_extrap_ifspp, start_idx_diff_threshold
  IMPLICIT NONE
  PRIVATE

CONTAINS

  SUBROUTINE oracle_abort()
    ERROR STOP 'icon_pmsl_oracle: ICON called finish()'
  END SUBROUTINE oracle_abort

  ! 0 on success, -1 if wp /= c_double.  Registers the abort callback of ICON's finish().
  INTEGER(c_int) FUNCTION oracle_init() BIND(C, name='oracle_init')
    IF (wp /= c_double) THEN
      oracle_init = -1
      RETURN
    END IF
    CALL init_logger(0, .TRUE., error_unit, callback_abort=oracle_abort)
    oracle_init = 0
  END FUNCTION oracle_init

  ! ICON's own constants for the fixture generator (it builds exact ties from them).
  SUBROUTINE oracle_constants(grav_out, rd_out, dtdz_out) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(OUT) :: grav_out, rd_out, dtdz_out
    grav_out = grav
    rd_out = rd
    dtdz_out = dtdz_standardatm
  END SUBROUTINE oracle_constants

  ! The module variables ICON reads: mo_parallel_config nproma, mo_initicon_config
  ! zpbl1 / zpbl2 (initicon_nml, defaults 500 / 1000 m), mo_io_config itype_pres_msl.
  SUBROUTINE oracle_set(nproma_in, zpbl1_in, zpbl2_in, itype_pres_msl_in) BIND(C, name='oracle_set')
    INTEGER(c_int), VALUE :: nproma_in, itype_pres_msl_in
    REAL(c_double), VALUE :: zpbl1_in, zpbl2_in
    nproma = nproma_in
    zpbl1 = zpbl1_in
    zpbl2 = zpbl2_in
    itype_pres_msl = itype_pres_msl_in
  END SUBROUTINE oracle_set

  ! mo_pp_tasks.f90:1165-1169
  SUBROUTINE oracle_pmsl_gme(np, nlev, nblks, npromz, pres, pres_sfc, temp, z_ifc, pmsl) &
       BIND(C, name='oracle_pmsl_gme')
    INTEGER(c_int), VALUE :: np, nlev, nblks, npromz
    REAL(c_double), INTENT(IN) :: pres(np, nlev, nblks), pres_sfc(np, nblks), temp(np, nlev, nblks), &
         z_ifc(np, nlev+1, nblks)
    REAL(c_double), INTENT(INOUT) :: pmsl(np, nblks)
    CALL diagnose_pmsl_gme(pres, pres_sfc, temp, z_ifc, pmsl, nblks, npromz, nlev, lacc=.FALSE.)
  END SUBROUTINE oracle_pmsl_gme

  ! mo_pp_tasks.f90:1185-1188 (reads itype_pres_msl)
  SUBROUTINE oracle_prepare_extrap_ifspp(np, nlev, nblks, npromz, z_ifc, z_mc, kextrap, zextrap, &
       wfac_extrap) BIND(C, name='oracle_prepare_extrap_ifspp')
    INTEGER(c_int), VALUE :: np, nlev, nblks, npromz
    REAL(c_double), INTENT(IN) :: z_ifc(np, nlev+1, nblks), z_mc(np, nlev, nblks)
    INTEGER(c_int), INTENT(INOUT) :: kextrap(np, nblks)
    REAL(c_double), INTENT(INOUT) :: zextrap(np, nblks), wfac_extrap(np, nblks)
    CALL prepare_extrap_ifspp(z_ifc, z_mc, nblks, npromz, nlev, kextrap, zextrap, wfac_extrap, lacc=.TRUE.)
  END SUBROUTINE oracle_prepare_extrap_ifspp

  ! mo_pp_tasks.f90:1191-1195
  SUBROUTINE oracle_pmsl_ifs(np, nlev, nblks, npromz, method, pres_sfc, temp, z_ifc, wfac_extrap, &
       kextrap, zextrap, pmsl) BIND(C, name='oracle_pmsl_ifs')
    INTEGER(c_int), VALUE :: np, nlev, nblks, npromz, method
    REAL(c_double), INTENT(IN) :: pres_sfc(np, nblks), temp(np, nlev, nblks), z_ifc(np, nlev+1, nblks), &
         wfac_extrap(np, nblks), zextrap(np, nblks)
    INTEGER(c_int), INTENT(IN) :: kextrap(np, nblks)
    REAL(c_double), INTENT(INOUT) :: pmsl(np, nblks)
    CALL diagnose_pmsl_ifs(pres_sfc, temp, z_ifc, pmsl, nblks, npromz, nlev, wfac_extrap, kextrap, &
         zextrap, method, lacc=.TRUE.)
  END SUBROUTINE oracle_pmsl_ifs

  ! mo_pp_tasks.f90:1143-1147 (reads zpbl1, zpbl2)
  SUBROUTINE oracle_prepare_extrap(np, nlev, nblks, npromz, z_mc, kpbl1, wfacpbl1, kpbl2, wfacpbl2) &
       BIND(C, name='oracle_prepare_extrap')
    INTEGER(c_int), VALUE :: np, nlev, nblks, npromz
    REAL(c_double), INTENT(IN) :: z_mc(np, nlev, nblks)
    INTEGER(c_int), INTENT(INOUT) :: kpbl1(np, nblks), kpbl2(np, nblks)
    REAL(c_double), INTENT(INOUT) :: wfacpbl1(np, nblks), wfacpbl2(np, nblks)
    CALL prepare_extrap(z_mc, nblks, npromz, nlev, kpbl1, wfacpbl1, kpbl2, wfacpbl2, lacc=.TRUE.)
  END SUBROUTINE oracle_prepare_extrap

  ! mo_nh_vert_interp.f90:1098, :1227: the scan start of one block (np slots, the first nlen are columns)
  INTEGER(c_int) FUNCTION oracle_scan_start(np, nlev, nlen, threshold, z, z_reference) &
       BIND(C, name='oracle_scan_start')
    INTEGER(c_int), VALUE :: np, nlev, nlen
    REAL(c_double), VALUE :: threshold
    REAL(c_double), INTENT(IN) :: z(np, nlev), z_reference(np)
    oracle_scan_start = start_idx_diff_threshold(threshold, z, z_reference, nlen, nlev, lacc=.FALSE.)
  END FUNCTION oracle_scan_start

  ! mo_pp_tasks.f90:1150-1155 (reads zpbl1, zpbl2)
  SUBROUTINE oracle_pmsl_sai(np, nlev, nblks, npromz, z_target, extrapol_dist, pres, tempv, z_mc, &
       wfacpbl1, kpbl1, wfacpbl2, kpbl2, pmsl) BIND(C, name='oracle_pmsl_sai')
    INTEGER(c_int), VALUE :: np, nlev, nblks, npromz
    REAL(c_double), VALUE :: z_target, extrapol_dist
    REAL(c_double), INTENT(IN) :: pres(np, nlev, nblks), tempv(np, nlev, nblks), z_mc(np, nlev, nblks), &
         wfacpbl1(np, nblks), wfacpbl2(np, nblks)
    INTEGER(c_int), INTENT(IN) :: kpbl1(np, nblks), kpbl2(np, nblks)
    REAL(c_double), INTENT(INOUT) :: pmsl(np, nblks)
    CALL diagnose_pmsl(pres, tempv, z_mc, pmsl, nblks, npromz, nlev, wfacpbl1, kpbl1, wfacpbl2, kpbl2, &
         z_target, extrapol_dist, lacc=.TRUE.)
  END SUBROUTINE oracle_pmsl_sai

END MODULE icon_pmsl_oracle

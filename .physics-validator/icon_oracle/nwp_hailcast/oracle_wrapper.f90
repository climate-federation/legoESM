! hc_trace: what the lines inserted by trace.py call (the `trace` build only; unused in every other build).
! icon_hailcast_oracle: BIND(C) entry that points ICON's structures at the caller's buffers and calls
! hailstone_driver with the arguments of its only caller (mo_opt_nwp_diagnostics.f90:5494).  No real arithmetic.
! The six growth routines are private in ICON's module; the build makes their symbols global in the object file
! (objcopy) and run_oracle.py calls them directly, so ICON's file is compiled unchanged.
MODULE hc_trace
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_ptr, c_f_pointer
  IMPLICIT NONE
  REAL(c_double) :: hc_poison = 0.0_c_double
  REAL(c_double), POINTER :: col(:,:) => NULL(), start(:,:,:) => NULL(), step(:,:,:,:) => NULL(), fin(:,:,:) => NULL()
  INTEGER(c_int), POINTER :: nstep(:,:) => NULL()
CONTAINS
  SUBROUTINE hc_set(poison, nlev, ncol, maxstep, pcol, pstart, pstep, pfin, pn) BIND(C, name='hc_set')
    REAL(c_double), VALUE :: poison
    INTEGER(c_int), VALUE :: nlev, ncol, maxstep
    TYPE(c_ptr), VALUE :: pcol, pstart, pstep, pfin, pn
    hc_poison = poison
    CALL c_f_pointer(pcol,   col,   [2*nlev + 2, ncol])
    CALL c_f_pointer(pstart, start, [8, 5, ncol])
    CALL c_f_pointer(pstep,  step,  [21, maxstep, 5, ncol])
    CALL c_f_pointer(pfin,   fin,   [9, 5, ncol])
    CALL c_f_pointer(pn,     nstep, [5, ncol])
  END SUBROUTINE hc_set
  SUBROUTINE hc_column(jc, kbas, zbas, rwa, ria)
    INTEGER, INTENT(IN) :: jc, kbas
    REAL(c_double), INTENT(IN) :: zbas, rwa(:), ria(:)
    col(:, jc) = [REAL(kbas, c_double), zbas, rwa, ria]
  END SUBROUTINE hc_column
  SUBROUTINE hc_start(jc, hs, ifout, lev, r)
    INTEGER, INTENT(IN) :: jc, hs, ifout, lev
    REAL(c_double), INTENT(IN) :: r(6)
    start(:, hs, jc) = [REAL(ifout, c_double), REAL(lev, c_double), r]
  END SUBROUTINE hc_start
  SUBROUTINE hc_step(jc, hs, ifout, lev, itype, cloudon, r)
    INTEGER, INTENT(IN) :: jc, hs, ifout, lev, itype, cloudon
    REAL(c_double), INTENT(IN) :: r(17)
    nstep(hs, jc) = nstep(hs, jc) + 1
    step(:, nstep(hs, jc), hs, jc) = [REAL([ifout, lev, itype, cloudon], c_double), r]
  END SUBROUTINE hc_step
  SUBROUTINE hc_end(jc, hs, r)
    INTEGER, INTENT(IN) :: jc, hs
    REAL(c_double), INTENT(IN) :: r(9)
    fin(:, hs, jc) = r
  END SUBROUTINE hc_end
END MODULE hc_trace

MODULE icon_hailcast_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_ptr, c_f_pointer
  USE mo_kind,               ONLY: wp
  USE mo_impl_constants,     ONLY: min_rlcell, max_rlcell, min_rlcell_int, grf_bdywidth_c
  USE mo_physical_constants, ONLY: grav, rd, rv, alv, als, alf
  USE mo_math_constants,     ONLY: pi
  USE mo_parallel_config,    ONLY: nproma
  USE mo_model_domain,       ONLY: t_patch
  USE mo_nonhydro_types,     ONLY: t_nh_prog, t_nh_diag, t_nh_metrics
  USE mo_diag_hailcast,      ONLY: hailstone_driver
  IMPLICIT NONE
CONTAINS
  SUBROUTINE oracle_constants(ok, c) BIND(C, name='oracle_constants')
    INTEGER(c_int), INTENT(OUT) :: ok
    REAL(c_double), INTENT(OUT) :: c(7)
    ok = MERGE(1, 0, wp == c_double)
    c = [grav, rd, rv, alv, als, alf, pi]
  END SUBROUTINE oracle_constants

  ! Computed cells: block sb from column si, block eb up to column ei, all columns of the blocks between.
  ! f = tracer (ICON's order qv qc qi qr qs qg), rho, w, temp, pres, z_ifc, topography, wdur, dhail
  SUBROUTINE oracle_driver(np, nlev, nblks, sb, eb, si, ei, wdur_min, f) BIND(C, name='oracle_driver')
    INTEGER(c_int), VALUE :: np, nlev, nblks, sb, eb, si, ei
    REAL(c_double), VALUE :: wdur_min
    TYPE(c_ptr), INTENT(IN) :: f(9)
    TYPE(t_patch)      :: patch
    TYPE(t_nh_prog)    :: prog, prog_rcf     ! as in ICON: rho and w in one time level, the tracers in the other
    TYPE(t_nh_diag)    :: diag
    TYPE(t_nh_metrics) :: metrics
    REAL(wp), POINTER, CONTIGUOUS :: topo(:,:), wdur(:,:), dhail(:,:,:)
    nproma = np
    patch%nlev = nlev
    patch%nblks_c = nblks
    ALLOCATE(patch%cells%start_index(min_rlcell:max_rlcell), patch%cells%end_index(min_rlcell:max_rlcell), &
         &   patch%cells%start_block(min_rlcell:max_rlcell), patch%cells%end_block(min_rlcell:max_rlcell))
    patch%cells%start_index = -HUGE(1)
    patch%cells%end_index   = -HUGE(1)
    patch%cells%start_block = -HUGE(1)
    patch%cells%end_block   = -HUGE(1)
    patch%cells%start_index(grf_bdywidth_c+1) = si
    patch%cells%end_index  (min_rlcell_int)   = ei
    patch%cells%start_block(grf_bdywidth_c+1) = sb
    patch%cells%end_block  (min_rlcell_int)   = eb
    CALL c_f_pointer(f(1), prog_rcf%tracer, [np, nlev, nblks, 6])
    CALL c_f_pointer(f(2), prog%rho,        [np, nlev, nblks])
    CALL c_f_pointer(f(3), prog%w,          [np, nlev+1, nblks])
    CALL c_f_pointer(f(4), diag%temp,       [np, nlev, nblks])
    CALL c_f_pointer(f(5), diag%pres,       [np, nlev, nblks])
    CALL c_f_pointer(f(6), metrics%z_ifc,   [np, nlev+1, nblks])
    CALL c_f_pointer(f(7), topo,            [np, nblks])
    CALL c_f_pointer(f(8), wdur,            [np, nblks])
    CALL c_f_pointer(f(9), dhail,           [np, 5, nblks])
    CALL hailstone_driver(patch, metrics, prog, prog_rcf, diag, wdur, topo, wdur_min, dhail)
  END SUBROUTINE oracle_driver
END MODULE icon_hailcast_oracle

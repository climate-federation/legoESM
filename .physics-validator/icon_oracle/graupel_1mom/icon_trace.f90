! Branch / intermediate-value trace for the ICON graupel oracle (traced build only).
!
! instrument.py inserts, before every IF chain of the instrumented ICON files,
!   CALL trc_chain(id, i, k, [c1, c2, ..., cn])
! with ALL conditions of the chain (IF, ELSE IF ...) evaluated at chain entry.
! The taken arm is the first true condition (1..n), or n+1 (ELSE arm or
! fall-through when no ELSE exists).  Conditions are side-effect free
! comparisons, and no statement runs between the chain entry and the
! evaluation of any ELSE IF in the original, so the recorded arm is exactly
! the arm the original code takes.  Caveat: ELSE IF conditions are evaluated
! even when an earlier arm is taken; this is safe only for side-effect-free,
! always-defined conditions.  In the instrumented routines the ELSE IF
! conditions are integer/logical PARAMETER tests and sidep < 0
! (a local set just above), and the traced library must reproduce the
! pristine one bitwise on every fixture (run_oracle.py compare).
!
! It also inserts CALL trc_snap(stage, i, k, [v1, ..., vn]) at fixed anchors
! (see instrument.py SNAPS) to record intermediate values per (i, k).
!
! (i, k) = (0, 0) means "not cell-indexed" (chain outside the main column
! loop); such hits only increment the global counters.
MODULE icon_trace
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_long_long
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: trc_chain, trc_snap

  INTEGER, PARAMETER :: max_chain = 512, max_arm = 8, max_stage = 8, max_var = 40

  INTEGER(c_long_long), SAVE :: arm_count(max_arm, max_chain) = 0
  INTEGER(c_int), ALLOCATABLE, SAVE :: arm_map(:, :, :)        ! (max_chain, nv, nk), 0 = not visited
  REAL(c_double), ALLOCATABLE, SAVE :: snap(:, :, :, :)        ! (max_var, max_stage, nv, nk)
  INTEGER, SAVE :: nv = 0, nk = 0

CONTAINS

  ! cellwise = 0: global arm counters only (large inputs); per-cell maps are then empty.
  SUBROUTINE trc_reset(nvec, ke, cellwise) BIND(C, name='trc_reset')
    INTEGER(c_int), VALUE :: nvec, ke, cellwise
    nv = MERGE(nvec, 0, cellwise /= 0)
    nk = MERGE(ke, 0, cellwise /= 0)
    arm_count = 0
    IF (ALLOCATED(arm_map)) DEALLOCATE (arm_map)
    IF (ALLOCATED(snap)) DEALLOCATE (snap)
    ALLOCATE (arm_map(max_chain, nv, nk), snap(max_var, max_stage, nv, nk))
    arm_map = 0
    snap = TRANSFER(INT(Z'7FF8DEAD00000000', c_long_long), 0.0_c_double)  ! quiet NaN = never written
  END SUBROUTINE trc_reset

  SUBROUTINE trc_chain(id, i, k, c)
    INTEGER, INTENT(IN) :: id, i, k
    LOGICAL, INTENT(IN) :: c(:)
    INTEGER :: j, arm
    IF (id < 1 .OR. id > max_chain .OR. SIZE(c) + 1 > max_arm) ERROR STOP 'icon_trace: chain id/arm overflow'
    arm = SIZE(c) + 1
    DO j = 1, SIZE(c)
      IF (c(j)) THEN
        arm = j
        EXIT
      END IF
    END DO
    arm_count(arm, id) = arm_count(arm, id) + 1
    IF (ALLOCATED(arm_map) .AND. i >= 1 .AND. i <= nv .AND. k >= 1 .AND. k <= nk) arm_map(id, i, k) = arm
  END SUBROUTINE trc_chain

  SUBROUTINE trc_snap(stage, i, k, v)
    INTEGER, INTENT(IN) :: stage, i, k
    REAL(c_double), INTENT(IN) :: v(:)
    IF (stage < 1 .OR. stage > max_stage .OR. SIZE(v) > max_var) ERROR STOP 'icon_trace: snap overflow'
    IF (ALLOCATED(snap) .AND. i >= 1 .AND. i <= nv .AND. k >= 1 .AND. k <= nk) snap(1:SIZE(v), stage, i, k) = v
  END SUBROUTINE trc_snap

  SUBROUTINE trc_get(counts, amap, snaps) BIND(C, name='trc_get')
    INTEGER(c_long_long), INTENT(OUT) :: counts(max_arm, max_chain)
    INTEGER(c_int), INTENT(OUT) :: amap(max_chain, nv, nk)
    REAL(c_double), INTENT(OUT) :: snaps(max_var, max_stage, nv, nk)
    counts = arm_count
    amap = arm_map
    snaps = snap
  END SUBROUTINE trc_get

  SUBROUTINE trc_dims(d) BIND(C, name='trc_dims')
    INTEGER(c_int), INTENT(OUT) :: d(4)
    d = [max_chain, max_arm, max_stage, max_var]
  END SUBROUTINE trc_dims

END MODULE icon_trace

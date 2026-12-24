! Stand-ins for the TKESV oracle (RULES.md).  No ICON arithmetic here.
!   mo_exception    : the one framework routine mo_turb_tkesv USEs (finish: stop with an error).
!   mo_tkesv_instr  : registry the wrapper reads back (names + arrays), and, for the
!                     instrumented build only (prepare.py), MIN / MAX / MERGE with a count of
!                     which operand is returned.  The banked outputs come from the build whose
!                     source does not call the counting functions.
MODULE mo_exception
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: finish
CONTAINS
  SUBROUTINE finish(name, text)
    CHARACTER(len=*), INTENT(IN) :: name, text
    WRITE (*, *) 'FINISH ', TRIM(name), ': ', TRIM(text)
    ERROR STOP 1
  END SUBROUTINE finish
END MODULE mo_exception

MODULE mo_tkesv_instr
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: trc, put, reg_clear, reg, nreg, cmax, cmin, cmrg, cnt, max_sites

  TYPE t_entry
    CHARACTER(len=24) :: name = ' '
    INTEGER :: k1 = 1                       ! first level stored (1-based)
    REAL(wp), ALLOCATABLE :: x(:, :)
  END TYPE t_entry
  INTEGER, PARAMETER :: max_reg = 256, max_sites = 400
  TYPE(t_entry) :: reg(max_reg)
  INTEGER :: nreg = 0
  ! cnt(1,:): first operand returned; cnt(2,:): second (or a NaN involved); cnt(3,:): equal operands
  INTEGER :: cnt(3, max_sites) = 0

  INTERFACE cmax
    MODULE PROCEDURE cmax_r, cmax_i
  END INTERFACE cmax
  INTERFACE cmin
    MODULE PROCEDURE cmin_r, cmin_i, cmin_r3
  END INTERFACE cmin
  INTERFACE cmrg
    MODULE PROCEDURE cmrg_r, cmrg_i
  END INTERFACE cmrg
CONTAINS
  SUBROUTINE reg_clear()
    INTEGER :: n
    DO n = 1, nreg
      DEALLOCATE (reg(n)%x)
    END DO
    nreg = 0
  END SUBROUTINE reg_clear

  SUBROUTINE trc(name, a, k1, k2)           ! levels k1..k2 of a local array
    CHARACTER(len=*), INTENT(IN) :: name
    REAL(wp), INTENT(IN) :: a(:, :)
    INTEGER, INTENT(IN) :: k1, k2
    IF (nreg == max_reg) ERROR STOP 2
    nreg = nreg + 1
    reg(nreg)%name = name
    reg(nreg)%k1 = k1
    ALLOCATE (reg(nreg)%x(SIZE(a, 1), k2 - k1 + 1))
    reg(nreg)%x(:, :) = a(:, k1:k2)
  END SUBROUTINE trc

  SUBROUTINE put(name, v)                   ! one scalar
    CHARACTER(len=*), INTENT(IN) :: name
    REAL(wp), INTENT(IN) :: v
    REAL(wp) :: a(1, 1)
    a = v
    CALL trc(name, a, 1, 1)
  END SUBROUTINE put

  SUBROUTINE tally(id, first, tie)
    INTEGER, INTENT(IN) :: id
    LOGICAL, INTENT(IN) :: first, tie
    INTEGER :: j
    j = MERGE(3, MERGE(1, 2, first), tie)
    cnt(j, id) = cnt(j, id) + 1
  END SUBROUTINE tally

  REAL(wp) FUNCTION cmax_r(id, a, b)
    INTEGER, INTENT(IN) :: id
    REAL(wp), INTENT(IN) :: a, b
    CALL tally(id, a > b, a == b)
    cmax_r = MAX(a, b)
  END FUNCTION cmax_r
  INTEGER FUNCTION cmax_i(id, a, b)
    INTEGER, INTENT(IN) :: id, a, b
    CALL tally(id, a > b, a == b)
    cmax_i = MAX(a, b)
  END FUNCTION cmax_i
  REAL(wp) FUNCTION cmin_r(id, a, b)
    INTEGER, INTENT(IN) :: id
    REAL(wp), INTENT(IN) :: a, b
    CALL tally(id, a < b, a == b)
    cmin_r = MIN(a, b)
  END FUNCTION cmin_r
  REAL(wp) FUNCTION cmin_r3(id, a, b, c)    ! only in an arm ICON's PARAMETERs switch off
    INTEGER, INTENT(IN) :: id
    REAL(wp), INTENT(IN) :: a, b, c
    CALL tally(id, a < MIN(b, c), a == MIN(b, c))
    cmin_r3 = MIN(a, b, c)
  END FUNCTION cmin_r3
  INTEGER FUNCTION cmin_i(id, a, b)
    INTEGER, INTENT(IN) :: id, a, b
    CALL tally(id, a < b, a == b)
    cmin_i = MIN(a, b)
  END FUNCTION cmin_i
  REAL(wp) FUNCTION cmrg_r(id, t, f, mask)  ! MERGE: first = the mask is true
    INTEGER, INTENT(IN) :: id
    REAL(wp), INTENT(IN) :: t, f
    LOGICAL, INTENT(IN) :: mask
    CALL tally(id, mask, .FALSE.)
    cmrg_r = MERGE(t, f, mask)
  END FUNCTION cmrg_r
  INTEGER FUNCTION cmrg_i(id, t, f, mask)
    INTEGER, INTENT(IN) :: id, t, f
    LOGICAL, INTENT(IN) :: mask
    CALL tally(id, mask, .FALSE.)
    cmrg_i = MERGE(t, f, mask)
  END FUNCTION cmrg_i
END MODULE mo_tkesv_instr

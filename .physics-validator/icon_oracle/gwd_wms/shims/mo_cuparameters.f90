! Shim (oracle build only): data_gwd reads lhook / dr_hook from mo_cuparameters.
MODULE mo_cuparameters
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  LOGICAL :: lhook = .FALSE.
CONTAINS
  SUBROUTINE dr_hook(name, k, handle)
    CHARACTER(LEN=*), INTENT(IN) :: name
    INTEGER, INTENT(IN) :: k
    REAL(wp), INTENT(INOUT) :: handle
  END SUBROUTINE dr_hook
END MODULE mo_cuparameters

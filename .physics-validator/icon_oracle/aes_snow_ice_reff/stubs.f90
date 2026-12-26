! Stand-in for ICON's mo_exception in the standalone oracle build. mo_cloud_mig_config
! (needed by mo_aes_graupel) uses `message` and `print_value` only inside
! print_cloud_mig_config, which this oracle never calls. No arithmetic.
MODULE mo_exception
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: message, print_value
CONTAINS
  SUBROUTINE message(name, text)
    CHARACTER(LEN=*), INTENT(IN) :: name, text
  END SUBROUTINE message
  SUBROUTINE print_value(label, value)
    CHARACTER(LEN=*), INTENT(IN) :: label
    REAL(wp), INTENT(IN) :: value
  END SUBROUTINE print_value
END MODULE mo_exception

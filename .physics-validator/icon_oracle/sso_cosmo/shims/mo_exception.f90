! Shim (oracle build only): mo_sso_cosmo USEs message but never calls it.
MODULE mo_exception
  IMPLICIT NONE
CONTAINS
  SUBROUTINE message(name, text)
    CHARACTER(LEN=*), INTENT(IN) :: name, text
  END SUBROUTINE message
END MODULE mo_exception

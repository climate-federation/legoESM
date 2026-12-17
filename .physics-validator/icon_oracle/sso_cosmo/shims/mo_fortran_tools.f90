! Shim (oracle build only): host execution (lacc = .FALSE.), as fortran-support's
! set_acc_host_or_device without OpenACC.
MODULE mo_fortran_tools
  IMPLICIT NONE
CONTAINS
  SUBROUTINE set_acc_host_or_device(lzacc, lacc)
    LOGICAL, INTENT(OUT) :: lzacc
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
    lzacc = .FALSE.
    IF (PRESENT(lacc)) lzacc = lacc
  END SUBROUTINE set_acc_host_or_device
END MODULE mo_fortran_tools

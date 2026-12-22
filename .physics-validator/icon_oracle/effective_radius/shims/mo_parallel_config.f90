! Oracle shim (vote E5): mo_reff_main USEs nproma but never reads it.
! Declaration copied from ICON's configure_model/mo_parallel_config.f90:45.
MODULE mo_parallel_config
  IMPLICIT NONE
  PUBLIC
  INTEGER  :: nproma = 0              ! inner loop length/vector length
END MODULE mo_parallel_config

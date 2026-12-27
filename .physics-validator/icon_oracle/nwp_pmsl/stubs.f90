! Stand-ins for the three ICON configuration modules the oracle sources USE (vote Q2).
! They hold VARIABLES only, set by oracle_wrapper.f90 (oracle_set); no arithmetic.
! Names and types are ICON 2026.10's: mo_parallel_config.f90 (nproma),
! mo_initicon_config.f90:99 (zpbl1, zpbl2), mo_io_config.f90:72 (itype_pres_msl).
! mo_exception and mo_fortran_tools are the real fortran-support library.
MODULE mo_parallel_config
  IMPLICIT NONE
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_initicon_config
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp) :: zpbl1 = 0._wp, zpbl2 = 0._wp
END MODULE mo_initicon_config

MODULE mo_io_config
  IMPLICIT NONE
  INTEGER :: itype_pres_msl = 0
END MODULE mo_io_config

! Shim (oracle build only): ICON's namelist defaults (mo_nwp_tuning_nml.f90:466-467);
! the wrapper may overwrite them before calling sugwwms.
MODULE mo_nwp_tuning_config
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp) :: tune_gfluxlaun = 2.50e-3_wp
  REAL(wp) :: tune_gcstar = 1.0_wp
END MODULE mo_nwp_tuning_config

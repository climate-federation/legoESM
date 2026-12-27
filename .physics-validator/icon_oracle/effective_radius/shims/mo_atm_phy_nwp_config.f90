! Oracle shim (vote E5): the one symbol mo_reff_main reads from ICON's
! configure_model/mo_atm_phy_nwp_config.f90 (line 256), value copied verbatim.
! The real module pulls in the patch, time and MPI trees.
MODULE mo_atm_phy_nwp_config
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
  REAL(KIND=wp), PARAMETER :: zcldlim  = 1.0e-8_wp !< threshold of cloud water/ice for cloud cover  (kg/kg)
END MODULE mo_atm_phy_nwp_config

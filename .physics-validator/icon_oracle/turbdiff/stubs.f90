! Minimal stand-ins for ICON modules the turbulence sources USE only for
! configuration flags or MPI ids.  Values are ICON 2026.10 namelist defaults:
! mo_lnd_nwp_nml.f90:298,305,310,319,323 and mo_nwp_phy_nml.f90:356.
MODULE mo_mpi
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: get_my_icon_mpi_id
CONTAINS
  INTEGER FUNCTION get_my_icon_mpi_id()
    get_my_icon_mpi_id = 0
  END FUNCTION get_my_icon_mpi_id
END MODULE mo_mpi

MODULE mo_lnd_nwp_config
  IMPLICIT NONE
  LOGICAL :: lterra_urb = .FALSE.
  INTEGER :: itype_kbmo = 2
  INTEGER :: itype_eisa = 3
  LOGICAL :: lseaice    = .TRUE.
  LOGICAL :: llake      = .TRUE.
END MODULE mo_lnd_nwp_config

MODULE mo_atm_phy_nwp_config
  IMPLICIT NONE
  LOGICAL :: lcuda_graph_turb_tran = .FALSE.
END MODULE mo_atm_phy_nwp_config

! Stand-ins for the ICON framework modules named in the USE list of mo_diag_hailcast.f90 that cannot be built without
! the whole model.  Each holds only the symbols and type components that are read (types as in
! ../nwp_opt_diag_hail_radar/stubs.f90, reduced); no arithmetic.  mo_kind, mo_impl_constants, mo_physical_constants,
! mo_math_constants and mo_loopindices are ICON's own files.
MODULE mo_run_config
  IMPLICIT NONE
  INTEGER :: iqv = 1, iqc = 2, iqi = 3, iqr = 4, iqs = 5, iqg = 6
END MODULE mo_run_config

MODULE mo_parallel_config
  IMPLICIT NONE
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_model_domain
  IMPLICIT NONE
  TYPE t_grid_part
    INTEGER, ALLOCATABLE :: start_index(:), end_index(:), start_block(:), end_block(:)
  END TYPE t_grid_part
  TYPE t_patch
    INTEGER :: id = 1, nlev = 0, nblks_c = 0
    TYPE(t_grid_part) :: cells, edges, verts
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_nonhydro_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_nh_prog
    REAL(wp), POINTER, CONTIGUOUS :: w(:,:,:) => NULL(), rho(:,:,:) => NULL(), tracer(:,:,:,:) => NULL()
  END TYPE t_nh_prog
  TYPE t_nh_diag
    REAL(wp), POINTER, CONTIGUOUS :: temp(:,:,:) => NULL(), pres(:,:,:) => NULL()
  END TYPE t_nh_diag
  TYPE t_nh_metrics
    REAL(wp), POINTER, CONTIGUOUS :: z_ifc(:,:,:) => NULL()
  END TYPE t_nh_metrics
END MODULE mo_nonhydro_types

! named in the USE list, never used by the routines
MODULE mo_intp_data_strc
  IMPLICIT NONE
  TYPE t_int_state
    INTEGER :: unused = 0
  END TYPE t_int_state
END MODULE mo_intp_data_strc

MODULE mo_nwp_phy_types
  IMPLICIT NONE
  TYPE t_nwp_phy_diag
    INTEGER :: unused = 0
  END TYPE t_nwp_phy_diag
END MODULE mo_nwp_phy_types

MODULE mo_nh_pzlev_config
  IMPLICIT NONE
  TYPE t_nh_pzlev_config
    INTEGER :: unused = 0
  END TYPE t_nh_pzlev_config
END MODULE mo_nh_pzlev_config

MODULE mo_fortran_tools
  IMPLICIT NONE
CONTAINS
  SUBROUTINE init()
    ERROR STOP 'init is not used by mo_diag_hailcast'
  END SUBROUTINE init
END MODULE mo_fortran_tools

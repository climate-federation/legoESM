! Minimal stand-ins for the ICON framework modules the three extracted routines of
! mo_radiation.f90 USE (vote D4).  They carry STORAGE only, no arithmetic: the values
! are set by oracle_wrapper.f90 from the fixture settings.  Component and variable names
! are ICON 2026.10's, so the extracted source compiles unchanged.  Real ICON modules are
! used for everything that carries a number: mo_kind, mo_physical_constants,
! mo_impl_constants, mo_radiation_config, libiconmath mo_math_constants / mo_math_types
! and libmtime.
MODULE mo_exception
  IMPLICIT NONE
CONTAINS
  SUBROUTINE finish(name, text)        ! the model aborts; the oracle never reaches it (UNCOVERED)
    CHARACTER(len=*), INTENT(IN) :: name
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: text
    WRITE (0, *) 'FINISH ', name
    IF (PRESENT(text)) WRITE (0, *) text
    ERROR STOP 'ICON finish() reached in the oracle'
  END SUBROUTINE finish
END MODULE mo_exception

MODULE mo_fortran_tools
  IMPLICIT NONE
CONTAINS
  SUBROUTINE set_acc_host_or_device(on_device, requested)
    LOGICAL, INTENT(OUT) :: on_device
    LOGICAL, OPTIONAL, INTENT(IN) :: requested
    on_device = .FALSE.
  END SUBROUTINE set_acc_host_or_device
END MODULE mo_fortran_tools

MODULE mo_model_domain                  ! mo_model_domain.f90: t_patch%id, nblks_c, npromz_c, cells%center
  USE mo_math_types, ONLY: t_geographical_coordinates
  IMPLICIT NONE
  TYPE t_grid_cells
    TYPE(t_geographical_coordinates), ALLOCATABLE :: center(:,:)
  END TYPE t_grid_cells
  TYPE t_patch
    INTEGER :: id = 1, nblks_c = 1, npromz_c = 0
    TYPE(t_grid_cells) :: cells
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_time_config                   ! mo_time_config.f90:81,134
  USE mtime, ONLY: datetime
  IMPLICIT NONE
  TYPE t_time_config
    TYPE(datetime), POINTER :: tc_exp_startdate => NULL()
  END TYPE t_time_config
  TYPE(t_time_config), TARGET, SAVE :: time_config
END MODULE mo_time_config

MODULE mo_lnd_nwp_config                ! mo_lnd_nwp_config.f90:129-131 (set at :246-252)
  IMPLICIT NONE
  INTEGER :: isub_water = 0, isub_lake = 0, isub_seaice = 0
END MODULE mo_lnd_nwp_config

MODULE mo_extpar_config                 ! mo_extpar_config.f90:22-28,122
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  TYPE t_ext_atm_attr
    INTEGER :: nhori = 0
  END TYPE t_ext_atm_attr
  TYPE(t_ext_atm_attr), TARGET :: ext_atm_attr(max_dom)
END MODULE mo_extpar_config

MODULE mo_nh_testcases_nml              ! mo_nh_testcases_nml.f90:112
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp) :: zenithang
END MODULE mo_nh_testcases_nml

MODULE mo_grid_config                   ! mo_grid_config.f90:83
  IMPLICIT NONE
  LOGICAL :: l_scm_mode = .FALSE.
END MODULE mo_grid_config

MODULE mo_scm_nml                       ! mo_scm_nml.f90:64-65
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp) :: lon_scm, lat_scm
END MODULE mo_scm_nml

! Copy of ../nwp_stoch_deep_sde/stubs.f90 (sister unit), module names in the comments changed.
! Stand-ins for the framework modules that mo_random_util, mo_stoch_sde, mo_time_base and mo_cuparameters USE and
! that are not in the ICON tree or would pull in the grid and MPI (RULES.md, vote A2).  No arithmetic.  Names, kinds
! and ranks are ICON 2026.10's, so the real files compile unchanged.  Nothing the oracle calls reaches a procedure
! below except message(), which stays silent; the others stop.

MODULE netcdf                      ! mo_stoch_sde USEs it and names nothing of it
  IMPLICIT NONE
END MODULE netcdf

MODULE mo_exception
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: message, message_text, finish
  CHARACTER(len=1000) :: message_text = ''
CONTAINS
  SUBROUTINE message(name, text)
    CHARACTER(len=*), INTENT(in) :: name, text
  END SUBROUTINE message
  SUBROUTINE finish(name, text)
    CHARACTER(len=*), INTENT(in) :: name, text
    WRITE (0, '(4a)') 'FINISH ', name, ': ', text
    ERROR STOP 7
  END SUBROUTINE finish
END MODULE mo_exception

MODULE mo_math_types               ! iconmath
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_geographical_coordinates
    REAL(wp) :: lon, lat
  END TYPE t_geographical_coordinates
END MODULE mo_math_types

MODULE mo_random_number_generators ! iconmath; called by add_random_noise_2d/_3d only (not part of the scheme)
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
CONTAINS
  INTEGER FUNCTION initialize_random_number_generator(iseed, jseed)
    INTEGER, INTENT(in) :: iseed, jseed
    initialize_random_number_generator = 0
    ERROR STOP 'stub initialize_random_number_generator called'
  END FUNCTION initialize_random_number_generator
  REAL(wp) FUNCTION generate_uniform_random_number(state)
    INTEGER, INTENT(inout) :: state
    generate_uniform_random_number = 0._wp
    ERROR STOP 'stub generate_uniform_random_number called'
  END FUNCTION generate_uniform_random_number
END MODULE mo_random_number_generators

MODULE mo_grid_subset              ! used by add_random_noise_* only (not part of the scheme)
  IMPLICIT NONE
  TYPE t_decomp_stub
    INTEGER, POINTER :: glb_index(:) => NULL()
  END TYPE t_decomp_stub
  TYPE t_entity_stub
    TYPE(t_decomp_stub) :: decomp_info
  END TYPE t_entity_stub
  TYPE t_patch_stub
    TYPE(t_entity_stub) :: cells, edges, verts
  END TYPE t_patch_stub
  TYPE t_subset_range
    INTEGER :: start_block = 0, end_block = -1, block_size = 0, entity_location = 0
    TYPE(t_patch_stub), POINTER :: patch => NULL()
  END TYPE t_subset_range
CONTAINS
  SUBROUTINE get_index_range(subset_range, current_block, start_index, end_index)
    TYPE(t_subset_range), INTENT(in) :: subset_range
    INTEGER, INTENT(in) :: current_block
    INTEGER, INTENT(out) :: start_index, end_index
    start_index = 0
    end_index = -1
    ERROR STOP 'stub get_index_range called'
  END SUBROUTINE get_index_range
END MODULE mo_grid_subset

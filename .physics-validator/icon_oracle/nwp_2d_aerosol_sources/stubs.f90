! Stand-ins for the ICON framework modules that mo_aerosol_sources.f90, mo_aerosol_util.f90, mo_loopindices.f90
! and the extracted nabla2_scalar USE (RULES.md, "Harness"; vote Q1).  They hold STORAGE only, filled by
! oracle_wrapper.f90; no arithmetic.  Names, kinds and ranks are those of ICON 2026.10 (7de853356c), so
! the ICON files compile unmodified.  One domain (id = 1).
MODULE mo_parallel_config
  IMPLICIT NONE
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_model_domain          ! grid/mo_model_domain.f90:184-248, 340-483, 522-582
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_patch
  INTEGER, PARAMETER :: rl0 = -20, rl1 = 20     ! covers min_rl*..max_rl* of mo_impl_constants
  TYPE t_grid_cells
    INTEGER :: start_block(rl0:rl1) = 1, end_block(rl0:rl1) = 1, start_index(rl0:rl1) = 1, end_index(rl0:rl1) = 0
    INTEGER, ALLOCATABLE :: neighbor_idx(:,:,:), neighbor_blk(:,:,:), edge_idx(:,:,:), edge_blk(:,:,:)
    REAL(wp), ALLOCATABLE :: area(:,:)
  END TYPE t_grid_cells
  TYPE t_grid_edges
    INTEGER :: start_block(rl0:rl1) = 1, end_block(rl0:rl1) = 1, start_index(rl0:rl1) = 1, end_index(rl0:rl1) = 0
    INTEGER, ALLOCATABLE :: cell_idx(:,:,:), cell_blk(:,:,:)
    REAL(wp), ALLOCATABLE :: inv_dual_edge_length(:,:)
  END TYPE t_grid_edges
  TYPE t_grid_vertices
    INTEGER :: start_index(rl0:rl1) = 1, end_index(rl0:rl1) = 0
  END TYPE t_grid_vertices
  TYPE t_grid_geometry_info
    INTEGER :: cell_type = 3                    ! triangles
  END TYPE t_grid_geometry_info
  TYPE t_patch
    INTEGER :: id = 1, level = 0, nlev = 0, nblks_c = 0, nblks_e = 0
    CHARACTER(LEN=8) :: grid_filename = ''
    TYPE(t_grid_geometry_info) :: geometry_info
    TYPE(t_grid_cells) :: cells
    TYPE(t_grid_edges) :: edges
    TYPE(t_grid_vertices) :: verts
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_intp_data_strc        ! shr_horizontal/mo_intp_data_strc.f90:249
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_int_state
  TYPE t_int_state
    REAL(wp), ALLOCATABLE :: geofac_n2s(:,:,:), geofac_div(:,:,:)
  END TYPE t_int_state
END MODULE mo_intp_data_strc

MODULE mo_lnd_nwp_config        ! configure_model/mo_lnd_nwp_config.f90:59, 129, 136
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  INTEGER :: ntiles_lnd = 0, isub_water = 0
  REAL(wp), ALLOCATABLE :: dzsoil(:)
END MODULE mo_lnd_nwp_config

MODULE mo_nwp_tuning_config
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp) :: tune_dust_abs = 0._wp
END MODULE mo_nwp_tuning_config

MODULE mo_advection_config      ! configure_model/mo_advection_config.f90:203-204
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: advection_config
  TYPE t_advection_config
    INTEGER :: kstart_aero(2) = 0, kend_aero(2) = 0
  END TYPE t_advection_config
  TYPE(t_advection_config) :: advection_config(0:max_dom)
END MODULE mo_advection_config

MODULE mo_nwp_phy_state         ! atm_phy_nwp/mo_nwp_parameters.f90:33
  USE mo_kind, ONLY: wp
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: phy_params
  TYPE t_phy_params
    REAL(wp) :: rcucov = 0._wp
  END TYPE t_phy_params
  TYPE(t_phy_params) :: phy_params(max_dom)
END MODULE mo_nwp_phy_state

MODULE mo_io_config
  IMPLICIT NONE
  INTEGER :: default_read_method = 0
END MODULE mo_io_config

MODULE mo_run_config
  IMPLICIT NONE
  INTEGER :: msg_level = 0
END MODULE mo_run_config

! Only the readers of mo_aerosol_sources.f90 (not applicable, never run here) call these: abort if reached.
MODULE mo_read_interface
  USE mo_kind, ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_stream_id, on_cells, openInputFile, closeFile, read_2D, read_2D_1time
  INTEGER, PARAMETER :: on_cells = 1
  TYPE t_stream_id
    INTEGER :: id = -1
  END TYPE t_stream_id
CONTAINS
  SUBROUTINE openInputFile(stream_id, filename, p_patch, input_method)
    TYPE(t_stream_id), INTENT(OUT) :: stream_id
    CHARACTER(LEN=*), INTENT(IN) :: filename
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: input_method
    ERROR STOP 'oracle stub: file input is not part of this oracle'
  END SUBROUTINE openInputFile
  SUBROUTINE closeFile(stream_id)
    TYPE(t_stream_id), INTENT(INOUT) :: stream_id
    ERROR STOP 'oracle stub: file input is not part of this oracle'
  END SUBROUTINE closeFile
  SUBROUTINE read_2D(stream_id, location, variable_name, fill_array)
    TYPE(t_stream_id), INTENT(INOUT) :: stream_id
    INTEGER, INTENT(IN) :: location
    CHARACTER(LEN=*), INTENT(IN) :: variable_name
    REAL(wp), INTENT(INOUT) :: fill_array(:,:)
    ERROR STOP 'oracle stub: file input is not part of this oracle'
  END SUBROUTINE read_2D
  SUBROUTINE read_2D_1time(stream_id, location, variable_name, fill_array)
    TYPE(t_stream_id), INTENT(INOUT) :: stream_id
    INTEGER, INTENT(IN) :: location
    CHARACTER(LEN=*), INTENT(IN) :: variable_name
    REAL(wp), INTENT(INOUT) :: fill_array(:,:)
    ERROR STOP 'oracle stub: file input is not part of this oracle'
  END SUBROUTINE read_2D_1time
END MODULE mo_read_interface

! Storage-only stand-ins for the ICON framework modules USEd by the extracted routines (extract.py; RULES.md, vote Q1).
! NO ARITHMETIC.  Component names, kinds and ranks are those of ICON 2026.10 (7de853356c), so the routines compile
! unchanged.  One domain (jg = 1), one block, one process.  Everything named stub_* exists only here.
MODULE mo_parallel_config          ! configure_model/mo_parallel_config.f90
  IMPLICIT NONE
  PUBLIC
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_communication            ! parallel_infrastructure/mo_communication.f90:129-150, 519-570
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_comm_pattern, exchange_data
  TYPE t_comm_pattern
    INTEGER :: stub_unused = 0
  END TYPE t_comm_pattern
CONTAINS
  ! the exchange of halo cells between processes: with one process there is nothing to exchange
  SUBROUTINE exchange_data(p_pat, lacc, recv)
    TYPE(t_comm_pattern), INTENT(IN) :: p_pat
    LOGICAL, INTENT(IN) :: lacc
    INTEGER, INTENT(INOUT) :: recv(:,:)
  END SUBROUTINE exchange_data
END MODULE mo_communication

MODULE mo_model_domain             ! grid/mo_model_domain.f90:148-255
  USE mo_communication, ONLY: t_comm_pattern
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_patch
  TYPE t_grid_cells
    INTEGER, ALLOCATABLE :: child_idx(:,:,:), child_blk(:,:,:)         ! (nproma, nblks_c, 4)
    INTEGER, ALLOCATABLE :: neighbor_idx(:,:,:), neighbor_blk(:,:,:)   ! (nproma, nblks_c, 3)
    ! ICON allocates them (min_rlcell:max_rlcell [, n_childdom]); here every refin_ctrl level is block 1
    INTEGER :: start_blk(-20:20,1) = 1, end_blk(-20:20,1) = 1, start_block(-20:20) = 1, end_block(-20:20) = 1
  END TYPE t_grid_cells
  TYPE t_patch
    INTEGER :: nblks_c = 1, n_childdom = 0, nlev = 0
    INTEGER :: stub_startidx = 1, stub_endidx = 0                      ! the column range get_indices_c returns
    TYPE(t_grid_cells) :: cells
    TYPE(t_comm_pattern) :: comm_pat_c
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_loopindices              ! shared/mo_loopindices.f90
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: get_indices_c
CONTAINS
  SUBROUTINE get_indices_c(p_patch, i_blk, i_startblk, i_endblk, i_startidx, i_endidx, irl_start, opt_rl_end)
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: i_blk, i_startblk, i_endblk, irl_start
    INTEGER, OPTIONAL, INTENT(IN) :: opt_rl_end
    INTEGER, INTENT(OUT) :: i_startidx, i_endidx
    i_startidx = p_patch%stub_startidx
    i_endidx = p_patch%stub_endidx
  END SUBROUTINE get_indices_c
END MODULE mo_loopindices

MODULE mo_sync                     ! parallel_infrastructure/mo_sync.f90:103-112, 343-373
  USE mo_kind, ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: sync_patch_array, SYNC_C
  INTEGER, PARAMETER :: SYNC_C = 1
  INTERFACE sync_patch_array
    MODULE PROCEDURE sync_patch_array_2d_dp, sync_patch_array_2d_int
  END INTERFACE sync_patch_array
CONTAINS
  ! halo update between processes: with one process there is nothing to do
  SUBROUTINE sync_patch_array_2d_dp(typ, p_patch, arr, lacc)
    INTEGER, INTENT(IN) :: typ
    TYPE(t_patch), INTENT(IN) :: p_patch
    REAL(wp), INTENT(INOUT) :: arr(:,:)
    LOGICAL, INTENT(IN) :: lacc
  END SUBROUTINE sync_patch_array_2d_dp
  SUBROUTINE sync_patch_array_2d_int(typ, p_patch, arr, lacc)
    INTEGER, INTENT(IN) :: typ
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(INOUT) :: arr(:,:)
    LOGICAL, INTENT(IN) :: lacc
  END SUBROUTINE sync_patch_array_2d_int
END MODULE mo_sync

MODULE mo_nonhydro_types           ! atm_dyn_iconam/mo_nonhydro_types.f90:27-47, 51-67, 287-297
  USE mo_kind, ONLY: wp
  USE mo_fortran_tools, ONLY: t_ptr_2d3d
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_nh_prog, t_nh_diag, t_nh_metrics
  TYPE t_nh_prog
    REAL(wp), POINTER, CONTIGUOUS :: w(:,:,:) => NULL(), rho(:,:,:) => NULL(), exner(:,:,:) => NULL(), &
      &                              theta_v(:,:,:) => NULL(), tracer(:,:,:,:) => NULL()
    TYPE(t_ptr_2d3d), ALLOCATABLE :: tracer_ptr(:)
  END TYPE t_nh_prog
  TYPE t_nh_diag
    REAL(wp), POINTER, CONTIGUOUS :: u(:,:,:) => NULL(), v(:,:,:) => NULL(), vor(:,:,:) => NULL(), &
      &                              temp(:,:,:) => NULL(), pres(:,:,:) => NULL()
  END TYPE t_nh_diag
  TYPE t_nh_metrics
    REAL(wp), POINTER, CONTIGUOUS :: z_ifc(:,:,:) => NULL(), z_mc(:,:,:) => NULL(), ddqz_z_full(:,:,:) => NULL()
  END TYPE t_nh_metrics
END MODULE mo_nonhydro_types

MODULE mo_nwp_phy_types            ! atm_phy_nwp/mo_nwp_phy_types.f90:54, 130, 148, 454-461, 508
  USE mo_kind, ONLY: wp
  USE mo_fortran_tools, ONLY: t_ptr_2d3d
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_nwp_phy_diag
  TYPE t_nwp_phy_diag
    TYPE(t_ptr_2d3d), ALLOCATABLE :: tot_ptr(:)
    REAL(wp), POINTER :: clc(:,:,:) => NULL(), cosmu0(:,:) => NULL(), low_ent_zone(:,:) => NULL()
    INTEGER, POINTER :: mbas_con(:,:) => NULL(), mtop_con(:,:) => NULL(), ktype(:,:) => NULL(), k950(:,:) => NULL()
  END TYPE t_nwp_phy_diag
END MODULE mo_nwp_phy_types

MODULE mo_intp_data_strc           ! shr_horizontal/mo_intp_data_strc.f90:82-116, 301
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_int_state
  TYPE t_cell_environ
    INTEGER :: max_nmbr_nghbr_cells = 0
    INTEGER, ALLOCATABLE :: idx(:,:,:), blk(:,:,:)
    REAL(wp), ALLOCATABLE :: area_norm(:,:,:)
    INTEGER :: max_nmbr_iter = 1                 ! the value compute_field_lpi insists on
  END TYPE t_cell_environ
  TYPE t_int_state
    TYPE(t_cell_environ) :: cell_environ
  END TYPE t_int_state
END MODULE mo_intp_data_strc

MODULE mo_run_config               ! configure_model/mo_run_config.f90:75, 121-142; tracer positions of this harness
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
  INTEGER :: iqv = 1, iqc = 2, iqi = 3, iqr = 4, iqs = 5, iqg = 6, iqh = 7, iqgl = 8, iqhl = 9
  REAL(wp) :: dtime = 0._wp
END MODULE mo_run_config

MODULE mo_atm_phy_nwp_config       ! configure_model/mo_atm_phy_nwp_config.f90:80, 136-137, 169-170 (values per call)
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: atm_phy_nwp_config
  TYPE t_atm_phy_nwp_config
    INTEGER :: inwp_gscp = 0, icalc_reff = 0, icpl_rad_reff = 0
    LOGICAL :: lhave_graupel = .FALSE., l2moment = .FALSE.
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config) :: atm_phy_nwp_config(max_dom)
END MODULE mo_atm_phy_nwp_config

MODULE mo_nonhydrostatic_config    ! configure_model/mo_nonhydrostatic_config.f90:87
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PUBLIC
  INTEGER :: kstart_moist(max_dom) = 1
END MODULE mo_nonhydrostatic_config

MODULE mo_grid_config              ! configure_model/mo_grid_config.f90:82
  IMPLICIT NONE
  PUBLIC
  LOGICAL :: l_limited_area = .FALSE.
END MODULE mo_grid_config

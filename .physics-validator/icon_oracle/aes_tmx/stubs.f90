! Minimal stand-ins for the ICON framework modules the TMX sources USE (vote V2).
! They carry STORAGE and LOOP BOUNDS only, no arithmetic: one block (nblks = 1,
! nproma = ncol), every refin_ctrl range = the whole block, MPI sync = no-op.
! Component names are ICON 2026.10's (mo_model_domain, mo_tmx_field_class,
! mo_vdf_atmo_memory, mo_nonhydro_types), so the real sources compile unchanged.
MODULE mo_model_domain
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_patch, t_tangent_vectors
  TYPE t_tangent_vectors
    REAL(wp) :: v1, v2
  END TYPE t_tangent_vectors
  TYPE t_grid_cells
    INTEGER :: start_block(-20:20) = 1, end_block(-20:20) = 1
  END TYPE t_grid_cells
  TYPE t_grid_edges
    INTEGER, ALLOCATABLE :: vertex_idx(:,:,:), vertex_blk(:,:,:), cell_idx(:,:,:), cell_blk(:,:,:)
    TYPE(t_tangent_vectors), ALLOCATABLE :: primal_normal_vert(:,:,:), dual_normal_vert(:,:,:)
  END TYPE t_grid_edges
  TYPE t_patch
    INTEGER :: id = 1, nlev = 0, nblks_c = 1, n_cells_stub = 0
    TYPE(t_grid_cells) :: cells
    TYPE(t_grid_edges) :: edges
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_loopindices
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
    i_startidx = 1
    i_endidx = p_patch%n_cells_stub
  END SUBROUTINE get_indices_c
END MODULE mo_loopindices

MODULE mo_sync
  USE mo_kind, ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: SYNC_C, SYNC_E, SYNC_V, sync_patch_array
  INTEGER, PARAMETER :: SYNC_C = 1, SYNC_E = 2, SYNC_V = 3
CONTAINS
  SUBROUTINE sync_patch_array(typ, p_patch, arr, lacc)
    INTEGER, INTENT(IN) :: typ
    TYPE(t_patch), INTENT(IN) :: p_patch
    REAL(wp), INTENT(INOUT) :: arr(:,:,:)
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
  END SUBROUTINE sync_patch_array
END MODULE mo_sync

MODULE mo_tmx_field_class
  USE mo_kind, ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_domain
  TYPE t_domain
    INTEGER :: id = 1, nlev = 0, ntiles = 0, nproma = 1, npromz = 1, nblks_c = 1, &
      & i_startblk_c = 1, i_endblk_c = 1, nblks_e = 1, i_startblk_e = 1, i_endblk_e = 1, nblks_v = 1
    INTEGER, ALLOCATABLE :: i_startidx_c(:), i_endidx_c(:)
    REAL(wp), ALLOCATABLE :: area(:,:)
    TYPE(t_patch), POINTER :: patch
  END TYPE t_domain
END MODULE mo_tmx_field_class

MODULE mo_vdf_atmo_memory
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_fld, t_vdf_atmo_config, t_vdf_atmo_inputs, t_vdf_atmo_diags
  TYPE t_fld
    REAL(wp), POINTER :: r0 => NULL(), r2(:,:) => NULL(), r3(:,:,:) => NULL()
    LOGICAL, POINTER :: l0 => NULL()
    INTEGER, POINTER :: i0 => NULL()
  CONTAINS
    PROCEDURE :: Get_ptr_wp0d, Get_ptr_wp2d, Get_ptr_wp3d, Get_ptr_vp3d, Get_ptr_l0d, Get_ptr_i0d
  END TYPE t_fld
  TYPE t_vdf_atmo_config
    TYPE(t_fld) :: use_louis, smag_constant, max_turb_scale, energy_type, cpd, cvd
  END TYPE t_vdf_atmo_config
  TYPE t_vdf_atmo_inputs
    TYPE(t_fld) :: dz_ic, geopot_agl_ic
  END TYPE t_vdf_atmo_inputs
  TYPE t_vdf_atmo_diags
    TYPE(t_fld) :: mix_len_sq, louis_factor
  END TYPE t_vdf_atmo_diags
CONTAINS
  FUNCTION Get_ptr_wp0d(this) RESULT(p)
    CLASS(t_fld), INTENT(in) :: this
    REAL(wp), POINTER :: p
    p => this%r0
  END FUNCTION Get_ptr_wp0d
  FUNCTION Get_ptr_wp2d(this) RESULT(p)
    CLASS(t_fld), INTENT(in) :: this
    REAL(wp), POINTER :: p(:,:)
    p => this%r2
  END FUNCTION Get_ptr_wp2d
  FUNCTION Get_ptr_wp3d(this) RESULT(p)
    CLASS(t_fld), INTENT(in) :: this
    REAL(wp), POINTER :: p(:,:,:)
    p => this%r3
  END FUNCTION Get_ptr_wp3d
  FUNCTION Get_ptr_vp3d(this) RESULT(p)
    CLASS(t_fld), INTENT(in) :: this
    REAL(wp), POINTER :: p(:,:,:)
    p => this%r3
  END FUNCTION Get_ptr_vp3d
  FUNCTION Get_ptr_l0d(this) RESULT(p)
    CLASS(t_fld), INTENT(in) :: this
    LOGICAL, POINTER :: p
    p => this%l0
  END FUNCTION Get_ptr_l0d
  FUNCTION Get_ptr_i0d(this) RESULT(p)
    CLASS(t_fld), INTENT(in) :: this
    INTEGER, POINTER :: p
    p => this%i0
  END FUNCTION Get_ptr_i0d
END MODULE mo_vdf_atmo_memory

MODULE mo_tmx_process_class
  USE mo_surrogate_class, ONLY: t_surrogate
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_tmx_process
  TYPE, EXTENDS(t_surrogate) :: t_tmx_process
  CONTAINS
    PROCEDURE :: Compute
  END TYPE t_tmx_process
CONTAINS
  SUBROUTINE Compute(this)
    CLASS(t_tmx_process), INTENT(inout) :: this
  END SUBROUTINE Compute
END MODULE mo_tmx_process_class

MODULE mo_nonhydro_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_nh_metrics
  TYPE t_nh_metrics
    REAL(wp), ALLOCATABLE :: wgtfac_c(:,:,:), wgtfacq_c(:,:,:), wgtfacq1_c(:,:,:), inv_ddqz_z_half(:,:,:)
  END TYPE t_nh_metrics
END MODULE mo_nonhydro_types

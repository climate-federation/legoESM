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
    INTEGER :: start_block(-20:20) = 1, end_block(-20:20) = 1, start_index(-20:20) = 1, end_index(-20:20) = 0
    INTEGER, ALLOCATABLE :: edge_idx(:,:,:), edge_blk(:,:,:), neighbor_idx(:,:,:), neighbor_blk(:,:,:), &
      & vertex_idx(:,:,:), vertex_blk(:,:,:)
  END TYPE t_grid_cells
  TYPE t_grid_vertices
    INTEGER :: start_block(-20:20) = 1, end_block(-20:20) = 1, start_index(-20:20) = 1, end_index(-20:20) = 0
    INTEGER, ALLOCATABLE :: cell_idx(:,:,:), cell_blk(:,:,:), edge_idx(:,:,:), edge_blk(:,:,:)
  END TYPE t_grid_vertices
  TYPE t_grid_edges
    INTEGER, ALLOCATABLE :: vertex_idx(:,:,:), vertex_blk(:,:,:), cell_idx(:,:,:), cell_blk(:,:,:)
    TYPE(t_tangent_vectors), ALLOCATABLE :: primal_normal_vert(:,:,:), dual_normal_vert(:,:,:), &
      & primal_normal_cell(:,:,:)
    INTEGER :: start_block(-20:20) = 1, end_block(-20:20) = 1, start_index(-20:20) = 1, end_index(-20:20) = 0
    REAL(wp), ALLOCATABLE :: tangent_orientation(:,:), inv_primal_edge_length(:,:), inv_dual_edge_length(:,:), &
      & inv_vert_vert_length(:,:), edge_cell_length(:,:,:)
  END TYPE t_grid_edges
  TYPE t_patch
    INTEGER :: id = 1, nlev = 0, nblks_c = 1, npromz_c = 0, n_cells_stub = 0
    TYPE(t_grid_cells) :: cells
    TYPE(t_grid_edges) :: edges
    TYPE(t_grid_vertices) :: verts
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_loopindices
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: get_indices_c, get_indices_e, get_indices_v
CONTAINS
  SUBROUTINE get_indices_c(p_patch, i_blk, i_startblk, i_endblk, i_startidx, i_endidx, irl_start, opt_rl_end)
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: i_blk, i_startblk, i_endblk, irl_start
    INTEGER, OPTIONAL, INTENT(IN) :: opt_rl_end
    INTEGER, INTENT(OUT) :: i_startidx, i_endidx
    i_startidx = 1
    i_endidx = p_patch%n_cells_stub
  END SUBROUTINE get_indices_c
  SUBROUTINE get_indices_e(p_patch, i_blk, i_startblk, i_endblk, i_startidx, i_endidx, irl_start, opt_rl_end)
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: i_blk, i_startblk, i_endblk, irl_start
    INTEGER, OPTIONAL, INTENT(IN) :: opt_rl_end
    INTEGER, INTENT(OUT) :: i_startidx, i_endidx
    i_startidx = 1
    i_endidx = p_patch%edges%end_index(irl_start)
  END SUBROUTINE get_indices_e
  SUBROUTINE get_indices_v(p_patch, i_blk, i_startblk, i_endblk, i_startidx, i_endidx, irl_start, opt_rl_end)
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: i_blk, i_startblk, i_endblk, irl_start
    INTEGER, OPTIONAL, INTENT(IN) :: opt_rl_end
    INTEGER, INTENT(OUT) :: i_startidx, i_endidx
    i_startidx = 1
    i_endidx = p_patch%verts%end_index(irl_start)
  END SUBROUTINE get_indices_v
END MODULE mo_loopindices

! What mo_icon_interpolation_scalar.f90 and mo_intp_rbf.f90 USE besides libiconmath.
MODULE mo_grid_config
  LOGICAL, PARAMETER :: l_limited_area = .FALSE.
END MODULE mo_grid_config
MODULE mo_run_config
  INTEGER, PARAMETER :: timers_level = 0
END MODULE mo_run_config
MODULE mo_parallel_config
  INTEGER :: nproma = 0
END MODULE mo_parallel_config
MODULE mo_timer
  INTEGER, PARAMETER :: timer_intp = 1
CONTAINS
  SUBROUTINE timer_start(t)
    INTEGER, INTENT(IN) :: t
  END SUBROUTINE timer_start
  SUBROUTINE timer_stop(t)
    INTEGER, INTENT(IN) :: t
  END SUBROUTINE timer_stop
END MODULE mo_timer
MODULE mo_intp_data_strc
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_int_state
    REAL(wp), ALLOCATABLE :: c_lin_e(:,:,:), e_bln_c_s(:,:,:), geofac_div(:,:,:), cells_aw_verts(:,:,:), &
      & rbf_vec_coeff_c(:,:,:,:), rbf_vec_coeff_e(:,:,:), rbf_vec_coeff_v(:,:,:,:), rbf_c2grad_coeff(:,:,:,:)
    INTEGER, ALLOCATABLE :: rbf_vec_idx_c(:,:,:), rbf_vec_blk_c(:,:,:), rbf_vec_idx_e(:,:,:), &
      & rbf_vec_blk_e(:,:,:), rbf_vec_idx_v(:,:,:), rbf_vec_blk_v(:,:,:), rbf_c2grad_idx(:,:,:), rbf_c2grad_blk(:,:,:)
  END TYPE t_int_state
END MODULE mo_intp_data_strc

MODULE mo_sync
  USE mo_kind, ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: SYNC_C, SYNC_E, SYNC_V, sync_patch_array, sync_patch_array_mult
  INTEGER, PARAMETER :: SYNC_C = 1, SYNC_E = 2, SYNC_V = 3
CONTAINS
  SUBROUTINE sync_patch_array(typ, p_patch, arr, lacc)
    INTEGER, INTENT(IN) :: typ
    TYPE(t_patch), INTENT(IN) :: p_patch
    REAL(wp), INTENT(INOUT) :: arr(:,:,:)
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
  END SUBROUTINE sync_patch_array
  SUBROUTINE sync_patch_array_mult(typ, p_patch, nfields, lacc, f3din1, f3din2, f3din3)
    INTEGER, INTENT(IN) :: typ, nfields
    TYPE(t_patch), INTENT(IN) :: p_patch
    LOGICAL, INTENT(IN) :: lacc
    REAL(wp), OPTIONAL, INTENT(INOUT) :: f3din1(:,:,:), f3din2(:,:,:), f3din3(:,:,:)
  END SUBROUTINE sync_patch_array_mult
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
  PUBLIC :: t_fld, t_vdf_atmo_config, t_vdf_atmo_inputs, t_vdf_atmo_diags, t_vel_grad_tensor
  TYPE t_vel_grad_tensor
    REAL(wp), POINTER :: ptr(:,:,:) => NULL()
  END TYPE t_vel_grad_tensor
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
    TYPE(t_vel_grad_tensor) :: vel_grad_e(3,3)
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
    REAL(wp), ALLOCATABLE :: wgtfac_c(:,:,:), wgtfacq_c(:,:,:), wgtfacq1_c(:,:,:), inv_ddqz_z_half(:,:,:), &
      & wgtfac_e(:,:,:), wgtfacq_e(:,:,:), wgtfacq1_e(:,:,:), inv_ddqz_z_full_e(:,:,:), inv_ddqz_z_half_v(:,:,:)
  END TYPE t_nh_metrics
END MODULE mo_nonhydro_types

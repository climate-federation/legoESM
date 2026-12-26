! Minimal stand-ins for the ICON framework modules that the 3-D LES turbulence sources USE.
! Started from ../aes_tmx/stubs.f90 (same style), cut to what this scheme needs and extended with the
! terrain metric fields, the prognostic/diagnostic state types and the statistics subset.
! They carry STORAGE and LOOP BOUNDS only, no arithmetic: one block (nblks = 1, nproma = the largest of
! the cell, edge and vertex counts), every refin_ctrl range = the whole closed sphere, no halo.
! The component names are ICON 2026.10's, so ICON's files compile unchanged.
MODULE mo_grid_subset
  IMPLICIT NONE
  TYPE t_subset_range
    INTEGER :: start_block = 1, end_block = 1, n = 0
    INTEGER, POINTER :: vertical_levels(:,:) => NULL()
  END TYPE t_subset_range
CONTAINS
  SUBROUTINE get_index_range(subset_range, current_block, start_index, end_index)
    TYPE(t_subset_range), INTENT(IN) :: subset_range
    INTEGER, INTENT(IN) :: current_block
    INTEGER, INTENT(OUT) :: start_index, end_index
    start_index = 1
    end_index = subset_range%n
  END SUBROUTINE get_index_range
END MODULE mo_grid_subset

MODULE mo_model_domain
  USE mo_kind, ONLY: wp
  USE mo_grid_subset, ONLY: t_subset_range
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
    REAL(wp), ALLOCATABLE :: area(:,:)
    TYPE(t_subset_range) :: owned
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
      & inv_vert_vert_length(:,:), edge_vert_length(:,:,:)
  END TYPE t_grid_edges
  TYPE t_patch
    INTEGER :: id = 1, nlev = 0, nlevp1 = 0, nblks_c = 1, nblks_e = 1, nblks_v = 1, npromz_c = 0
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
    i_endidx = p_patch%cells%end_index(irl_start)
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

MODULE mo_grid_config
  LOGICAL, PARAMETER :: l_limited_area = .FALSE.
END MODULE mo_grid_config
MODULE mo_run_config
  INTEGER, PARAMETER :: timers_level = 0
  INTEGER :: msg_level = 0
  INTEGER, PARAMETER :: iqv = 1, iqc = 2, iqtke = 3
END MODULE mo_run_config
MODULE mo_parallel_config
  INTEGER :: nproma = 0
  LOGICAL :: p_test_run = .TRUE.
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

! The halo exchange does nothing on one block.  sync_patch_array keeps a copy of what it is given, in call
! order: that shows arrays which are local to an ICON routine (vn_new, the edge tendency of w, var_ic).
MODULE mo_sync
  USE mo_kind, ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: SYNC_C, SYNC_E, SYNC_V, sync_patch_array, sync_patch_array_mult, global_sum_array, seen, nseen
  INTEGER, PARAMETER :: SYNC_C = 1, SYNC_E = 2, SYNC_V = 3
  TYPE t_seen
    REAL(wp), ALLOCATABLE :: a(:,:,:)
  END TYPE t_seen
  TYPE(t_seen), SAVE :: seen(8)
  INTEGER, SAVE :: nseen = 0
CONTAINS
  SUBROUTINE sync_patch_array(typ, p_patch, arr, lacc)
    INTEGER, INTENT(IN) :: typ
    TYPE(t_patch), INTENT(IN) :: p_patch
    REAL(wp), INTENT(INOUT) :: arr(:,:,:)
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
    nseen = nseen + 1
    IF (nseen <= SIZE(seen)) seen(nseen)%a = arr
  END SUBROUTINE sync_patch_array
  SUBROUTINE sync_patch_array_mult(typ, p_patch, nfields, lacc, f3din1, f3din2, f3din3, f3din4)
    INTEGER, INTENT(IN) :: typ, nfields
    TYPE(t_patch), INTENT(IN) :: p_patch
    LOGICAL, INTENT(IN) :: lacc
    REAL(wp), OPTIONAL, INTENT(INOUT) :: f3din1(:,:,:), f3din2(:,:,:), f3din3(:,:,:), f3din4(:,:,:)
  END SUBROUTINE sync_patch_array_mult
  REAL(wp) FUNCTION global_sum_array(a)     ! named by global_hor_mean, which is never called
    REAL(wp), INTENT(IN) :: a(:,:)
    ERROR STOP 'global_sum_array stub reached'
    global_sum_array = 0._wp
  END FUNCTION global_sum_array
END MODULE mo_sync

MODULE mo_nonhydro_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_nh_prog
    REAL(wp), ALLOCATABLE :: w(:,:,:), vn(:,:,:), rho(:,:,:), exner(:,:,:), tke(:,:,:), tracer(:,:,:,:)
  END TYPE t_nh_prog
  TYPE t_nh_diag
    REAL(wp), ALLOCATABLE :: u(:,:,:), v(:,:,:), temp(:,:,:), tempv(:,:,:), ddt_tracer_adv(:,:,:,:)
  END TYPE t_nh_diag
  TYPE t_nh_metrics
    REAL(wp), ALLOCATABLE :: wgtfac_c(:,:,:), wgtfacq_c(:,:,:), wgtfacq1_c(:,:,:), &
      & wgtfac_e(:,:,:), wgtfacq_e(:,:,:), wgtfacq1_e(:,:,:), mixing_length_sq(:,:,:), ddqz_z_half(:,:,:), &
      & inv_ddqz_z_half(:,:,:), inv_ddqz_z_half_e(:,:,:), inv_ddqz_z_half_v(:,:,:), &
      & inv_ddqz_z_full(:,:,:), inv_ddqz_z_full_e(:,:,:), inv_ddqz_z_full_v(:,:,:), &
      & ddxn_z_full(:,:,:), ddxn_z_full_c(:,:,:), ddxn_z_full_v(:,:,:), ddxn_z_half_e(:,:,:), ddxn_z_half_c(:,:,:), &
      & ddxt_z_full(:,:,:), ddxt_z_full_c(:,:,:), ddxt_z_full_v(:,:,:), ddxt_z_half_e(:,:,:), ddxt_z_half_c(:,:,:), &
      & ddxt_z_half_v(:,:,:)
  END TYPE t_nh_metrics
END MODULE mo_nonhydro_types

MODULE mo_nwp_phy_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_nwp_phy_diag
    REAL(wp), POINTER :: tkvm(:,:,:) => NULL(), tkvh(:,:,:) => NULL()
    REAL(wp), ALLOCATABLE :: bruvais(:,:,:), mech_prod(:,:,:), &
      & umfl_s(:,:), vmfl_s(:,:), shfl_s(:,:), lhfl_s(:,:), turb_diag_1dvar(:,:)
  END TYPE t_nwp_phy_diag
  TYPE t_nwp_phy_tend
    REAL(wp), ALLOCATABLE :: ddt_u_turb(:,:,:), ddt_v_turb(:,:,:), ddt_w_turb(:,:,:), ddt_temp_turb(:,:,:), &
      & ddt_tracer_turb(:,:,:,:)
  END TYPE t_nwp_phy_tend
END MODULE mo_nwp_phy_types

MODULE mo_nwp_lnd_types
  IMPLICIT NONE
  TYPE t_lnd_prog
    INTEGER :: unused = 0
  END TYPE t_lnd_prog
  TYPE t_lnd_diag
    INTEGER :: unused = 0
  END TYPE t_lnd_diag
END MODULE mo_nwp_lnd_types

! Surface fluxes are plain inputs of the scheme (umfl_s, vmfl_s, shfl_s, lhfl_s): ICON's own surface routine
! would set them here.
MODULE mo_surface_les
  USE mo_kind, ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  USE mo_nonhydro_types, ONLY: t_nh_diag, t_nh_metrics
  USE mo_nwp_lnd_types, ONLY: t_lnd_prog, t_lnd_diag
  USE mo_nwp_phy_types, ONLY: t_nwp_phy_diag
  IMPLICIT NONE
CONTAINS
  SUBROUTINE surface_conditions(p_nh_metrics, p_patch, p_nh_diag, p_prog_lnd_now, p_prog_lnd_new, p_diag_lnd, &
      & prm_diag, theta, qv, p_sim_time, lacc)
    TYPE(t_nh_metrics), INTENT(IN) :: p_nh_metrics
    TYPE(t_patch), INTENT(IN) :: p_patch
    TYPE(t_nh_diag), INTENT(IN) :: p_nh_diag
    TYPE(t_lnd_prog), INTENT(IN) :: p_prog_lnd_now
    TYPE(t_lnd_prog), INTENT(INOUT) :: p_prog_lnd_new
    TYPE(t_lnd_diag), INTENT(INOUT) :: p_diag_lnd
    TYPE(t_nwp_phy_diag), INTENT(INOUT) :: prm_diag
    REAL(wp), INTENT(IN) :: theta(:,:,:), qv(:,:,:), p_sim_time
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
  END SUBROUTINE surface_conditions
END MODULE mo_surface_les

MODULE mo_atm_phy_nwp_config
  TYPE t_atm_phy_nwp_config
    INTEGER :: inwp_turb = 5
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config), SAVE :: atm_phy_nwp_config(1)
END MODULE mo_atm_phy_nwp_config

MODULE mo_turbulent_diagnostic
  LOGICAL :: is_sampling_time = .FALSE.
  INTEGER, PARAMETER :: idx_sgs_u_flx = 1, idx_sgs_v_flx = 2, idx_sgs_th_flx = 3, idx_sgs_qv_flx = 4, &
    & idx_sgs_qc_flx = 5, n_sgs_flx = 5
END MODULE mo_turbulent_diagnostic

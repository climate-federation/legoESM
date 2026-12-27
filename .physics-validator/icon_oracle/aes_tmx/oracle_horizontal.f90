! BIND(C) entry points for the horizontal (triangular C-grid) part of ICON's TMX.
!
! One block (nblks = 1), explicit-shape column-major buffers, level 1 = model top.
! No ICON arithmetic is written here: the routines are ICON's own (real
! mo_icon_interpolation_scalar, mo_intp_rbf and libiconmath; verbatim extracts of
! mo_vdf_atmo), and the loops of mo_vdf.f90 and the call sequence of
! Compute_diagnostics are the byte-for-byte line ranges extract.py writes to *.inc
! (RULES.md O5). The variables below carry the names those lines use.
MODULE icon_tmx_horizontal_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_fortran_tools, ONLY: init
  USE mo_impl_constants, ONLY: min_rlcell_int, min_rledge_int, min_rlvert_int
  USE mo_impl_constants_grf, ONLY: grf_bdywidth_c, grf_bdywidth_e
  USE mo_model_domain, ONLY: t_patch
  USE mo_loopindices, ONLY: get_indices_e
  USE mo_sync, ONLY: SYNC_C, SYNC_E, SYNC_V, sync_patch_array, sync_patch_array_mult
  USE mo_intp_data_strc, ONLY: t_int_state
  USE mo_nonhydro_types, ONLY: t_nh_metrics
  USE mo_vdf_atmo_memory, ONLY: t_vdf_atmo_diags
  USE mo_icon_interpolation_scalar, ONLY: cells2edges_scalar, cells2verts_scalar
  USE mo_intp_rbf, ONLY: rbf_vec_interpol_cell, rbf_vec_interpol_edge, rbf_vec_interpol_vertex
  USE tmx_vdf_atmo_x, ONLY: interpolate_eddy_viscosity2cell
  USE tmx_vdf_atmo_h_x
  IMPLICIT NONE
  PRIVATE

  TYPE(t_patch), TARGET, SAVE :: patch_data
  TYPE(t_patch), POINTER, SAVE :: patch
  TYPE(t_int_state), TARGET, SAVE :: p_int
  TYPE(t_nh_metrics), SAVE :: p_nh_metrics
  INTEGER, POINTER, SAVE :: iecidx(:,:,:), iecblk(:,:,:), ividx(:,:,:), ivblk(:,:,:), ieidx(:,:,:), ieblk(:,:,:)
  INTEGER, PARAMETER :: i_startblk_c = 1, i_endblk_c = 1
  INTEGER, SAVE :: i_startidx_c(1) = 1, i_endidx_c(1), nc, ne, nv, nlev

CONTAINS

  SUBROUTINE oracle_h_setup(nc_, ne_, nv_, nlev_, c2e, e2c, e2c2v, v2c, idx_c, idx_e, idx_v, pnv, dnv, pnc, &
       tangent_orientation, inv_primal, inv_dual, inv_vert_vert, edge_cell_length, c_lin_e, e_bln_c_s, geofac_div, &
       cells_aw_verts, coeff_c, coeff_e, coeff_v, wgtfac_c, wgtfac_e, wgtfacq_e, wgtfacq1_e, inv_dz_e, inv_dz_iv) &
       BIND(C, name='oracle_h_setup')
    INTEGER(c_int), VALUE :: nc_, ne_, nv_, nlev_
    INTEGER(c_int), INTENT(IN) :: c2e(nc_,3), e2c(ne_,2), e2c2v(ne_,4), v2c(nv_,6), idx_c(9,nc_), idx_e(4,ne_), &
         idx_v(6,nv_)
    REAL(c_double), INTENT(IN) :: pnv(ne_,4,2), dnv(ne_,4,2), pnc(ne_,2,2), tangent_orientation(ne_), &
         inv_primal(ne_), inv_dual(ne_), inv_vert_vert(ne_), edge_cell_length(ne_,2), c_lin_e(ne_,2), &
         e_bln_c_s(nc_,3), geofac_div(nc_,3), cells_aw_verts(nv_,6), coeff_c(9,2,nc_), coeff_e(4,ne_), &
         coeff_v(6,2,nv_), wgtfac_c(nc_,nlev_+1), wgtfac_e(ne_,nlev_+1), wgtfacq_e(ne_,3), wgtfacq1_e(ne_,3), &
         inv_dz_e(ne_,nlev_), inv_dz_iv(nv_,nlev_+1)
    TYPE(t_patch) :: p
    nc = nc_; ne = ne_; nv = nv_; nlev = nlev_
    i_endidx_c = nc
    p%nlev = nlev
    p%n_cells_stub = nc
    p%cells%end_index = nc
    p%edges%end_index = ne
    p%verts%end_index = nv
    p%cells%edge_idx = RESHAPE(c2e, [nc,1,3]);     ALLOCATE(p%cells%edge_blk(nc,1,3), SOURCE=1)
    p%edges%cell_idx = RESHAPE(e2c, [ne,1,2]);     ALLOCATE(p%edges%cell_blk(ne,1,2), SOURCE=1)
    p%edges%vertex_idx = RESHAPE(e2c2v, [ne,1,4]); ALLOCATE(p%edges%vertex_blk(ne,1,4), SOURCE=1)
    p%verts%cell_idx = RESHAPE(v2c, [nv,1,6]);     ALLOCATE(p%verts%cell_blk(nv,1,6), SOURCE=1)
    ALLOCATE(p%edges%primal_normal_vert(ne,1,4), p%edges%dual_normal_vert(ne,1,4), p%edges%primal_normal_cell(ne,1,2))
    p%edges%primal_normal_vert(:,1,:)%v1 = pnv(:,:,1)
    p%edges%primal_normal_vert(:,1,:)%v2 = pnv(:,:,2)
    p%edges%dual_normal_vert(:,1,:)%v1 = dnv(:,:,1)
    p%edges%dual_normal_vert(:,1,:)%v2 = dnv(:,:,2)
    p%edges%primal_normal_cell(:,1,:)%v1 = pnc(:,:,1)
    p%edges%primal_normal_cell(:,1,:)%v2 = pnc(:,:,2)
    p%edges%tangent_orientation = RESHAPE(tangent_orientation, [ne,1])
    p%edges%inv_primal_edge_length = RESHAPE(inv_primal, [ne,1])
    p%edges%inv_dual_edge_length = RESHAPE(inv_dual, [ne,1])
    p%edges%inv_vert_vert_length = RESHAPE(inv_vert_vert, [ne,1])
    p%edges%edge_cell_length = RESHAPE(edge_cell_length, [ne,1,2])
    patch_data = p
    patch => patch_data
    p_int%c_lin_e = RESHAPE(c_lin_e, [ne,2,1])
    p_int%e_bln_c_s = RESHAPE(e_bln_c_s, [nc,3,1])
    p_int%geofac_div = RESHAPE(geofac_div, [nc,3,1])
    p_int%cells_aw_verts = RESHAPE(cells_aw_verts, [nv,6,1])
    p_int%rbf_vec_idx_c = RESHAPE(idx_c, [9,nc,1]); p_int%rbf_vec_blk_c = 0*p_int%rbf_vec_idx_c + 1
    p_int%rbf_vec_idx_e = RESHAPE(idx_e, [4,ne,1]); p_int%rbf_vec_blk_e = 0*p_int%rbf_vec_idx_e + 1
    p_int%rbf_vec_idx_v = RESHAPE(idx_v, [6,nv,1]); p_int%rbf_vec_blk_v = 0*p_int%rbf_vec_idx_v + 1
    p_int%rbf_vec_coeff_c = RESHAPE(coeff_c, [9,2,nc,1])
    p_int%rbf_vec_coeff_e = RESHAPE(coeff_e, [4,ne,1])
    p_int%rbf_vec_coeff_v = RESHAPE(coeff_v, [6,2,nv,1])
    p_nh_metrics%wgtfac_c = RESHAPE(wgtfac_c, [nc,nlev+1,1])
    p_nh_metrics%wgtfac_e = RESHAPE(wgtfac_e, [ne,nlev+1,1])
    p_nh_metrics%wgtfacq_e = RESHAPE(wgtfacq_e, [ne,3,1])
    p_nh_metrics%wgtfacq1_e = RESHAPE(wgtfacq1_e, [ne,3,1])
    p_nh_metrics%inv_ddqz_z_full_e = RESHAPE(inv_dz_e, [ne,nlev,1])
    p_nh_metrics%inv_ddqz_z_half_v = RESHAPE(inv_dz_iv, [nv,nlev+1,1])
    iecidx => patch%edges%cell_idx;   iecblk => patch%edges%cell_blk
    ividx => patch%edges%vertex_idx;  ivblk => patch%edges%vertex_blk
    ieidx => patch%cells%edge_idx;    ieblk => patch%cells%edge_blk
  END SUBROUTINE oracle_h_setup

  ! Compute_diagnostics before the closure, and the eddy viscosities interpolated after it.
  SUBROUTINE oracle_h_diagnostics(pum1, pvm1, pwp1, vn, u_vert, v_vert, w_vert, w_ie, grad, shear, div_stress, &
       div_c, mech_prod) BIND(C, name='oracle_h_diagnostics')
    REAL(c_double), TARGET, INTENT(INOUT) :: pum1(nc,nlev,1), pvm1(nc,nlev,1), pwp1(nc,nlev+1,1)
    REAL(c_double), TARGET, INTENT(INOUT) :: vn(ne,nlev,1), u_vert(nv,nlev,1), v_vert(nv,nlev,1), &
         w_vert(nv,nlev+1,1), w_ie(ne,nlev+1,1), grad(ne,nlev,1,3,3), shear(ne,nlev,1), div_stress(ne,nlev,1), &
         div_c(nc,nlev,1), mech_prod(nc,nlev+1,1)
    REAL(wp), TARGET :: vn_ie(ne,nlev+1,1), vt_ie(ne,nlev+1,1)
    TYPE(t_vdf_atmo_diags) :: diags
    INTEGER :: i, j
    DO j = 1, 3
      DO i = 1, 3
        diags%vel_grad_e(i,j)%ptr => grad(:,:,:,i,j)
      END DO
    END DO
#include "diagnostics.inc"
  END SUBROUTINE oracle_h_diagnostics

  SUBROUTINE oracle_h_viscosity(km_ic, km_min, km_c, km_iv, km_ie) BIND(C, name='oracle_h_viscosity')
    REAL(c_double), TARGET, INTENT(IN) :: km_ic(nc,nlev+1,1)
    REAL(c_double), VALUE :: km_min
    REAL(c_double), TARGET, INTENT(INOUT) :: km_c(nc,nlev,1), km_iv(nv,nlev+1,1), km_ie(ne,nlev+1,1)
    CALL interpolate_eddy_viscosity2cell(km_ic, km_min, patch, grf_bdywidth_c, min_rlcell_int-1, km_c)
    CALL interpolate_eddy_viscosity2half_vertex(km_ic, km_min, patch, p_int, km_iv)
    CALL interpolate_eddy_viscosity2half_edge(km_ic, km_min, patch, p_int, km_ie)
  END SUBROUTINE oracle_h_viscosity

  SUBROUTINE oracle_h_tracer(rturb_prandtl, km_ie, rho, state, tend) BIND(C, name='oracle_h_tracer')
    REAL(c_double), VALUE :: rturb_prandtl
    REAL(c_double), INTENT(IN) :: km_ie(ne,nlev+1,1), rho(nc,nlev,1), state(nc,nlev,1)
    REAL(c_double), INTENT(INOUT) :: tend(nc,nlev,1)
    REAL(wp) :: nabla2_e(ne,nlev,1), hori_tend_c(nc,nlev,1)
    INTEGER :: jb, jk, je, jc, rl_start, rl_end, i_startblk, i_endblk, i_startidx, i_endidx
#include "tracer.inc"
  END SUBROUTINE oracle_h_tracer

  SUBROUTINE oracle_h_energy(rturb_prandtl, zfactor, km_ie, rho, energy, tend_energy) BIND(C, name='oracle_h_energy')
    REAL(c_double), VALUE :: rturb_prandtl, zfactor
    REAL(c_double), INTENT(IN) :: km_ie(ne,nlev+1,1), rho(nc,nlev,1), energy(nc,nlev,1)
    REAL(c_double), INTENT(INOUT) :: tend_energy(nc,nlev,1)
    REAL(wp) :: nabla2_e(ne,nlev,1), hori_tend_c(nc,nlev,1)
    INTEGER :: jb, jk, je, jc, rl_start, rl_end, i_startblk, i_endblk, i_startidx, i_endidx
#include "energy.inc"
  END SUBROUTINE oracle_h_energy

  SUBROUTINE oracle_h_hor_wind(rho, vn, u_vert, v_vert, km_c, km_iv, div_c, mflux_u, mflux_v, tot_tend, stress, &
       tend_u, tend_v) BIND(C, name='oracle_h_hor_wind')
    REAL(c_double), INTENT(IN) :: rho(nc,nlev,1), vn(ne,nlev,1), u_vert(nv,nlev,1), v_vert(nv,nlev,1), &
         km_c(nc,nlev,1), km_iv(nv,nlev+1,1), div_c(nc,nlev,1), mflux_u(nc,1), mflux_v(nc,1)
    REAL(c_double), INTENT(INOUT) :: tot_tend(ne,nlev,1), stress(ne,1), tend_u(nc,nlev,1), tend_v(nc,nlev,1)
    REAL(wp), PARAMETER :: z_2by3  = 2._wp/3._wp
    REAL(wp) :: inv_rhoe(ne,nlev,1), vn_vert1, vn_vert2, vn_vert3, vn_vert4, dvt, flux_up_c, flux_dn_c, &
         flux_up_v, flux_dn_v, stress_c1n, stress_c2n, flux_dn_e
    INTEGER :: jb, jk, je, jcn, jbn, jvn, rl_start, rl_end, i_startblk, i_endblk, i_startidx, i_endidx
#include "hor_wind.inc"
    jb = 1
    DO je = 1, ne
#include "stress.inc"
      stress(je,jb) = flux_dn_e
    END DO
    CALL rbf_vec_interpol_cell(tot_tend, patch, p_int, tend_u, tend_v, lacc=.TRUE., opt_rlend=min_rlcell_int)
  END SUBROUTINE oracle_h_hor_wind

  SUBROUTINE oracle_h_vert_wind(pum1, pvm1, vn, u_vert, v_vert, w_vert, w_ie, km_ic, km_iv, inv_dzh, inv_rho_ic, &
       vt_e, tend) BIND(C, name='oracle_h_vert_wind')
    REAL(c_double), INTENT(IN) :: pum1(nc,nlev,1), pvm1(nc,nlev,1), vn(ne,nlev,1), u_vert(nv,nlev,1), &
         v_vert(nv,nlev,1), w_vert(nv,nlev+1,1), w_ie(ne,nlev+1,1), km_ic(nc,nlev+1,1), km_iv(nv,nlev+1,1), &
         inv_dzh(nc,nlev+1,1), inv_rho_ic(nc,nlev+1,1)
    REAL(c_double), INTENT(INOUT) :: vt_e(ne,nlev,1), tend(nc,nlev+1,1)
    REAL(wp) :: hori_tend_e(ne,nlev+1,1), dvn1, dvn2, dvt1, dvt2, flux_up_c, flux_dn_c, flux_up_v, flux_dn_v
    INTEGER :: jb, jk, je, jc, jcn, jbn, jvn, rl_start, rl_end, i_startblk, i_endblk, i_startidx, i_endidx
    CALL rbf_vec_interpol_edge(vn, patch, p_int, vt_e, lacc=.TRUE., opt_rlend=min_rledge_int-1)   ! mo_vdf.f90:1701
#include "vert_wind.inc"
  END SUBROUTINE oracle_h_vert_wind
END MODULE icon_tmx_horizontal_oracle

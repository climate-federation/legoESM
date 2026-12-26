! BIND(C) entry points around ICON's src/atm_phy_les/mo_sgs_turbmetric.f90 (3-D LES turbulence with terrain
! metric terms).  One block, level 1 = model top.  No arithmetic is written here: the wrapper stores inputs,
! calls ICON's routines (reached because that one file is compiled with -DPRIVATE=PUBLIC, vote Q1) and copies
! arrays out.  The module variables carry the names of the driver's dummies, because lines 113-193 of the
! driver are included byte for byte (driver_begin.inc, vote Q11), as are lines 236-237 (driver_dry.inc).
!
! Call order: les_setup, les_config_set, les_io(put) ..., les_step(k) ..., les_io(get) ...
MODULE les_sgs_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double, c_char, c_null_char
  USE, INTRINSIC :: ieee_arithmetic, ONLY: ieee_value, ieee_quiet_nan
  USE mo_kind, ONLY: wp
  USE mo_exception, ONLY: message
  USE mo_fortran_tools, ONLY: init
  USE mo_impl_constants, ONLY: min_rlcell, min_rlcell_int
  USE mo_model_domain, ONLY: t_patch
  USE mo_loopindices, ONLY: get_indices_c
  USE mo_intp_data_strc, ONLY: t_int_state
  USE mo_nonhydro_types, ONLY: t_nh_prog, t_nh_diag, t_nh_metrics
  USE mo_nwp_phy_types, ONLY: t_nwp_phy_diag, t_nwp_phy_tend
  USE mo_nwp_lnd_types, ONLY: t_lnd_prog, t_lnd_diag
  USE mo_surface_les, ONLY: surface_conditions
  USE mo_parallel_config, ONLY: nproma, p_test_run
  USE mo_run_config, ONLY: iqv, iqc, iqtke, msg_level
  USE mo_atm_phy_nwp_config, ONLY: atm_phy_nwp_config
  USE mo_les_config, ONLY: les_config
  USE mo_turbulent_diagnostic, ONLY: is_sampling_time, n_sgs_flx
  USE mo_sync, ONLY: seen, nseen
  USE mo_nh_vert_interp_les, ONLY: vert_intp_full2half_cell_3d, brunt_vaisala_freq, init_vertical_grid_for_les
  USE mo_sgs_turbmetric, ONLY: drive_subgrid_diffusion_m, smagorinsky_model, prognostic_tke, diffuse_hori_velocity, &
    & diffuse_vert_velocity, diffuse_scalar, diffuse_tke, tracer_theta, tracer_qv, tracer_qc, inmodule, &
    & km_iv, km_ie, km_c, kh_ie, theta_v, rho_ic, div_c, u_vert, v_vert, w_ie, w_vert, u_iv, v_iv, vn_ie, vt_ie
  IMPLICIT NONE
  PRIVATE

  TYPE(t_patch), TARGET, SAVE :: p_patch
  TYPE(t_int_state), TARGET, SAVE :: p_int
  TYPE(t_nh_metrics), TARGET, SAVE :: p_nh_metrics
  TYPE(t_nh_prog), SAVE :: p_nh_prog, p_nh_prog_now_rcf, p_nh_prog_rcf
  TYPE(t_nh_diag), SAVE :: p_nh_diag
  TYPE(t_nwp_phy_diag), SAVE :: prm_diag
  TYPE(t_nwp_phy_tend), TARGET, SAVE :: prm_nwp_tend
  TYPE(t_lnd_prog), SAVE :: p_prog_lnd_now, p_prog_lnd_new
  TYPE(t_lnd_diag), SAVE :: p_diag_lnd
  REAL(wp), SAVE :: dt = 0._wp, p_sim_time = 0._wp
  REAL(wp), ALLOCATABLE, SAVE :: theta(:,:,:), D_11_ie(:,:,:), D_12_ie(:,:,:), D_13_ie(:,:,:), diff_tke(:,:,:)

CONTAINS

  ! Geometry and storage.  tke_levels: number of levels of the TKE tracer array; ICON has nlev, but
  ! diffuse_tke reads level nlev+1 of it, so the fixtures give it nlev+1 (vote Q4).  alloc_kh_ie = 0 leaves
  ! kh_ie unallocated, as ICON does (vote Q2).
  SUBROUTINE les_setup(nc, ne, nv, nlev, tke_levels, alloc_kh_ie, c2e, e2c, e2c2v, v2c, idx_c, idx_e, idx_v, &
       pnv, dnv, pnc, coeff_c, coeff_e, coeff_v) BIND(C, name='les_setup')
    INTEGER(c_int), VALUE :: nc, ne, nv, nlev, tke_levels, alloc_kh_ie
    INTEGER(c_int), INTENT(IN) :: c2e(nc,3), e2c(ne,2), e2c2v(ne,4), v2c(nv,6), idx_c(9,nc), idx_e(4,ne), idx_v(6,nv)
    REAL(c_double), INTENT(IN) :: pnv(ne,4,2), dnv(ne,4,2), pnc(ne,2,2), coeff_c(9,2,nc), coeff_e(4,ne), coeff_v(6,2,nv)
    TYPE(t_patch) :: fresh_patch               ! default-initialised at every call: nothing is left from the last case
    TYPE(t_int_state) :: fresh_int
    TYPE(t_nh_metrics) :: fresh_metrics
    TYPE(t_nh_prog) :: fresh_prog
    TYPE(t_nh_diag) :: fresh_diag
    TYPE(t_nwp_phy_diag) :: fresh_phy
    TYPE(t_nwp_phy_tend) :: fresh_tend
    INTEGER :: n, k, h
    n = MAX(nc, ne, nv); k = nlev; h = nlev + 1
    nproma = n
    msg_level = 0
    p_patch = fresh_patch
    p_int = fresh_int
    p_nh_metrics = fresh_metrics
    p_nh_prog = fresh_prog; p_nh_prog_now_rcf = fresh_prog; p_nh_prog_rcf = fresh_prog
    p_nh_diag = fresh_diag
    prm_diag = fresh_phy
    prm_nwp_tend = fresh_tend
    IF (ALLOCATED(kh_ie)) DEALLOCATE(kh_ie)
    IF (alloc_kh_ie /= 0) ALLOCATE(kh_ie(n,h,1), SOURCE=0._wp)
    IF (ALLOCATED(diff_tke)) DEALLOCATE(diff_tke, D_11_ie, D_12_ie, D_13_ie)
    ALLOCATE(diff_tke(n,h,1), D_11_ie(n,h,1), D_12_ie(n,h,1), D_13_ie(n,h,1), SOURCE=0._wp)

    p_patch%nlev = k; p_patch%nlevp1 = h
    p_patch%cells%end_index = nc; p_patch%edges%end_index = ne; p_patch%verts%end_index = nv
    p_patch%cells%owned%n = nc
    ALLOCATE(p_patch%cells%edge_idx(n,1,3), p_patch%cells%edge_blk(n,1,3), p_patch%edges%cell_idx(n,1,2), &
      & p_patch%edges%cell_blk(n,1,2), p_patch%edges%vertex_idx(n,1,4), p_patch%edges%vertex_blk(n,1,4), &
      & p_patch%verts%cell_idx(n,1,6), p_patch%verts%cell_blk(n,1,6), SOURCE=1)
    p_patch%cells%edge_idx(1:nc,1,:) = c2e
    p_patch%edges%cell_idx(1:ne,1,:) = e2c
    p_patch%edges%vertex_idx(1:ne,1,:) = e2c2v
    p_patch%verts%cell_idx(1:nv,1,:) = v2c
    ALLOCATE(p_patch%edges%primal_normal_vert(n,1,4), p_patch%edges%dual_normal_vert(n,1,4), &
      & p_patch%edges%primal_normal_cell(n,1,2))
    p_patch%edges%primal_normal_vert(1:ne,1,:)%v1 = pnv(:,:,1)
    p_patch%edges%primal_normal_vert(1:ne,1,:)%v2 = pnv(:,:,2)
    p_patch%edges%dual_normal_vert(1:ne,1,:)%v1 = dnv(:,:,1)
    p_patch%edges%dual_normal_vert(1:ne,1,:)%v2 = dnv(:,:,2)
    p_patch%edges%primal_normal_cell(1:ne,1,:)%v1 = pnc(:,:,1)
    p_patch%edges%primal_normal_cell(1:ne,1,:)%v2 = pnc(:,:,2)
    ALLOCATE(p_int%rbf_vec_idx_c(9,n,1), p_int%rbf_vec_blk_c(9,n,1), p_int%rbf_vec_idx_e(4,n,1), &
      & p_int%rbf_vec_blk_e(4,n,1), p_int%rbf_vec_idx_v(6,n,1), p_int%rbf_vec_blk_v(6,n,1), SOURCE=1)
    ALLOCATE(p_int%rbf_vec_coeff_c(9,2,n,1), p_int%rbf_vec_coeff_e(4,n,1), p_int%rbf_vec_coeff_v(6,2,n,1), SOURCE=0._wp)
    p_int%rbf_vec_idx_c(:,1:nc,1) = idx_c; p_int%rbf_vec_coeff_c(:,:,1:nc,1) = coeff_c
    p_int%rbf_vec_idx_e(:,1:ne,1) = idx_e; p_int%rbf_vec_coeff_e(:,1:ne,1) = coeff_e
    p_int%rbf_vec_idx_v(:,1:nv,1) = idx_v; p_int%rbf_vec_coeff_v(:,:,1:nv,1) = coeff_v

    ALLOCATE(p_patch%cells%area(n,1), p_patch%edges%tangent_orientation(n,1), p_patch%edges%inv_primal_edge_length(n,1), &
      & p_patch%edges%inv_dual_edge_length(n,1), p_patch%edges%inv_vert_vert_length(n,1), &
      & p_patch%edges%edge_vert_length(n,1,2), &
      & p_int%c_lin_e(n,2,1), p_int%e_bln_c_s(n,3,1), p_int%geofac_div(n,3,1), p_int%cells_aw_verts(n,6,1), SOURCE=0._wp)
    ALLOCATE(p_nh_metrics%wgtfac_c(n,h,1), p_nh_metrics%wgtfacq_c(n,3,1), p_nh_metrics%wgtfacq1_c(n,3,1), &
      & p_nh_metrics%wgtfac_e(n,h,1), p_nh_metrics%wgtfacq_e(n,3,1), p_nh_metrics%wgtfacq1_e(n,3,1), &
      & p_nh_metrics%mixing_length_sq(n,h,1), p_nh_metrics%ddqz_z_half(n,h,1), p_nh_metrics%inv_ddqz_z_half(n,h,1), &
      & p_nh_metrics%inv_ddqz_z_half_e(n,h,1), p_nh_metrics%inv_ddqz_z_half_v(n,h,1), p_nh_metrics%inv_ddqz_z_full(n,k,1), &
      & p_nh_metrics%inv_ddqz_z_full_e(n,k,1), p_nh_metrics%inv_ddqz_z_full_v(n,k,1), &
      & p_nh_metrics%ddxn_z_full(n,k,1), p_nh_metrics%ddxn_z_full_c(n,k,1), p_nh_metrics%ddxn_z_full_v(n,k,1), &
      & p_nh_metrics%ddxn_z_half_e(n,h,1), p_nh_metrics%ddxn_z_half_c(n,h,1), &
      & p_nh_metrics%ddxt_z_full(n,k,1), p_nh_metrics%ddxt_z_full_c(n,k,1), p_nh_metrics%ddxt_z_full_v(n,k,1), &
      & p_nh_metrics%ddxt_z_half_e(n,h,1), p_nh_metrics%ddxt_z_half_c(n,h,1), p_nh_metrics%ddxt_z_half_v(n,h,1), SOURCE=0._wp)
    ALLOCATE(p_nh_prog%w(n,h,1), p_nh_prog%vn(n,k,1), p_nh_prog%rho(n,k,1), p_nh_prog%exner(n,k,1), &
      & p_nh_prog%tracer(n,k,1,iqtke), p_nh_prog_now_rcf%tke(n,h,1), p_nh_prog_rcf%tke(n,h,1), &
      & p_nh_prog_rcf%tracer(n,tke_levels,1,iqtke), p_nh_diag%u(n,k,1), p_nh_diag%v(n,k,1), p_nh_diag%temp(n,k,1), &
      & p_nh_diag%tempv(n,k,1), p_nh_diag%ddt_tracer_adv(n,k,1,iqtke), SOURCE=0._wp)
    ALLOCATE(prm_diag%tkvm(n,h,1), prm_diag%tkvh(n,h,1), prm_diag%bruvais(n,h,1), prm_diag%mech_prod(n,h,1), &
      & prm_diag%umfl_s(n,1), prm_diag%vmfl_s(n,1), prm_diag%shfl_s(n,1), prm_diag%lhfl_s(n,1), &
      & prm_diag%turb_diag_1dvar(h,n_sgs_flx), SOURCE=0._wp)
    ALLOCATE(prm_nwp_tend%ddt_u_turb(n,k,1), prm_nwp_tend%ddt_v_turb(n,k,1), prm_nwp_tend%ddt_w_turb(n,h,1), &
      & prm_nwp_tend%ddt_temp_turb(n,k,1), prm_nwp_tend%ddt_tracer_turb(n,k,1,iqtke), SOURCE=0._wp)
  END SUBROUTINE les_setup

  SUBROUTINE les_config_set(inwp_turb, vert_scheme_type, dry, sampling, test_run, turb_prandtl, rturb_prandtl, km_min, &
       dt_) BIND(C, name='les_config_set')
    INTEGER(c_int), VALUE :: inwp_turb, vert_scheme_type, dry, sampling, test_run
    REAL(c_double), VALUE :: turb_prandtl, rturb_prandtl, km_min, dt_
    atm_phy_nwp_config(1)%inwp_turb = inwp_turb
    les_config(1)%vert_scheme_type = vert_scheme_type
    les_config(1)%is_dry_cbl = dry /= 0
    les_config(1)%les_metric = .TRUE.
    les_config(1)%turb_prandtl = turb_prandtl
    les_config(1)%rturb_prandtl = rturb_prandtl
    les_config(1)%km_min = km_min
    is_sampling_time = sampling /= 0
    p_test_run = test_run /= 0
    dt = dt_
  END SUBROUTINE les_config_set

  ! One call of the driver's sequence (0-10), its clean-up (11), the whole driver (12), the metric set-up (13), and
  ! NaN in every work array that the driver has allocated but not set by the end of step 0 (14; vote Q3).
  SUBROUTINE les_step(step) BIND(C, name='les_step')
    INTEGER(c_int), VALUE :: step
    INTEGER :: nlev, nlevp1, i_startblk, i_endblk, i_startidx, i_endidx, rl_start, rl_end, jb, jc, jk, jg
    REAL(wp) :: nan
    nseen = 0
    SELECT CASE (step)
    CASE (0)
#include "driver_begin.inc"
    CASE (1)
      CALL brunt_vaisala_freq(p_patch, p_nh_metrics, nproma, theta_v, prm_diag%bruvais, lacc=.TRUE.)
    CASE (2)
      CALL smagorinsky_model(p_nh_prog, p_nh_metrics, p_patch, p_int, prm_diag%tkvh, prm_diag%mech_prod, prm_diag%tkvm, &
        & prm_diag%bruvais, D_11_ie, D_12_ie, D_13_ie)
    CASE (3)
      CALL diffuse_tke(p_nh_prog_now_rcf%tke, p_nh_prog_rcf%tracer(:,:,:,iqtke), p_nh_metrics, p_patch, p_int, diff_tke, &
        & prm_diag, dt)
    CASE (4)
      CALL prognostic_tke(p_nh_prog, p_nh_prog_now_rcf, p_nh_prog_rcf, p_nh_diag, p_nh_metrics, p_patch, p_int, prm_diag, &
        & dt, D_11_ie, D_12_ie, D_13_ie)
    CASE (5)
      CALL diffuse_hori_velocity(p_nh_prog, p_nh_diag, p_nh_metrics, p_patch, p_int, prm_diag, prm_nwp_tend%ddt_u_turb, &
        & prm_nwp_tend%ddt_v_turb, D_11_ie, D_12_ie, D_13_ie, dt)
    CASE (6)
      CALL diffuse_vert_velocity(p_nh_prog, p_nh_diag, p_nh_metrics, p_patch, p_int, prm_diag%tkvm, &
        & prm_nwp_tend%ddt_w_turb, dt)
    CASE (7)
      CALL diffuse_scalar(theta, p_nh_metrics, p_patch, p_int, prm_nwp_tend%ddt_temp_turb, p_nh_prog%exner, prm_diag, &
        & p_nh_prog%rho, dt, tracer_theta)
    CASE (8)
      CALL diffuse_scalar(p_nh_prog%tracer(:,:,:,iqv), p_nh_metrics, p_patch, p_int, prm_nwp_tend%ddt_tracer_turb(:,:,:,iqv), &
        & p_nh_prog%exner, prm_diag, p_nh_prog%rho, dt, tracer_qv)
    CASE (9)
      CALL diffuse_scalar(p_nh_prog%tracer(:,:,:,iqc), p_nh_metrics, p_patch, p_int, prm_nwp_tend%ddt_tracer_turb(:,:,:,iqc), &
        & p_nh_prog%exner, prm_diag, p_nh_prog%rho, dt, tracer_qc)
    CASE (10)
#include "driver_dry.inc"
    CASE (11)
      DEALLOCATE(u_vert, v_vert, w_vert, vn_ie, vt_ie, w_ie, km_iv, km_ie, theta, theta_v, km_c, rho_ic, div_c, u_iv, v_iv)
    CASE (12)
      CALL drive_subgrid_diffusion_m(p_sim_time, p_nh_prog, p_nh_prog_now_rcf, p_nh_prog_rcf, p_nh_diag, p_nh_metrics, &
        & p_patch, p_int, p_prog_lnd_now, p_prog_lnd_new, p_diag_lnd, prm_diag, prm_nwp_tend, dt, lacc=.TRUE.)
    CASE (13)
      CALL init_vertical_grid_for_les(1, p_patch, p_int, p_nh_metrics)
    CASE (14)
      nan = ieee_value(nan, ieee_quiet_nan)
      u_vert = nan; v_vert = nan; u_iv = nan; v_iv = nan; w_vert = nan; vn_ie = nan; vt_ie = nan; w_ie = nan; div_c = nan
      D_11_ie = nan; D_12_ie = nan; D_13_ie = nan; diff_tke = nan
      IF (ALLOCATED(kh_ie)) kh_ie = nan
    CASE DEFAULT
      ERROR STOP 'les_step: unknown step'
    END SELECT
  END SUBROUTINE les_step

  ! Copy the first n rows of the named array in (put /= 0) or out; nk = its number of columns.
  SUBROUTINE les_io(cname, buf, n, nk, put) BIND(C, name='les_io')
    CHARACTER(KIND=c_char), INTENT(IN) :: cname(*)
    INTEGER(c_int), VALUE :: n, nk, put
    REAL(c_double), INTENT(INOUT) :: buf(n,nk)
    CHARACTER(LEN=32) :: name
    INTEGER :: i
    name = ' '
    DO i = 1, LEN(name)
      IF (cname(i) == c_null_char) EXIT
      name(i:i) = cname(i)
    END DO
#define IO(key, arr) CASE (key); CALL xfer(arr, SIZE(arr,1), SIZE(arr)/SIZE(arr,1))
    SELECT CASE (name)
    IO('area', p_patch%cells%area)
    IO('tangent_orientation', p_patch%edges%tangent_orientation)
    IO('inv_primal_edge_length', p_patch%edges%inv_primal_edge_length)
    IO('inv_dual_edge_length', p_patch%edges%inv_dual_edge_length)
    IO('inv_vert_vert_length', p_patch%edges%inv_vert_vert_length)
    IO('edge_vert_length', p_patch%edges%edge_vert_length)
    IO('c_lin_e', p_int%c_lin_e)
    IO('e_bln_c_s', p_int%e_bln_c_s)
    IO('geofac_div', p_int%geofac_div)
    IO('cells_aw_verts', p_int%cells_aw_verts)
    IO('wgtfac_c', p_nh_metrics%wgtfac_c)
    IO('wgtfacq_c', p_nh_metrics%wgtfacq_c)
    IO('wgtfacq1_c', p_nh_metrics%wgtfacq1_c)
    IO('wgtfac_e', p_nh_metrics%wgtfac_e)
    IO('wgtfacq_e', p_nh_metrics%wgtfacq_e)
    IO('wgtfacq1_e', p_nh_metrics%wgtfacq1_e)
    IO('mixing_length_sq', p_nh_metrics%mixing_length_sq)
    IO('ddqz_z_half', p_nh_metrics%ddqz_z_half)
    IO('inv_ddqz_z_half', p_nh_metrics%inv_ddqz_z_half)
    IO('inv_ddqz_z_half_e', p_nh_metrics%inv_ddqz_z_half_e)
    IO('inv_ddqz_z_half_v', p_nh_metrics%inv_ddqz_z_half_v)
    IO('inv_ddqz_z_full', p_nh_metrics%inv_ddqz_z_full)
    IO('inv_ddqz_z_full_e', p_nh_metrics%inv_ddqz_z_full_e)
    IO('inv_ddqz_z_full_v', p_nh_metrics%inv_ddqz_z_full_v)
    IO('ddxn_z_full', p_nh_metrics%ddxn_z_full)
    IO('ddxn_z_full_c', p_nh_metrics%ddxn_z_full_c)
    IO('ddxn_z_full_v', p_nh_metrics%ddxn_z_full_v)
    IO('ddxn_z_half_e', p_nh_metrics%ddxn_z_half_e)
    IO('ddxn_z_half_c', p_nh_metrics%ddxn_z_half_c)
    IO('ddxt_z_full', p_nh_metrics%ddxt_z_full)
    IO('ddxt_z_full_c', p_nh_metrics%ddxt_z_full_c)
    IO('ddxt_z_full_v', p_nh_metrics%ddxt_z_full_v)
    IO('ddxt_z_half_e', p_nh_metrics%ddxt_z_half_e)
    IO('ddxt_z_half_c', p_nh_metrics%ddxt_z_half_c)
    IO('ddxt_z_half_v', p_nh_metrics%ddxt_z_half_v)
    IO('w', p_nh_prog%w)
    IO('vn', p_nh_prog%vn)
    IO('rho', p_nh_prog%rho)
    IO('exner', p_nh_prog%exner)
    IO('qv', p_nh_prog%tracer(:,:,:,iqv))
    IO('qc', p_nh_prog%tracer(:,:,:,iqc))
    IO('u', p_nh_diag%u)
    IO('v', p_nh_diag%v)
    IO('temp', p_nh_diag%temp)
    IO('tempv', p_nh_diag%tempv)
    IO('umfl_s', prm_diag%umfl_s)
    IO('vmfl_s', prm_diag%vmfl_s)
    IO('shfl_s', prm_diag%shfl_s)
    IO('lhfl_s', prm_diag%lhfl_s)
    IO('tke_now', p_nh_prog_now_rcf%tke)
    IO('tke_new', p_nh_prog_rcf%tke)
    IO('tke_tracer', p_nh_prog_rcf%tracer(:,:,:,iqtke))
    IO('ddt_tke_adv', p_nh_diag%ddt_tracer_adv(:,:,:,iqtke))
    IO('km_ic', prm_diag%tkvm)
    IO('kh_ic', prm_diag%tkvh)
    IO('bruvais', prm_diag%bruvais)
    IO('mech_prod', prm_diag%mech_prod)
    IO('theta', theta)
    IO('theta_v', theta_v)
    IO('rho_ic', rho_ic)
    IO('w_vert', w_vert)
    IO('w_ie', w_ie)
    IO('u_vert', u_vert)
    IO('v_vert', v_vert)
    IO('vn_ie', vn_ie)
    IO('vt_ie', vt_ie)
    IO('u_iv', u_iv)
    IO('v_iv', v_iv)
    IO('D_11_ie', D_11_ie)
    IO('D_12_ie', D_12_ie)
    IO('D_13_ie', D_13_ie)
    IO('div_c', div_c)
    IO('km_c', km_c)
    IO('km_iv', km_iv)
    IO('km_ie', km_ie)
    IO('kh_ie', kh_ie)
    IO('diff_tke', diff_tke)
    IO('ddt_u', prm_nwp_tend%ddt_u_turb)
    IO('ddt_v', prm_nwp_tend%ddt_v_turb)
    IO('ddt_w', prm_nwp_tend%ddt_w_turb)
    IO('ddt_temp', prm_nwp_tend%ddt_temp_turb)
    IO('ddt_qv', prm_nwp_tend%ddt_tracer_turb(:,:,:,iqv))
    IO('ddt_qc', prm_nwp_tend%ddt_tracer_turb(:,:,:,iqc))
    IO('profiles', prm_diag%turb_diag_1dvar)
    IO('seen1', seen(1)%a)
    IO('seen2', seen(2)%a)
    CASE DEFAULT
      WRITE(0,*) 'les_io: unknown name ', name
      ERROR STOP 1
    END SELECT
  CONTAINS
    SUBROUTINE xfer(a, na, ka)
      INTEGER, INTENT(IN) :: na, ka
      REAL(wp), INTENT(INOUT) :: a(na,ka)
      IF (ka /= nk .OR. n > na) THEN
        WRITE(0,*) 'les_io: wrong shape for ', name, n, nk, na, ka
        ERROR STOP 1
      END IF
      IF (put /= 0) THEN
        a(1:n,:) = buf
      ELSE
        buf = a(1:n,:)
      END IF
    END SUBROUTINE xfer
  END SUBROUTINE les_io

  INTEGER(c_int) FUNCTION les_nseen() BIND(C, name='les_nseen')
    les_nseen = nseen
  END FUNCTION les_nseen
END MODULE les_sgs_oracle

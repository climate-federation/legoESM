! BIND(C) entry points (ctypes) to ICON's wind, thermodynamic and convection output diagnostics (opt_diag_x: verbatim
! spans of mo_opt_nwp_diagnostics.f90, extract.py).  NO ARITHMETIC here: oracle_set_state copies one block of columns into
! the storage-only types of stubs.f90, every other entry sets the configuration variables its routine reads and calls it.
!
! Arrays are column-major buffers of the caller: full levels (np, nlev), half levels (np, nlev+1), columns (np); level 1 =
! model top; all level and column numbers are ICON's 1-based ones; columns is..ie are computed.  Outputs are INTENT(INOUT)
! here, so the caller's pre-fill shows every slot ICON leaves unwritten.
MODULE oracle_wrapper
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind,                    ONLY: wp
  USE mo_parallel_config,         ONLY: nproma
  USE mo_granules_phys,           ONLY: init_satpres_coeffs
  USE mo_physical_constants,      ONLY: grav, rd, cpd, rdv, o_m_rdv, vtmpc1, tmelt, alvdcp
  USE mo_math_constants,          ONLY: pi
  USE mo_model_domain,            ONLY: t_patch
  USE mo_nonhydro_types,          ONLY: t_nh_prog, t_nh_diag, t_nh_metrics
  USE mo_nwp_phy_types,           ONLY: t_nwp_phy_diag
  USE mo_intp_data_strc,          ONLY: t_int_state
  USE mo_run_config,              ONLY: dtime
  USE mo_atm_phy_nwp_config,      ONLY: atm_phy_nwp_config
  USE mo_nonhydrostatic_config,   ONLY: kstart_moist
  USE mo_grid_config,             ONLY: l_limited_area
  USE mo_nwp_tuning_config,       ONLY: tune_dursun_scaling, itune_vis_diag, itune_ceiling_diag
  USE opt_diag_x
  IMPLICIT NONE
  PRIVATE
  INTEGER, PARAMETER :: jg = 1, ntracer = 9
  TYPE(t_patch), TARGET :: patch, parent
  TYPE(t_nh_prog)       :: prog
  TYPE(t_nh_diag)       :: diag
  TYPE(t_nh_metrics)    :: metrics
  TYPE(t_nwp_phy_diag)  :: phy
  TYPE(t_int_state)     :: int_state

CONTAINS

  ! Selects ICON's saturation pressure coefficients (namelist itype_satpres_coeffs, 1 = DWD default, 2 = IFS) through
  ! ICON's own init_satpres_coeffs.  0 on success, -1 if wp /= c_double.
  INTEGER(c_int) FUNCTION oracle_init(itype_satpres) BIND(C, name='oracle_init')
    INTEGER(c_int), VALUE :: itype_satpres
    oracle_init = init_satpres_coeffs(itype_satpres)
    IF (wp /= c_double) oracle_init = -1
  END FUNCTION oracle_init

  ! ICON's constants, for the fixture generator and the log
  SUBROUTINE oracle_constants(c) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(OUT) :: c(9)
    c = (/ grav, rd, cpd, rdv, o_m_rdv, vtmpc1, tmelt, alvdcp, pi /)
  END SUBROUTINE oracle_constants

  SUBROUTINE oracle_esat_water(n, t, esat) BIND(C, name='oracle_esat_water')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(INOUT) :: esat(n)
    esat = esat_water(t)
  END SUBROUTINE oracle_esat_water

  ! tracer(:,:,1:9) = qv, qc, qi, qr, qs, qg, qh, qgl, qhl (stubs.f90 mo_run_config); tot(:,:,1:3) = grid + subgrid qv, qc, qi
  SUBROUTINE oracle_set_state(np, nlev, is, ie, z_ifc, z_mc, ddqz_z_full, w, rho, exner, theta_v, temp, pres, u, v, vor, &
       clc, tracer, tot, cosmu0, k950, ktype, mbas_con, mtop_con) BIND(C, name='oracle_set_state')
    INTEGER(c_int), VALUE :: np, nlev, is, ie
    REAL(c_double), INTENT(IN) :: z_ifc(np,nlev+1), z_mc(np,nlev), ddqz_z_full(np,nlev), w(np,nlev+1), rho(np,nlev), &
         exner(np,nlev), theta_v(np,nlev), temp(np,nlev), pres(np,nlev), u(np,nlev), v(np,nlev), vor(np,nlev), &
         clc(np,nlev), tracer(np,nlev,ntracer), tot(np,nlev,3), cosmu0(np)
    INTEGER(c_int), INTENT(IN) :: k950(np), ktype(np), mbas_con(np), mtop_con(np)
    INTEGER :: jt, jc
    IF (ASSOCIATED(metrics%z_ifc)) CALL free_state()
    nproma = np
    patch%nlev = nlev
    patch%stub_startidx = is
    patch%stub_endidx = ie
    ALLOCATE(metrics%z_ifc(np,nlev+1,1), metrics%z_mc(np,nlev,1), metrics%ddqz_z_full(np,nlev,1), prog%w(np,nlev+1,1), &
         prog%rho(np,nlev,1), prog%exner(np,nlev,1), prog%theta_v(np,nlev,1), prog%tracer(np,nlev,1,ntracer), &
         diag%temp(np,nlev,1), diag%pres(np,nlev,1), diag%u(np,nlev,1), diag%v(np,nlev,1), diag%vor(np,nlev,1), &
         phy%clc(np,nlev,1), phy%cosmu0(np,1), phy%low_ent_zone(np,1), phy%k950(np,1), phy%ktype(np,1), &
         phy%mbas_con(np,1), phy%mtop_con(np,1), prog%tracer_ptr(ntracer), phy%tot_ptr(3))
    metrics%z_ifc(:,:,1) = z_ifc
    metrics%z_mc(:,:,1) = z_mc
    metrics%ddqz_z_full(:,:,1) = ddqz_z_full
    prog%w(:,:,1) = w
    prog%rho(:,:,1) = rho
    prog%exner(:,:,1) = exner
    prog%theta_v(:,:,1) = theta_v
    prog%tracer(:,:,1,:) = tracer
    DO jt = 1, ntracer
      prog%tracer_ptr(jt)%p_3d => prog%tracer(:,:,:,jt)
    END DO
    DO jt = 1, 3
      ALLOCATE(phy%tot_ptr(jt)%p_3d(np,nlev,1))
      phy%tot_ptr(jt)%p_3d(:,:,1) = tot(:,:,jt)
    END DO
    diag%temp(:,:,1) = temp
    diag%pres(:,:,1) = pres
    diag%u(:,:,1) = u
    diag%v(:,:,1) = v
    diag%vor(:,:,1) = vor
    phy%clc(:,:,1) = clc
    phy%cosmu0(:,1) = cosmu0
    phy%k950(:,1) = k950
    phy%ktype(:,1) = ktype
    phy%mbas_con(:,1) = mbas_con
    phy%mtop_con(:,1) = mtop_con
    ! until oracle_set_parents is called: every cell is its own parent, its own four children and its only neighbour
    CALL alloc_parent(np, is, ie, 1)
    DO jc = 1, np
      parent%cells%child_idx(jc,1,:) = jc
      int_state%cell_environ%idx(jc,1,1) = jc
    END DO
    int_state%cell_environ%area_norm = 1.0_wp
  END SUBROUTINE oracle_set_state

  SUBROUTINE free_state()
    INTEGER :: jt
    DO jt = 1, 3
      DEALLOCATE(phy%tot_ptr(jt)%p_3d)
    END DO
    DEALLOCATE(metrics%z_ifc, metrics%z_mc, metrics%ddqz_z_full, prog%w, prog%rho, prog%exner, prog%theta_v, &
         prog%tracer, diag%temp, diag%pres, diag%u, diag%v, diag%vor, phy%clc, phy%cosmu0, phy%low_ent_zone, phy%k950, &
         phy%ktype, phy%mbas_con, phy%mtop_con, prog%tracer_ptr, phy%tot_ptr)
  END SUBROUTINE free_state

  SUBROUTINE alloc_parent(np, is, ie, nmax)
    INTEGER, INTENT(IN) :: np, is, ie, nmax
    IF (ALLOCATED(parent%cells%child_idx)) DEALLOCATE(parent%cells%child_idx, parent%cells%child_blk, &
         int_state%cell_environ%idx, int_state%cell_environ%blk, int_state%cell_environ%area_norm)
    ALLOCATE(parent%cells%child_idx(np,1,4), parent%cells%child_blk(np,1,4), int_state%cell_environ%idx(np,1,nmax), &
         int_state%cell_environ%blk(np,1,nmax), int_state%cell_environ%area_norm(np,1,nmax))
    parent%nlev = patch%nlev
    parent%stub_startidx = is
    parent%stub_endidx = ie
    parent%cells%child_idx = -1
    parent%cells%child_blk = 1
    int_state%cell_environ%idx = -1
    int_state%cell_environ%blk = 1
    int_state%cell_environ%area_norm = 0.0_wp
    int_state%cell_environ%max_nmbr_nghbr_cells = nmax
  END SUBROUTINE alloc_parent

  ! A neighbourhood for the 'updraft in environment' test of compute_field_lpi: npar parent cells (1..npar of the block),
  ! the four children of each, and up to nmax neighbouring parents; an entry counts where area_norm > 1e-7 (ICON)
  SUBROUTINE oracle_set_parents(npar, nmax, child_idx, environ_idx, area_norm) BIND(C, name='oracle_set_parents')
    INTEGER(c_int), VALUE :: npar, nmax
    INTEGER(c_int), INTENT(IN) :: child_idx(npar,4), environ_idx(npar,nmax)
    REAL(c_double), INTENT(IN) :: area_norm(npar,nmax)
    CALL alloc_parent(nproma, 1, npar, nmax)
    parent%cells%child_idx(1:npar,1,:) = child_idx
    int_state%cell_environ%idx(1:npar,1,:) = environ_idx
    int_state%cell_environ%area_norm(1:npar,1,:) = area_norm
  END SUBROUTINE oracle_set_parents

  ! slev = 0: opt_slev and opt_elev absent (an unallocated actual is an absent optional argument, F2008 12.5.2.12)
  SUBROUTINE oracle_omega(slev, elev, omega) BIND(C, name='oracle_omega')
    INTEGER(c_int), VALUE :: slev, elev
    REAL(c_double), INTENT(INOUT) :: omega(nproma,patch%nlev,1)
    INTEGER, ALLOCATABLE :: opt_slev, opt_elev
    IF (slev > 0) THEN
      ALLOCATE(opt_slev, opt_elev)
      opt_slev = slev
      opt_elev = elev
    END IF
    CALL compute_field_omega(patch, prog, omega, opt_slev=opt_slev, opt_elev=opt_elev, lacc=.FALSE.)
  END SUBROUTINE oracle_omega

  SUBROUTINE oracle_lpi(kstart, inwp_gscp, l2moment, limited_area, lpi) BIND(C, name='oracle_lpi')
    INTEGER(c_int), VALUE :: kstart, inwp_gscp, l2moment, limited_area
    REAL(c_double), INTENT(INOUT) :: lpi(nproma,1)
    kstart_moist(jg) = kstart
    l_limited_area = limited_area /= 0
    atm_phy_nwp_config(jg)%lhave_graupel = .TRUE.
    atm_phy_nwp_config(jg)%inwp_gscp = inwp_gscp
    atm_phy_nwp_config(jg)%l2moment = l2moment /= 0
    CALL compute_field_lpi(patch, jg, parent, int_state, metrics, prog, prog, diag, lpi, lacc=.FALSE.)
  END SUBROUTINE oracle_lpi

  SUBROUTINE oracle_ceiling(kstart, itune, ceiling_height) BIND(C, name='oracle_ceiling')
    INTEGER(c_int), VALUE :: kstart, itune
    REAL(c_double), INTENT(INOUT) :: ceiling_height(nproma,1)
    kstart_moist(jg) = kstart
    itune_ceiling_diag = itune
    CALL compute_field_ceiling(patch, jg, metrics, phy, ceiling_height, lacc=.FALSE.)
  END SUBROUTINE oracle_ceiling

  SUBROUTINE oracle_shallow_heights(hbas_sc, htop_sc) BIND(C, name='oracle_shallow_heights')
    REAL(c_double), INTENT(INOUT) :: hbas_sc(nproma,1), htop_sc(nproma,1)
    CALL compute_field_hbas_sc(patch, metrics, phy, hbas_sc, lacc=.FALSE.)
    CALL compute_field_htop_sc(patch, metrics, phy, htop_sc, lacc=.FALSE.)
  END SUBROUTINE oracle_shallow_heights

  SUBROUTINE oracle_uh_max(zmin, zmax, uh_max) BIND(C, name='oracle_uh_max')
    REAL(c_double), VALUE :: zmin, zmax
    REAL(c_double), INTENT(INOUT) :: uh_max(nproma,1)
    CALL compute_field_uh_max(patch, metrics, prog, diag, zmin, zmax, uh_max, lacc=.FALSE.)
  END SUBROUTINE oracle_uh_max

  SUBROUTINE oracle_cell_tracks(vorw_ctmax, w_ctmax) BIND(C, name='oracle_cell_tracks')
    REAL(c_double), INTENT(INOUT) :: vorw_ctmax(nproma,1), w_ctmax(nproma,1)
    CALL compute_field_vorw_ctmax(patch, metrics, diag, vorw_ctmax, lacc=.FALSE.)
    CALL compute_field_w_ctmax(patch, metrics, prog, w_ctmax, lacc=.FALSE.)
  END SUBROUTINE oracle_cell_tracks

  ! nopt = 0: neither dursun_m nor dursun_r associated, 1: dursun_m, 2: both (vote Q10); the pressure is that of the
  ! lowest level, as in ICON's caller (mo_nwp_diagnosis.f90:2476-2492)
  SUBROUTINE oracle_dursun(nopt, dt_phy, scaling, thresh, width, zsct, swflxsfc, swflx_up_sfc, swflx_dn_sfc_diff, &
       twater, dursun, dursun_m, dursun_r) BIND(C, name='oracle_dursun')
    INTEGER(c_int), VALUE :: nopt
    REAL(c_double), VALUE :: dt_phy, scaling, thresh, width, zsct
    REAL(c_double), INTENT(IN) :: swflxsfc(nproma,1), swflx_up_sfc(nproma,1), swflx_dn_sfc_diff(nproma,1), twater(nproma,1)
    REAL(c_double), INTENT(INOUT) :: dursun(nproma,1)
    REAL(c_double), INTENT(INOUT), TARGET :: dursun_m(nproma,1), dursun_r(nproma,1)
    REAL(wp), POINTER :: pm(:,:), pr(:,:)
    NULLIFY(pm, pr)
    IF (nopt >= 1) pm => dursun_m
    IF (nopt >= 2) pr => dursun_r
    tune_dursun_scaling = scaling
    CALL compute_field_dursun(patch, dt_phy, dursun, swflxsfc, swflx_up_sfc, swflx_dn_sfc_diff, phy%cosmu0, thresh, &
         width, pm, pr, zsct, diag%pres(:,patch%nlev,:), twater, lacc=.FALSE.)
  END SUBROUTINE oracle_dursun

  SUBROUTINE oracle_updraft_duration(dt, neighbor_idx, wdur, wup_mask) BIND(C, name='oracle_updraft_duration')
    REAL(c_double), VALUE :: dt
    INTEGER(c_int), INTENT(IN) :: neighbor_idx(nproma,3)
    REAL(c_double), INTENT(INOUT) :: wdur(nproma,1)
    INTEGER(c_int), INTENT(INOUT) :: wup_mask(nproma,1)
    dtime = dt
    ALLOCATE(patch%cells%neighbor_idx(nproma,1,3), patch%cells%neighbor_blk(nproma,1,3))
    patch%cells%neighbor_idx(:,1,:) = neighbor_idx
    patch%cells%neighbor_blk = 1
    CALL compute_updraft_duration(patch, prog%w, wdur, wup_mask)
    DEALLOCATE(patch%cells%neighbor_idx, patch%cells%neighbor_blk)
  END SUBROUTINE oracle_updraft_duration

  SUBROUTINE oracle_wshear(nh, heights, wshear_u, wshear_v) BIND(C, name='oracle_wshear')
    INTEGER(c_int), VALUE :: nh
    REAL(c_double), INTENT(IN) :: heights(nh)
    REAL(c_double), INTENT(INOUT) :: wshear_u(nproma,nh,1), wshear_v(nproma,nh,1)
    CALL compute_field_wshear(patch, metrics, diag%u, heights, wshear_u)
    CALL compute_field_wshear(patch, metrics, diag%v, heights, wshear_v)
  END SUBROUTINE oracle_wshear

  SUBROUTINE oracle_lapserate(pu, pl, lapserate) BIND(C, name='oracle_lapserate')
    REAL(c_double), VALUE :: pu, pl
    REAL(c_double), INTENT(INOUT) :: lapserate(nproma,1)
    CALL compute_field_lapserate(patch, metrics, diag, pu, pl, lapserate)
  END SUBROUTINE oracle_lapserate

  SUBROUTINE oracle_srh(nh, heights, z_up_meanwind, z_low_shear, z_up_shear, dz_shear, srh) BIND(C, name='oracle_srh')
    INTEGER(c_int), VALUE :: nh
    REAL(c_double), INTENT(IN) :: heights(nh)
    REAL(c_double), VALUE :: z_up_meanwind, z_low_shear, z_up_shear, dz_shear
    REAL(c_double), INTENT(INOUT) :: srh(nproma,nh,1)
    CALL compute_field_srh(patch, metrics, diag, heights, z_up_meanwind, z_low_shear, z_up_shear, dz_shear, srh)
  END SUBROUTINE oracle_srh

  SUBROUTINE oracle_visibility(itune, lhave_graupel, icpl_rad_reff, icalc_reff, vis) BIND(C, name='oracle_visibility')
    INTEGER(c_int), VALUE :: itune, lhave_graupel, icpl_rad_reff, icalc_reff
    REAL(c_double), INTENT(INOUT) :: vis(nproma,1)
    itune_vis_diag = itune
    atm_phy_nwp_config(jg)%lhave_graupel = lhave_graupel /= 0
    atm_phy_nwp_config(jg)%icpl_rad_reff = icpl_rad_reff
    atm_phy_nwp_config(jg)%icalc_reff = icalc_reff
    CALL compute_field_visibility(patch, prog, prog, diag, phy, jg, vis, lacc=.FALSE.)
  END SUBROUTINE oracle_visibility

  SUBROUTINE oracle_inversion_height(kstart, inv_height, low_ent_zone) BIND(C, name='oracle_inversion_height')
    INTEGER(c_int), VALUE :: kstart
    REAL(c_double), INTENT(INOUT) :: inv_height(nproma,1), low_ent_zone(nproma,1)
    kstart_moist(jg) = kstart
    phy%low_ent_zone = low_ent_zone
    CALL compute_field_inversion_height(patch, jg, metrics, prog, diag, phy, inv_height)
    low_ent_zone = phy%low_ent_zone
  END SUBROUTINE oracle_inversion_height

END MODULE oracle_wrapper

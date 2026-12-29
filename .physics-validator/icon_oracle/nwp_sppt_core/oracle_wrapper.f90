! BIND(C) entry points of the compiled ICON SPPT core (via ctypes).  Every entry forwards to ONE routine of
! src/sppt/mo_sppt_core.f90 or mo_sppt_config.f90, both compiled whole; the wrapper only points ICON's types at the caller's
! arrays and sets the switches.  No arithmetic.
!
! Arrays are column-major buffers of the caller in ICON's block layout (nproma, nlev, nblks[, n]); level 1 = model top.
! first(jb):last(jb) are the cells ICON treats in block jb; the other cells belong to the lateral boundary zone.
! Order of the last axis: the nine fast tendencies are T, u, v, qv, qc, qi, qr, qs, qg; the six water increments are
! qv, qc, qi, qr, qs, qg; tracers are qv, qc, qi, qr, qs[, qg], then any others.
MODULE nwp_sppt_core_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind,                  ONLY: wp
  USE mtime,                    ONLY: datetime
  USE mo_physical_constants,    ONLY: p0ref, rd, grav
  USE mo_model_domain,          ONLY: t_patch
  USE mo_loopindices,           ONLY: first_cell, last_cell
  USE mo_vertical_coord_table,  ONLY: vct_a
  USE mo_run_config,            ONLY: iqv, iqc, iqi, iqr, iqs, iqg
  USE mo_nonhydrostatic_config, ONLY: kstart_moist
  USE mo_atm_phy_nwp_config,    ONLY: atm_phy_nwp_config
  USE mo_nonhydro_types,        ONLY: t_nh_prog
  USE mo_nwp_phy_types,         ONLY: t_nwp_phy_tend
  USE mo_sppt_types,            ONLY: t_sppt
  USE mo_sppt_config,           ONLY: configure_sppt, sppt_config
  USE mo_sppt_core,             ONLY: time_interpol_rn, calc_tend, pert_tend, apply_tend
  IMPLICIT NONE
  PRIVATE
CONTAINS

  ! 0 on success, -1 if wp is not c_double.  Hands out the three ICON constants of the taper.
  INTEGER(c_int) FUNCTION oracle_init(p0ref_out, rd_out, grav_out) BIND(C, name='oracle_init')
    REAL(c_double), INTENT(OUT) :: p0ref_out, rd_out, grav_out
    p0ref_out = p0ref
    rd_out = rd
    grav_out = grav
    oracle_init = MERGE(0, -1, wp == c_double)
  END FUNCTION oracle_init

  ! Tracer indices as ICON sets them for one-moment microphysics: graupel 6 with inwp_gscp = 2, 0 (none) otherwise.
  SUBROUTINE oracle_switches(graupel, detrain, kstart) BIND(C, name='oracle_switches')
    INTEGER(c_int), VALUE :: graupel, detrain, kstart
    iqv = 1; iqc = 2; iqi = 3; iqr = 4; iqs = 5
    iqg = MERGE(6, 0, graupel /= 0)
    atm_phy_nwp_config(1)%ldetrain_conv_prec = detrain /= 0
    kstart_moist(1) = kstart
  END SUBROUTINE oracle_switches

  SUBROUTINE set_blocks(patch, nproma, nlev, nblks, first, last)
    TYPE(t_patch), INTENT(INOUT) :: patch
    INTEGER, INTENT(IN) :: nproma, nlev, nblks, first(nblks), last(nblks)
    patch%nlev = nlev
    patch%cells%start_block(:) = 1
    patch%cells%end_block(:) = nblks
    IF (ALLOCATED(patch%cells%center)) DEALLOCATE (patch%cells%center)
    ALLOCATE (patch%cells%center(nproma, nblks))
    first_cell = first
    last_cell = last
  END SUBROUTINE set_blocks

  ! configure_sppt, one domain with one cell: the vertical taper from the height table.
  SUBROUTINE oracle_taper(nlev, height, taper) BIND(C, name='oracle_taper')
    INTEGER(c_int), VALUE :: nlev
    REAL(c_double), INTENT(IN)  :: height(nlev+1)
    REAL(c_double), INTENT(OUT) :: taper(nlev)
    TYPE(t_patch) :: patch(1)
    TYPE(datetime), TARGET :: now
    TYPE(datetime), POINTER :: p_now
    CALL set_blocks(patch(1), 1, nlev, 1, [1], [1])
    vct_a = height
    sppt_config(1)%lsppt = .TRUE.
    sppt_config(1)%hinc_rn = 21600._wp
    sppt_config(1)%dlat_rn = 5._wp
    sppt_config(1)%dlon_rn = 5._wp
    p_now => now
    CALL configure_sppt(1, patch, p_now)
    taper = sppt_config(1)%taper
    DEALLOCATE (sppt_config(1)%taper)
  END SUBROUTINE oracle_taper

  ! time_interpol_rn at the moment when its time weight is exactly 1 (elapsed = hinc_rn), so that rn_3d = rn * taper.
  SUBROUTINE oracle_taper_rn(nproma, nlev, nblks, first, last, rn, taper, rn_3d) BIND(C, name='oracle_taper_rn')
    INTEGER(c_int), VALUE :: nproma, nlev, nblks
    INTEGER(c_int), INTENT(IN) :: first(nblks), last(nblks)
    REAL(c_double), INTENT(IN) :: rn(nproma, nblks), taper(nlev)
    REAL(c_double), INTENT(INOUT) :: rn_3d(nproma, nlev, nblks)
    TYPE(t_patch) :: patch
    TYPE(datetime), TARGET :: now
    TYPE(datetime), POINTER :: p_now
    CALL set_blocks(patch, nproma, nlev, nblks, first, last)
    sppt_config(1)%hinc_rn = 21600._wp
    sppt_config(1)%validity_date_rn_2d_new%seconds = 21600._wp
    now%seconds = 0._wp
    sppt_config(1)%taper = taper
    p_now => now
    CALL time_interpol_rn(patch, sppt_config(1), rn, rn, p_now, rn_3d, lacc=.TRUE.)
    DEALLOCATE (sppt_config(1)%taper)
  END SUBROUTINE oracle_taper_rn

  SUBROUTINE oracle_calc_tend(nproma, nlev, nblks, first, last, ddt, var_new, var_now, dt) BIND(C, name='oracle_calc_tend')
    INTEGER(c_int), VALUE :: nproma, nlev, nblks
    INTEGER(c_int), INTENT(IN) :: first(nblks), last(nblks)
    REAL(c_double), INTENT(INOUT) :: ddt(nproma, nlev, nblks)
    REAL(c_double), INTENT(IN) :: var_new(nproma, nlev, nblks), var_now(nproma, nlev, nblks)
    REAL(c_double), VALUE :: dt
    INTEGER :: jb
    DO jb = 1, nblks
      CALL calc_tend(first(jb), last(jb), nlev, ddt(:,:,jb), var_new(:,:,jb), var_now(:,:,jb), dt, lacc=.TRUE.)
    END DO
  END SUBROUTINE oracle_calc_tend

  SUBROUTINE point_at(sppt, rn_3d, fast, incr)
    TYPE(t_sppt), INTENT(INOUT) :: sppt
    REAL(wp), TARGET, CONTIGUOUS, INTENT(IN) :: rn_3d(:,:,:), fast(:,:,:,:), incr(:,:,:,:)
    sppt%rn_3d => rn_3d
    sppt%ddt_temp_fast => fast(:,:,:,1)
    sppt%ddt_u_fast    => fast(:,:,:,2)
    sppt%ddt_v_fast    => fast(:,:,:,3)
    sppt%ddt_qv_fast   => fast(:,:,:,4)
    sppt%ddt_qc_fast   => fast(:,:,:,5)
    sppt%ddt_qi_fast   => fast(:,:,:,6)
    sppt%ddt_qr_fast   => fast(:,:,:,7)
    sppt%ddt_qs_fast   => fast(:,:,:,8)
    sppt%ddt_qg_fast   => fast(:,:,:,9)
    sppt%ddt_qv => incr(:,:,:,1)
    sppt%ddt_qc => incr(:,:,:,2)
    sppt%ddt_qi => incr(:,:,:,3)
    sppt%ddt_qr => incr(:,:,:,4)
    sppt%ddt_qs => incr(:,:,:,5)
    sppt%ddt_qg => incr(:,:,:,6)
  END SUBROUTINE point_at

  SUBROUTINE oracle_pert_tend(nproma, nlev, nblks, first, last, rn_3d, fast, conv, rho, ddt_t, ddt_u, ddt_v, incr) &
      & BIND(C, name='oracle_pert_tend')
    INTEGER(c_int), VALUE :: nproma, nlev, nblks
    INTEGER(c_int), INTENT(IN) :: first(nblks), last(nblks)
    REAL(c_double), TARGET, INTENT(IN) :: rn_3d(nproma, nlev, nblks), fast(nproma, nlev, nblks, 9)
    REAL(c_double), TARGET, INTENT(IN) :: conv(nproma, nlev, nblks, 5)
    REAL(c_double), INTENT(IN) :: rho(nproma, nlev, nblks)
    REAL(c_double), INTENT(INOUT) :: ddt_t(nproma, nlev, nblks), ddt_u(nproma, nlev, nblks), ddt_v(nproma, nlev, nblks)
    REAL(c_double), TARGET, INTENT(INOUT) :: incr(nproma, nlev, nblks, 6)
    TYPE(t_sppt) :: sppt
    TYPE(t_nwp_phy_tend) :: prm_nwp_tend
    INTEGER :: jb
    CALL point_at(sppt, rn_3d, fast, incr)
    prm_nwp_tend%ddt_tracer_pconv => conv
    DO jb = 1, nblks
      CALL pert_tend(jb, 1, first(jb), last(jb), nlev, sppt, prm_nwp_tend, rho(:,:,jb), &
        &            ddt_t(:,:,jb), ddt_u(:,:,jb), ddt_v(:,:,jb), lacc=.TRUE.)
    END DO
  END SUBROUTINE oracle_pert_tend

  SUBROUTINE oracle_apply_tend(nproma, nlev, nblks, ntracer, first, last, incr, tracer, dt) BIND(C, name='oracle_apply_tend')
    INTEGER(c_int), VALUE :: nproma, nlev, nblks, ntracer
    INTEGER(c_int), INTENT(IN) :: first(nblks), last(nblks)
    REAL(c_double), TARGET, INTENT(IN) :: incr(nproma, nlev, nblks, 6)
    REAL(c_double), TARGET, INTENT(INOUT) :: tracer(nproma, nlev, nblks, ntracer)
    REAL(c_double), VALUE :: dt
    REAL(wp), TARGET, ALLOCATABLE :: unused(:,:,:,:)      ! apply_tend reads neither the pattern nor the fast tendencies
    TYPE(t_sppt) :: sppt
    TYPE(t_nh_prog) :: prog
    TYPE(t_patch) :: patch
    CALL set_blocks(patch, nproma, nlev, nblks, first, last)
    ALLOCATE (unused(1, 1, 1, 9))
    CALL point_at(sppt, unused(:,:,:,1), unused, incr)
    prog%tracer => tracer
    CALL apply_tend(patch, sppt, prog, dt, lacc=.TRUE.)
  END SUBROUTINE oracle_apply_tend

END MODULE nwp_sppt_core_oracle

module vdiff_oracle
  use iso_c_binding, only: c_int, c_double
  use mo_kind, only: wp
  use mo_grid_config, only: grid_angular_velocity
  use mo_granules_phys, only: init_satpres_coeffs
  use mo_nh_testcases_nml, only: isrfc_type, ufric, shflx, lhflx
  use mo_run_config, only: iforcing
  use mo_sleve_config, only: top_height
  use mo_convect_tables, only: init_convect_tables
  use mo_turb_vdiff_config, only: t_vdiff_config, vdiff_config_init, vdiff_config_update
  use mo_turb_vdiff_params, only: tpfac1
  use vdiff_diag, only: atm_exchange_coeff
  use vdiff_solver
  implicit none
contains
  subroutine run_vdiff(n, ntr, nt, options, params, full, half, fc, tracers, emissions, sfc, tile, boundary, &
                       interior, scalar, heat, down, a, a_bottom, b_setup, b_bottom, b, &
                       ab_richt, bb_richt, richt, momentum, flux, b_boundary, solution, &
                       tendency, tr_tendency, diagnostics, z0tile, tke, times) bind(c)
    integer(c_int), value :: n, ntr, nt
    integer(c_int), intent(in) :: options(6)
    real(c_double), intent(in) :: params(7)
    real(c_double), intent(in) :: full(1,n,16), half(1,n+1,2), fc(1,2)
    real(c_double), intent(in) :: tracers(1,n,ntr), emissions(1,ntr)
    real(c_double), intent(in) :: sfc(1,9), tile(1,nt,6), boundary(1,9)
    real(c_double), intent(out) :: interior(1,n-1,10), scalar(1,7), heat(1,n), down(1,n,4)
    real(c_double), intent(out) :: a(1,n,3,7), a_bottom(1,3,nt,2)
    real(c_double), intent(out) :: b_setup(1,n,9+ntr), b_bottom(1,nt,2), b(1,n,9+ntr)
    real(c_double), intent(out) :: ab_richt(1,3,nt,2), bb_richt(1,nt,2), richt(1,nt,4)
    real(c_double), intent(out) :: momentum(1,nt,3), flux(1,nt), b_boundary(1,n,9+ntr)
    real(c_double), intent(out) :: solution(1,n,9+ntr), tendency(1,n,9), tr_tendency(1,n,ntr)
    real(c_double), intent(out) :: diagnostics(1,2), z0tile(1,nt), tke(1,n+1), times(1,n,3)
    real(wp) :: dt, zconst, ghf(1,n), ghh(1,n+1), invmass(1,n), invmassh(1,n-1)
    real(wp) :: factor(1,n), km(1,n), kv(1,n), kte(1,n), kth(1,n)
    real(wp) :: up_tend(1,n,9), up_tr(1,n,ntr), up_diag(1,2), up_z0tile(1,nt), up_sol(1,n,9+ntr)
    real(wp), allocatable :: ufl(:), vfl(:)
    type(t_vdiff_config) :: cfg
    logical, save :: tables_initialized = .false.
    integer :: k, water, land

    if (.not. tables_initialized) then
      ! mo_atmo_nonhydrostatic.f90:331–333 initializes default Tetens coefficients.
      if (init_satpres_coeffs() /= 0) error stop 'default saturation coefficients'
      call init_convect_tables
      tables_initialized = .true.
    end if
    call vdiff_config_init(cfg)
    cfg%lmix_max = params(7)
    call vdiff_config_update(cfg)
    call init_vdiff_solver(2, ntr)

    iforcing = options(1)
    isrfc_type = options(2)
    ljsb = options(3) > 0
    land = options(3)
    water = options(4)
    if (options(5) /= 0) ufl = boundary(:,3)
    if (options(6) /= 0) vfl = boundary(:,4)
    dt = params(1)
    ufric = params(2)
    grid_angular_velocity = params(3)
    top_height = params(4)
    shflx = params(5)
    lhflx = params(6)

    ! Transcribed vdiff_down, mo_turb_vdiff.f90:375–404, 466–488.
    ghf = full(:,:,1) - half(1,n+1,1)
    ghh = half(:,:,1) - half(1,n+1,1)
    invmass = 1._wp / full(:,:,3)
    invmassh = 2._wp / (full(:,:n-1,3) + full(:,2:,3))
    call atm_exchange_coeff(1, 1, 1, 1, n, n-1, dt, fc(:,1), ghf, ghh, full(:,:,2), &
                            full(:,:,5), full(:,:,6), full(:,:,7), full(:,:,8), full(:,:,9), full(:,:,10), &
                            full(:,:,4), half(:,:,2), full(:,:,11), fc(:,2), full(:,:,16), full(:,:,15), cfg, &
                            heat, scalar(:,1), interior(:,:,1), interior(:,:,2), interior(:,:,3), interior(:,:,4), &
                            interior(:,:,5), interior(:,:,6), interior(:,:,7), interior(:,:,8), &
                            scalar(:,2), scalar(:,3), scalar(:,4), scalar(:,5), scalar(:,6), &
                            interior(:,:,9), interior(:,:,10), .false.)

    ! vdiff_down:488–536. Surface outputs consumed by this stage are explicit.
    km(:,:n-1) = interior(:,:,3)
    km(:,n) = sfc(:,2)
    kv(:,:n-1) = interior(:,:,5)
    kv(:,n) = sfc(:,3)
    kte(:,:n-1) = interior(:,:,6)
    kte(:,n) = sfc(:,4)
    kth(:,:n-1) = interior(:,:,7)
    kth(:,n) = sfc(:,5)
    factor(:,:n-1) = interior(:,:,8)
    factor(:,n) = sfc(:,1)
    down(:,:n-1,1) = interior(:,:,9)
    down(:,n,1) = sfc(:,8)
    down(:,:n-1,2) = interior(:,:,10)
    down(:,n,2) = -999._wp
    down(:,:n-1,3) = interior(:,:,2)
    down(:,n,3) = sfc(:,6)
    if (isrfc_type == 1) down(:,n,3) = sfc(:,9)
    down(:,:n-1,4) = interior(:,:,1)
    down(:,n,4) = sfc(:,7)

    ! vdiff_down:698–735. Zero-initialize reserved slots for banking.
    zconst = tpfac1 * dt
    factor = factor * zconst
    scalar(:,7) = factor(:,n)
    a = 0._wp
    a_bottom = 0._wp
    call matrix_setup_elim(1, 1, 1, n, n-1, nt, km, interior(:,:,4), tile(:,:,1), kv, &
                           kte, kth, factor, invmass, invmassh, a, a_bottom)
    b_setup = 0._wp
    b_bottom = 0._wp
    call rhs_setup(1, 1, 1, n, n-1, nt, ntr, dt, full(:,:,5), full(:,:,6), heat, &
                   full(:,:,9), full(:,:,12), full(:,:,13), full(:,:,14), tracers, emissions, &
                   invmass, down(:,:,3), down(:,:,4), a, b_setup, b_bottom)
    b = b_setup
    call rhs_elim(1, 1, n, a, b)

    ab_richt = a_bottom
    bb_richt = b_bottom
    call matrix_to_richtmyer_coeff(1, 1, n, nt, land, a(:,:,:,imh:imqv), b(:,:,ih:iqv), &
                                   dt, boundary(:,7), ab_richt, bb_richt, &
                                   richt(:,:,1), richt(:,:,2), richt(:,:,3), richt(:,:,4), &
                                   .false., pcair=boundary(:,8), pcsat=boundary(:,9))
    call vdiff_get_richtmyer_coeff_momentum(1, 1, n, nt, a, b, factor(:,n), tile(:,:,2), &
                                           full(:,:,3), momentum(:,:,1), momentum(:,:,2), momentum(:,:,3), .false.)
    do k = 1, nt
      call vdiff_surface_flux(1, 1, dt, factor(:,n), tile(:,k,2), &
                              momentum(:,k,1), momentum(:,k,2), tile(:,k,6), flux(:,k))
    end do
    b_boundary = b
    call vdiff_update_boundary(1, 1, n, dt, full(:,n,3), boundary(:,1), boundary(:,2), &
                               a, a_bottom, heat(:,n), full(:,n,9), b_boundary, .false., ufl, vfl)
    solution = b_boundary
    call rhs_bksub(1, 1, n, a, solution)
    tendency(:,:,7) = full(:,:,14)
    z0tile = tile(:,:,5)
    call vdiff_tendencies(1, 1, 1, n, n-1, ntr, nt, water, dt, &
                          full(:,:,5), full(:,:,6), full(:,:,7), full(:,:,3), &
                          full(:,:,9), full(:,:,12), full(:,:,13), tracers, full(:,:,2), heat, &
                          down(:,:,3), down(:,:,4), tile(:,:,2), tile(:,:,3), solution, &
                          boundary(:,5), boundary(:,6), tile(:,:,4), cfg, diagnostics(:,1), &
                          tendency(:,:,7), z0tile, tendency(:,:,1), tendency(:,:,2), tendency(:,:,3), &
                          tendency(:,:,4), tendency(:,:,5), tendency(:,:,6), tr_tendency, &
                          diagnostics(:,2), tendency(:,:,8), tendency(:,:,9))
    up_sol = b_boundary
    up_tend(:,:,7) = full(:,:,14)
    up_z0tile = tile(:,:,5)
    call vdiff_up(1, 1, 1, n, n-1, ntr, nt, water, 2, dt, tile(:,:,3), tile(:,:,2), a, heat, &
                  full(:,:,5), full(:,:,6), full(:,:,7), full(:,:,3), full(:,:,9), full(:,:,12), full(:,:,13), &
                  tracers, full(:,:,2), down(:,:,3), cfg, up_sol, boundary(:,5), boundary(:,6), &
                  boundary(:,5), boundary(:,6), tile(:,:,4), down(:,:,4), up_tend(:,:,7), up_z0tile, &
                  up_diag(:,1), up_tend(:,:,1), up_tend(:,:,2), up_tend(:,:,3), up_tend(:,:,4), up_tend(:,:,5), &
                  up_tend(:,:,6), up_tr, up_diag(:,2), up_tend(:,:,9), up_tend(:,:,8), .false.)
    if (any(up_sol /= solution) .or. any(up_tend /= tendency) .or. any(up_tr /= tr_tendency) .or. &
        any(up_diag /= diagnostics) .or. any(up_z0tile /= z0tile)) error stop 'up composition'
    call vdiff_get_tke(1, 1, n, cfg, tendency(:,:,8), down(:,:,1), tke, .false.)

    do k = 1, n
      times(1,k,1) = vdiff_mixed_time_value(full(1,k,6), full(1,k,5))
      times(1,k,2) = vdiff_new_time_value(times(1,k,1), full(1,k,5))
      times(1,k,3) = vdiff_new_time_value(solution(1,k,iu), full(1,k,5), scaled=.true.)
    end do
    call cleanup_vdiff_solver()
  end subroutine
end module

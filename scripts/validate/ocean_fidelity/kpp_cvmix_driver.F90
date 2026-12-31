! Standalone CVMix boundary-layer depth for a batch of columns: kpp_cvmix_driver INPUT OUTPUT.
! Build against CVMix-src src/shared (pinned commit in kpp_cvmix_oracle.py).
! Input, stream float64 file: ncol, nlev, dz(nlev), then per column
!   ustar [m/s], bf_stable [m2/s3, > 0 stabilising], delta_buoy(nlev), delta_V2(nlev), N_iface(nlev+1).
! Output, stream float64: per column the CVMix depth with and without the Monin-Obukhov limit.
program kpp_cvmix_driver
  use cvmix_kinds_and_types, only : r8 => cvmix_r8
  use cvmix_kpp
  implicit none
  real(r8) :: head(2), ustar, bf, h(2), kh
  real(r8), allocatable :: dz(:), zw(:), zt(:), db(:), dv2(:), n(:), ws(:), bfk(:), ri(:)
  type(cvmix_kpp_params_type), target :: par(2)
  character(len=512) :: fin, fout
  integer :: ncol, nlev, i, k, m
  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(10, file=trim(fin), access='stream', form='unformatted', status='old')
  open(11, file=trim(fout), access='stream', form='unformatted', status='replace')
  read(10) head
  ncol = nint(head(1)); nlev = nint(head(2))
  allocate(dz(nlev), zw(nlev+1), zt(nlev), db(nlev), dv2(nlev), n(nlev+1), ws(nlev), bfk(nlev), ri(nlev))
  read(10) dz
  zw(1) = 0.0_r8
  do k = 1, nlev
    zw(k+1) = zw(k) - dz(k)
    zt(k) = zw(k) - 0.5_r8*dz(k)
  end do
  do m = 1, 2
    call cvmix_init_kpp(ri_crit=0.3_r8, minVtsqr=1e-10_r8, vonkarman=0.4_r8, surf_layer_ext=0.1_r8, &
                        Cv=1.6_r8, interp_type='quadratic', lEkman=.false., lMonOb=(m == 1), &
                        CVmix_kpp_params_user=par(m))
  end do
  do i = 1, ncol
    read(10) ustar, bf, db, dv2, n
    bfk = bf
    ! arguments: sigma, boundary-layer depth [m, positive], buoyancy flux, friction velocity
    call cvmix_kpp_compute_turbulent_scales(1.0_r8, -zt, bfk, ustar, w_s=ws, CVmix_kpp_params_user=par(1))
    ri = cvmix_kpp_compute_bulk_Richardson(zt, db, dv2, ws_cntr=ws, N_iface=n, CVmix_kpp_params_user=par(1))
    do m = 1, 2
      call cvmix_kpp_compute_OBL_depth(ri, zw, h(m), kh, zt_cntr=zt, surf_fric=ustar, surf_buoy=bfk, &
                                       CVmix_kpp_params_user=par(m))
    end do
    write(11) h
  end do
end program kpp_cvmix_driver

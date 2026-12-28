! Standalone driver for the CAM6 (cam_cesm2_1_rel_60) RIDGE orographic
! gravity-wave drag oracle.  It reproduces gw_drag.F90's gw_rdg_calc
! (:1936-2203, type BETA) on columns read from a text file: for each of the
! n_rdg ridges  kwvrdg, effgw (:2077-2080) -> gw_rdg_src -> gw_rdg_belowpeak
! -> gw_rdg_break_trap(ldo_trapped_waves=.false.) -> gw_drag_prof(kwvrdg,
! satfac_in=1, lapply_vdiff=gw_rdg_do_vdiff) ; tendencies summed over ridges;
! energy_change -> flx_heat.  gw_rdg's module parameters are set through its
! own gw_rdg_readnl from a namelist the driver writes with the CAM6 f09
! values.  alpha = 0: CAM's kwvrdg branch never uses the damping (taudmp =
! tau(k+1), gw_common.F90:509).  kvtt = 0.  vramp unassociated (gw_top_taper
! = .false.), tau_0_ubc = .false., ktop = 1.  gw_rdg / gw_common / coords_1d
! / linear_1d_operators / vdiff_lu_solver / gw_diffusion compiled UNMODIFIED.
program gw_rdg_driver
  use gw_utils, only: r8
  use coords_1d, only: Coords1D
  use gw_common, only: GWBand, gw_common_init, gw_prof, gw_drag_prof, energy_change
  use gw_rdg, only: gw_rdg_readnl, gw_rdg_src, gw_rdg_belowpeak, gw_rdg_break_trap, gw_rdg_do_vdiff
  implicit none
  integer :: ncol, pver, ncnst, nrdg, i, k, m, nn, iu, ou
  real(r8) :: gravit, rair, cpair, dt, effgw_rdg, effgw_rdg_max, cd_llb, prndl
  real(r8) :: c_gammamax, frx0, frx1, fr_c, orohmin, orostratmin, orom2min
  real(r8), allocatable :: pint(:,:), t(:,:), u(:,:), v(:,:), zm(:,:), zi(:,:)
  real(r8), allocatable :: mxdis(:,:), angll(:,:), anixy(:,:), hwdth(:,:), afrac(:,:)
  real(r8), allocatable :: rhoi(:,:), nm(:,:), ni(:,:), piln(:,:), dse(:,:), alpha(:)
  real(r8), allocatable :: q(:,:,:), kvtt(:,:), effgw(:), kwvrdg(:)
  real(r8), allocatable :: tau(:,:,:), ubm(:,:), ubi(:,:), xv(:), yv(:), c(:,:)
  real(r8), allocatable :: utgw(:,:), vtgw(:,:), ttgw(:,:), qtgw(:,:,:)
  real(r8), allocatable :: egwdffi(:,:), gwut(:,:,:), dttdf(:,:), dttke(:,:)
  real(r8), allocatable :: pu(:,:), pv(:,:), ps(:,:), pq(:,:,:), taurx(:,:), taury(:,:), de(:)
  real(r8), allocatable :: ubmsrc(:), usrc(:), vsrc(:), nsrc(:), rsrc(:), m2src(:), tlb(:), bwv(:)
  real(r8), allocatable :: Fr1(:), Fr2(:), Frx(:), tauoro(:), taudsw(:), hdspwv(:), hdspdw(:), wbr(:)
  integer, allocatable :: src_level(:), tend_level(:), bwv_level(:), tlb_level(:), isoflag(:)
  integer, allocatable :: src_out(:,:)
  real(r8), allocatable :: diag(:,:,:)
  real(r8), pointer :: vramp(:) => null()
  type(Coords1D) :: p
  type(GWBand) :: band_oro
  character(len=512) :: errstring, fin, fout, fnl

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(newunit=iu, file=trim(fin), status='old', action='read')
  read(iu,*) ncol, pver, ncnst, nrdg
  read(iu,*) gravit, rair, cpair
  read(iu,*) dt, effgw_rdg, effgw_rdg_max, cd_llb, prndl
  read(iu,*) c_gammamax, frx0, frx1, fr_c, orohmin, orostratmin, orom2min
  allocate(pint(ncol,pver+1), t(ncol,pver), u(ncol,pver), v(ncol,pver), zm(ncol,pver), &
       zi(ncol,pver+1), q(ncol,pver,ncnst), mxdis(ncol,nrdg), angll(ncol,nrdg), &
       anixy(ncol,nrdg), hwdth(ncol,nrdg), afrac(ncol,nrdg))
  do i = 1, ncol
     read(iu,*) mxdis(i,:)
     read(iu,*) angll(i,:)
     read(iu,*) anixy(i,:)
     read(iu,*) hwdth(i,:)
     read(iu,*) afrac(i,:)
     read(iu,*) pint(i,:)
     read(iu,*) t(i,:)
     read(iu,*) u(i,:)
     read(iu,*) v(i,:)
     read(iu,*) zm(i,:)
     read(iu,*) zi(i,:)
     do m = 1, ncnst
        read(iu,*) q(i,:,m)
     end do
  end do
  close(iu)

  ! CAM6 f09 gw_rdg_nl (namelist_defaults_cam.xml:528-539, build-namelist:3342-3361).
  fnl = trim(fout)//'.nl'
  open(newunit=ou, file=trim(fnl), status='replace', action='write')
  write(ou,'(a)') '&gw_rdg_nl'
  write(ou,'(a)') ' gw_rdg_do_divstream = .true.'
  write(ou,'(a)') ' gw_rdg_do_smooth_regimes = .false.'
  write(ou,'(a)') ' gw_rdg_do_adjust_tauoro = .true.'
  write(ou,'(a)') ' gw_rdg_do_backward_compat = .false.'
  write(ou,'(a)') ' gw_rdg_C_BetaMax_DS = 0.0d0'
  write(ou,'(a)') ' gw_rdg_C_BetaMax_SM = 2.0d0'
  write(ou,'(a,es25.16e3)') ' gw_rdg_C_GammaMax = ', c_gammamax
  write(ou,'(a,es25.16e3)') ' gw_rdg_Frx0 = ', frx0
  write(ou,'(a,es25.16e3)') ' gw_rdg_Frx1 = ', frx1
  write(ou,'(a,es25.16e3)') ' gw_rdg_Fr_c = ', fr_c
  write(ou,'(a,es25.16e3)') ' gw_rdg_orohmin = ', orohmin
  write(ou,'(a)') ' gw_rdg_orovmin = 1.0d-3'
  write(ou,'(a,es25.16e3)') ' gw_rdg_orostratmin = ', orostratmin
  write(ou,'(a,es25.16e3)') ' gw_rdg_orom2min = ', orom2min
  write(ou,'(a)') '/'
  close(ou)
  call gw_rdg_readnl(trim(fnl))

  allocate(alpha(pver+1))
  alpha = 0._r8
  call gw_common_init(pver, .false., 1, gravit, rair, alpha, prndl, 1._r8, errstring)
  if (trim(errstring) /= "") stop 'gw_common_init'
  band_oro = GWBand(0, 2.5_r8, 1._r8, 1.e5_r8)   ! ngwv = 0; kwv/fcrit2 unused with kwvrdg
  p = Coords1D(pint)
  allocate(rhoi(ncol,pver+1), nm(ncol,pver), ni(ncol,pver+1), piln(ncol,pver+1), &
       dse(ncol,pver), kvtt(ncol,pver+1), effgw(ncol), kwvrdg(ncol))
  allocate(tau(ncol,0:0,pver+1), ubm(ncol,pver), ubi(ncol,pver+1), xv(ncol), yv(ncol), &
       c(ncol,0:0), utgw(ncol,pver), vtgw(ncol,pver), ttgw(ncol,pver), qtgw(ncol,pver,ncnst), &
       egwdffi(ncol,pver+1), gwut(ncol,pver,0:0), dttdf(ncol,pver), dttke(ncol,pver), &
       src_level(ncol), tend_level(ncol), bwv_level(ncol), tlb_level(ncol), isoflag(ncol))
  allocate(pu(ncol,pver), pv(ncol,pver), ps(ncol,pver), pq(ncol,pver,ncnst), &
       taurx(ncol,pver+1), taury(ncol,pver+1), de(ncol), ubmsrc(ncol), usrc(ncol), &
       vsrc(ncol), nsrc(ncol), rsrc(ncol), m2src(ncol), tlb(ncol), bwv(ncol), Fr1(ncol), &
       Fr2(ncol), Frx(ncol), tauoro(ncol), taudsw(ncol), hdspwv(ncol), hdspdw(ncol), wbr(ncol))
  allocate(src_out(ncol,nrdg), diag(ncol,nrdg,8))
  piln = log(pint)
  kvtt = 0._r8
  dse = cpair*t + gravit*zm
  call gw_prof(ncol, p, cpair, t, rhoi, nm, ni)
  pu = 0._r8; pv = 0._r8; ps = 0._r8; pq = 0._r8; taurx = 0._r8; taury = 0._r8

  do nn = 1, nrdg
     kwvrdg  = 0.001_r8 / ( hwdth(:,nn) + 0.001_r8 )
     isoflag = 0
     effgw   = effgw_rdg * afrac(:,nn)          ! afrac = hwdth*clngt/gbxar
     effgw   = min( effgw_rdg_max , effgw )
     call gw_rdg_src(ncol, band_oro, p, &
          u, v, t, mxdis(:,nn), angll(:,nn), anixy(:,nn), kwvrdg, isoflag, zi, nm, &
          src_level, tend_level, bwv_level, tlb_level, tau, ubm, ubi, xv, yv,  &
          ubmsrc, usrc, vsrc, nsrc, rsrc, m2src, tlb, bwv, Fr1, Fr2, Frx, c)
     call gw_rdg_belowpeak(ncol, band_oro, cd_llb, &
          t, mxdis(:,nn), anixy(:,nn), kwvrdg, &
          zi, nm, ni, rhoi, &
          src_level, tau, &
          ubmsrc, nsrc, rsrc, m2src, tlb, bwv, Fr1, Fr2, Frx, &
          tauoro, taudsw, hdspwv, hdspdw)
     call gw_rdg_break_trap(ncol, band_oro, &
          zi, nm, ni, ubm, ubi, rhoi, kwvrdg , bwv, tlb, wbr, &
          src_level, tlb_level, hdspwv, hdspdw,  mxdis(:,nn), &
          tauoro, taudsw, tau, &
          ldo_trapped_waves=.false.)
     src_out(:,nn) = src_level
     diag(:,nn,1) = m2src; diag(:,nn,2) = Frx; diag(:,nn,3) = tlb; diag(:,nn,4) = bwv
     diag(:,nn,5) = wbr;   diag(:,nn,6) = tauoro; diag(:,nn,7) = taudsw; diag(:,nn,8) = Fr2
     call gw_drag_prof(ncol, band_oro, p, src_level, tend_level, dt, &
          t, vramp,    &
          piln, rhoi, nm, ni, ubm, ubi, xv, yv,   &
          effgw, c, kvtt, q, dse, tau, utgw, vtgw, &
          ttgw, qtgw, egwdffi,   gwut, dttdf, dttke, &
          kwvrdg=kwvrdg, &
          satfac_in = 1._r8, lapply_vdiff=gw_rdg_do_vdiff )
     pu = pu + utgw; pv = pv + vtgw; ps = ps + ttgw; pq = pq + qtgw
     do k = 1, pver+1
        taurx(:,k) = taurx(:,k) + tau(:,0,k)*xv
        taury(:,k) = taury(:,k) + tau(:,0,k)*yv
     end do
  end do
  call energy_change(dt, p, u, v, pu, pv, ps, de)

  open(newunit=ou, file=trim(fout), status='replace', action='write')
  write(ou,'(a,4i6)') '# ncol pver ncnst nrdg', ncol, pver, ncnst, nrdg
  do i = 1, ncol
     write(ou,'(a,i4,es25.16e3)') 'col', i, de(i)
     write(ou,'(a,100i6)') 'src', src_out(i,:)
     do m = 1, 8
        write(ou,'(a,i0,100es25.16e3)') 'diag', m, diag(i,:,m)
     end do
     write(ou,'(a,100es25.16e3)') 'taux', taurx(i,:)
     write(ou,'(a,100es25.16e3)') 'tauy', taury(i,:)
     write(ou,'(a,100es25.16e3)') 'utgw', pu(i,:)
     write(ou,'(a,100es25.16e3)') 'vtgw', pv(i,:)
     write(ou,'(a,100es25.16e3)') 'ttgw', ps(i,:)/cpair
     do m = 1, ncnst
        write(ou,'(a,i0,100es25.16e3)') 'qtgw', m, pq(i,:,m)
     end do
  end do
  close(ou)
  write(*,*) 'ORACLE_OK', ncol, pver, ncnst, nrdg
end program gw_rdg_driver

! Standalone driver for the CAM6 (cam_cesm2_1_rel_60) BETA-RIDGE orographic
! gravity-wave drag oracle (use_gw_rdg_beta, the CAM6 cam6 physics default).
! It reproduces gw_drag.F90's gw_tend ridge branch (gw_drag.F90:1841-1872) on
! columns read from a text file: gw_prof (gw_drag.F90:1369), mxdis floored at
! 0 (gw_drag.F90:1857-1859), then gw_rdg_calc (gw_drag.F90:1936-2203)
! verbatim: per ridge nn = 1..n_rdg the efficiency / wavenumber, gw_rdg_src,
! gw_rdg_belowpeak, gw_rdg_break_trap(ldo_trapped_waves=trpd_leewv) and
! gw_drag_prof(kwvrdg, satfac_in=1, lapply_vdiff=gw_rdg_do_vdiff), the
! tendencies summed over ridges.  The gw_rdg_nl namelist is READ by CAM's own
! gw_rdg_readnl from the file given as argument 3.  kvtt = 0 (no molecular
! diffusion, gw_drag.F90:1394-1395); gw_top_taper off (vramp null);
! tau_0_ubc .false.; ktop = 1.  The Newtonian alpha profile is not used by the
! ridge path (kwvrdg present: taudmp = tau(k+1)), so alpha = 0 is passed.
! Constants (gravit, rair, cpair) are READ from the input so the oracle runs
! with the caller's constants.  gbxar is read in km^2 (CAM multiplies the topo
! file's GBXAR by (rearth/1000)^2 at init; the caller does that).
! All gw_* / coords_1d / linear_1d_operators / vdiff_lu_solver sources are
! compiled UNMODIFIED.
program gw_rdg_driver
  use gw_utils, only: r8
  use coords_1d, only: Coords1D
  use gw_common, only: GWBand, gw_common_init, gw_prof, gw_drag_prof
  use gw_rdg, only: gw_rdg_readnl, gw_rdg_src, gw_rdg_belowpeak, &
       gw_rdg_break_trap, gw_rdg_do_vdiff
  implicit none
  integer :: ncol, pver, ncnst, nrdg, i, k, m, nn, iu, ou, itrp
  real(r8) :: gravit, rair, cpair, dt, effgw_rdg, effgw_rdg_max, rdg_cd_llb, prndl
  logical :: trpd_leewv
  real(r8), allocatable :: pint(:,:), t(:,:), u(:,:), v(:,:), zm(:,:), zi(:,:)
  real(r8), allocatable :: gbxar(:), mxdis(:,:), angll(:,:), anixy(:,:), hwdth(:,:), clngt(:,:)
  real(r8), allocatable :: rhoi(:,:), nm(:,:), ni(:,:), piln(:,:), dse(:,:), alpha(:)
  real(r8), allocatable :: q(:,:,:), kvtt(:,:), effgw(:), kwvrdg(:)
  real(r8), allocatable :: tau(:,:,:), ubm(:,:), ubi(:,:), xv(:), yv(:), c(:,:)
  real(r8), allocatable :: utgw(:,:), vtgw(:,:), ttgw(:,:), qtgw(:,:,:)
  real(r8), allocatable :: utrdg(:,:), vtrdg(:,:), ttrdg(:,:), qtrdg(:,:,:)
  real(r8), allocatable :: taurx(:,:), taury(:,:)
  real(r8), allocatable :: egwdffi(:,:), gwut(:,:,:), dttdf(:,:), dttke(:,:)
  real(r8), allocatable :: ubmsrc(:), usrc(:), vsrc(:), nsrc(:), rsrc(:), m2src(:)
  real(r8), allocatable :: tlb(:), bwv(:), Fr1(:), Fr2(:), Frx(:)
  real(r8), allocatable :: tauoro(:), taudsw(:), hdspwv(:), hdspdw(:), wbr(:)
  integer, allocatable :: src_level(:), tend_level(:), bwv_level(:), tlb_level(:), isoflag(:)
  integer, allocatable :: src0(:)
  ! diagnostic only: gw_rdg_break_trap's WKB phase, recomputed verbatim below
  real(r8), allocatable :: m2(:,:), delz(:), phswkb(:,:), phs_x(:)
  integer :: kp1
  real(r8), pointer :: vramp(:) => null()
  type(Coords1D) :: p
  type(GWBand) :: band_oro
  character(len=512) :: errstring, fin, fout, fnl

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  call get_command_argument(3, fnl)
  call gw_rdg_readnl(trim(fnl))
  open(newunit=iu, file=trim(fin), status='old', action='read')
  read(iu,*) ncol, pver, ncnst, nrdg
  read(iu,*) gravit, rair, cpair
  read(iu,*) dt, effgw_rdg, effgw_rdg_max, rdg_cd_llb, prndl, itrp
  trpd_leewv = (itrp /= 0)
  allocate(pint(ncol,pver+1), t(ncol,pver), u(ncol,pver), v(ncol,pver), &
       zm(ncol,pver), zi(ncol,pver+1), q(ncol,pver,ncnst), gbxar(ncol), &
       mxdis(ncol,nrdg), angll(ncol,nrdg), anixy(ncol,nrdg), hwdth(ncol,nrdg), clngt(ncol,nrdg))
  do i = 1, ncol
     read(iu,*) gbxar(i)
     read(iu,*) mxdis(i,:)
     read(iu,*) angll(i,:)
     read(iu,*) anixy(i,:)
     read(iu,*) hwdth(i,:)
     read(iu,*) clngt(i,:)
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

  allocate(alpha(pver+1)); alpha = 0._r8
  call gw_common_init(pver, .false., 1, gravit, rair, alpha, prndl, 1._r8, errstring)
  if (trim(errstring) /= "") stop 'gw_common_init'
  ! gw_init: band_oro = GWBand(0, gw_dc, fcrit2, wavelength_mid); unused by the ridge path.
  band_oro = GWBand(0, 2.5_r8, 1._r8, 1.e5_r8)
  p = Coords1D(pint)
  allocate(rhoi(ncol,pver+1), nm(ncol,pver), ni(ncol,pver+1), piln(ncol,pver+1), &
       dse(ncol,pver), kvtt(ncol,pver+1), effgw(ncol), kwvrdg(ncol))
  allocate(tau(ncol,0:0,pver+1), ubm(ncol,pver), ubi(ncol,pver+1), xv(ncol), yv(ncol), &
       c(ncol,0:0), utgw(ncol,pver), vtgw(ncol,pver), ttgw(ncol,pver), qtgw(ncol,pver,ncnst), &
       utrdg(ncol,pver), vtrdg(ncol,pver), ttrdg(ncol,pver), qtrdg(ncol,pver,ncnst), &
       taurx(ncol,pver+1), taury(ncol,pver+1), &
       egwdffi(ncol,pver+1), gwut(ncol,pver,0:0), dttdf(ncol,pver), dttke(ncol,pver), &
       src_level(ncol), tend_level(ncol), bwv_level(ncol), tlb_level(ncol), isoflag(ncol), &
       src0(ncol), ubmsrc(ncol), usrc(ncol), vsrc(ncol), nsrc(ncol), rsrc(ncol), m2src(ncol), &
       tlb(ncol), bwv(ncol), Fr1(ncol), Fr2(ncol), Frx(ncol), tauoro(ncol), taudsw(ncol), &
       hdspwv(ncol), hdspdw(ncol), wbr(ncol))
  allocate(m2(ncol,pver), delz(ncol), phswkb(ncol,pver+1), phs_x(ncol))
  piln = log(pint)
  kvtt = 0._r8
  ! state%s = cpair*T + gravit*zm + phis; phis is a per-column constant and
  ! the conservative diffusion annihilates it, so it is omitted here.
  dse = cpair*t + gravit*zm
  call gw_prof(ncol, p, cpair, t, rhoi, nm, ni)
  ! gw_drag.F90:1857-1859
  where (mxdis < 0._r8) mxdis = 0._r8

  open(newunit=ou, file=trim(fout), status='replace', action='write')
  write(ou,'(a,4i6)') '# ncol pver ncnst nrdg', ncol, pver, ncnst, nrdg

  ! ---- gw_rdg_calc (gw_drag.F90:2082-2160) ----
  taurx = 0._r8; taury = 0._r8
  ttrdg = 0._r8; utrdg = 0._r8; vtrdg = 0._r8; qtrdg = 0._r8
  do nn = 1, nrdg
     kwvrdg  = 0.001_r8 / ( hwdth(:,nn) + 0.001_r8 )
     isoflag = 0
     effgw   = effgw_rdg * ( hwdth(1:ncol,nn)* clngt(1:ncol,nn) ) / gbxar(1:ncol)
     effgw   = min( effgw_rdg_max , effgw )
     call gw_rdg_src(ncol, band_oro, p, &
        u, v, t, mxdis(:,nn), angll(:,nn), anixy(:,nn), kwvrdg, isoflag, zi, nm, &
        src_level, tend_level, bwv_level, tlb_level, tau, ubm, ubi, xv, yv,  &
        ubmsrc, usrc, vsrc, nsrc, rsrc, m2src, tlb, bwv, Fr1, Fr2, Frx, c)
     src0 = src_level
     call gw_rdg_belowpeak(ncol, band_oro, rdg_cd_llb, &
        t, mxdis(:,nn), anixy(:,nn), kwvrdg, &
        zi, nm, ni, rhoi, &
        src_level, tau, &
        ubmsrc, nsrc, rsrc, m2src, tlb, bwv, Fr1, Fr2, Frx, &
        tauoro, taudsw, hdspwv, hdspdw)
     call gw_rdg_break_trap(ncol, band_oro, &
        zi, nm, ni, ubm, ubi, rhoi, kwvrdg , bwv, tlb, wbr, &
        src_level, tlb_level, hdspwv, hdspdw,  mxdis(:,nn), &
        tauoro, taudsw, tau, &
        ldo_trapped_waves=trpd_leewv)
     ! DIAGNOSTIC (not fed back): phswkb of gw_rdg_break_trap (gw_rdg.F90,
     ! non_hydro = 0), copied verbatim, to report the phase excess over 3pi/2
     ! at the breaking interface (fixture construction only).
     m2 = (nm  / (abs(ubm)+.01_r8))**2
     do k=pver,1,-1
        kp1=min( k+1, pver )
        where( (m2(:,k) <= 0.0_r8 ).or.(m2(:,kp1) <= 0.0_r8 ) )
           m2(:,k) = 0._r8
        endwhere
     end do
     m2 = SQRT( m2 )
     phswkb(:,:)=0
     do k=pver,1,-1
        where( zi(:,k) > tlb(:) )
           delz(:) = min( zi(:,k)-zi(:,k+1) , zi(:,k)-tlb(:) )
           phswkb(:,k) = phswkb(:,k+1) + m2(:,k)*delz(:)
        endwhere
     end do
     do i = 1, ncol
        phs_x(i) = -1._r8
        if (wbr(i) > 0._r8) phs_x(i) = phswkb(i, src_level(i)) - 1.5_r8*acos(-1._r8)
     end do
     do i = 1, ncol
        write(ou,'(a,2i4,3i6,14es25.16e3)') 'rdg', i, nn, src0(i), src_level(i), tlb_level(i), &
             effgw(i), kwvrdg(i), xv(i), yv(i), ubmsrc(i), nsrc(i), rsrc(i), m2src(i), &
             tlb(i), bwv(i), wbr(i), tauoro(i), taudsw(i), phs_x(i)
        write(ou,'(a,2i4,100es25.16e3)') 'tauin', i, nn, tau(i,0,:)
     end do
     call gw_drag_prof(ncol, band_oro, p, src_level, tend_level, dt, &
        t, vramp,    &
        piln, rhoi, nm, ni, ubm, ubi, xv, yv,   &
        effgw, c, kvtt, q, dse, tau, utgw, vtgw, &
        ttgw, qtgw, egwdffi,   gwut, dttdf, dttke, &
        kwvrdg=kwvrdg, &
        satfac_in = 1._r8, lapply_vdiff=gw_rdg_do_vdiff )
     do k = 1, pver
        utrdg(:,k) = utrdg(:,k) + utgw(:,k)
        vtrdg(:,k) = vtrdg(:,k) + vtgw(:,k)
        ttrdg(:,k) = ttrdg(:,k) + ttgw(:,k)
     end do
     do m = 1, ncnst
        do k = 1, pver
           qtrdg(:,k,m) = qtrdg(:,k,m) + qtgw(:,k,m)
        end do
     end do
     do k = 1, pver+1
        taurx(:,k)  =  taurx(:,k) + tau(:,0,k)*xv
        taury(:,k)  =  taury(:,k) + tau(:,0,k)*yv
     end do
     do i = 1, ncol
        write(ou,'(a,2i4,100es25.16e3)') 'tauout', i, nn, tau(i,0,:)
     end do
  end do

  do i = 1, ncol
     write(ou,'(a,i4)') 'col', i
     write(ou,'(a,100es25.16e3)') 'utgw', utrdg(i,:)
     write(ou,'(a,100es25.16e3)') 'vtgw', vtrdg(i,:)
     write(ou,'(a,100es25.16e3)') 'ttgw', ttrdg(i,:)/cpair
     write(ou,'(a,100es25.16e3)') 'taurx', taurx(i,:)
     write(ou,'(a,100es25.16e3)') 'taury', taury(i,:)
     do m = 1, ncnst
        write(ou,'(a,i0,100es25.16e3)') 'qtgw', m, qtrdg(i,:,m)
     end do
  end do
  close(ou)
  write(*,*) 'ORACLE_OK', ncol, pver, ncnst, nrdg
end program gw_rdg_driver

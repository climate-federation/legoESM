! Driver for WRF v4.8.0 phys/module_mp_thompson.F in its aerosol-aware mode
! (mp_physics=28: nc, nwfa, nifa prognostic; wif_input_opt=1, i.e. no black
! carbon), calling thompson_init and mp_gt_driver with the arguments WRF
! passes for CASE (THOMPSONAERO) in phys/module_physics_init.F and
! phys/module_microphysics_driver.F.
!
! usage: thompson_aero_driver <infile> <outfile>
! Both files are streams of int32 and fp64 numbers, arrays in Fortran order,
! level 1 = BOTTOM.  The dump build also writes <outfile>.dmp.  The working
! directory must hold WRF's run/CCN_ACTIVATE.BIN (see build.sh for its byte
! order).
!
! infile: int32 mode, then
!  mode 1, columns:
!    int32 ncol nz nstep nout aer_init_opt; fp64 dt
!    fp64 (ncol,nz) T p dz w qv qc qi qr qs qg ni nr nc nwfa nifa dTdt
!    fp64 (ncol) nwfa2d nifa2d
!    dTdt [K/s] is an imposed heating: T = T + dTdt*dt BEFORE every call.
!   outfile, after every nout steps: fp64 (ncol,nz) T qv qc qi qr qs qg ni nr
!    nc nwfa nifa; fp64 (ncol) RAINNC SNOWNC GRAUPELNC (sums since step 1).
!   outfile.dmp, after every nout steps: fp64 (ncol,nz,ndmp) mp_thompson's
!    arrays of the LAST call (names: patch_dump.py), fp64 (ncol,4) the four
!    precipitation amounts summed since step 1.
!  mode 2, functions: for each of Eff_aero (rain, snow, graupel), activ_ncloud,
!    iceDeMott, iceKoop, delta_p: int32 n, then fp64 (n) per argument.
!   outfile: fp64 (n) per function, then the tables tnc_wev and tnccn_act.
!  mode 3, initial profiles: int32 ncol nz; fp64 (ncol,nz) hgt (height of the
!    lower interface of each layer; hgt(:,1) = terrain).
!   outfile: fp64 (ncol,nz) nwfa nifa; fp64 (ncol) nwfa2d.
! th is passed as T with pii = 1 so t1d = th*pii = T exactly.
program thompson_aero_driver
  use module_mp_thompson, only: thompson_init, mp_gt_driver, Eff_aero, &
       activ_ncloud, iceDeMott, iceKoop, delta_p, tnc_wev, tnccn_act
#ifdef THOM_DUMP
  use thom_dump
#endif
  implicit none
  character(len=512) :: fin, fout
  integer :: ui, uo, mode, n
  real, allocatable :: a(:,:), f(:)

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(newunit=ui, file=fin, access='stream', form='unformatted', status='old')
  open(newunit=uo, file=fout, access='stream', form='unformatted', status='replace')
  read(ui) mode
  select case (mode)
  case (1)
    call columns
  case (2)
    call functions
  case (3)
    call profiles
  case default
    stop 'unknown mode'
  end select
  close(uo)

contains

  ! thompson_init as WRF calls it.  The memory is one column and one row
  ! wider than the tile's mass points, like the last tile of a WRF domain, so
  ! its MAXVAL(nwfa(its:ite-1,:,jts:jte-1)) test sees every column.
  subroutine init(ncol, nz, hgt, nwfa, nifa, nwfa2d)
    integer, intent(in) :: ncol, nz
    real, intent(in) :: hgt(ncol,nz)
    real, intent(inout) :: nwfa(ncol,nz), nifa(ncol,nz), nwfa2d(ncol)
    real, dimension(ncol+1,nz,2) :: h, wfa, ifa, bca, alt
    real, dimension(ncol+1,2) :: wfa2d, bca2d, urb
    h = 0.; wfa = 0.; ifa = 0.; bca = 0.; alt = 1.; wfa2d = 0.; bca2d = 0.; urb = 0.
    h(1:ncol,:,1) = hgt
    wfa(1:ncol,:,1) = nwfa
    ifa(1:ncol,:,1) = nifa
    call thompson_init(hgt=h, orho=alt, nwfa2d=wfa2d, nbca2d=bca2d, nwfa=wfa, &
         nifa=ifa, nbca=bca, wif_input_opt=1, frc_urb2d=urb, dx=1.0e3, dy=1.0e3, &
         is_start=.true., ids=1, ide=ncol+1, jds=1, jde=2, kds=1, kde=nz, &
         ims=1, ime=ncol+1, jms=1, jme=2, kms=1, kme=nz, &
         its=1, ite=ncol+1, jts=1, jte=2, kts=1, kte=nz)
    nwfa = wfa(1:ncol,:,1)
    nifa = ifa(1:ncol,:,1)
    nwfa2d = wfa2d(1:ncol,1)
  end subroutine init

  subroutine tables
    real :: h(1,2), wfa(1,2), ifa(1,2), src(1)
    h(1,:) = (/0., 100./)
    wfa = 1.; ifa = 1.; src = 0.
    call init(1, 2, h, wfa, ifa, src)
  end subroutine tables

  subroutine profiles
    integer :: ncol, nz
    real, allocatable :: hgt(:,:), nwfa(:,:), nifa(:,:), nwfa2d(:)
    read(ui) ncol, nz
    allocate(hgt(ncol,nz), nwfa(ncol,nz), nifa(ncol,nz), nwfa2d(ncol))
    read(ui) hgt
    nwfa = 0.; nifa = 0.; nwfa2d = 0.
    call init(ncol, nz, hgt, nwfa, nifa, nwfa2d)
    write(uo) nwfa, nifa, nwfa2d
  end subroutine profiles

  subroutine args(m)          ! the next n samples of m arguments
    integer, intent(in) :: m
    read(ui) n
    if (allocated(a)) deallocate(a, f)
    allocate(a(n,m), f(n))
    read(ui) a
  end subroutine args

  subroutine functions
    integer :: i, j
    character(len=1), parameter :: sp(3) = (/'r', 's', 'g'/)
    call tables
    do j = 1, 3
      call args(5)
      do i = 1, n
        f(i) = Eff_aero(a(i,1), a(i,2), a(i,3), a(i,4), a(i,5), sp(j))
      end do
      write(uo) f
    end do
    call args(3)
    do i = 1, n
      f(i) = activ_ncloud(a(i,1), a(i,2), a(i,3))
    end do
    write(uo) f
    call args(6)
    do i = 1, n
      f(i) = iceDeMott(a(i,1), a(i,2), a(i,3), a(i,4), a(i,5), a(i,6))
    end do
    write(uo) f
    call args(5)
    do i = 1, n
      f(i) = iceKoop(a(i,1), a(i,2), a(i,3), a(i,4), a(i,5))
    end do
    write(uo) f
    call args(5)
    do i = 1, n
      f(i) = delta_p(a(i,1), a(i,2), a(i,3), a(i,4), a(i,5))
    end do
    write(uo) f
    write(uo) real(tnc_wev, 8), real(tnccn_act, 8)
  end subroutine functions

  subroutine columns
    integer, parameter :: ns = 16
    integer :: ncol, nz, nstep, nout, aer_init_opt, it
    real :: dt
    real, allocatable, dimension(:,:,:,:) :: x
    real, allocatable, dimension(:,:,:) :: pii, nbca, refl, rec, rei, res
    real, allocatable, dimension(:,:) :: nwfa2d, nifa2d, nbca2d, rainnc, rainncv, &
         snownc, snowncv, grnc, grncv, sr
#ifdef THOM_DUMP
    integer :: ud
    real, allocatable :: ppt(:,:)
#endif
    read(ui) ncol, nz, nstep, nout, aer_init_opt, dt
    allocate(x(ncol,nz,1,ns), pii(ncol,nz,1), nbca(ncol,nz,1), refl(ncol,nz,1), &
         rec(ncol,nz,1), rei(ncol,nz,1), res(ncol,nz,1))
    allocate(nwfa2d(ncol,1), nifa2d(ncol,1), nbca2d(ncol,1), rainnc(ncol,1), &
         rainncv(ncol,1), snownc(ncol,1), snowncv(ncol,1), grnc(ncol,1), &
         grncv(ncol,1), sr(ncol,1))
    read(ui) x, nwfa2d, nifa2d
    pii = 1.; nbca = 0.; nbca2d = 0.; refl = 0.; rec = 0.; rei = 0.; res = 0.
    rainnc = 0.; rainncv = 0.; snownc = 0.; snowncv = 0.; grnc = 0.; grncv = 0.; sr = 0.
    call tables
#ifdef THOM_DUMP
    allocate(dmp(ncol,nz,ndmp), dmp_ppt(ncol,4), ppt(ncol,4))
    ppt = 0.
    open(newunit=ud, file=trim(fout)//'.dmp', access='stream', form='unformatted', &
         status='replace')
#endif
    do it = 1, nstep
      x(:,:,:,1) = x(:,:,:,1) + x(:,:,:,16)*dt
#ifdef THOM_DUMP
      dmp = 0.
      dmp_ppt = 0.
#endif
      call mp_gt_driver(qv=x(:,:,:,5), qc=x(:,:,:,6), qr=x(:,:,:,8), qi=x(:,:,:,7), &
           qs=x(:,:,:,9), qg=x(:,:,:,10), ni=x(:,:,:,11), nr=x(:,:,:,12), &
           nc=x(:,:,:,13), nwfa=x(:,:,:,14), nifa=x(:,:,:,15), nbca=nbca, &
           nwfa2d=nwfa2d, nifa2d=nifa2d, nbca2d=nbca2d, aer_init_opt=aer_init_opt, &
           wif_input_opt=1, th=x(:,:,:,1), pii=pii, p=x(:,:,:,2), w=x(:,:,:,4), &
           dz=x(:,:,:,3), dt_in=dt, itimestep=it, &
           RAINNC=rainnc, RAINNCV=rainncv, SNOWNC=snownc, SNOWNCV=snowncv, &
           GRAUPELNC=grnc, GRAUPELNCV=grncv, SR=sr, refl_10cm=refl, &
           re_cloud=rec, re_ice=rei, re_snow=res, has_reqc=0, has_reqi=0, has_reqs=0, &
           ids=1, ide=ncol+1, jds=1, jde=2, kds=1, kde=nz, &
           ims=1, ime=ncol, jms=1, jme=1, kms=1, kme=nz, &
           its=1, ite=ncol, jts=1, jte=1, kts=1, kte=nz)
#ifdef THOM_DUMP
      ppt = ppt + dmp_ppt
#endif
      if (mod(it, nout) == 0) then
        write(uo) x(:,:,1,1), x(:,:,1,5:15), rainnc, snownc, grnc
#ifdef THOM_DUMP
        write(ud) dmp, ppt
#endif
      end if
    end do
#ifdef THOM_DUMP
    close(ud)
#endif
  end subroutine columns

end program thompson_aero_driver

! Standalone driver for CICE 5 atmo_boundary_layer over ice, with the settings
! of the CESM2.1 reference run (highfreq, five iterations, tolerance 0,
! cold-air-outbreak wind enhancement on, no form drag) and the ice at rest.
! usage: driver <infile> <outfile>
! infile: first line N; then N lines: zlvl uatm vatm potT Qa rhoa TsfK
program drv
  use ice_kinds_mod
  use ice_constants, only: Tffresh, qqqice, TTTice, c0
  use ice_atmo, only: atmo_boundary_layer, calc_strair, formdrag, highfreq, &
       flux_convergence_tolerance, flux_convergence_max_iteration, use_coldair_outbreak_mod
  implicit none
  character(len=256) :: fin, fout
  integer :: n, i
  integer (kind=int_kind), allocatable :: ii(:), jj(:)
  real (kind=dbl_kind), allocatable, dimension(:,:) :: z,u,v,th,q,rho,tk,ts,w,zero, &
       sx,sy,tref,qref,delt,delq,lh,sh,cdn,cd,uref
  call get_command_argument(1,fin); call get_command_argument(2,fout)
  highfreq = .true.; calc_strair = .true.; formdrag = .false.
  flux_convergence_tolerance = c0; flux_convergence_max_iteration = 5
  use_coldair_outbreak_mod = .true.
  open(10,file=trim(fin),status='old'); read(10,*) n
  allocate(ii(n),jj(n),z(n,1),u(n,1),v(n,1),th(n,1),q(n,1),rho(n,1),tk(n,1),ts(n,1),w(n,1),zero(n,1), &
       sx(n,1),sy(n,1),tref(n,1),qref(n,1),delt(n,1),delq(n,1),lh(n,1),sh(n,1),cdn(n,1),cd(n,1),uref(n,1))
  do i=1,n
     read(10,*) z(i,1),u(i,1),v(i,1),th(i,1),q(i,1),rho(i,1),tk(i,1)
     ii(i)=i; jj(i)=1
  end do
  close(10)
  zero=c0; cdn=c0; sx=c0; sy=c0
  ts = tk - Tffresh; w = sqrt(u**2 + v**2)
  call atmo_boundary_layer(n, 1, 'ice', n, ii, jj, ts, th, u, v, w, z, q, rho, &
       sx, sy, tref, qref, delt, delq, lh, sh, cdn, cd, uice=zero, vice=zero, Uref=uref)
  open(11,file=trim(fout),status='replace')
  write(11,'(a)') '# ssq sen lat strx stry'
  do i=1,n
     write(11,'(5es26.17e3)') qqqice*exp(-TTTice/(ts(i,1)+Tffresh))/rho(i,1), &
          sh(i,1)*delt(i,1), lh(i,1)*delq(i,1), sx(i,1), sy(i,1)
  end do
  close(11)
  write(*,*) 'ORACLE_OK n=', n
end program drv

! CESM 2.1's unchanged RRTMG_SW alone.  "tables": its reduced tables after rrtmg_sw_ini -> tables.bin.
! "columns": cloud-free columns without particles in.bin -> out.bin (fluxes down, up, from the ground up); the patched copy
! of rrtmg_sw_spcvmc writes the optical depths and the sun per g-point to tau.bin (make.py).
program driver
  use shr_kind_mod, only: r8 => shr_kind_r8
  use parrrsw, only: nbndsw, ngptsw
  use rrtmg_sw_init, only: rrtmg_sw_ini
  use rrtmg_sw_rad, only: rrtmg_sw
  implicit none
  integer :: n, k, icld = 2
  character(len=16) :: what
  real(r8), allocatable, dimension(:,:) :: play, plev, tlay, tlev, h2o, o3, co2, ch4, o2, n2o, re, up, dn, hr, upc, dnc, hrc, a1, a2, a3, a4, a5, a6
  real(r8), allocatable, dimension(:,:,:) :: z3, one3, ta, sa, ga, su, sd
  real(r8), allocatable, dimension(:) :: asdir, asdif, aldir, aldif, mu
  real(r8) :: g(4), solvar(nbndsw)
  call get_command_argument(1, what)
  call rrtmg_sw_ini
  if (what == 'tables') then
    open(12, file='tables.bin', access='stream', form='unformatted', status='replace')
    call write_tables(12)
    close(12)
    stop
  end if
  open(10, file='in.bin', access='stream', form='unformatted', status='old'); read(10) n, k
  allocate(play(n,k), plev(n,k+1), tlay(n,k), tlev(n,k+1), h2o(n,k), o3(n,k), co2(n,k), ch4(n,k), o2(n,k), n2o(n,k), re(n,k))
  allocate(up(n,k+1), dn(n,k+1), hr(n,k), upc(n,k+1), dnc(n,k+1), hrc(n,k), a1(n,k+1), a2(n,k+1), a3(n,k+1), a4(n,k+1), a5(n,k+1), a6(n,k+1))
  allocate(z3(ngptsw,n,k), one3(ngptsw,n,k), ta(n,k,nbndsw), sa(n,k,nbndsw), ga(n,k,nbndsw), su(nbndsw,n,k+1), sd(nbndsw,n,k+1))
  allocate(asdir(n), asdif(n), aldir(n), aldif(n), mu(n))
  read(10) play, plev, tlay, tlev, h2o, o3, g, asdir, asdif, aldir, aldif, mu, solvar; close(10)
  co2 = g(1); ch4 = g(2); n2o = g(3); o2 = g(4); z3 = 0; one3 = 1; ta = 0; sa = 1; ga = 0; re = 10
  call rrtmg_sw(1, n, k, icld, play, plev, tlay, tlev, tlev(:,1), h2o, o3, co2, ch4, o2, n2o, asdir, asdif, aldir, aldif, mu, 1._r8, 0, solvar, &
       z3, z3, one3, z3, z3, z3, z3, re, re, ta, sa, ga, up, dn, hr, upc, dnc, hrc, a1, a2, a3, a4, a5, a6, su, sd)
  open(11, file='out.bin', access='stream', form='unformatted', status='replace'); write(11) dnc, upc; close(11)
contains
#include "write_tables.inc"
end program driver

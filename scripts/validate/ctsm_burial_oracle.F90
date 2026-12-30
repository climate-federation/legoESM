program burial_oracle
  ! Build: gfortran -ffree-line-length-none ctsm_burial_oracle.F90 -o b && ./b < ctsm_burial_oracle_cases.txt
  ! Feeds tests/land/unit/test_canopy_snow_albedo.py::BURIAL.
  ! Executes VERBATIM CNVegStructUpdateMod.F90 of CESM 2.1 (release-clm5.0) lines 283-292
  ! (snow burial of leaf/stem area, plants with their own carbon: use_cn = .true., as in the
  ! AMIP runs of CESM2) on one patch.  noveg = 0, nbrdlf_dcd_brl_shrub = 11 (CTSM pftconMod).
  ! Input row: ivt htop hbot snow_depth tlai tsai ; output row: elai esai
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  integer, parameter :: noveg = 0, nbrdlf_dcd_brl_shrub = 11
  integer :: p, c, ivt(1), ncase, k
  real(r8) :: htop(1), hbot(1), snow_depth(1), tlai(1), tsai(1), elai(1), esai(1), ol, fb
  p = 1; c = 1
  read(*,*) ncase
  do k = 1, ncase
    read(*,*) ivt(1), htop(1), hbot(1), snow_depth(1), tlai(1), tsai(1)
         if (ivt(p) > noveg .and. ivt(p) <= nbrdlf_dcd_brl_shrub ) then
            ol = min( max(snow_depth(c)-hbot(p), 0._r8), htop(p)-hbot(p))
            fb = 1._r8 - ol / max(1.e-06_r8, htop(p)-hbot(p))
         else
            fb = 1._r8 - max(min(snow_depth(c),0.2_r8),0._r8)/0.2_r8   ! 0.2m is assumed
            !depth of snow required for complete burial of grasses
         endif

         elai(p) = max(tlai(p)*fb, 0.0_r8)
         esai(p) = max(tsai(p)*fb, 0.0_r8)
    write(*,'(2es25.16)') elai(1), esai(1)
  end do
end program burial_oracle

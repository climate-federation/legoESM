! One step of CLM5's grain growth (SnowAge_grain, CESM 2.1 SnowSnicarMod.F90, UNMODIFIED)
! for many snow columns, without new snow and without water that freezes.  Its stub
! modules are those of ../../clm50_snicar_oracle.F90 (all before its program).
! stdin:  the two table files; dt [s], columns; then per column: layers, thickness [m] and
!         temperature [K] of the top soil layer, snow cover, and per layer, top first:
!         thickness on the covered part [m], ice, liquid [kg/m2], temperature [K], radius [um]
! stdout: per column the new radii [um], top first
program snow_age_driver
  use shr_kind_mod, only: r8 => shr_kind_r8
  use clm_varctl, only: fsnowoptics, fsnowaging
  use clm_varpar, only: nlevsno
  use clm_time_manager, only: dtime_g
  use decompMod, only: bounds_type
  use ColumnType, only: col
  use atm2lndType
  use WaterStateType
  use WaterFluxType
  use TemperatureType
  use SnowSnicarMod
  implicit none
  type(bounds_type) :: b
  type(atm2lnd_type) :: air
  type(waterstate_type) :: ws
  type(waterflux_type) :: wf
  type(temperature_type) :: ts
  integer :: n, k, j, top, nlay, one(1) = (/1/), none(1) = (/1/)
  character(len=512) :: line

  read (*, '(a)') line; fsnowoptics = adjustl(line)
  read (*, '(a)') line; fsnowaging = adjustl(line)
  read (*, *) dtime_g, n
  call SnowOptics_init()
  call SnowAge_init()
  allocate (air%forc_t_downscaled_col(1), ws%h2osno_col(1), ws%frac_sno_eff_col(1))
  allocate (ws%snw_rds_top_col(1), ws%sno_liq_top_col(1), ws%snw_rds_col(1, -nlevsno+1:0))
  allocate (ws%h2osoi_liq_col(1, -nlevsno+1:1), ws%h2osoi_ice_col(1, -nlevsno+1:1))
  allocate (wf%qflx_snow_grnd_col(1), wf%qflx_snofrz_lyr_col(1, -nlevsno+1:0))
  allocate (ts%t_soisno_col(1, -nlevsno+1:1), ts%t_grnd_col(1), ts%snot_top_col(1), ts%dTdz_top_col(1))
  air%forc_t_downscaled_col = 260._r8
  wf%qflx_snow_grnd_col = 0._r8; wf%qflx_snofrz_lyr_col = 0._r8
  do k = 1, n
    read (*, *) nlay, col%dz(1, 1), ts%t_soisno_col(1, 1), ws%frac_sno_eff_col(1)
    top = 1 - nlay
    col%snl(1) = -nlay
    do j = top, 0
      read (*, *) col%dz(1, j), ws%h2osoi_ice_col(1, j), ws%h2osoi_liq_col(1, j), &
                  ts%t_soisno_col(1, j), ws%snw_rds_col(1, j)
    end do
    ws%h2osno_col(1) = sum(ws%h2osoi_ice_col(1, top:0)) + sum(ws%h2osoi_liq_col(1, top:0))
    call SnowAge_grain(b, 1, one, 0, none, wf, ws, ts, air)
    write (*, '(20es26.17)') ws%snw_rds_col(1, top:0)
  end do
end program snow_age_driver

! Thin BIND(C) entries around ICON's ecRad interface routines (ICON 2026.10, 7de853356c):
! the PUBLIC drivers of mo_nwp_ecrad_utilities.f90 and the generic nwp_ecrad_prep_aerosol of
! mo_nwp_ecrad_prep_aerosol.f90, both compiled whole and unmodified.
!
! NO ARITHMETIC HERE.  Each entry copies its arguments into ICON's module variables and into the
! stand-in ecRad storage (stubs.f90), calls ONE ICON routine with the arguments ICON's caller
! passes (mo_nwp_ecrad_interface.f90, lines cited), and copies the storage back.  Every output
! array is pre-filled with SENTINEL so storage ICON leaves unwritten is visible (vote F1).
! Index range is always the whole array (i_startidx = 1, i_endidx = ncol; vote F2).
! Pointer arguments are associated exactly when ICON's caller associates them, so a branch that
! read a field its caller does not supply would crash instead of passing.
MODULE icon_ecrad_interface_oracle
  USE, INTRINSIC :: ISO_C_BINDING, ONLY: c_int, c_double
  IMPLICIT NONE
  PRIVATE
  REAL(c_double), PARAMETER :: sentinel = -7.77e33_c_double
  INTEGER(c_int), PARAMETER :: isentinel = -777777777_c_int

CONTAINS

INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, NAME='oracle_wp_ok')
  USE mo_kind, ONLY: wp, rp
  oracle_wp_ok = 0
  IF (wp == c_double .AND. rp == c_double) oracle_wp_ok = 1   ! rp = dp: ICON's default configure
END FUNCTION oracle_wp_ok

! ICON's defaults, compiled from ICON's own source lines (extract.py spans, vote B4).
!   irad  : irad_h2o, irad_co2, irad_ch4, irad_n2o, irad_o3, irad_o2, irad_cfc11, irad_cfc12
!   vmr   : vmr_co2, vmr_ch4, vmr_n2o, vmr_o2, vmr_cfc11, vmr_cfc12
!   rdef  : decorr_pole, decorr_equator, tune_difrad_3dcont, cloud_fraction_threshold, fact_reffc, SENTINEL
!   ldef  : ecrad_check_input, lcalculate_fsd
!   vpp   : vpp_ch4(1:3), vpp_n2o(1:3)   (PARAMETERs of the real mo_radiation_config)
SUBROUTINE oracle_defaults(irad, vmr, rdef, ldef, vpp, isent) BIND(C, NAME='oracle_defaults')
  USE mo_kind, ONLY: wp
  USE mo_math_constants, ONLY: pi
  USE mo_physical_constants, ONLY: rhoh2o
  USE mo_radiation_config
  USE mo_nwp_tuning_config, ONLY: tune_difrad_3dcont
  USE mo_ecrad, ONLY: ecrad_conf
  INTEGER(c_int), INTENT(OUT) :: irad(8), ldef(2), isent
  REAL(c_double), INTENT(OUT) :: vmr(6), rdef(6), vpp(3,2)
  REAL(wp) :: fact_reffc
#include "nml_irad.inc"
#include "nml_vmr.inc"
#include "nml_decorr.inc"
#include "nml_check_input.inc"
#include "nml_fsd.inc"
#include "nml_difrad_3dcont.inc"
#include "init_clc_threshold.inc"
#include "iface_fact_reffc.inc"
  irad = (/ irad_h2o, irad_co2, irad_ch4, irad_n2o, irad_o3, irad_o2, irad_cfc11, irad_cfc12 /)
  vmr = (/ vmr_co2, vmr_ch4, vmr_n2o, vmr_o2, vmr_cfc11, vmr_cfc12 /)
  rdef = (/ decorr_pole, decorr_equator, tune_difrad_3dcont, ecrad_conf%cloud_fraction_threshold, &
    &       fact_reffc, sentinel /)
  ldef = MERGE(1, 0, (/ ecrad_check_input, lcalculate_fsd /))
  vpp(:,1) = vpp_ch4
  vpp(:,2) = vpp_n2o
  isent = isentinel
END SUBROUTINE oracle_defaults

! ICON's Tegen band scaling tables for the RRTM gas model (mo_aerosol_util.f90:43-50, :111-177;
! tegen_scal_factors = these tables, :212-226).  tab(:,:,1..3) = absorption, scattering, asymmetry.
SUBROUTINE oracle_tegen_tables(tab) BIND(C, NAME='oracle_tegen_tables')
  USE mo_kind, ONLY: wp
  REAL(c_double), INTENT(OUT) :: tab(30,5,3)
#include "tegen_decl.inc"
#include "tegen_data.inc"
  tab(:,:,1) = zaea_rrtm
  tab(:,:,2) = zaes_rrtm
  tab(:,:,3) = zaeg_rrtm
END SUBROUTINE oracle_tegen_tables

! ecrad_set_single_level (call: mo_nwp_ecrad_interface.f90:374-378).
!   idate = day, hour, minute;  scm = lon_scm, lat_scm
!   sfc_in  : cosmu0, tsfc, albvisdif, albnirdif, albvisdir, albnirdir, emis_rad
!   sfc_out : cos_sza, skin_temperature, sw_albedo(:,1:2), sw_albedo_direct(:,1:2), lw_emissivity(:,1)
SUBROUTINE oracle_single_level(n, idate, lscm, scm, lon, lat, sfc_in, sfc_out, iseed) &
  & BIND(C, NAME='oracle_single_level')
  USE mo_math_types, ONLY: t_geographical_coordinates
  USE mtime, ONLY: datetime
  USE mo_grid_config, ONLY: l_scm_mode
  USE mo_scm_nml, ONLY: lon_scm, lat_scm
  USE mo_ecrad, ONLY: t_ecrad_single_level_type
  USE mo_nwp_ecrad_utilities, ONLY: ecrad_set_single_level
  INTEGER(c_int), VALUE :: n, lscm
  INTEGER(c_int), INTENT(IN) :: idate(3)
  REAL(c_double), INTENT(IN) :: scm(2), lon(n), lat(n), sfc_in(n,7)
  REAL(c_double), INTENT(OUT) :: sfc_out(n,7)
  INTEGER(c_int), INTENT(OUT) :: iseed(n)
  TYPE(t_ecrad_single_level_type) :: sl
  TYPE(datetime), POINTER :: dt
  TYPE(t_geographical_coordinates), TARGET :: cc(n)
  ALLOCATE(dt)
  dt%date%day = idate(1)
  dt%time%hour = idate(2)
  dt%time%minute = idate(3)
  cc(:)%lon = lon
  cc(:)%lat = lat
  l_scm_mode = (lscm /= 0)
  lon_scm = scm(1)
  lat_scm = scm(2)
  ALLOCATE(sl%cos_sza(n), sl%skin_temperature(n), sl%sw_albedo(n,2), sl%sw_albedo_direct(n,2), &
    &      sl%lw_emissivity(n,1), sl%iseed(n))
  sl%cos_sza = sentinel
  sl%skin_temperature = sentinel
  sl%sw_albedo = sentinel
  sl%sw_albedo_direct = sentinel
  sl%lw_emissivity = sentinel
  sl%iseed = isentinel
  CALL ecrad_set_single_level(sl, dt, cc, sfc_in(:,1), sfc_in(:,2), sfc_in(:,3), sfc_in(:,4), &
    &                         sfc_in(:,5), sfc_in(:,6), sfc_in(:,7), 1, n, lacc=.TRUE.)
  sfc_out(:,1) = sl%cos_sza
  sfc_out(:,2) = sl%skin_temperature
  sfc_out(:,3:4) = sl%sw_albedo
  sfc_out(:,5:6) = sl%sw_albedo_direct
  sfc_out(:,7) = sl%lw_emissivity(:,1)
  iseed = sl%iseed
  l_scm_mode = .FALSE.
  DEALLOCATE(dt)
END SUBROUTINE oracle_single_level

! ecrad_set_thermodynamics (call: :381-383).  icount = calc_saturation_wrt_liquid calls, finish calls.
SUBROUTINE oracle_thermodynamics(n, k, lcheck, temp, pres, pres_ifc, p_hl, t_hl, p_fl, t_fl, icount) &
  & BIND(C, NAME='oracle_thermodynamics')
  USE mo_exception, ONLY: n_finish
  USE mo_radiation_config, ONLY: ecrad_check_input
  USE mo_ecrad, ONLY: t_ecrad_thermodynamics_type
  USE mo_nwp_ecrad_utilities, ONLY: ecrad_set_thermodynamics
  INTEGER(c_int), VALUE :: n, k, lcheck
  REAL(c_double), INTENT(IN) :: temp(n,k), pres(n,k), pres_ifc(n,k+1)
  REAL(c_double), INTENT(OUT) :: p_hl(n,k+1), t_hl(n,k+1), p_fl(n,k), t_fl(n,k)
  INTEGER(c_int), INTENT(OUT) :: icount(2)
  TYPE(t_ecrad_thermodynamics_type) :: th
  ALLOCATE(th%pressure_hl(n,k+1), th%temperature_hl(n,k+1), th%pressure_fl(n,k), th%temperature_fl(n,k))
  th%pressure_hl = sentinel
  th%temperature_hl = sentinel
  th%pressure_fl = sentinel
  th%temperature_fl = sentinel
  ecrad_check_input = (lcheck /= 0)
  n_finish = 0
  CALL ecrad_set_thermodynamics(th, temp, pres, pres_ifc, k, k + 1, 1, n, lacc=.TRUE.)
  p_hl = th%pressure_hl
  t_hl = th%temperature_hl
  p_fl = th%pressure_fl
  t_fl = th%temperature_fl
  icount = (/ th%n_calc_saturation, n_finish /)
  ecrad_check_input = .FALSE.
END SUBROUTINE oracle_thermodynamics

! ecrad_set_clouds (call: :392-403; pointer association :308-340).
!   hyd  : ecrad_hyd_list (used only with general cloud optics)
!   iopt : use_general_cloud_optics, icpl_reff, ecrad_check_input, lcalculate_fsd, l_scm_mode,
!          graupel tracer present (iqg > 0)
!   ropt : decorr_pole, decorr_equator, fact_reffc, clc_min, lon_scm, lat_scm
!   q(:,:,1:5) = qc, qi, qr, qs, qg;  land(:,1:2) = fr_land, fr_glac
!   reff(:,:,1:5) = reff_liq, reff_frz, reff_rain, reff_snow, reff_graupel
!   icount : set_overlap_param calls, finish calls
SUBROUTINE oracle_clouds(n, k, nt, hyd, iopt, ropt, lon, lat, q, clc, temp, pres, acdnc, land, reff, fsd, &
  &                      fraction, mixr, effr, fstd, decorr, icount) BIND(C, NAME='oracle_clouds')
  USE mo_kind, ONLY: wp, rp
  USE mo_exception, ONLY: n_finish
  USE mo_math_types, ONLY: t_geographical_coordinates
  USE mo_grid_config, ONLY: l_scm_mode
  USE mo_scm_nml, ONLY: lon_scm, lat_scm
  USE mo_radiation_config, ONLY: decorr_pole, decorr_equator, ecrad_check_input, lcalculate_fsd
  USE mo_ecrad, ONLY: t_ecrad_cloud_type, t_ecrad_thermodynamics_type, ecrad_hyd_list
  USE mo_nwp_ecrad_utilities, ONLY: ecrad_set_clouds
  INTEGER(c_int), VALUE :: n, k, nt
  INTEGER(c_int), INTENT(IN) :: hyd(nt), iopt(6)
  REAL(c_double), INTENT(IN) :: ropt(6), lon(n), lat(n), clc(n,k), temp(n,k), pres(n,k)
  REAL(c_double), INTENT(IN), TARGET :: q(n,k,5), acdnc(n,k), land(n,2), reff(n,k,5), fsd(n,k)
  REAL(c_double), INTENT(OUT) :: fraction(n,k), mixr(n,k,nt), effr(n,k,nt), fstd(n,k), decorr(n)
  INTEGER(c_int), INTENT(OUT) :: icount(2)
  TYPE(t_ecrad_cloud_type), TARGET :: cl
  TYPE(t_ecrad_thermodynamics_type) :: th
  TYPE(t_geographical_coordinates), TARGET :: cc(n)
  REAL(wp), POINTER :: p_acdnc(:,:), p_glac(:), p_land(:), p_qr(:,:), p_qs(:,:), p_qg(:,:), p_rliq(:,:), &
    & p_rfrz(:,:), p_rrain(:,:), p_rsnow(:,:), p_rgraupel(:,:), p_fsd(:,:)
  INTEGER :: icpl_reff
  LOGICAL :: use_general
  REAL(rp) :: clc_min

  use_general = (iopt(1) /= 0)
  icpl_reff = iopt(2)
  ecrad_check_input = (iopt(3) /= 0)
  lcalculate_fsd = (iopt(4) /= 0)
  l_scm_mode = (iopt(5) /= 0)
  decorr_pole = ropt(1)
  decorr_equator = ropt(2)
  clc_min = ropt(4)
  lon_scm = ropt(5)
  lat_scm = ropt(6)
  cc(:)%lon = lon
  cc(:)%lat = lat
  IF (ALLOCATED(ecrad_hyd_list)) DEALLOCATE(ecrad_hyd_list)
  IF (use_general) THEN                       ! mo_nwp_ecrad_init.f90:189
    ALLOCATE(ecrad_hyd_list(nt))
    ecrad_hyd_list = hyd
  END IF

  ALLOCATE(cl%mixing_ratio(n,k,nt), cl%effective_radius(n,k,nt), cl%fraction(n,k), cl%fractional_std(n,k), &
    &      cl%decorrelation_length(n))
  cl%q_liq => cl%mixing_ratio(:,:,1)
  cl%q_ice => cl%mixing_ratio(:,:,2)
  cl%re_liq => cl%effective_radius(:,:,1)
  cl%re_ice => cl%effective_radius(:,:,2)
  cl%mixing_ratio = sentinel
  cl%effective_radius = sentinel
  cl%fraction = sentinel
  cl%fractional_std = sentinel
  cl%decorrelation_length = sentinel

  NULLIFY(p_acdnc, p_glac, p_land, p_qr, p_qs, p_qg, p_rliq, p_rfrz, p_rrain, p_rsnow, p_rgraupel, p_fsd)
  IF (lcalculate_fsd) p_fsd => fsd            ! mo_nwp_ecrad_interface.f90:308-310
  IF (icpl_reff == 0) THEN                    ! :317-324
    p_acdnc => acdnc
    p_land => land(:,1)
    p_glac => land(:,2)
  ELSE
    p_rliq => reff(:,:,1)
    p_rfrz => reff(:,:,2)
  END IF
  IF (icpl_reff == 2) THEN                    ! :332-340
    p_qr => q(:,:,3)
    p_qs => q(:,:,4)
    IF (iopt(6) /= 0) p_qg => q(:,:,5)        ! IF (iqg > 0), :336
    p_rrain => reff(:,:,3)
    p_rsnow => reff(:,:,4)
    IF (iopt(6) /= 0) p_rgraupel => reff(:,:,5)   ! IF (iqg > 0), :339
  END IF

  n_finish = 0
  CALL ecrad_set_clouds(cl, th, q(:,:,1), q(:,:,2), clc, temp, pres, p_acdnc, p_glac, p_land, &
    &                   p_qr, p_qs, p_qg, p_rliq, p_rfrz, p_rrain, p_rsnow, p_rgraupel, p_fsd, &
    &                   icpl_reff, ropt(3), clc_min, use_general, cc, k, 1, n, lacc=.TRUE.)
  fraction = cl%fraction
  mixr = cl%mixing_ratio
  effr = cl%effective_radius
  fstd = cl%fractional_std
  decorr = cl%decorrelation_length
  icount = (/ cl%n_set_overlap_param, n_finish /)
  DEALLOCATE(cl%mixing_ratio, cl%effective_radius)
  ecrad_check_input = .FALSE.
  lcalculate_fsd = .FALSE.
  l_scm_mode = .FALSE.
END SUBROUTINE oracle_clouds

! ecrad_set_gas (call: :386-389; pointer association :342-349).
!   irad : irad_h2o, irad_co2, irad_ch4, irad_n2o, irad_o3, irad_o2, irad_cfc11, irad_cfc12
!   vmr  : vmr_co2, vmr_ch4, vmr_n2o, vmr_o2, vmr_cfc11, vmr_cfc12
!   ghg  : ghg_co2mmr, ghg_ch4mmr, ghg_n2ommr, ghg_cfcmmr(1), ghg_cfcmmr(2)
!   ext(:,:,1:8) = qvrad_ext, o3rad_ext, co2rad_ext, o2rad_ext, cfc11rad_ext, cfc12rad_ext, n2orad_ext, ch4rad_ext
!   per gas (harness index, stubs.f90): units (0 never put, 1 mass, 2 volume mixing ratio), wellmixed, nput, mr
!   icount : ecrad_set_gas_units calls, finish calls, message calls
SUBROUTINE oracle_gas(n, k, irad, vmr, ghg, o3, qv, pres, ext, units, wellmixed, nput, mr, icount) &
  & BIND(C, NAME='oracle_gas')
  USE mo_kind, ONLY: wp
  USE mo_exception, ONLY: n_finish, n_message
  USE mo_radiation_config, ONLY: vmr_co2, vmr_n2o, vmr_o2, vmr_ch4, vmr_cfc11, vmr_cfc12, irad_h2o, irad_o3, &
    & irad_co2, irad_n2o, irad_ch4, irad_o2, irad_cfc11, irad_cfc12
  USE mo_bc_greenhouse_gases, ONLY: ghg_co2mmr, ghg_ch4mmr, ghg_n2ommr, ghg_cfcmmr
  USE mo_ecrad, ONLY: t_ecrad_gas_type, t_ecrad_conf, NMaxGases, n_set_gas_units
  USE mo_nwp_ecrad_utilities, ONLY: ecrad_set_gas
  INTEGER(c_int), VALUE :: n, k
  INTEGER(c_int), INTENT(IN) :: irad(8)
  REAL(c_double), INTENT(IN) :: vmr(6), ghg(5), o3(n,k), qv(n,k), pres(n,k)
  REAL(c_double), INTENT(IN), TARGET :: ext(n,k,8)
  INTEGER(c_int), INTENT(OUT) :: units(NMaxGases), wellmixed(NMaxGases), nput(NMaxGases), icount(3)
  REAL(c_double), INTENT(OUT) :: mr(n,k,NMaxGases)
  TYPE(t_ecrad_gas_type) :: gas
  TYPE(t_ecrad_conf) :: conf
  REAL(wp), POINTER :: p_qv(:,:), p_o3(:,:), p_co2(:,:), p_o2(:,:), p_cfc11(:,:), p_cfc12(:,:), p_n2o(:,:), &
    & p_ch4(:,:)

  irad_h2o = irad(1)
  irad_co2 = irad(2)
  irad_ch4 = irad(3)
  irad_n2o = irad(4)
  irad_o3 = irad(5)
  irad_o2 = irad(6)
  irad_cfc11 = irad(7)
  irad_cfc12 = irad(8)
  vmr_co2 = vmr(1)
  vmr_ch4 = vmr(2)
  vmr_n2o = vmr(3)
  vmr_o2 = vmr(4)
  vmr_cfc11 = vmr(5)
  vmr_cfc12 = vmr(6)
  ghg_co2mmr = ghg(1)
  ghg_ch4mmr = ghg(2)
  ghg_n2ommr = ghg(3)
  ghg_cfcmmr = ghg(4:5)

  NULLIFY(p_qv, p_o3, p_co2, p_o2, p_cfc11, p_cfc12, p_n2o, p_ch4)
  IF (irad_h2o == -1) p_qv => ext(:,:,1)      ! mo_nwp_ecrad_interface.f90:342-349
  IF (irad_o3 == -1) p_o3 => ext(:,:,2)
  IF (irad_co2 == -1) p_co2 => ext(:,:,3)
  IF (irad_o2 == -1) p_o2 => ext(:,:,4)
  IF (irad_cfc11 == -1) p_cfc11 => ext(:,:,5)
  IF (irad_cfc12 == -1) p_cfc12 => ext(:,:,6)
  IF (irad_n2o == -1) p_n2o => ext(:,:,7)
  IF (irad_ch4 == -1) p_ch4 => ext(:,:,8)

  ALLOCATE(gas%mixing_ratio(n,k,NMaxGases))
  gas%mixing_ratio = sentinel
  n_finish = 0
  n_message = 0
  n_set_gas_units = 0
  CALL ecrad_set_gas(gas, conf, o3, qv, pres, p_qv, p_o3, p_co2, p_o2, p_cfc11, p_cfc12, p_n2o, p_ch4, &
    &                1, n, k, lacc=.TRUE.)
  units = gas%iunits
  wellmixed = MERGE(1, 0, gas%is_well_mixed)
  nput = gas%n_put
  mr = gas%mixing_ratio
  icount = (/ n_set_gas_units, n_finish, n_message /)
END SUBROUTINE oracle_gas

! ecrad_store_fluxes (call: :484-494), jg = 1.
!   iopt : l_3d_rad_fluxes, ecrad_check_input;  mask = cosmu0mask (0/1)
!   nw, ib(:,j), wgt(:,j) : nweight / iband / weight of j = 1 NIR, 2 VIS, 3 PAR (mo_ecrad module state)
!   flx(:,:,1:9) = ecrad_flux%sw_dn, sw_up, lw_dn, lw_up, sw_dn_clear, sw_up_clear, lw_dn_clear,
!                  lw_up_clear, sw_dn_direct;  band(:,:,1:2) = sw_dn_surf_band, sw_dn_direct_surf_band
!   out1(:,1:12) = trsol_up_toa, trsol_up_sfc, trsol_nir_sfc, trsol_vis_sfc, trsol_par_sfc, fr_nir_sfc_diff,
!                  fr_vis_sfc_diff, fr_par_sfc_diff, trsol_dn_sfc_diff, trsolclr_sfc, lwflx_up_sfc_rs, lwflxclr_sfc
!   out2(:,:,1:10) = trsolall, lwflxall, lwflx_up, lwflx_dn, swflx_up, swflx_dn, lwflx_up_clr, lwflx_dn_clr,
!                    swflx_up_clr, swflx_dn_clr
SUBROUTINE oracle_store_fluxes(n, k1, nb, iopt, zsct, cosmu0, mask, nw, ib, wgt, flx, band, out1, out2, &
  &                            cosmu0_after, nfinish) BIND(C, NAME='oracle_store_fluxes')
  USE mo_kind, ONLY: wp
  USE mo_exception, ONLY: n_finish
  USE mo_radiation_config, ONLY: ecrad_check_input
  USE mo_atm_phy_nwp_config, ONLY: atm_phy_nwp_config
  USE mo_ecrad, ONLY: t_ecrad_flux_type, nweight_nir_ecrad, iband_nir_ecrad, weight_nir_ecrad, &
    & nweight_vis_ecrad, iband_vis_ecrad, weight_vis_ecrad, nweight_par_ecrad, iband_par_ecrad, weight_par_ecrad
  USE mo_nwp_ecrad_utilities, ONLY: ecrad_store_fluxes
  INTEGER(c_int), VALUE :: n, k1, nb
  INTEGER(c_int), INTENT(IN) :: iopt(2), mask(n), nw(3), ib(100,3)
  REAL(c_double), VALUE :: zsct
  REAL(c_double), INTENT(IN) :: cosmu0(n), wgt(100,3), flx(n,k1,9), band(nb,n,2)
  REAL(c_double), INTENT(OUT) :: out1(n,12), out2(n,k1,10), cosmu0_after(n)
  INTEGER(c_int), INTENT(OUT) :: nfinish
  TYPE(t_ecrad_flux_type) :: fl
  LOGICAL :: lmask(n)

  atm_phy_nwp_config(1)%l_3d_rad_fluxes = (iopt(1) /= 0)
  ecrad_check_input = (iopt(2) /= 0)
  nweight_nir_ecrad = nw(1)
  iband_nir_ecrad = ib(:,1)
  weight_nir_ecrad = wgt(:,1)
  nweight_vis_ecrad = nw(2)
  iband_vis_ecrad = ib(:,2)
  weight_vis_ecrad = wgt(:,2)
  nweight_par_ecrad = nw(3)
  iband_par_ecrad = ib(:,3)
  weight_par_ecrad = wgt(:,3)
  lmask = (mask /= 0)
  ALLOCATE(fl%sw_dn(n,k1), fl%sw_up(n,k1), fl%lw_dn(n,k1), fl%lw_up(n,k1), fl%sw_dn_clear(n,k1), &
    &      fl%sw_up_clear(n,k1), fl%lw_dn_clear(n,k1), fl%lw_up_clear(n,k1), fl%sw_dn_direct(n,k1), &
    &      fl%sw_dn_surf_band(nb,n), fl%sw_dn_direct_surf_band(nb,n))
  fl%sw_dn = flx(:,:,1)
  fl%sw_up = flx(:,:,2)
  fl%lw_dn = flx(:,:,3)
  fl%lw_up = flx(:,:,4)
  fl%sw_dn_clear = flx(:,:,5)
  fl%sw_up_clear = flx(:,:,6)
  fl%lw_dn_clear = flx(:,:,7)
  fl%lw_up_clear = flx(:,:,8)
  fl%sw_dn_direct = flx(:,:,9)
  fl%sw_dn_surf_band = band(:,:,1)
  fl%sw_dn_direct_surf_band = band(:,:,2)
  out1 = sentinel
  out2 = sentinel
  cosmu0_after = cosmu0          ! INTENT(INOUT) in ICON: returned to show it is not modified
  n_finish = 0
  CALL ecrad_store_fluxes(1, fl, cosmu0_after, out2(:,:,1), out1(:,1), out1(:,2), out1(:,3), out1(:,4), &
    &                     out1(:,5), out1(:,6), out1(:,7), out1(:,8), out1(:,9), out1(:,10), out2(:,:,2), &
    &                     out1(:,11), out1(:,12), out2(:,:,3), out2(:,:,4), out2(:,:,5), out2(:,:,6), &
    &                     out2(:,:,7), out2(:,:,8), out2(:,:,9), out2(:,:,10), lmask, zsct, 1, n, k1, lacc=.TRUE.)
  nfinish = n_finish
  atm_phy_nwp_config(1)%l_3d_rad_fluxes = .FALSE.
  ecrad_check_input = .FALSE.
END SUBROUTINE oracle_store_fluxes

! add_3D_diffuse_rad (call: :515-519).  Only ecrad_flux%sw_dn is read.
!   frdiff(:,1:4) = fr_nir_sfc_diff, fr_vis_sfc_diff, fr_par_sfc_diff, trsol_dn_sfc_diff (INOUT)
SUBROUTINE oracle_add_3d_diffuse_rad(n, k, tune, clc, pres, temp, cosmu0, sw_dn, frdiff) &
  & BIND(C, NAME='oracle_add_3d_diffuse_rad')
  USE mo_nwp_tuning_config, ONLY: tune_difrad_3dcont
  USE mo_ecrad, ONLY: t_ecrad_flux_type
  USE mo_nwp_ecrad_utilities, ONLY: add_3D_diffuse_rad
  INTEGER(c_int), VALUE :: n, k
  REAL(c_double), VALUE :: tune
  REAL(c_double), INTENT(IN) :: clc(n,k), pres(n,k), temp(n,k), cosmu0(n), sw_dn(n,k+1)
  REAL(c_double), INTENT(INOUT) :: frdiff(n,4)
  TYPE(t_ecrad_flux_type) :: fl
  tune_difrad_3dcont = tune
  ALLOCATE(fl%sw_dn(n,k+1))
  fl%sw_dn = sw_dn
  CALL add_3D_diffuse_rad(fl, clc, pres, temp, cosmu0, frdiff(:,1), frdiff(:,2), frdiff(:,3), frdiff(:,4), &
    &                     1, n, k, lacc=.TRUE.)
END SUBROUTINE oracle_add_3d_diffuse_rad

! nwp_ecrad_prep_aerosol, Tegen specific (call: :427-431; slev = 1).
!   iopt : do_lw, do_sw;  zaeq(:,:,1:5) = zaeq1..zaeq5
!   scal(:,:,1:3) = tegen_scal_factors%absorption, %scattering, %asymmetry  (nlw + nsw bands, 5 species)
SUBROUTINE oracle_aerosol_tegen(n, k, nlw, nsw, iopt, zaeq, scal, od_lw, ssa_lw, g_lw, od_sw, ssa_sw, g_sw) &
  & BIND(C, NAME='oracle_aerosol_tegen')
  USE mo_ecrad, ONLY: t_ecrad_aerosol_type, t_ecrad_conf
  USE mo_aerosol_util, ONLY: tegen_scal_factors
  USE mo_nwp_ecrad_prep_aerosol, ONLY: nwp_ecrad_prep_aerosol
  INTEGER(c_int), VALUE :: n, k, nlw, nsw
  INTEGER(c_int), INTENT(IN) :: iopt(2)
  REAL(c_double), INTENT(IN) :: zaeq(n,k,5), scal(nlw+nsw,5,3)
  REAL(c_double), INTENT(OUT) :: od_lw(nlw,k,n), ssa_lw(nlw,k,n), g_lw(nlw,k,n)
  REAL(c_double), INTENT(OUT) :: od_sw(nsw,k,n), ssa_sw(nsw,k,n), g_sw(nsw,k,n)
  TYPE(t_ecrad_aerosol_type) :: aer
  TYPE(t_ecrad_conf) :: conf
  conf%do_lw = (iopt(1) /= 0)
  conf%do_sw = (iopt(2) /= 0)
  conf%n_bands_lw = nlw
  conf%n_bands_sw = nsw
  IF (ALLOCATED(tegen_scal_factors%absorption)) THEN
    DEALLOCATE(tegen_scal_factors%absorption, tegen_scal_factors%scattering, tegen_scal_factors%asymmetry)
  END IF
  ALLOCATE(tegen_scal_factors%absorption(nlw+nsw,5), tegen_scal_factors%scattering(nlw+nsw,5), &
    &      tegen_scal_factors%asymmetry(nlw+nsw,5))
  tegen_scal_factors%n_bands = nlw + nsw
  tegen_scal_factors%absorption = scal(:,:,1)
  tegen_scal_factors%scattering = scal(:,:,2)
  tegen_scal_factors%asymmetry = scal(:,:,3)
  ALLOCATE(aer%od_lw(nlw,k,n), aer%ssa_lw(nlw,k,n), aer%g_lw(nlw,k,n), aer%od_sw(nsw,k,n), &
    &      aer%ssa_sw(nsw,k,n), aer%g_sw(nsw,k,n))
  aer%od_lw = sentinel
  aer%ssa_lw = sentinel
  aer%g_lw = sentinel
  aer%od_sw = sentinel
  aer%ssa_sw = sentinel
  aer%g_sw = sentinel
  CALL nwp_ecrad_prep_aerosol(1, k, 1, n, zaeq(:,:,1), zaeq(:,:,2), zaeq(:,:,3), zaeq(:,:,4), zaeq(:,:,5), &
    &                         conf, aer, lacc=.TRUE.)
  od_lw = aer%od_lw
  ssa_lw = aer%ssa_lw
  g_lw = aer%g_lw
  od_sw = aer%od_sw
  ssa_sw = aer%ssa_sw
  g_sw = aer%g_sw
END SUBROUTINE oracle_aerosol_tegen

END MODULE icon_ecrad_interface_oracle

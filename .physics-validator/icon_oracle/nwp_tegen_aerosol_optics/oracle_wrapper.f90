! BIND(C) entry points for the compiled ICON Tegen / CAMS / Kinne aerosol oracle (via ctypes).
!
! Arrays are explicit-shape column-major buffers owned by the caller, one ICON block:
! full levels (nproma, nlev), half levels (nproma, nlev+1), level 1 = model top; the species axis is
! ICON's 1 = sea salt, 2 = organics, 3 = black carbon, 4 = sulphate, 5 = dust
! (mo_impl_constants.f90:316-320), the optical-depth axis is zaeq1..zaeq5.
! Every entry forwards to the verbatim ICON routine (extract.py) with the arguments of ICON's caller;
! the wrapper contains no arithmetic.  Outputs are INTENT(INOUT) so that the caller's pre-fill shows
! every slot ICON leaves unwritten.
MODULE icon_tegen_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE, INTRINSIC :: iso_fortran_env, ONLY: error_unit
  USE mo_kind, ONLY: wp, rp
  USE mo_physical_constants, ONLY: rd, grav, cpd, rdv, o_m_rdv, tmelt
  USE mo_math_constants, ONLY: rad2deg
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_lookup_tables_constants, ONLY: c1es, c3les, c4les
  USE mo_impl_constants, ONLY: iss, iorg, ibc, iso4, idu
  USE mo_exception, ONLY: init_logger
  USE mo_parallel_config, ONLY: nproma
  USE mo_atm_phy_nwp_config, ONLY: i2daero_dust, i2daero_seas, i2daero_anthro
  USE mo_nwp_tuning_config, ONLY: tune_dust_abs
  USE mo_thdyn_functions, ONLY: sat_pres_water
  USE mo_ecrad, ONLY: t_ecrad_conf
  USE tegen_aerosol_util_x, ONLY: jpband, jpsw, zaea_rrtm, zaes_rrtm, zaeg_rrtm, tegen_scal_factors, &
    & rrtm_wavenum1_lw, rrtm_wavenum2_lw, rrtm_wavenum1_sw, rrtm_wavenum2_sw, &
    & init_aerosol_props_tegen_rrtm, init_aerosol_props_tegen_ecrad, tune_dust, &
    & get_nbands_lw_aerosol, get_nbands_sw_aerosol
  USE tegen_nwp_aerosol_x, ONLY: calc_aod550_kinne, vinterp_cams, nwp_aerosol_tegen
  IMPLICIT NONE
  PRIVATE

CONTAINS

  SUBROUTINE oracle_abort()
    ERROR STOP 'icon_tegen_oracle: ICON called finish()'
  END SUBROUTINE oracle_abort

  ! 0 on success.  Registers the abort callback of ICON's finish(); checks the kinds and the index
  ! order this file documents.
  INTEGER(c_int) FUNCTION oracle_init() BIND(C, name='oracle_init')
    oracle_init = -1
    IF (wp /= c_double .OR. rp /= c_double) RETURN
    IF (jpband /= 16 .OR. jpsw /= 14) RETURN
    IF (iss /= 1 .OR. iorg /= 2 .OR. ibc /= 3 .OR. iso4 /= 4 .OR. idu /= 5) RETURN
    CALL init_logger(0, .TRUE., error_unit, callback_abort=oracle_abort)
    oracle_init = 0
  END FUNCTION oracle_init

  ! mo_atmo_nonhydrostatic.f90:331: the coefficients of sat_pres_water are run-time variables, zero until
  ! this call.  itype = itype_satpres_coeffs of nwp_phy_nml: 1 = DWD (default), 2 = IFS.
  INTEGER(c_int) FUNCTION oracle_satpres(itype) BIND(C, name='oracle_satpres')
    INTEGER(c_int), VALUE :: itype
    oracle_satpres = init_satpres_coeffs(itype)
  END FUNCTION oracle_satpres

  ! ICON's constants, for the bank and for the arm census of fixtures.py.
  SUBROUTINE oracle_constants(c) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(OUT) :: c(10)
    c = [rd, grav, cpd, rdv, o_m_rdv, rad2deg, tmelt, c1es, c3les, c4les]
  END SUBROUTINE oracle_constants

  SUBROUTINE oracle_sat_pres_water(n, temp, es) BIND(C, name='oracle_sat_pres_water')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: temp(n)
    REAL(c_double), INTENT(INOUT) :: es(n)
    es = sat_pres_water(temp)
  END SUBROUTINE oracle_sat_pres_water

  ! mo_aerosol_util.f90:105 and the band limits :54-70
  SUBROUTINE oracle_tables(absorption, scattering, asymmetry, wn1_lw, wn2_lw, wn1_sw, wn2_sw) &
       BIND(C, name='oracle_tables')
    REAL(c_double), INTENT(INOUT) :: absorption(jpsw+jpband, 5), scattering(jpsw+jpband, 5), &
         asymmetry(jpsw+jpband, 5), wn1_lw(jpband), wn2_lw(jpband), wn1_sw(jpsw), wn2_sw(jpsw)
    CALL init_aerosol_props_tegen_rrtm()
    absorption = zaea_rrtm
    scattering = zaes_rrtm
    asymmetry = zaeg_rrtm
    wn1_lw = rrtm_wavenum1_lw
    wn2_lw = rrtm_wavenum2_lw
    wn1_sw = rrtm_wavenum1_sw
    wn2_sw = rrtm_wavenum2_sw
  END SUBROUTINE oracle_tables

  ! mo_aerosol_util.f90:193.  n = number of rows of the result the caller allocated; map_lw / map_sw are
  ! what ecRad's method would return, (wavenumber interval, band or g-point).
  ! seen = (n_bands ICON used, get_nbands_lw, get_nbands_sw, calls lw, calls sw, use_bands lw, use_bands sw)
  SUBROUTINE oracle_bands(l_rrtm, do_lw, do_sw, per_g_lw, per_g_sw, n_bands_lw, n_bands_sw, ng_lw, nband_lw, &
       ng_sw, nband_sw, nmap_lw, nmap_sw, n, map_lw, map_sw, absorption, scattering, asymmetry, seen, &
       wn1_lw, wn2_lw, wn1_sw, wn2_sw) BIND(C, name='oracle_bands')
    INTEGER(c_int), VALUE :: l_rrtm, do_lw, do_sw, per_g_lw, per_g_sw, n_bands_lw, n_bands_sw, ng_lw, nband_lw, &
         ng_sw, nband_sw, nmap_lw, nmap_sw, n
    REAL(c_double), INTENT(IN) :: map_lw(jpband, nmap_lw), map_sw(jpsw, nmap_sw)
    REAL(c_double), INTENT(INOUT) :: absorption(n, 5), scattering(n, 5), asymmetry(n, 5), &
         wn1_lw(jpband), wn2_lw(jpband), wn1_sw(jpsw), wn2_sw(jpsw)
    INTEGER(c_int), INTENT(INOUT) :: seen(7)
    TYPE(t_ecrad_conf) :: conf
    conf%do_lw = do_lw /= 0
    conf%do_sw = do_sw /= 0
    conf%do_cloud_aerosol_per_lw_g_point = per_g_lw /= 0
    conf%do_cloud_aerosol_per_sw_g_point = per_g_sw /= 0
    conf%n_bands_lw = n_bands_lw
    conf%n_bands_sw = n_bands_sw
    conf%gas_optics_lw%spectral_def%ng = ng_lw
    conf%gas_optics_lw%spectral_def%nband = nband_lw
    conf%gas_optics_sw%spectral_def%ng = ng_sw
    conf%gas_optics_sw%spectral_def%nband = nband_sw
    conf%gas_optics_lw%spectral_def%mapping_given = map_lw
    conf%gas_optics_sw%spectral_def%mapping_given = map_sw
    CALL init_aerosol_props_tegen_ecrad(conf, l_rrtm /= 0)
    seen(1) = tegen_scal_factors%n_bands
    seen(2) = get_nbands_lw_aerosol(conf)
    seen(3) = get_nbands_sw_aerosol(conf)
    seen(4) = conf%gas_optics_lw%spectral_def%ncall
    seen(5) = conf%gas_optics_sw%spectral_def%ncall
    seen(6) = conf%gas_optics_lw%spectral_def%use_bands_seen
    seen(7) = conf%gas_optics_sw%spectral_def%use_bands_seen
    IF (seen(1) == n) THEN
      absorption = tegen_scal_factors%absorption
      scattering = tegen_scal_factors%scattering
      asymmetry = tegen_scal_factors%asymmetry
    END IF
    IF (seen(4) > 0) THEN
      wn1_lw = conf%gas_optics_lw%spectral_def%wavenumber1_seen
      wn2_lw = conf%gas_optics_lw%spectral_def%wavenumber2_seen
    END IF
    IF (seen(5) > 0) THEN
      wn1_sw = conf%gas_optics_sw%spectral_def%wavenumber1_seen
      wn2_sw = conf%gas_optics_sw%spectral_def%wavenumber2_seen
    END IF
    CALL tegen_scal_factors%finalize()
  END SUBROUTINE oracle_bands

  ! mo_nwp_rrtm_interface.f90:167-169
  SUBROUTINE oracle_tune_dust(np, iend, dust_abs, lat, lon, tunefac) BIND(C, name='oracle_tune_dust')
    INTEGER(c_int), VALUE :: np, iend
    REAL(c_double), VALUE :: dust_abs
    REAL(c_double), INTENT(IN) :: lat(np), lon(np)
    REAL(c_double), INTENT(INOUT) :: tunefac(np, jpband)
    tune_dust_abs = dust_abs
    CALL tune_dust(lat, lon, iend, tunefac)
  END SUBROUTINE oracle_tune_dust

  ! mo_nwp_aerosol.f90:527
  SUBROUTINE oracle_aod550(np, istart, iend, nlev, od_sw_band10, aod_550nm) BIND(C, name='oracle_aod550')
    INTEGER(c_int), VALUE :: np, istart, iend, nlev
    REAL(c_double), INTENT(IN) :: od_sw_band10(np, nlev)
    REAL(c_double), INTENT(INOUT) :: aod_550nm(np)
    CALL calc_aod550_kinne(istart, iend, nlev, od_sw_band10, aod_550nm, lacc=.FALSE.)
  END SUBROUTINE oracle_aod550

  ! mo_nwp_aerosol.f90:576-578
  SUBROUTINE oracle_vinterp(np, istart, iend, nlev, nk1, pres, pres_sfc, cams_pres, cams, camsaermr) &
       BIND(C, name='oracle_vinterp')
    INTEGER(c_int), VALUE :: np, istart, iend, nlev, nk1
    REAL(c_double), INTENT(IN) :: pres(np, nlev), pres_sfc(np), cams_pres(np, nk1), cams(np, nk1)
    REAL(c_double), INTENT(INOUT) :: camsaermr(np, nlev)
    CALL vinterp_cams(istart, iend, pres, pres_sfc, cams_pres_in=cams_pres, cams=cams, nlev=nlev, &
         camsaermr=camsaermr)
  END SUBROUTINE oracle_vinterp

  ! mo_nwp_aerosol.f90:355-367
  SUBROUTINE oracle_tegen(np, istart, iend, nlev, i2dust, i2seas, i2anthro, k850, temp, pres, pres_ifc, qv, &
       aer_mo1, aer_mo2, pref_aerdis, latitude, dpres_mc, time_weight, aerosol, aercl, zaeq) &
       BIND(C, name='oracle_tegen')
    INTEGER(c_int), VALUE :: np, istart, iend, nlev, i2dust, i2seas, i2anthro
    INTEGER(c_int), INTENT(IN) :: k850(np)
    REAL(c_double), INTENT(IN) :: temp(np, nlev), pres(np, nlev), pres_ifc(np, nlev+1), qv(np, nlev), &
         aer_mo1(np, 5), aer_mo2(np, 5), pref_aerdis(np), latitude(np), dpres_mc(np, nlev)
    REAL(c_double), VALUE :: time_weight
    REAL(c_double), INTENT(INOUT), TARGET :: aerosol(np, 5), aercl(np, 5)
    REAL(c_double), INTENT(INOUT) :: zaeq(np, nlev, 5)
    nproma = np
    i2daero_dust = i2dust
    i2daero_seas = i2seas
    i2daero_anthro = i2anthro
    CALL nwp_aerosol_tegen(istart, iend, nlev, nlev+1, k850, temp, pres, pres_ifc, qv, &
         aer_mo1(:,iss), aer_mo1(:,iorg), aer_mo1(:,ibc), aer_mo1(:,iso4), aer_mo1(:,idu), &
         aer_mo2(:,iss), aer_mo2(:,iorg), aer_mo2(:,ibc), aer_mo2(:,iso4), aer_mo2(:,idu), &
         pref_aerdis, latitude, dpres_mc, time_weight, aerosol, &
         aercl(:,iss), aercl(:,iorg), aercl(:,ibc), aercl(:,iso4), aercl(:,idu), &
         zaeq(:,:,1), zaeq(:,:,2), zaeq(:,:,3), zaeq(:,:,4), zaeq(:,:,5), lacc=.FALSE.)
  END SUBROUTINE oracle_tegen

END MODULE icon_tegen_oracle

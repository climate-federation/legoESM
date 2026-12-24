! C entry points of the ICON-AES radiation-host oracle (CLAUDE.md RULE 6; RULES.md, votes V1-V14).
! No arithmetic of the scheme is typed here.  Every entry moves arrays between the keyed store
! (oracle_store in stubs.f90) and the dummy arguments of a compiled ICON routine; store keys are
! ICON's dummy-argument names, outputs carry the prefix "out_".  The three ICON modules with
! PRIVATE leaves are compiled with -DPRIVATE=PUBLIC (vote V1), their bytes are unchanged.
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_double, c_char, c_null_char
  USE mo_kind, ONLY: wp
  USE mo_math_constants, ONLY: pi
  USE mo_physical_constants, ONLY: grav, rhoh2o, rd_o_cpd, amd, amw, amco2, amch4, amn2o, amo2, amo3, amc11, amc12
  USE oracle_store, ONLY: keep, fetch, find, scalar, store_clear, slot, nslot, call_log, sentinel
  USE mtime, ONLY: datetime
  USE mo_vertical_coord_table, ONLY: vct_a
  USE mo_run_config, ONLY: ntracer, iqv, iqc, iqi, iqs, iqt, ico2, io3
  USE mo_parallel_config, ONLY: nproma_sub
  USE mo_coupling_config, ONLY: config_coupled_to_aero, config_coupled_to_o3
  USE mo_aes_rad_config, ONLY: aes_rad_config, init_aes_rad_config, eval_aes_rad_config
  USE mo_aes_cop_config, ONLY: aes_cop_config, init_aes_cop_config, eval_aes_cop_config
  USE mo_aes_cov_config, ONLY: aes_cov_config, init_aes_cov_config, eval_aes_cov_config
  USE mo_aes_phy_config, ONLY: aes_phy_config
  USE mo_bc_greenhouse_gases, ONLY: ghg_co2vmr, ghg_ch4vmr, ghg_n2ovmr, ghg_cfcvmr
  USE mo_bc_ozone, ONLY: ext_ozone
  USE mo_optical_props, ONLY: ty_optical_props
  USE mo_rte_rrtmgp_setup, ONLY: k_dist_lw, k_dist_sw, cloud_optics_lw, cloud_optics_sw
  USE mo_radiation_general, ONLY: wavenum1, wavenum2, delwave
  USE mo_radiation_solar_data, ONLY: ssi_default, ssi_amip, ssi_cmip5_picontrol, ssi_cmip6_picontrol, &
    ssi_RCEdiurnOn, ssi_RCEdiurnOFF, ssi_RCEmip_analytical
  USE mo_fluxes_icon, ONLY: ty_fluxes_broadband_icon, set_fractions
  USE mo_cloud_gas_profiles, ONLY: init_gas_profiles, gas_profiles, cloud_profiles, tanh_profile, gas
  USE mo_rte_rrtmgp_interface, ONLY: clamp_pressure, clamp_temperature, reorient_3d_wrt2, &
    rearrange_bands2rrtmgp, prepare_cloud_mass_for_optics, prepare_cloud_particle_size_for_optics, &
    modify_hydrometeor_conc_by_inhomogeneity, ssi_radt, pressure_scale, inverse_pressure_scale, &
    droplet_scale, nir_vis_boundary, top_at_1
  USE mo_rte_rrtmgp_radiation, ONLY: rte_rrtmgp_radiation, calculate_temperature_pressure
  IMPLICIT NONE
CONTAINS
  FUNCTION fstr(c) RESULT(f)
    CHARACTER(kind=c_char), INTENT(IN) :: c(*)
    CHARACTER(len=:), ALLOCATABLE :: f
    INTEGER :: n, i
    n = 0
    DO WHILE (c(n + 1) /= c_null_char)
      n = n + 1
    END DO
    ALLOCATE(CHARACTER(len=n) :: f)
    DO i = 1, n
      f(i:i) = c(i)
    END DO
  END FUNCTION fstr

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1_c_int, 0_c_int, wp == c_double .AND. STORAGE_SIZE(1._wp) == 64)
  END FUNCTION oracle_wp_ok

  SUBROUTINE oracle_clear() BIND(C, name='oracle_clear')
    CALL store_clear()
  END SUBROUTINE oracle_clear

  SUBROUTINE oracle_put(key, rank, shp, a) BIND(C, name='oracle_put')
    CHARACTER(kind=c_char), INTENT(IN) :: key(*)
    INTEGER(c_int), VALUE :: rank
    INTEGER(c_int), INTENT(IN) :: shp(rank)
    REAL(c_double), INTENT(IN) :: a(*)
    INTEGER :: n
    n = PRODUCT(shp)
    SELECT CASE (rank)
    CASE (1)
      CALL keep(fstr(key), a(1:n))
    CASE (2)
      CALL keep(fstr(key), RESHAPE(a(1:n), [shp(1), shp(2)]))
    CASE (3)
      CALL keep(fstr(key), RESHAPE(a(1:n), [shp(1), shp(2), shp(3)]))
    CASE DEFAULT
      ERROR STOP 'oracle_put: rank'
    END SELECT
  END SUBROUTINE oracle_put

  INTEGER(c_int) FUNCTION oracle_nkeys() BIND(C, name='oracle_nkeys')
    oracle_nkeys = nslot
  END FUNCTION oracle_nkeys

  SUBROUTINE oracle_key(i, n, buf, rank, shp) BIND(C, name='oracle_key')
    INTEGER(c_int), VALUE :: i, n
    CHARACTER(kind=c_char), INTENT(OUT) :: buf(n)
    INTEGER(c_int), INTENT(OUT) :: rank, shp(3)
    INTEGER :: j, l
    IF (i < 1 .OR. i > nslot) ERROR STOP 'oracle_key: index'
    l = LEN_TRIM(slot(i)%key)
    IF (l + 1 > n) ERROR STOP 'oracle_key: buffer'
    DO j = 1, l
      buf(j) = slot(i)%key(j:j)
    END DO
    buf(l + 1) = c_null_char
    rank = slot(i)%rank
    shp = slot(i)%shp
  END SUBROUTINE oracle_key

  SUBROUTINE oracle_get(i, n, a) BIND(C, name='oracle_get')
    INTEGER(c_int), VALUE :: i, n
    REAL(c_double), INTENT(OUT) :: a(n)
    IF (i < 1 .OR. i > nslot) ERROR STOP 'oracle_get: index'
    IF (SIZE(slot(i)%v) /= n) ERROR STOP 'oracle_get: size'
    a = slot(i)%v
  END SUBROUTINE oracle_get

  SUBROUTINE oracle_log(n, buf) BIND(C, name='oracle_log')
    INTEGER(c_int), VALUE :: n
    CHARACTER(kind=c_char), INTENT(OUT) :: buf(n)
    INTEGER :: j, l
    l = LEN_TRIM(call_log)
    IF (l + 1 > n) ERROR STOP 'oracle_log: buffer'
    DO j = 1, l
      buf(j) = call_log(j:j)
    END DO
    buf(l + 1) = c_null_char
  END SUBROUTINE oracle_log

  ! ------------------------------------------------------------------ configuration
  SUBROUTINE cfg_real(name, x, to_store)
    CHARACTER(len=*), INTENT(IN) :: name
    REAL(wp), INTENT(INOUT) :: x
    LOGICAL, INTENT(IN) :: to_store
    IF (to_store) THEN
      CALL keep('cfg_'//name, [x])
    ELSE
      x = scalar('cfg_'//name)
    END IF
  END SUBROUTINE cfg_real

  SUBROUTINE cfg_int(name, i, to_store)
    CHARACTER(len=*), INTENT(IN) :: name
    INTEGER, INTENT(INOUT) :: i
    LOGICAL, INTENT(IN) :: to_store
    IF (to_store) THEN
      CALL keep('cfg_'//name, [REAL(i, wp)])
    ELSE
      i = NINT(scalar('cfg_'//name))
    END IF
  END SUBROUTINE cfg_int

  SUBROUTINE cfg_log(name, l, to_store)
    CHARACTER(len=*), INTENT(IN) :: name
    LOGICAL, INTENT(INOUT) :: l
    LOGICAL, INTENT(IN) :: to_store
    IF (to_store) THEN
      CALL keep('cfg_'//name, [MERGE(1._wp, 0._wp, l)])
    ELSE
      l = scalar('cfg_'//name) > 0.5_wp
    END IF
  END SUBROUTINE cfg_log

  ! One line per configuration value the scheme reads, by ICON's component name (domain 1).
  SUBROUTINE cfg_io(s)
    LOGICAL, INTENT(IN) :: s
    CALL cfg_int('isolrad', aes_rad_config(1)%isolrad, s)
    CALL cfg_real('fsolrad', aes_rad_config(1)%fsolrad, s)
    CALL cfg_int('irad_h2o', aes_rad_config(1)%irad_h2o, s)
    CALL cfg_int('irad_co2', aes_rad_config(1)%irad_co2, s)
    CALL cfg_int('irad_ch4', aes_rad_config(1)%irad_ch4, s)
    CALL cfg_int('irad_n2o', aes_rad_config(1)%irad_n2o, s)
    CALL cfg_int('irad_o3', aes_rad_config(1)%irad_o3, s)
    CALL cfg_int('irad_o2', aes_rad_config(1)%irad_o2, s)
    CALL cfg_int('irad_cfc11', aes_rad_config(1)%irad_cfc11, s)
    CALL cfg_int('irad_cfc12', aes_rad_config(1)%irad_cfc12, s)
    CALL cfg_int('irad_aero', aes_rad_config(1)%irad_aero, s)
    CALL cfg_log('lrad_aero_diag', aes_rad_config(1)%lrad_aero_diag, s)
    CALL cfg_real('vmr_co2', aes_rad_config(1)%vmr_co2, s)
    CALL cfg_real('vmr_ch4', aes_rad_config(1)%vmr_ch4, s)
    CALL cfg_real('vmr_n2o', aes_rad_config(1)%vmr_n2o, s)
    CALL cfg_real('vmr_o2', aes_rad_config(1)%vmr_o2, s)
    CALL cfg_real('vmr_cfc11', aes_rad_config(1)%vmr_cfc11, s)
    CALL cfg_real('vmr_cfc12', aes_rad_config(1)%vmr_cfc12, s)
    CALL cfg_real('frad_h2o', aes_rad_config(1)%frad_h2o, s)
    CALL cfg_real('frad_co2', aes_rad_config(1)%frad_co2, s)
    CALL cfg_real('frad_ch4', aes_rad_config(1)%frad_ch4, s)
    CALL cfg_real('frad_n2o', aes_rad_config(1)%frad_n2o, s)
    CALL cfg_real('frad_o3', aes_rad_config(1)%frad_o3, s)
    CALL cfg_real('frad_o2', aes_rad_config(1)%frad_o2, s)
    CALL cfg_real('frad_cfc11', aes_rad_config(1)%frad_cfc11, s)
    CALL cfg_real('frad_cfc12', aes_rad_config(1)%frad_cfc12, s)
    CALL cfg_log('lclrsky_lw', aes_rad_config(1)%lclrsky_lw, s)
    CALL cfg_log('lclrsky_sw', aes_rad_config(1)%lclrsky_sw, s)
    CALL cfg_real('cinhomi', aes_cop_config(1)%cinhomi, s)
    CALL cfg_real('cinhoml_cfl', aes_cop_config(1)%cinhoml_cfl, s)
    CALL cfg_real('cinhoml_cfo', aes_cop_config(1)%cinhoml_cfo, s)
    CALL cfg_real('cinhoml_sf', aes_cop_config(1)%cinhoml_sf, s)
    CALL cfg_real('cinhoml_lts_height', aes_cop_config(1)%cinhoml_lts_height, s)
    CALL cfg_real('cinhoml_del1', aes_cop_config(1)%cinhoml_del1, s)
    CALL cfg_real('cinhoml_del2', aes_cop_config(1)%cinhoml_del2, s)
    CALL cfg_int('cinhoml_jk', aes_cop_config(1)%cinhoml_jk, s)
    CALL cfg_real('cqx', aes_cov_config(1)%cqx, s)
    CALL cfg_int('jks_cloudy', aes_phy_config(1)%jks_cloudy, s)
    CALL cfg_log('coupled_to_aero', config_coupled_to_aero, s)
    CALL cfg_log('coupled_to_o3', config_coupled_to_o3, s)
    CALL cfg_int('ntracer', ntracer, s)
    CALL cfg_int('iqv', iqv, s)
    CALL cfg_int('iqc', iqc, s)
    CALL cfg_int('iqi', iqi, s)
    CALL cfg_int('iqs', iqs, s)
    CALL cfg_int('iqt', iqt, s)
    CALL cfg_int('ico2', ico2, s)
    CALL cfg_int('io3', io3, s)
    CALL cfg_int('nproma_sub', nproma_sub, s)
    CALL cfg_real('ghg_co2vmr', ghg_co2vmr, s)
    CALL cfg_real('ghg_ch4vmr', ghg_ch4vmr, s)
    CALL cfg_real('ghg_n2ovmr', ghg_n2ovmr, s)
    CALL cfg_real('ghg_cfcvmr1', ghg_cfcvmr(1), s)
    CALL cfg_real('ghg_cfcvmr2', ghg_cfcvmr(2), s)
  END SUBROUTINE cfg_io

  ! mode 0: ICON's own defaults (init_aes_*_config); 1: export to the store as cfg_<name>;
  ! 2: import from the store; 3: ICON's own validation and derived values (eval_aes_*_config with
  ! the fixture's vct_a), then init_gas_profiles.
  SUBROUTINE oracle_config(mode) BIND(C, name='oracle_config')
    INTEGER(c_int), VALUE :: mode
    INTEGER :: i
    SELECT CASE (mode)
    CASE (0)
      CALL init_aes_rad_config
      CALL init_aes_cop_config
      CALL init_aes_cov_config
      aes_phy_config(:)%jks_cloudy = 1
      config_coupled_to_aero = .FALSE.
      config_coupled_to_o3 = .FALSE.
      ntracer = 0
      iqv = 0
      iqc = 0
      iqi = 0
      iqs = 0
      iqt = 0
      ico2 = 0
      io3 = 0
      nproma_sub = -1
      ghg_co2vmr = 0._wp
      ghg_ch4vmr = 0._wp
      ghg_n2ovmr = 0._wp
      ghg_cfcvmr = 0._wp
    CASE (1)
      CALL cfg_io(.TRUE.)
    CASE (2)
      CALL cfg_io(.FALSE.)
    CASE (3)
      i = find('vct_a')
      IF (i == 0) ERROR STOP 'oracle_config: vct_a missing'
      IF (ALLOCATED(vct_a)) DEALLOCATE(vct_a)
      ALLOCATE(vct_a(SIZE(slot(i)%v)))
      CALL fetch('vct_a', vct_a)
      CALL eval_aes_rad_config(1)
      CALL eval_aes_cop_config(1)
      CALL eval_aes_cov_config(1)
      CALL init_gas_profiles()
    CASE DEFAULT
      ERROR STOP 'oracle_config: mode'
    END SELECT
  END SUBROUTINE oracle_config

  ! Spectral bookkeeping and table limits of the library objects, from the fixture.
  SUBROUTINE run_spectral(nbndsw, ngptsw, nbndlw)
    INTEGER, INTENT(IN) :: nbndsw, ngptsw, nbndlw
    REAL(wp) :: bs(2,nbndsw), bl(2,nbndlw)
    IF (ALLOCATED(k_dist_sw%band_lims_wvn)) DEALLOCATE(k_dist_sw%band_lims_wvn)
    IF (ALLOCATED(k_dist_sw%band2gpt)) DEALLOCATE(k_dist_sw%band2gpt)
    IF (ALLOCATED(k_dist_sw%solar_source)) DEALLOCATE(k_dist_sw%solar_source)
    IF (ALLOCATED(k_dist_lw%band_lims_wvn)) DEALLOCATE(k_dist_lw%band_lims_wvn)
    IF (ALLOCATED(k_dist_lw%band2gpt)) DEALLOCATE(k_dist_lw%band2gpt)
    ALLOCATE(k_dist_sw%band_lims_wvn(2,nbndsw), k_dist_sw%band2gpt(2,nbndsw), k_dist_sw%solar_source(ngptsw))
    ALLOCATE(k_dist_lw%band_lims_wvn(2,nbndlw), k_dist_lw%band2gpt(2,nbndlw))
    CALL fetch('sw_band_lims_wvn', k_dist_sw%band_lims_wvn)
    CALL fetch('sw_band2gpt', bs)
    k_dist_sw%band2gpt = NINT(bs)
    CALL fetch('sw_solar_source', k_dist_sw%solar_source)
    CALL fetch('lw_band_lims_wvn', k_dist_lw%band_lims_wvn)
    CALL fetch('lw_band2gpt', bl)
    k_dist_lw%band2gpt = NINT(bl)
    k_dist_lw%press_min = scalar('lw_press_min')
    k_dist_lw%press_max = scalar('lw_press_max')
    k_dist_lw%temp_min = scalar('lw_temp_min')
    k_dist_lw%temp_max = scalar('lw_temp_max')
    cloud_optics_lw%tag = 'lw'
    cloud_optics_lw%radliq_lwr = scalar('cld_lw_radliq_lwr')
    cloud_optics_lw%radliq_upr = scalar('cld_lw_radliq_upr')
    cloud_optics_lw%radice_lwr = scalar('cld_lw_radice_lwr')
    cloud_optics_lw%radice_upr = scalar('cld_lw_radice_upr')
    cloud_optics_sw%tag = 'sw'
    cloud_optics_sw%radliq_lwr = scalar('cld_sw_radliq_lwr')
    cloud_optics_sw%radliq_upr = scalar('cld_sw_radliq_upr')
    cloud_optics_sw%radice_lwr = scalar('cld_sw_radice_lwr')
    cloud_optics_sw%radice_upr = scalar('cld_sw_radice_upr')
  END SUBROUTINE run_spectral

  SUBROUTINE ozone_container(kbdim)   ! storage ICON indexes before calling the ozone remap
    INTEGER, INTENT(IN) :: kbdim
    IF (ALLOCATED(ext_ozone)) DEALLOCATE(ext_ozone)
    ALLOCATE(ext_ozone(1))
    ext_ozone(1)%nplev_o3 = 2
    ALLOCATE(ext_ozone(1)%plev_full_o3(2), ext_ozone(1)%plev_half_o3(3), ext_ozone(1)%o3_plev(kbdim,2,1,0:13))
    ext_ozone(1)%plev_full_o3 = 0._wp
    ext_ozone(1)%plev_half_o3 = 0._wp
    ext_ozone(1)%o3_plev = 0._wp
  END SUBROUTINE ozone_container

  ! ------------------------------------------------------------------ dispatcher
  SUBROUTINE want(nd, n)
    INTEGER, INTENT(IN) :: nd, n
    IF (nd /= n) ERROR STOP 'oracle_run: wrong number of dimensions'
  END SUBROUTINE want

  SUBROUTINE oracle_run(name, nd, d) BIND(C, name='oracle_run')
    CHARACTER(kind=c_char), INTENT(IN) :: name(*)
    INTEGER(c_int), VALUE :: nd
    INTEGER(c_int), INTENT(IN) :: d(*)
    CHARACTER(len=:), ALLOCATABLE :: r
    r = fstr(name)
    SELECT CASE (r)
    CASE ('tables')
      CALL run_tables()
    CASE ('spectral')
      CALL want(nd, 3)
      CALL run_spectral(d(1), d(2), d(3))
    CASE ('init_gas_profiles')
      CALL run_gas_table()
    CASE ('calculate_temperature_pressure')
      CALL want(nd, 2)
      CALL run_temperature_pressure(d(1), d(2))
    CASE ('gas_profiles')
      CALL want(nd, 3)
      CALL run_gas_profiles(d(1), d(2), d(3))
    CASE ('cloud_profiles')
      CALL want(nd, 3)
      CALL run_cloud_profiles(d(1), d(2), d(3))
    CASE ('tanh_profile')
      CALL want(nd, 2)
      CALL run_tanh_profile(d(1), d(2))
    CASE ('clamp_pressure')
      CALL want(nd, 2)
      CALL run_clamp(d(1), d(2), .TRUE.)
    CASE ('clamp_temperature')
      CALL want(nd, 2)
      CALL run_clamp(d(1), d(2), .FALSE.)
    CASE ('prepare_cloud_mass_for_optics')
      CALL want(nd, 2)
      CALL run_cloud_mass(d(1), d(2))
    CASE ('prepare_cloud_particle_size_for_optics')
      CALL want(nd, 2)
      CALL run_particle_size(d(1), d(2))
    CASE ('modify_hydrometeor_conc_by_inhomogeneity')
      CALL want(nd, 3)
      CALL run_inhomogeneity(d(1), d(2), d(3))
    CASE ('set_fractions')
      CALL want(nd, 1)
      CALL run_set_fractions(d(1))
    CASE ('reduce_icon')
      CALL want(nd, 7)
      CALL run_reduce(d(1), d(2), d(3), d(4), d(5) /= 0, d(6) /= 0, d(7) /= 0)
    CASE ('reorient_3d_wrt2')
      CALL want(nd, 3)
      CALL run_reorder(d(1), d(2), d(3), .TRUE.)
    CASE ('rearrange_bands2rrtmgp')
      CALL want(nd, 3)
      CALL run_reorder(d(1), d(2), d(3), .FALSE.)
    CASE ('rte_rrtmgp_radiation')
      CALL want(nd, 5)
      CALL run_radiation(d(1), d(2), d(3), d(4), d(5))
    CASE DEFAULT
      WRITE(0, '(2a)') 'oracle_run: unknown routine ', r
      ERROR STOP 1
    END SELECT
  END SUBROUTINE oracle_run

  ! ------------------------------------------------------------------ compiled tables and constants
  SUBROUTINE run_tables()
    CALL keep('out_wavenum1', wavenum1)
    CALL keep('out_wavenum2', wavenum2)
    CALL keep('out_delwave', delwave)
    CALL keep('out_ssi_default', ssi_default)
    CALL keep('out_ssi_amip', ssi_amip)
    CALL keep('out_ssi_cmip5_picontrol', ssi_cmip5_picontrol)
    CALL keep('out_ssi_cmip6_picontrol', ssi_cmip6_picontrol)
    CALL keep('out_ssi_RCEdiurnOn', ssi_RCEdiurnOn)
    CALL keep('out_ssi_RCEdiurnOFF', ssi_RCEdiurnOFF)
    CALL keep('out_ssi_RCEmip_analytical', ssi_RCEmip_analytical)
    CALL keep('out_pi', [pi])
    CALL keep('out_grav', [grav])
    CALL keep('out_rhoh2o', [rhoh2o])
    CALL keep('out_rd_o_cpd', [rd_o_cpd])
    CALL keep('out_amd', [amd])
    CALL keep('out_amw', [amw])
    CALL keep('out_amco2', [amco2])
    CALL keep('out_amch4', [amch4])
    CALL keep('out_amn2o', [amn2o])
    CALL keep('out_amo2', [amo2])
    CALL keep('out_amo3', [amo3])
    CALL keep('out_amc11', [amc11])
    CALL keep('out_amc12', [amc12])
    CALL keep('out_pressure_scale', [pressure_scale])
    CALL keep('out_inverse_pressure_scale', [inverse_pressure_scale])
    CALL keep('out_droplet_scale', [droplet_scale])
    CALL keep('out_nir_vis_boundary', [nir_vis_boundary])
    CALL keep('out_top_at_1', [MERGE(1._wp, 0._wp, top_at_1)])
  END SUBROUTINE run_tables

  SUBROUTINE run_gas_table()   ! the module table init_gas_profiles fills (mo_cloud_gas_profiles.f90:70-138)
    CALL keep('out_mmr2vmr', gas(:,1)%mmr2vmr)
    CALL keep('out_irad', REAL(gas(:,1)%irad, wp))
    CALL keep('out_itrac', REAL(gas(:,1)%itrac, wp))
    CALL keep('out_frad', gas(:,1)%frad)
    CALL keep('out_vmr', gas(:,1)%vmr)
    CALL keep('out_vpp_ch4', gas(3,1)%vpp)
    CALL keep('out_vpp_n2o', gas(6,1)%vpp)
  END SUBROUTINE run_gas_table

  ! ------------------------------------------------------------------ leaves, one ICON routine each
  SUBROUTINE run_temperature_pressure(kbdim, klev)
    INTEGER, INTENT(IN) :: kbdim, klev
    REAL(wp) :: pp_hl(kbdim,klev+1), pp_fl(kbdim,klev), tk_fl(kbdim,klev), tk_sfc(kbdim)
    REAL(wp) :: pp_sfc(kbdim), tk_hl(kbdim,klev+1)
    CALL fetch('pp_hl', pp_hl)
    CALL fetch('pp_fl', pp_fl)
    CALL fetch('tk_fl', tk_fl)
    CALL fetch('tk_sfc', tk_sfc)
    pp_sfc = sentinel
    tk_hl = sentinel
    CALL calculate_temperature_pressure(jcs=1, jce=kbdim, kbdim=kbdim, klev=klev, pp_hl=pp_hl, pp_fl=pp_fl, &
      tk_fl=tk_fl, tk_sfc=tk_sfc, pp_sfc=pp_sfc, tk_hl=tk_hl)
    CALL keep('out_pp_sfc', pp_sfc)
    CALL keep('out_tk_hl', tk_hl)
  END SUBROUTINE run_temperature_pressure

  SUBROUTINE run_gas_profiles(kbdim, klev, ntrac)
    INTEGER, INTENT(IN) :: kbdim, klev, ntrac
    REAL(wp) :: pp_hl(kbdim,klev+1), pp_fl(kbdim,klev), xq_trc(kbdim,klev,ntrac)
    REAL(wp) :: xvmr_vap(kbdim,klev), xvmr_co2(kbdim,klev), xvmr_o3(kbdim,klev), xvmr_o2(kbdim,klev), &
      xvmr_ch4(kbdim,klev), xvmr_n2o(kbdim,klev), xvmr_cfc(kbdim,klev,2)
    TYPE(datetime) :: this_datetime
    CALL fetch('pp_hl', pp_hl)
    CALL fetch('pp_fl', pp_fl)
    CALL fetch('xq_trc', xq_trc)
    xvmr_vap = sentinel
    xvmr_co2 = sentinel
    xvmr_o3 = sentinel
    xvmr_o2 = sentinel
    xvmr_ch4 = sentinel
    xvmr_n2o = sentinel
    xvmr_cfc = sentinel
    CALL ozone_container(kbdim)
    CALL gas_profiles(jg=1, jb=1, jcs=1, jce=kbdim, kbdim=kbdim, klev=klev, ntracer=ntrac, &
      this_datetime=this_datetime, pp_hl=pp_hl, pp_fl=pp_fl, xq_trc=xq_trc, xvmr_vap=xvmr_vap, &
      xvmr_co2=xvmr_co2, xvmr_o3=xvmr_o3, xvmr_o2=xvmr_o2, xvmr_ch4=xvmr_ch4, xvmr_n2o=xvmr_n2o, &
      xvmr_cfc=xvmr_cfc)
    CALL keep('out_xvmr_vap', xvmr_vap)
    CALL keep('out_xvmr_co2', xvmr_co2)
    CALL keep('out_xvmr_o3', xvmr_o3)
    CALL keep('out_xvmr_o2', xvmr_o2)
    CALL keep('out_xvmr_ch4', xvmr_ch4)
    CALL keep('out_xvmr_n2o', xvmr_n2o)
    CALL keep('out_xvmr_cfc', xvmr_cfc)
  END SUBROUTINE run_gas_profiles

  SUBROUTINE run_cloud_profiles(kbdim, klev, ntrac)
    INTEGER, INTENT(IN) :: kbdim, klev, ntrac
    REAL(wp) :: xq_trc(kbdim,klev,ntrac), xm_air(kbdim,klev), xm_liq(kbdim,klev), xm_ice(kbdim,klev)
    CALL fetch('xq_trc', xq_trc)
    CALL fetch('xm_air', xm_air)
    xm_liq = sentinel
    xm_ice = sentinel
    CALL cloud_profiles(jg=1, jcs=1, jce=kbdim, klev=klev, xq_trc=xq_trc, xm_air=xm_air, xm_liq=xm_liq, &
      xm_ice=xm_ice)
    CALL keep('out_xm_liq', xm_liq)
    CALL keep('out_xm_ice', xm_ice)
  END SUBROUTINE run_cloud_profiles

  SUBROUTINE run_tanh_profile(kbdim, klev)
    INTEGER, INTENT(IN) :: kbdim, klev
    REAL(wp) :: pressure(kbdim,klev), gas_profile(kbdim,klev), vpp(3)
    CALL fetch('pressure', pressure)
    CALL fetch('vpp', vpp)
    CALL fetch('gas_profile', gas_profile)
    CALL tanh_profile(jcs=1, jce=kbdim, pressure=pressure, vpp=vpp, gas_profile=gas_profile)
    CALL keep('out_gas_profile', gas_profile)
  END SUBROUTINE run_tanh_profile

  SUBROUTINE run_clamp(m, n, pressure)
    INTEGER, INTENT(IN) :: m, n
    LOGICAL, INTENT(IN) :: pressure
    REAL(wp) :: src(m,n), tgt(m,n)
    CALL fetch('src', src)
    tgt = sentinel
    IF (pressure) THEN
      CALL clamp_pressure(src=src, tgt=tgt, low=scalar('low'), high=scalar('high'))
    ELSE
      CALL clamp_temperature(src=src, tgt=tgt, low=scalar('low'), high=scalar('high'))
    END IF
    CALL keep('out_tgt', tgt)
  END SUBROUTINE run_clamp

  SUBROUTINE run_cloud_mass(ncol, klev)
    INTEGER, INTENT(IN) :: ncol, klev
    REAL(wp) :: xm_liq(ncol,klev), xm_ice(ncol,klev), zlwp(ncol,klev), ziwp(ncol,klev)
    CALL fetch('xm_liq', xm_liq)
    CALL fetch('xm_ice', xm_ice)
    zlwp = sentinel
    ziwp = sentinel
    CALL prepare_cloud_mass_for_optics(xm_liq=xm_liq, xm_ice=xm_ice, zlwp=zlwp, ziwp=ziwp)
    CALL keep('out_zlwp', zlwp)
    CALL keep('out_ziwp', ziwp)
  END SUBROUTINE run_cloud_mass

  SUBROUTINE run_particle_size(ncol, klev)
    INTEGER, INTENT(IN) :: ncol, klev
    REAL(wp) :: zlwp(ncol,klev), ziwp(ncol,klev), cdnc(ncol,klev), reff_ice(ncol,klev), dz(ncol,klev)
    REAL(wp) :: re_drop(ncol,klev), re_cryst(ncol,klev), mask(ncol)
    LOGICAL :: laland(ncol), laglac(ncol)
    CALL fetch('zlwp', zlwp)
    CALL fetch('ziwp', ziwp)
    CALL fetch('cdnc', cdnc)
    CALL fetch('reff_ice', reff_ice)
    CALL fetch('dz', dz)
    CALL fetch('laland', mask)
    laland = mask > 0.5_wp
    CALL fetch('laglac', mask)
    laglac = mask > 0.5_wp
    re_drop = sentinel
    re_cryst = sentinel
    CALL prepare_cloud_particle_size_for_optics(ncol=ncol, klev=klev, relmin=scalar('relmin'), &
      relmax=scalar('relmax'), reimin=scalar('reimin'), reimax=scalar('reimax'), zlwp=zlwp, ziwp=ziwp, &
      cdnc=cdnc, reff_ice=reff_ice, dz=dz, laland=laland, laglac=laglac, re_drop=re_drop, re_cryst=re_cryst)
    CALL keep('out_re_drop', re_drop)
    CALL keep('out_re_cryst', re_cryst)
  END SUBROUTINE run_particle_size

  SUBROUTINE run_inhomogeneity(ncol, nlay, cinhoml_jk)
    INTEGER, INTENT(IN) :: ncol, nlay, cinhoml_jk
    REAL(wp) :: tk_fl(ncol,nlay), tk_sfc(ncol), pp_fl(ncol,nlay), pp_sfc(ncol), lts(ncol), cinhoml(ncol)
    REAL(wp) :: zlwp(ncol,nlay), ziwp(ncol,nlay), mask(ncol)
    LOGICAL :: laland(ncol), laglac(ncol)
    CALL fetch('tk_fl', tk_fl)
    CALL fetch('tk_sfc', tk_sfc)
    CALL fetch('pp_fl', pp_fl)
    CALL fetch('pp_sfc', pp_sfc)
    CALL fetch('lts', lts)       ! ICON leaves lts unwritten when cinhoml_sf == cinhoml_cfo (:1904)
    CALL fetch('zlwp', zlwp)
    CALL fetch('ziwp', ziwp)
    CALL fetch('laland', mask)
    laland = mask > 0.5_wp
    CALL fetch('laglac', mask)
    laglac = mask > 0.5_wp
    cinhoml = sentinel
    CALL modify_hydrometeor_conc_by_inhomogeneity(ncol=ncol, nlay=nlay, cinhomi=scalar('cinhomi'), &
      cinhoml_cfo=scalar('cinhoml_cfo'), cinhoml_cfl=scalar('cinhoml_cfl'), cinhoml_sf=scalar('cinhoml_sf'), &
      cinhoml_del1=scalar('cinhoml_del1'), cinhoml_del2=scalar('cinhoml_del2'), cinhoml_jk=cinhoml_jk, &
      tk_fl=tk_fl, tk_sfc=tk_sfc, pp_fl=pp_fl, pp_sfc=pp_sfc, laland=laland, laglac=laglac, lts=lts, &
      cinhoml=cinhoml, zlwp=zlwp, ziwp=ziwp)
    CALL keep('out_lts', lts)
    CALL keep('out_cinhoml', cinhoml)
    CALL keep('out_zlwp', zlwp)
    CALL keep('out_ziwp', ziwp)
  END SUBROUTINE run_inhomogeneity

  SUBROUTINE run_set_fractions(nbnd)
    INTEGER, INTENT(IN) :: nbnd
    TYPE(ty_optical_props) :: op
    TYPE(ty_fluxes_broadband_icon) :: fl
    ALLOCATE(op%band_lims_wvn(2,nbnd))
    CALL fetch('band_lims_wvn', op%band_lims_wvn)
    CALL set_fractions(fl, op)
    CALL keep('out_frc_par', fl%frc_par)
    CALL keep('out_frc_vis', fl%frc_vis)
    CALL keep('out_frc_nir', fl%frc_nir)
  END SUBROUTINE run_set_fractions

  ! reduce_icon through its type-bound name, as the library calls it; the parent's spectral sum
  ! is the library's, so the broadband profiles flux_up / flux_dn are plain inputs here.
  SUBROUTINE run_reduce(ncol, nlev, ngpt, nbnd, is_sw, is_allsky, top)
    INTEGER, INTENT(IN) :: ncol, nlev, ngpt, nbnd
    LOGICAL, INTENT(IN) :: is_sw, is_allsky, top
    TYPE(ty_optical_props) :: op
    TYPE(ty_fluxes_broadband_icon) :: fl
    REAL(wp), TARGET :: flux_up(ncol,nlev), flux_dn(ncol,nlev), t(ncol,15)
    REAL(wp) :: gpt_flux_up(ncol,nlev,ngpt), gpt_flux_dn(ncol,nlev,ngpt), gpt_flux_dn_dir(ncol,nlev,ngpt)
    REAL(wp) :: b(2,nbnd)
    CHARACTER(len=128) :: msg
    ALLOCATE(op%band_lims_wvn(2,nbnd), op%band2gpt(2,nbnd))
    CALL fetch('band_lims_wvn', op%band_lims_wvn)
    CALL fetch('band2gpt', b)
    op%band2gpt = NINT(b)
    CALL fetch('flux_up', flux_up)
    CALL fetch('flux_dn', flux_dn)
    CALL fetch('gpt_flux_up', gpt_flux_up)
    CALL fetch('gpt_flux_dn', gpt_flux_dn)
    CALL fetch('gpt_flux_dn_dir', gpt_flux_dn_dir)
    CALL set_fractions(fl, op)
    fl%is_sw = is_sw
    fl%is_allsky = is_allsky
    t = sentinel
    fl%flux_up => flux_up
    fl%flux_dn => flux_dn
    fl%flux_dn_toa => t(:,1)
    fl%flux_up_toa => t(:,2)
    fl%flux_nt_toa => t(:,3)
    fl%flux_dn_sfc => t(:,4)
    fl%flux_up_sfc => t(:,5)
    fl%flux_nt_sfc => t(:,6)
    fl%vis_dn_dir_sfc => t(:,7)
    fl%par_dn_dir_sfc => t(:,8)
    fl%nir_dn_dir_sfc => t(:,9)
    fl%vis_dn_dff_sfc => t(:,10)
    fl%par_dn_dff_sfc => t(:,11)
    fl%nir_dn_dff_sfc => t(:,12)
    fl%vis_up_sfc => t(:,13)
    fl%par_up_sfc => t(:,14)
    fl%nir_up_sfc => t(:,15)
    IF (is_sw) THEN
      msg = fl%reduce(gpt_flux_up, gpt_flux_dn, op, top, gpt_flux_dn_dir)
    ELSE
      msg = fl%reduce(gpt_flux_up, gpt_flux_dn, op, top)
    END IF
    IF (msg /= '') ERROR STOP 'reduce_icon returned an error'
    CALL keep('out_flux_dn_toa', t(:,1))
    CALL keep('out_flux_up_toa', t(:,2))
    CALL keep('out_flux_nt_toa', t(:,3))
    CALL keep('out_flux_dn_sfc', t(:,4))
    CALL keep('out_flux_up_sfc', t(:,5))
    CALL keep('out_flux_nt_sfc', t(:,6))
    CALL keep('out_vis_dn_dir_sfc', t(:,7))
    CALL keep('out_par_dn_dir_sfc', t(:,8))
    CALL keep('out_nir_dn_dir_sfc', t(:,9))
    CALL keep('out_vis_dn_dff_sfc', t(:,10))
    CALL keep('out_par_dn_dff_sfc', t(:,11))
    CALL keep('out_nir_dn_dff_sfc', t(:,12))
    CALL keep('out_vis_up_sfc', t(:,13))
    CALL keep('out_par_up_sfc', t(:,14))
    CALL keep('out_nir_up_sfc', t(:,15))
    CALL keep('out_are_desired', [MERGE(1._wp, 0._wp, fl%are_desired())])
  END SUBROUTINE run_reduce

  SUBROUTINE run_reorder(n1, n2, n3, vertical)
    INTEGER, INTENT(IN) :: n1, n2, n3
    LOGICAL, INTENT(IN) :: vertical
    REAL(wp) :: field(n1,n2,n3)
    CALL fetch('field', field)
    IF (vertical) THEN
      CALL reorient_3d_wrt2(field)
    ELSE
      CALL rearrange_bands2rrtmgp(nproma=n1, klev=n2, nbnd=n3, field=field)
    END IF
    CALL keep('out_field', field)
  END SUBROUTINE run_reorder

  ! The whole public driver (mo_rte_rrtmgp_radiation.f90:42-310), every argument by ICON's keyword.
  SUBROUTINE run_radiation(jcs, jce, nproma, klev, ntrac)
    INTEGER, INTENT(IN) :: jcs, jce, nproma, klev, ntrac
    LOGICAL :: loland(nproma), loglac(nproma)
    TYPE(datetime) :: this_datetime
    REAL(wp) :: mask(nproma), xq_trc(nproma,klev,ntrac), reff_ice(nproma,klev)
    REAL(wp) :: pcos_mu0(nproma), alb_vis_dir(nproma), alb_nir_dir(nproma), alb_vis_dif(nproma), &
      alb_nir_dif(nproma), emissivity(nproma), tk_sfc(nproma), lts(nproma), cinhoml(nproma)
    REAL(wp) :: zf(nproma,klev), dz(nproma,klev), pp_fl(nproma,klev), tk_fl(nproma,klev), xm_air(nproma,klev), &
      cdnc(nproma,klev)
    REAL(wp) :: zh(nproma,klev+1), pp_hl(nproma,klev+1)
    REAL(wp) :: lw_up_toa(nproma), lw_nt_toa(nproma), lw_dn_sfc(nproma), lw_up_sfc(nproma), lw_nt_sfc(nproma), &
      lw_up_toa_clr(nproma), lw_nt_toa_clr(nproma), lw_dn_sfc_clr(nproma), lw_nt_sfc_clr(nproma), &
      sw_dn_toa(nproma), sw_up_toa(nproma), sw_nt_toa(nproma), sw_dn_sfc(nproma), sw_up_sfc(nproma), &
      sw_nt_sfc(nproma), sw_up_toa_clr(nproma), sw_nt_toa_clr(nproma), sw_dn_sfc_clr(nproma), &
      sw_up_sfc_clr(nproma), sw_nt_sfc_clr(nproma), vis_dn_dir_sfc(nproma), par_dn_dir_sfc(nproma), &
      nir_dn_dir_sfc(nproma), vis_dn_dff_sfc(nproma), par_dn_dff_sfc(nproma), nir_dn_dff_sfc(nproma), &
      vis_up_sfc(nproma), par_up_sfc(nproma), nir_up_sfc(nproma)
    REAL(wp) :: lw_dnw_clr(nproma,klev+1), lw_upw_clr(nproma,klev+1), sw_dnw_clr(nproma,klev+1), &
      sw_upw_clr(nproma,klev+1), lw_dnw(nproma,klev+1), lw_upw(nproma,klev+1), sw_dnw(nproma,klev+1), &
      sw_upw(nproma,klev+1)
    REAL(wp) :: q_rlw(nproma,klev), q_rsw(nproma,klev), q_rad(nproma,klev), xv_ozn(nproma,klev), &
      aer_aod_533(nproma,klev), aer_ssa_533(nproma,klev), aer_asy_533(nproma,klev), &
      aer_aod_2325(nproma,klev), aer_ssa_2325(nproma,klev), aer_asy_2325(nproma,klev), &
      aer_aod_9731(nproma,klev)
    CALL fetch('loland', mask)
    loland = mask > 0.5_wp
    CALL fetch('loglac', mask)
    loglac = mask > 0.5_wp
    CALL fetch('pcos_mu0', pcos_mu0)
    CALL fetch('alb_vis_dir', alb_vis_dir)
    CALL fetch('alb_nir_dir', alb_nir_dir)
    CALL fetch('alb_vis_dif', alb_vis_dif)
    CALL fetch('alb_nir_dif', alb_nir_dif)
    CALL fetch('emissivity', emissivity)
    CALL fetch('tk_sfc', tk_sfc)
    CALL fetch('zf', zf)
    CALL fetch('dz', dz)
    CALL fetch('pp_fl', pp_fl)
    CALL fetch('tk_fl', tk_fl)
    CALL fetch('xm_air', xm_air)
    CALL fetch('cdnc', cdnc)
    CALL fetch('zh', zh)
    CALL fetch('pp_hl', pp_hl)
    CALL fetch('lts', lts)
    CALL fetch('cinhoml', cinhoml)
    CALL fetch('xq_trc', xq_trc)
    CALL fetch('reff_ice', reff_ice)
    CALL fetch('ssi_radt', ssi_radt(:,1))
    lw_up_toa = sentinel
    lw_nt_toa = sentinel
    lw_dn_sfc = sentinel
    lw_up_sfc = sentinel
    lw_nt_sfc = sentinel
    lw_up_toa_clr = sentinel
    lw_nt_toa_clr = sentinel
    lw_dn_sfc_clr = sentinel
    lw_nt_sfc_clr = sentinel
    sw_dn_toa = sentinel
    sw_up_toa = sentinel
    sw_nt_toa = sentinel
    sw_dn_sfc = sentinel
    sw_up_sfc = sentinel
    sw_nt_sfc = sentinel
    sw_up_toa_clr = sentinel
    sw_nt_toa_clr = sentinel
    sw_dn_sfc_clr = sentinel
    sw_up_sfc_clr = sentinel
    sw_nt_sfc_clr = sentinel
    vis_dn_dir_sfc = sentinel
    par_dn_dir_sfc = sentinel
    nir_dn_dir_sfc = sentinel
    vis_dn_dff_sfc = sentinel
    par_dn_dff_sfc = sentinel
    nir_dn_dff_sfc = sentinel
    vis_up_sfc = sentinel
    par_up_sfc = sentinel
    nir_up_sfc = sentinel
    lw_dnw_clr = sentinel
    lw_upw_clr = sentinel
    sw_dnw_clr = sentinel
    sw_upw_clr = sentinel
    lw_dnw = sentinel
    lw_upw = sentinel
    sw_dnw = sentinel
    sw_upw = sentinel
    q_rlw = sentinel
    q_rsw = sentinel
    q_rad = sentinel
    xv_ozn = sentinel
    aer_aod_533 = sentinel
    aer_ssa_533 = sentinel
    aer_asy_533 = sentinel
    aer_aod_2325 = sentinel
    aer_ssa_2325 = sentinel
    aer_asy_2325 = sentinel
    aer_aod_9731 = sentinel
    CALL ozone_container(nproma)
    CALL rte_rrtmgp_radiation( &
      jg=1, jb=1, jcs=jcs, jce=jce, nproma=nproma, klev=klev, ntracer=ntrac, loland=loland, loglac=loglac, &
      this_datetime=this_datetime, pcos_mu0=pcos_mu0, alb_vis_dir=alb_vis_dir, alb_nir_dir=alb_nir_dir, &
      alb_vis_dif=alb_vis_dif, alb_nir_dif=alb_nir_dif, emissivity=emissivity, tk_sfc=tk_sfc, zf=zf, &
      dz=dz, pp_fl=pp_fl, tk_fl=tk_fl, xm_air=xm_air, cdnc=cdnc, zh=zh, pp_hl=pp_hl, lts=lts, &
      cinhoml=cinhoml, xq_trc=xq_trc, reff_ice=reff_ice, lw_up_toa=lw_up_toa, lw_nt_toa=lw_nt_toa, &
      lw_dn_sfc=lw_dn_sfc, lw_up_sfc=lw_up_sfc, lw_nt_sfc=lw_nt_sfc, lw_up_toa_clr=lw_up_toa_clr, &
      lw_nt_toa_clr=lw_nt_toa_clr, lw_dn_sfc_clr=lw_dn_sfc_clr, lw_nt_sfc_clr=lw_nt_sfc_clr, &
      sw_dn_toa=sw_dn_toa, sw_up_toa=sw_up_toa, sw_nt_toa=sw_nt_toa, sw_dn_sfc=sw_dn_sfc, &
      sw_up_sfc=sw_up_sfc, sw_nt_sfc=sw_nt_sfc, sw_up_toa_clr=sw_up_toa_clr, sw_nt_toa_clr=sw_nt_toa_clr, &
      sw_dn_sfc_clr=sw_dn_sfc_clr, sw_up_sfc_clr=sw_up_sfc_clr, sw_nt_sfc_clr=sw_nt_sfc_clr, &
      vis_dn_dir_sfc=vis_dn_dir_sfc, par_dn_dir_sfc=par_dn_dir_sfc, nir_dn_dir_sfc=nir_dn_dir_sfc, &
      vis_dn_dff_sfc=vis_dn_dff_sfc, par_dn_dff_sfc=par_dn_dff_sfc, nir_dn_dff_sfc=nir_dn_dff_sfc, &
      vis_up_sfc=vis_up_sfc, par_up_sfc=par_up_sfc, nir_up_sfc=nir_up_sfc, lw_dnw_clr=lw_dnw_clr, &
      lw_upw_clr=lw_upw_clr, sw_dnw_clr=sw_dnw_clr, sw_upw_clr=sw_upw_clr, lw_dnw=lw_dnw, lw_upw=lw_upw, &
      sw_dnw=sw_dnw, sw_upw=sw_upw, q_rlw=q_rlw, q_rsw=q_rsw, q_rad=q_rad, xv_ozn=xv_ozn, &
      aer_aod_533=aer_aod_533, aer_ssa_533=aer_ssa_533, aer_asy_533=aer_asy_533, &
      aer_aod_2325=aer_aod_2325, aer_ssa_2325=aer_ssa_2325, aer_asy_2325=aer_asy_2325, &
      aer_aod_9731=aer_aod_9731)
    CALL keep('out_lts', lts)
    CALL keep('out_cinhoml', cinhoml)
    CALL keep('out_reff_ice', reff_ice)
    CALL keep('out_lw_up_toa', lw_up_toa)
    CALL keep('out_lw_nt_toa', lw_nt_toa)
    CALL keep('out_lw_dn_sfc', lw_dn_sfc)
    CALL keep('out_lw_up_sfc', lw_up_sfc)
    CALL keep('out_lw_nt_sfc', lw_nt_sfc)
    CALL keep('out_lw_up_toa_clr', lw_up_toa_clr)
    CALL keep('out_lw_nt_toa_clr', lw_nt_toa_clr)
    CALL keep('out_lw_dn_sfc_clr', lw_dn_sfc_clr)
    CALL keep('out_lw_nt_sfc_clr', lw_nt_sfc_clr)
    CALL keep('out_sw_dn_toa', sw_dn_toa)
    CALL keep('out_sw_up_toa', sw_up_toa)
    CALL keep('out_sw_nt_toa', sw_nt_toa)
    CALL keep('out_sw_dn_sfc', sw_dn_sfc)
    CALL keep('out_sw_up_sfc', sw_up_sfc)
    CALL keep('out_sw_nt_sfc', sw_nt_sfc)
    CALL keep('out_sw_up_toa_clr', sw_up_toa_clr)
    CALL keep('out_sw_nt_toa_clr', sw_nt_toa_clr)
    CALL keep('out_sw_dn_sfc_clr', sw_dn_sfc_clr)
    CALL keep('out_sw_up_sfc_clr', sw_up_sfc_clr)
    CALL keep('out_sw_nt_sfc_clr', sw_nt_sfc_clr)
    CALL keep('out_vis_dn_dir_sfc', vis_dn_dir_sfc)
    CALL keep('out_par_dn_dir_sfc', par_dn_dir_sfc)
    CALL keep('out_nir_dn_dir_sfc', nir_dn_dir_sfc)
    CALL keep('out_vis_dn_dff_sfc', vis_dn_dff_sfc)
    CALL keep('out_par_dn_dff_sfc', par_dn_dff_sfc)
    CALL keep('out_nir_dn_dff_sfc', nir_dn_dff_sfc)
    CALL keep('out_vis_up_sfc', vis_up_sfc)
    CALL keep('out_par_up_sfc', par_up_sfc)
    CALL keep('out_nir_up_sfc', nir_up_sfc)
    CALL keep('out_lw_dnw_clr', lw_dnw_clr)
    CALL keep('out_lw_upw_clr', lw_upw_clr)
    CALL keep('out_sw_dnw_clr', sw_dnw_clr)
    CALL keep('out_sw_upw_clr', sw_upw_clr)
    CALL keep('out_lw_dnw', lw_dnw)
    CALL keep('out_lw_upw', lw_upw)
    CALL keep('out_sw_dnw', sw_dnw)
    CALL keep('out_sw_upw', sw_upw)
    CALL keep('out_q_rlw', q_rlw)
    CALL keep('out_q_rsw', q_rsw)
    CALL keep('out_q_rad', q_rad)
    CALL keep('out_xv_ozn', xv_ozn)
    CALL keep('out_aer_aod_533', aer_aod_533)
    CALL keep('out_aer_ssa_533', aer_ssa_533)
    CALL keep('out_aer_asy_533', aer_asy_533)
    CALL keep('out_aer_aod_2325', aer_aod_2325)
    CALL keep('out_aer_ssa_2325', aer_ssa_2325)
    CALL keep('out_aer_asy_2325', aer_asy_2325)
    CALL keep('out_aer_aod_9731', aer_aod_9731)
  END SUBROUTINE run_radiation
END MODULE oracle_wrapper

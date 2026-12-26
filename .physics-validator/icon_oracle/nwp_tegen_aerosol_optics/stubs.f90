! Stand-ins for the ICON modules the extracted routines USE and that cannot be built here (vote Q1).
! They hold VARIABLES only, set by oracle_wrapper.f90; no arithmetic.  Names and types are ICON
! 2026.10's: mo_parallel_config (nproma), mo_atm_phy_nwp_config.f90:228-230 (i2daero_*),
! mo_nwp_tuning_config.f90 (tune_dust_abs).
MODULE mo_parallel_config
  IMPLICIT NONE
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_atm_phy_nwp_config
  IMPLICIT NONE
  INTEGER :: i2daero_dust = 0, i2daero_seas = 0, i2daero_anthro = 0
END MODULE mo_atm_phy_nwp_config

MODULE mo_nwp_tuning_config
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp) :: tune_dust_abs = 0._wp
END MODULE mo_nwp_tuning_config

! The components of ecRad's configuration that init_aerosol_props_tegen_ecrad and
! get_nbands_*_aerosol read (mo_aerosol_util.f90:193-382).  ecRad itself is neither compiled nor
! called: calc_mapping_from_wavenumber_bands hands back the matrix the fixture supplies
! (wavenumber interval, ecRad band or g-point) and records its arguments.
MODULE mo_ecrad
  USE mo_kind, ONLY: rp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_ecrad_conf
  TYPE t_spectral_def
    INTEGER :: ng = 0, nband = 0, ncall = 0, use_bands_seen = -1
    REAL(rp), ALLOCATABLE :: mapping_given(:,:), wavenumber1_seen(:), wavenumber2_seen(:)
  CONTAINS
    PROCEDURE :: calc_mapping_from_wavenumber_bands
  END TYPE t_spectral_def
  TYPE t_gas_optics
    TYPE(t_spectral_def) :: spectral_def
  END TYPE t_gas_optics
  TYPE t_ecrad_conf
    LOGICAL :: do_lw = .FALSE., do_sw = .FALSE.
    LOGICAL :: do_cloud_aerosol_per_lw_g_point = .FALSE., do_cloud_aerosol_per_sw_g_point = .FALSE.
    INTEGER :: n_bands_lw = 0, n_bands_sw = 0
    TYPE(t_gas_optics) :: gas_optics_lw, gas_optics_sw
  END TYPE t_ecrad_conf
CONTAINS
  SUBROUTINE calc_mapping_from_wavenumber_bands(this, wavenumber1, wavenumber2, mapping, use_bands)
    CLASS(t_spectral_def), INTENT(INOUT) :: this
    REAL(rp), INTENT(IN) :: wavenumber1(:), wavenumber2(:)
    REAL(rp), ALLOCATABLE, INTENT(INOUT) :: mapping(:,:)
    LOGICAL, INTENT(IN) :: use_bands
    this%ncall = this%ncall + 1
    this%use_bands_seen = MERGE(1, 0, use_bands)
    this%wavenumber1_seen = wavenumber1
    this%wavenumber2_seen = wavenumber2
    mapping = this%mapping_given
  END SUBROUTINE calc_mapping_from_wavenumber_bands
END MODULE mo_ecrad

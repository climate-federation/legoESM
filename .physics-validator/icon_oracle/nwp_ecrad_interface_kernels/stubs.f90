! Stand-ins for the modules mo_nwp_ecrad_utilities.f90 and mo_nwp_ecrad_prep_aerosol.f90 USE and
! this harness does not build (RULES.md O3-O5, votes B1-B3).  They carry STORAGE and CALL COUNTERS
! only, no arithmetic.  ecRad itself is never compiled or called (coordinator note): the derived
! types below only have the components ICON's interface code reads or writes, with ecRad's
! component names so the ICON sources compile unchanged.
!
! Compiled with -cpp -I<extract dir>: ICON's own declarations of mo_ecrad.f90 are #included
! byte for byte (extract.py: mo_ecrad_decl.inc, mo_ecrad_proc.inc).

! finish() records instead of aborting (vote B2); message() counts.
MODULE mo_exception
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: finish, message, n_finish, n_message
  INTEGER :: n_finish = 0, n_message = 0
CONTAINS
  SUBROUTINE finish(name, text, exit_no)
    CHARACTER(LEN=*), INTENT(IN) :: name
    CHARACTER(LEN=*), INTENT(IN), OPTIONAL :: text
    INTEGER, INTENT(IN), OPTIONAL :: exit_no
    n_finish = n_finish + 1
  END SUBROUTINE finish
  SUBROUTINE message(name, text)
    CHARACTER(LEN=*), INTENT(IN) :: name, text
    n_message = n_message + 1
  END SUBROUTINE message
END MODULE mo_exception

! fortran-support f15d8eb5 mo_fortran_tools.F90:2926-2951 without _OPENACC: the assertion is
! empty and set_acc_host_or_device returns .FALSE.
MODULE mo_fortran_tools
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: set_acc_host_or_device, assert_acc_device_only, assert_acc_host_only
CONTAINS
  SUBROUTINE assert_acc_device_only(routine_name, lacc)
    CHARACTER(LEN=*), INTENT(IN) :: routine_name
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
  END SUBROUTINE assert_acc_device_only
  SUBROUTINE assert_acc_host_only(routine_name, lacc)
    CHARACTER(LEN=*), INTENT(IN) :: routine_name
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
  END SUBROUTINE assert_acc_host_only
  PURE SUBROUTINE set_acc_host_or_device(lzacc, lacc)
    LOGICAL, INTENT(OUT) :: lzacc
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
    lzacc = .FALSE.
  END SUBROUTINE set_acc_host_or_device
END MODULE mo_fortran_tools

MODULE fortran_support
  USE mo_kind, ONLY: wp
  USE mo_fortran_tools, ONLY: assert_acc_host_only, assert_acc_device_only
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: assert_acc_host_only, assert_acc_device_only, t_ptr_2d_wp
  TYPE t_ptr_2d_wp
    REAL(wp), POINTER :: p(:,:) => NULL()
  END TYPE t_ptr_2d_wp
END MODULE fortran_support

! libmtime: only the three integers create_rdm_seed_in_time reads.
MODULE mtime
  USE ISO_C_BINDING, ONLY: c_int, c_int64_t
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: datetime
  TYPE :: date
    INTEGER(c_int64_t) :: year = 0
    INTEGER(c_int) :: month = 0, day = 0
  END TYPE date
  TYPE :: time
    INTEGER(c_int) :: hour = 0, minute = 0, second = 0, ms = 0
  END TYPE time
  TYPE :: datetime
    TYPE(date) :: date
    TYPE(time) :: time
  END TYPE datetime
END MODULE mtime

MODULE mo_atm_phy_nwp_config
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PUBLIC
  TYPE t_atm_phy_nwp_config
    LOGICAL :: l_3d_rad_fluxes = .FALSE.
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config), TARGET :: atm_phy_nwp_config(max_dom)
END MODULE mo_atm_phy_nwp_config

! mo_bc_greenhouse_gases.f90:54-55 (values read from bc_greenhouse_gases.nc in ICON; plain inputs here).
MODULE mo_bc_greenhouse_gases
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
  REAL(wp) :: ghg_co2mmr = 0._wp, ghg_ch4mmr = 0._wp, ghg_n2ommr = 0._wp
  REAL(wp) :: ghg_cfcmmr(2) = 0._wp
END MODULE mo_bc_greenhouse_gases

MODULE mo_parallel_config
  IMPLICIT NONE
  PUBLIC
  INTEGER :: nproma = 0, nproma_sub = -1
END MODULE mo_parallel_config

MODULE mo_grid_config
  IMPLICIT NONE
  PUBLIC
  LOGICAL :: l_scm_mode = .FALSE.
END MODULE mo_grid_config

MODULE mo_scm_nml
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
  REAL(wp) :: lon_scm = 0._wp, lat_scm = 0._wp   ! mo_scm_nml.f90:64-65
END MODULE mo_scm_nml

! ICON's mo_ecrad re-exports ecRad's types.  Here: stand-in types (storage), recording
! procedures, and ICON's own declarations #included from mo_ecrad.f90.
MODULE mo_ecrad
  USE mo_kind, ONLY: wp, rp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: ecrad_set_gas_units, ecrad_conf
  PUBLIC :: t_ecrad_conf, t_ecrad_single_level_type, t_ecrad_thermodynamics_type
  PUBLIC :: t_ecrad_gas_type, t_ecrad_flux_type, t_ecrad_cloud_type, t_ecrad_aerosol_type
  PUBLIC :: t_opt_ptrs
  PUBLIC :: IMassMixingRatio, IVolumeMixingRatio, NMaxGases
  PUBLIC :: ecRad_IH2O, ecRad_ICO2, ecRad_IO3, ecRad_IN2O, ecRad_ICO, ecRad_ICH4
  PUBLIC :: ecRad_IO2, ecRad_ICFC11, ecRad_ICFC12, ecRad_IHCFC22, ecRad_ICCl4
  PUBLIC :: nweight_nir_ecrad, iband_nir_ecrad, weight_nir_ecrad
  PUBLIC :: nweight_vis_ecrad, iband_vis_ecrad, weight_vis_ecrad
  PUBLIC :: nweight_par_ecrad, iband_par_ecrad, weight_par_ecrad
  PUBLIC :: ecrad_hyd_list
  PUBLIC :: ecrad_iqc, ecrad_iqi, ecrad_iqr, ecrad_iqs, ecrad_iqg
  PUBLIC :: n_set_gas_units

  ! Harness codes (NOT ecRad's enumerator values; ICON passes them through opaquely).
  ! Unit code 0 = "this gas was never put".
  INTEGER, PARAMETER :: IMassMixingRatio = 1, IVolumeMixingRatio = 2
  INTEGER, PARAMETER :: NMaxGases = 11
  INTEGER, PARAMETER :: ecRad_IH2O = 1, ecRad_ICO2 = 2, ecRad_IO3 = 3, ecRad_IN2O = 4, ecRad_ICO = 5, &
    & ecRad_ICH4 = 6, ecRad_IO2 = 7, ecRad_ICFC11 = 8, ecRad_ICFC12 = 9, ecRad_IHCFC22 = 10, ecRad_ICCl4 = 11
  INTEGER :: n_set_gas_units = 0

  ! Only what the ICON interface and the stand-in mo_aerosol_util read.  n_bands_lw / n_bands_sw
  ! stand for the count get_nbands_*_aerosol returns (bands or g-points).
  TYPE t_ecrad_conf
    LOGICAL :: do_lw = .TRUE., do_sw = .TRUE.
    INTEGER :: n_bands_lw = 0, n_bands_sw = 0
    REAL(rp) :: cloud_fraction_threshold = 0._rp
  END TYPE t_ecrad_conf

  TYPE t_ecrad_single_level_type
    REAL(rp), ALLOCATABLE :: cos_sza(:), skin_temperature(:)
    REAL(rp), ALLOCATABLE :: sw_albedo(:,:), sw_albedo_direct(:,:), lw_emissivity(:,:)
    INTEGER, ALLOCATABLE :: iseed(:)
  END TYPE t_ecrad_single_level_type

  TYPE t_ecrad_thermodynamics_type
    REAL(rp), ALLOCATABLE :: pressure_hl(:,:), temperature_hl(:,:), pressure_fl(:,:), temperature_fl(:,:)
    INTEGER :: n_calc_saturation = 0
  CONTAINS
    PROCEDURE :: calc_saturation_wrt_liquid => thermo_calc_saturation
    PROCEDURE :: out_of_physical_bounds => thermo_oob
  END TYPE t_ecrad_thermodynamics_type

  TYPE t_ecrad_gas_type
    INTEGER :: iunits(NMaxGases) = 0
    INTEGER :: n_put(NMaxGases) = 0
    LOGICAL :: is_well_mixed(NMaxGases) = .FALSE.
    REAL(rp), ALLOCATABLE :: mixing_ratio(:,:,:)        ! (ncol, nlev, NMaxGases)
  CONTAINS
    PROCEDURE :: put => gas_put
    PROCEDURE :: put_well_mixed => gas_put_well_mixed
  END TYPE t_ecrad_gas_type

  TYPE t_ecrad_flux_type
    REAL(rp), ALLOCATABLE :: sw_dn(:,:), sw_up(:,:), lw_dn(:,:), lw_up(:,:)
    REAL(rp), ALLOCATABLE :: sw_dn_clear(:,:), sw_up_clear(:,:), lw_dn_clear(:,:), lw_up_clear(:,:)
    REAL(rp), ALLOCATABLE :: sw_dn_direct(:,:)
    REAL(rp), ALLOCATABLE :: sw_dn_surf_band(:,:), sw_dn_direct_surf_band(:,:)   ! (nband, ncol)
  CONTAINS
    PROCEDURE :: out_of_physical_bounds => flux_oob
  END TYPE t_ecrad_flux_type

  ! As in ecRad, q_liq / q_ice / re_liq / re_ice alias the first two hydrometeor types.
  TYPE t_ecrad_cloud_type
    REAL(rp), POINTER :: mixing_ratio(:,:,:) => NULL(), effective_radius(:,:,:) => NULL()
    REAL(rp), POINTER :: q_liq(:,:) => NULL(), q_ice(:,:) => NULL()
    REAL(rp), POINTER :: re_liq(:,:) => NULL(), re_ice(:,:) => NULL()
    REAL(rp), ALLOCATABLE :: fraction(:,:), fractional_std(:,:)
    REAL(rp), ALLOCATABLE :: decorrelation_length(:)   ! what ICON handed to set_overlap_param
    INTEGER :: n_set_overlap_param = 0
  CONTAINS
    PROCEDURE :: set_overlap_param => cloud_set_overlap_param
    PROCEDURE :: out_of_physical_bounds => cloud_oob
  END TYPE t_ecrad_cloud_type

  TYPE t_ecrad_aerosol_type
    REAL(rp), ALLOCATABLE :: od_lw(:,:,:), ssa_lw(:,:,:), g_lw(:,:,:)   ! (band, lev, col)
    REAL(rp), ALLOCATABLE :: od_sw(:,:,:), ssa_sw(:,:,:), g_sw(:,:,:)
    REAL(rp), ALLOCATABLE :: mixing_ratio(:,:,:)
  END TYPE t_ecrad_aerosol_type

#include "mo_ecrad_decl.inc"

CONTAINS

#include "mo_ecrad_proc.inc"

  SUBROUTINE ecrad_set_gas_units(config, gas)
    TYPE(t_ecrad_conf), INTENT(IN) :: config
    TYPE(t_ecrad_gas_type), INTENT(INOUT) :: gas
    n_set_gas_units = n_set_gas_units + 1
  END SUBROUTINE ecrad_set_gas_units

  SUBROUTINE thermo_calc_saturation(this, istartcol, iendcol)
    CLASS(t_ecrad_thermodynamics_type), INTENT(INOUT) :: this
    INTEGER, OPTIONAL, INTENT(IN) :: istartcol, iendcol
    this%n_calc_saturation = this%n_calc_saturation + 1
  END SUBROUTINE thermo_calc_saturation

  ! Vote B3: the stand-in check never triggers.
  LOGICAL FUNCTION thermo_oob(this, istartcol, iendcol, do_fix)
    CLASS(t_ecrad_thermodynamics_type), INTENT(INOUT) :: this
    INTEGER, OPTIONAL, INTENT(IN) :: istartcol, iendcol
    LOGICAL, OPTIONAL, INTENT(IN) :: do_fix
    thermo_oob = .FALSE.
  END FUNCTION thermo_oob

  LOGICAL FUNCTION flux_oob(this, istartcol, iendcol)
    CLASS(t_ecrad_flux_type), INTENT(INOUT) :: this
    INTEGER, OPTIONAL, INTENT(IN) :: istartcol, iendcol
    flux_oob = .FALSE.
  END FUNCTION flux_oob

  LOGICAL FUNCTION cloud_oob(this, istartcol, iendcol, do_fix)
    CLASS(t_ecrad_cloud_type), INTENT(INOUT) :: this
    INTEGER, OPTIONAL, INTENT(IN) :: istartcol, iendcol
    LOGICAL, OPTIONAL, INTENT(IN) :: do_fix
    cloud_oob = .FALSE.
  END FUNCTION cloud_oob

  SUBROUTINE cloud_set_overlap_param(this, thermodynamics, decorrelation_length, istartcol, iendcol)
    CLASS(t_ecrad_cloud_type), INTENT(INOUT) :: this
    TYPE(t_ecrad_thermodynamics_type), INTENT(IN) :: thermodynamics
    REAL(rp), INTENT(IN) :: decorrelation_length(:)
    INTEGER, OPTIONAL, INTENT(IN) :: istartcol, iendcol
    INTEGER :: i1
    i1 = 1
    IF (PRESENT(istartcol)) i1 = istartcol
    this%decorrelation_length(i1:i1 + SIZE(decorrelation_length) - 1) = decorrelation_length
    this%n_set_overlap_param = this%n_set_overlap_param + 1
  END SUBROUTINE cloud_set_overlap_param

  SUBROUTINE gas_put(this, igas, iunits, mixing_ratio, scale_factor, istartcol)
    CLASS(t_ecrad_gas_type), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: igas, iunits
    REAL(rp), INTENT(IN) :: mixing_ratio(:,:)
    REAL(rp), OPTIONAL, INTENT(IN) :: scale_factor
    INTEGER, OPTIONAL, INTENT(IN) :: istartcol
    INTEGER :: i1
    i1 = 1
    IF (PRESENT(istartcol)) i1 = istartcol
    this%mixing_ratio(i1:i1 + SIZE(mixing_ratio, 1) - 1, :, igas) = mixing_ratio
    this%iunits(igas) = iunits
    this%is_well_mixed(igas) = .FALSE.
    this%n_put(igas) = this%n_put(igas) + 1
  END SUBROUTINE gas_put

  SUBROUTINE gas_put_well_mixed(this, igas, iunits, mixing_ratio, scale_factor, istartcol, iendcol)
    CLASS(t_ecrad_gas_type), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: igas, iunits
    REAL(rp), INTENT(IN) :: mixing_ratio
    REAL(rp), OPTIONAL, INTENT(IN) :: scale_factor
    INTEGER, OPTIONAL, INTENT(IN) :: istartcol, iendcol
    INTEGER :: i1, i2
    i1 = 1
    i2 = SIZE(this%mixing_ratio, 1)
    IF (PRESENT(istartcol)) i1 = istartcol
    IF (PRESENT(iendcol)) i2 = iendcol
    this%mixing_ratio(i1:i2, :, igas) = mixing_ratio
    this%iunits(igas) = iunits
    this%is_well_mixed(igas) = .TRUE.
    this%n_put(igas) = this%n_put(igas) + 1
  END SUBROUTINE gas_put_well_mixed

END MODULE mo_ecrad

! mo_aerosol_util.f90:72-88 (type and variable) and :350-382 (band counts: the ecRad count if the
! spectral region is computed, else 0).  The tables themselves are inputs of the oracle entry.
MODULE mo_aerosol_util
  USE mo_kind, ONLY: wp
  USE mo_ecrad, ONLY: t_ecrad_conf
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_tegen_scal_factors, tegen_scal_factors, get_nbands_lw_aerosol, get_nbands_sw_aerosol
  TYPE t_tegen_scal_factors
    INTEGER :: n_bands = 0
    REAL(wp), ALLOCATABLE :: absorption(:,:), scattering(:,:), asymmetry(:,:)   ! (n_bands, 5 species)
  END TYPE t_tegen_scal_factors
  TYPE(t_tegen_scal_factors), TARGET :: tegen_scal_factors
CONTAINS
  FUNCTION get_nbands_lw_aerosol(ecrad_conf) RESULT(n_bands_lw)
    TYPE(t_ecrad_conf), INTENT(IN) :: ecrad_conf
    INTEGER :: n_bands_lw
    n_bands_lw = 0
    IF (ecrad_conf%do_lw) n_bands_lw = ecrad_conf%n_bands_lw
  END FUNCTION get_nbands_lw_aerosol
  FUNCTION get_nbands_sw_aerosol(ecrad_conf) RESULT(n_bands_sw)
    TYPE(t_ecrad_conf), INTENT(IN) :: ecrad_conf
    INTEGER :: n_bands_sw
    n_bands_sw = 0
    IF (ecrad_conf%do_sw) n_bands_sw = ecrad_conf%n_bands_sw
  END FUNCTION get_nbands_sw_aerosol
END MODULE mo_aerosol_util

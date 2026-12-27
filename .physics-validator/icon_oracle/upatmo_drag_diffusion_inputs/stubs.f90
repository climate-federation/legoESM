! Stand-ins for the ICON framework objects the extracted lines refer to (RULES.md, "The oracle").
! STORAGE ONLY, no arithmetic.  Component names, kinds and ranks are ICON 2026.10's (mo_upatmo_types.f90:40-150,
! mo_upatmo_phy_config.f90:60-240, mo_nonhydro_types.f90:33-82, :440, mo_nwp_phy_types.f90:611-612), so the lines compile
! unchanged.  One block (jb = 1).  Arrays are (column, level, block[, gas or tracer]).
MODULE upatmo_stubs
  USE mo_kind, ONLY: wp
  USE mo_upatmo_impl_const, ONLY: iUpatmoGasId, iUpatmoPrcId
  IMPLICIT NONE
  PUBLIC

  INTEGER, PARAMETER :: iqv = 1, iqc = 2, iqi = 3      ! mo_run_config: ICON's slots with cloud microphysics
  LOGICAL :: finish_called = .FALSE.                   ! mo_exception: the wrapper reports it instead of stopping

  TYPE t_upatmo_diag
    REAL(wp), POINTER, CONTIGUOUS :: gas(:,:,:,:) => NULL(), mdry(:,:,:) => NULL(), amd(:,:,:) => NULL(), &
      & cpair(:,:,:) => NULL(), grav(:,:,:) => NULL(), sclrlw(:,:,:) => NULL(), effrsw(:,:,:) => NULL()
  END TYPE t_upatmo_diag

  TYPE t_upatmo_tend
    REAL(wp), POINTER, CONTIGUOUS :: ddt_temp_srbc(:,:,:) => NULL(), ddt_temp_nlte(:,:,:) => NULL(), &
      & ddt_temp_euv(:,:,:) => NULL(), ddt_temp_vdfmol(:,:,:) => NULL(), ddt_temp_fric(:,:,:) => NULL(), &
      & ddt_temp_no(:,:,:) => NULL(), ddt_temp_chemheat(:,:,:) => NULL(), ddt_temp_joule(:,:,:) => NULL()
  END TYPE t_upatmo_tend

  TYPE t_upatmo
    TYPE(t_upatmo_diag) :: diag
    TYPE(t_upatmo_tend) :: tend
  END TYPE t_upatmo

  TYPE t_phy_gas
    CHARACTER(LEN=20) :: name = ' ', longname = ' '
    REAL(wp) :: vmr2mmr = -1._wp, mmr2vmr = -1._wp, mass2mol = -1._wp
    LOGICAL :: l_prc(iUpatmoPrcId%nitem) = .FALSE.
  END TYPE t_phy_gas

  TYPE t_upatmo_nwp_phy
    TYPE(t_phy_gas) :: gas(iUpatmoGasId%nitem)
    REAL(wp) :: thermdyn_cpl_fac = -1._wp
  END TYPE t_upatmo_nwp_phy

  TYPE t_upatmo_phy_config
    INTEGER :: nwp_thermdyn_cpl = 0
  END TYPE t_upatmo_phy_config

  TYPE t_nh_prog
    REAL(wp), POINTER, CONTIGUOUS :: exner(:,:,:) => NULL(), tracer(:,:,:,:) => NULL()
  END TYPE t_nh_prog

  TYPE t_nh_diag
    REAL(wp), POINTER, CONTIGUOUS :: temp(:,:,:) => NULL(), airmass_new(:,:,:) => NULL()
  END TYPE t_nh_diag

  TYPE t_nh_metrics
    REAL(wp), POINTER, CONTIGUOUS :: z_mc(:,:,:) => NULL(), deepatmo_gradh_mc(:) => NULL()
  END TYPE t_nh_metrics

  TYPE t_nwp_phy_tend
    REAL(wp), POINTER, CONTIGUOUS :: ddt_temp_radsw(:,:,:) => NULL(), ddt_temp_radlw(:,:,:) => NULL()
  END TYPE t_nwp_phy_tend

CONTAINS

  SUBROUTINE finish(name, text)
    CHARACTER(LEN=*), INTENT(IN) :: name, text
    finish_called = LEN(name) + LEN(text) > 0
  END SUBROUTINE finish

END MODULE upatmo_stubs

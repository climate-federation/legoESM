! Stand-ins for the ICON framework objects the extracted interface lines refer to (RULES.md O2).
! STORAGE ONLY, no arithmetic.  Component names and declared kinds are ICON 2026.10's
! (mo_nonhydro_types.f90:29-35, :53-64, :249-250; mo_nwp_phy_types.f90:90-145, :267-281, :610-634;
! mo_model_domain t_patch; mo_atm_phy_nwp_config; mo_nonhydrostatic_config; mo_parallel_config;
! mo_vertical_coord_table), so the extracted lines compile unchanged.  One block (jb = 1), one
! domain (jg = 1), nproma = number of columns.  Arrays are (column, level, block[, tracer]).
MODULE slowphys_stubs
  USE mo_kind, ONLY: wp, vp
  IMPLICIT NONE
  PUBLIC

  ! mo_run_config tracer indices of ICON's one-moment set (iqv..iqs = 1..5 with inwp_gscp = 1, 2)
  INTEGER, PARAMETER :: iqv = 1, iqc = 2, iqi = 3, iqr = 4, iqs = 5
  INTEGER :: nproma = 0                      ! mo_parallel_config
  INTEGER :: kstart_moist(1) = 1             ! mo_nonhydrostatic_config
  REAL(wp), ALLOCATABLE :: vct_a(:)          ! mo_vertical_coord_table: nominal half-level heights [m]

  TYPE t_atm_phy_nwp_config
    INTEGER :: inwp_turb = 1, inwp_gscp = 1
    LOGICAL :: ldetrain_conv_prec = .FALSE.
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config) :: atm_phy_nwp_config(1)

  TYPE t_patch
    INTEGER :: nlev = 0, nlevp1 = 0, nshift_total = 0
  END TYPE t_patch

  TYPE t_nh_prog
    REAL(wp), ALLOCATABLE :: w(:,:,:), rho(:,:,:), tracer(:,:,:,:)
  END TYPE t_nh_prog

  TYPE t_nh_diag
    REAL(wp), ALLOCATABLE :: u(:,:,:), v(:,:,:), temp(:,:,:), ddt_tracer_adv(:,:,:,:)
    REAL(vp), ALLOCATABLE :: ddt_temp_dyn(:,:,:)
  END TYPE t_nh_diag

  TYPE t_nwp_phy_tend
    REAL(wp), ALLOCATABLE :: ddt_temp_radsw(:,:,:), ddt_temp_radlw(:,:,:), ddt_temp_turb(:,:,:), &
      &                      ddt_tracer_turb(:,:,:,:), ddt_tracer_pconv(:,:,:,:)
    REAL(vp), ALLOCATABLE :: ddt_temp_pconv(:,:,:), ddt_u_gwd(:,:,:), ddt_u_sso(:,:,:), &
      &                      ddt_v_gwd(:,:,:), ddt_v_sso(:,:,:)
  END TYPE t_nwp_phy_tend

  TYPE t_nwp_phy_diag
    REAL(wp), ALLOCATABLE :: con_gust(:,:), shfl_s(:,:), qhfl_s(:,:), t_2m(:,:), &
      &                      rain_con_rate(:,:), snow_con_rate(:,:), &
      &                      rain_con_rate_3d(:,:,:), snow_con_rate_3d(:,:,:), &
      &                      lpi_con(:,:), mlpi_con(:,:), lfd_con(:,:), &
      &                      lpi_con_max(:,:), mlpi_con_max(:,:), lfd_con_max(:,:), &
      &                      clc(:,:,:), tot_cld(:,:,:,:)
    INTEGER, ALLOCATABLE :: mtop_con(:,:), k850(:,:), k950(:,:), ktype(:,:)
  END TYPE t_nwp_phy_diag
END MODULE slowphys_stubs

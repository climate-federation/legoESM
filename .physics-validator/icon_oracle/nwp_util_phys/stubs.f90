! Storage-only stand-ins for the ICON framework modules that mo_util_phys.f90 USEs
! (RULES.md O2; votes V1, V2, V4, V5).  No arithmetic.  Component names, kinds and
! attributes are those of ICON 2026.10 (7de853356c), so the real mo_util_phys.f90
! compiles unchanged.  One domain (jg = 1).  Everything named stub_* exists only here.
MODULE mo_parallel_config
  IMPLICIT NONE
  PUBLIC
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_exception
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: finish
CONTAINS
  ! ICON's finish aborts the model; here it aborts the oracle process (vote V2).
  SUBROUTINE finish(name, text)
    CHARACTER(len=*), INTENT(IN) :: name
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: text
    IF (PRESENT(text)) THEN
      WRITE (0, '(4a)') 'FINISH ', name, ': ', text
    ELSE
      WRITE (0, '(2a)') 'FINISH ', name
    END IF
    ERROR STOP 'ICON finish() reached in the nwp_util_phys oracle'
  END SUBROUTINE finish
END MODULE mo_exception

MODULE mo_fortran_tools
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: assign_if_present, set_acc_host_or_device, assert_acc_host_only, t_ptr_2d3d, t_ptr_tracer
  ! declarations as in fortran-support f15d8eb5 src/mo_fortran_tools.F90:96-99, 112-115
  TYPE t_ptr_2d3d
    REAL(wp), POINTER :: p_3d(:, :, :) => NULL()
    REAL(wp), POINTER :: p_2d(:, :) => NULL()
  END TYPE t_ptr_2d3d
  TYPE t_ptr_tracer
    REAL(wp), POINTER :: ptr(:, :) => NULL()
    INTEGER           :: idx_tracer
  END TYPE t_ptr_tracer
  INTERFACE assign_if_present
    MODULE PROCEDURE assign_if_present_integer
  END INTERFACE assign_if_present
CONTAINS
  ! as fortran-support f15d8eb5 src/mo_fortran_tools.F90:315-321
  SUBROUTINE assign_if_present_integer(y, x)
    INTEGER, INTENT(INOUT)        :: y
    INTEGER, INTENT(IN), OPTIONAL :: x
    IF (.NOT. PRESENT(x)) RETURN
    IF (x == -HUGE(x)) RETURN
    y = x
  END SUBROUTINE assign_if_present_integer
  ! host build (no _OPENACC): as fortran-support src/mo_fortran_tools.F90:2941-2951
  PURE SUBROUTINE set_acc_host_or_device(lzacc, lacc)
    LOGICAL, INTENT(OUT) :: lzacc
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
    lzacc = .FALSE.
  END SUBROUTINE set_acc_host_or_device
  ! host build (no _OPENACC): a no-op, as fortran-support src/mo_fortran_tools.F90:2913-2924
  SUBROUTINE assert_acc_host_only(routine_name, lacc)
    CHARACTER(len=*), INTENT(IN) :: routine_name
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
  END SUBROUTINE assert_acc_host_only
END MODULE mo_fortran_tools

MODULE mo_model_domain
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_patch
  TYPE t_grid_cells
    INTEGER :: start_blk(-20:20, 1) = 1, end_blk(-20:20, 1) = 1
  END TYPE t_grid_cells
  TYPE t_patch
    INTEGER :: nblks_c = 1, npromz_c = 0, n_childdom = 0
    INTEGER :: stub_startidx = 1, stub_endidx = 0   ! the column range get_indices_c returns (vote W8)
    TYPE(t_grid_cells) :: cells
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_loopindices
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: get_indices_c
CONTAINS
  SUBROUTINE get_indices_c(p_patch, i_blk, i_startblk, i_endblk, i_startidx, i_endidx, irl_start, opt_rl_end)
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: i_blk, i_startblk, i_endblk, irl_start
    INTEGER, OPTIONAL, INTENT(IN) :: opt_rl_end
    INTEGER, INTENT(OUT) :: i_startidx, i_endidx
    i_startidx = p_patch%stub_startidx
    i_endidx = p_patch%stub_endidx
  END SUBROUTINE get_indices_c
END MODULE mo_loopindices

MODULE mo_nonhydro_types
  USE mo_kind, ONLY: wp
  USE mo_fortran_tools, ONLY: t_ptr_2d3d, t_ptr_tracer
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_nh_prog, t_nh_diag, t_nh_metrics
  TYPE t_nh_prog      ! mo_nonhydro_types.f90:27-47
    REAL(wp), POINTER, CONTIGUOUS :: exner(:,:,:) => NULL(), tracer(:,:,:,:) => NULL()
    TYPE(t_ptr_2d3d), ALLOCATABLE :: tracer_ptr(:)
    TYPE(t_ptr_tracer), ALLOCATABLE :: conv_tracer(:,:)
  END TYPE t_nh_prog
  TYPE t_nh_diag      ! mo_nonhydro_types.f90:51-64
    REAL(wp), POINTER, CONTIGUOUS :: temp(:,:,:) => NULL()
  END TYPE t_nh_diag
  TYPE t_nh_metrics   ! mo_nonhydro_types.f90:287-297
    REAL(wp), POINTER, CONTIGUOUS :: ddqz_z_full(:,:,:) => NULL(), geopot_agl(:,:,:) => NULL()
  END TYPE t_nh_metrics
END MODULE mo_nonhydro_types

MODULE mo_nwp_phy_types
  USE mo_kind, ONLY: wp
  USE mo_fortran_tools, ONLY: t_ptr_tracer
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_nwp_phy_diag, t_nwp_phy_tend
  TYPE t_nwp_phy_diag   ! mo_nwp_phy_types.f90:268-303
    REAL(wp), POINTER, CONTIGUOUS :: rain_con_rate_corr(:,:) => NULL(), rain_con_rate(:,:) => NULL(), &
      & snow_con_rate_corr(:,:) => NULL(), snow_con_rate(:,:) => NULL(), rain_con(:,:) => NULL(), &
      & snow_con(:,:) => NULL(), prec_con(:,:) => NULL(), prec_con_d(:,:) => NULL()
  END TYPE t_nwp_phy_diag
  TYPE t_nwp_phy_tend   ! mo_nwp_phy_types.f90:608-687
    REAL(wp), POINTER, CONTIGUOUS :: ddt_tracer_pconv(:,:,:,:) => NULL()
    REAL(wp), ALLOCATABLE :: ddt_tracer_ls(:,:), q_nudge(:,:)
    TYPE(t_ptr_tracer), ALLOCATABLE :: conv_tracer_tend(:,:)
  END TYPE t_nwp_phy_tend
END MODULE mo_nwp_phy_types

MODULE mo_run_config    ! mo_run_config.f90:118-155 (values set per fixture by the wrapper)
  IMPLICIT NONE
  PUBLIC
  INTEGER :: iqv = 0, iqc = 0, iqi = 0, iqr = 0, iqs = 0, nqtendphy = 0, iqm_max = 0
  INTEGER :: iqnr = 0, iqni = 0, iqns = 0, iqnc = 0, ininact = 0
  INTEGER :: iqb_last = 132
  INTEGER :: iqbin(1:132) = 0
  LOGICAL :: lart = .FALSE.
END MODULE mo_run_config

MODULE mo_ls_forcing_nml   ! mo_ls_forcing_nml.f90:31,86: default .FALSE.; never set here (vote V5)
  IMPLICIT NONE
  PUBLIC
  LOGICAL :: is_ls_forcing = .FALSE.
END MODULE mo_ls_forcing_nml

MODULE mo_ls_forcing
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: apply_ls_forc_nudge_qv
CONTAINS
  ! Interface of src/atm_phy_les/mo_ls_forcing.f90:1373-1388.  Not part of this scheme: aborts if reached.
  SUBROUTINE apply_ls_forc_nudge_qv(i_startidx, i_endidx, dt_loc, nqtendphy, pdtime, kstart_moist, kend, &
    & geopot_agl, ddt_tracer_ls, q_nudge, tracer, lacc)
    INTEGER,  INTENT(IN)    :: i_startidx, i_endidx
    INTEGER,  INTENT(IN)    :: nqtendphy
    REAL(wp), INTENT(IN)    :: pdtime
    REAL(wp), INTENT(IN)    :: dt_loc
    INTEGER,  INTENT(IN)    :: kstart_moist
    INTEGER,  INTENT(IN)    :: kend
    REAL(wp), INTENT(IN)    :: geopot_agl(:,:)
    REAL(wp), INTENT(IN)    :: ddt_tracer_ls(:,:)
    REAL(wp), INTENT(IN)    :: q_nudge(:,:)
    REAL(wp), INTENT(INOUT) :: tracer(:,:,:)
    LOGICAL,  INTENT(IN), OPTIONAL :: lacc
    ERROR STOP 'apply_ls_forc_nudge_qv reached in the nwp_util_phys oracle (is_ls_forcing must stay .FALSE.)'
  END SUBROUTINE apply_ls_forc_nudge_qv
END MODULE mo_ls_forcing

MODULE mo_atm_phy_nwp_config   ! mo_atm_phy_nwp_config.f90:80,84,101,162,170,217
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: atm_phy_nwp_config, t_atm_phy_nwp_config
  TYPE t_atm_phy_nwp_config
    INTEGER :: inwp_gscp = 0
    INTEGER :: inwp_convection = 0
    LOGICAL :: ldetrain_conv_prec = .FALSE.
    LOGICAL :: lcalc_acc_avg = .FALSE.
    LOGICAL :: l2moment = .FALSE.
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config), TARGET :: atm_phy_nwp_config(max_dom)
END MODULE mo_atm_phy_nwp_config

MODULE mo_art_config   ! mo_art_config.f90:141-142,170
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: art_config, t_art_config
  TYPE t_art_config
    LOGICAL :: lart_conv = .FALSE.
    INTEGER :: nconv_tracer = 0
  END TYPE t_art_config
  TYPE(t_art_config), TARGET :: art_config(0:max_dom)
END MODULE mo_art_config

MODULE mo_nonhydrostatic_config   ! mo_nonhydrostatic_config.f90:87
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PUBLIC
  INTEGER :: kstart_moist(max_dom) = 1
END MODULE mo_nonhydrostatic_config

MODULE microphysics_1mom_schemes   ! getter of microphysics_1mom_schemes.f90:50-53; the value is a fixture input (V4)
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: get_mean_crystal_mass, stub_zxiconv
  REAL(wp) :: stub_zxiconv = 0._wp
CONTAINS
  SUBROUTINE get_mean_crystal_mass(mean_crystal_mass)
    REAL(wp), INTENT(OUT) :: mean_crystal_mass
    mean_crystal_mass = stub_zxiconv
  END SUBROUTINE get_mean_crystal_mass
END MODULE microphysics_1mom_schemes

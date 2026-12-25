! Stand-ins for the ICON framework modules that mo_o3_util.f90 USEs (RULES.md O1, vote V1).
! They carry STORAGE, SETTINGS and LOOP BOUNDS only, no ozone arithmetic: one block
! (nblks_c = 1, nproma = ncol), every refin_ctrl range = the whole block. Component and
! procedure names are ICON 2026.10's, so the three ICON files compile unmodified.
! Real ICON modules used beside these: mo_kind, mo_physical_constants, mo_impl_constants(_grf),
! mo_math_constants, mo_math_types, mo_bcs_time_interpolation and the mtime library.

! finish() does not abort here (vote V5): it counts the call and keeps the message, and the
! wrapper hands the count to the caller. What ICON computes after a finish is not defined.
MODULE mo_exception
  IMPLICIT NONE
  PUBLIC
  CHARACTER(len=1024) :: message_text = ''
  CHARACTER(len=1024) :: last_finish = ''
  INTEGER :: n_finish = 0
CONTAINS
  SUBROUTINE finish(name, text)
    CHARACTER(len=*), INTENT(in) :: name
    CHARACTER(len=*), INTENT(in), OPTIONAL :: text
    n_finish = n_finish + 1
    last_finish = name
    IF (PRESENT(text)) last_finish = TRIM(name)//': '//text
  END SUBROUTINE finish
  SUBROUTINE message(name, text)
    CHARACTER(len=*), INTENT(in) :: name, text
  END SUBROUTINE message
END MODULE mo_exception

MODULE mo_parallel_config
  IMPLICIT NONE
  PUBLIC
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_model_domain
  USE mo_math_types, ONLY: t_geographical_coordinates
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_patch
  TYPE t_grid_cells
    INTEGER :: start_blk(-20:20,1) = 1, end_blk(-20:20,1) = 1
    TYPE(t_geographical_coordinates), ALLOCATABLE :: center(:,:)
  END TYPE t_grid_cells
  TYPE t_patch
    INTEGER :: id = 1, nlev = 0, nblks_c = 1, npromz_c = 0, n_childdom = 0, nshift_total = 0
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
    i_startidx = 1
    i_endidx = p_patch%npromz_c
  END SUBROUTINE get_indices_c
END MODULE mo_loopindices

MODULE mo_nonhydro_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_nh_diag
  TYPE t_nh_diag
    REAL(wp), POINTER :: temp(:,:,:) => NULL(), pres(:,:,:) => NULL(), pres_ifc(:,:,:) => NULL(), &
      & dpres_mc(:,:,:) => NULL()
  END TYPE t_nh_diag
END MODULE mo_nonhydro_types

MODULE mo_nwp_phy_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_nwp_phy_diag
  TYPE t_nwp_phy_diag
    REAL(wp), POINTER :: vio3(:,:) => NULL(), hmo3(:,:) => NULL()
    INTEGER, POINTER :: k850(:,:) => NULL()
  END TYPE t_nwp_phy_diag
END MODULE mo_nwp_phy_types

! Only o3_zl2ml calls these, and o3_zl2ml has no caller in ICON 2026.10 (RULES.md scope).
MODULE mo_nh_vert_interp
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: prepare_lin_intp, lin_intp
CONTAINS
  SUBROUTINE prepare_lin_intp(z3d_in, z3d_out, nblks, npromz, nlevs_in, nlevs_out, wfac, idx0, bot_idx, lacc)
    REAL(wp), INTENT(IN) :: z3d_in(:,:,:), z3d_out(:,:,:)
    INTEGER, INTENT(IN) :: nblks, npromz, nlevs_in, nlevs_out
    REAL(wp), INTENT(INOUT) :: wfac(:,:,:)
    INTEGER, INTENT(INOUT) :: idx0(:,:,:), bot_idx(:,:)
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
    ERROR STOP 'oracle stub: prepare_lin_intp is not part of this oracle'
  END SUBROUTINE prepare_lin_intp
  SUBROUTINE lin_intp(f3d_in, f3d_out, nblks, npromz, nlevs_in, nlevs_out, wfac, idx0, bot_idx, &
      & kpbl1, wfacpbl1, kpbl2, wfacpbl2, l_loglin, l_pd_limit, l_extrapol, lacc)
    REAL(wp), INTENT(IN) :: f3d_in(:,:,:)
    REAL(wp), INTENT(INOUT) :: f3d_out(:,:,:), wfac(:,:,:), wfacpbl1(:,:), wfacpbl2(:,:)
    INTEGER, INTENT(IN) :: nblks, npromz, nlevs_in, nlevs_out
    INTEGER, INTENT(INOUT) :: idx0(:,:,:), bot_idx(:,:), kpbl1(:,:), kpbl2(:,:)
    LOGICAL, INTENT(IN) :: l_loglin, l_pd_limit, l_extrapol
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
    ERROR STOP 'oracle stub: lin_intp is not part of this oracle'
  END SUBROUTINE lin_intp
END MODULE mo_nh_vert_interp

MODULE mo_coupling_config
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: is_coupled_to_o3
CONTAINS
  LOGICAL FUNCTION is_coupled_to_o3()
    is_coupled_to_o3 = .FALSE.
  END FUNCTION is_coupled_to_o3
END MODULE mo_coupling_config

MODULE mo_radiation_config
  IMPLICIT NONE
  PUBLIC
  INTEGER :: irad_o3 = 0
END MODULE mo_radiation_config

MODULE mo_nwp_tuning_config
  IMPLICIT NONE
  PUBLIC
  INTEGER :: itune_o3 = 0
END MODULE mo_nwp_tuning_config

! Only o3_interface (host dispatch, not driven) reads these.
MODULE mo_bc_ozone
  USE mo_kind, ONLY: wp, i8
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: ext_ozone, read_bc_ozone
  TYPE t_ext_ozone
    REAL(wp), ALLOCATABLE :: o3_plev(:,:,:,:), plev_full_o3(:), plev_half_o3(:)
    INTEGER :: nplev_o3
    INTEGER(i8) :: year
  END TYPE t_ext_ozone
  TYPE(t_ext_ozone), ALLOCATABLE, TARGET :: ext_ozone(:)
CONTAINS
  SUBROUTINE read_bc_ozone(year, p_patch, irad_o3, vmr2mmr_opt, opt_from_coupler, lacc)
    INTEGER(i8), INTENT(IN) :: year
    TYPE(t_patch), TARGET, INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: irad_o3
    REAL(wp), INTENT(IN), OPTIONAL :: vmr2mmr_opt
    LOGICAL, INTENT(IN), OPTIONAL :: opt_from_coupler, lacc
    ERROR STOP 'oracle stub: read_bc_ozone (file read) is not part of this oracle'
  END SUBROUTINE read_bc_ozone
END MODULE mo_bc_ozone

! The three fields calc_o3_gems reads; ICON fills them in configure_atm_phy_nwp
! (mo_atm_phy_nwp_config.f90:588-699), which the wrapper runs from a verbatim span.
MODULE mo_atm_phy_nwp_config
  USE mo_kind, ONLY: wp
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: atm_phy_nwp_config, icpl_o3_tp
  TYPE t_atm_phy_nwp_config
    REAL(wp), ALLOCATABLE :: fac_ozone(:)
    REAL(wp), ALLOCATABLE :: shapefunc_ozone(:,:)
    REAL(wp)              :: ozone_maxinc
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config), TARGET :: atm_phy_nwp_config(max_dom)
  INTEGER :: icpl_o3_tp = 0
END MODULE mo_atm_phy_nwp_config

! Only calc_o3_clim (GME arm, not driven) reads the start date.
MODULE mo_time_config
  USE mtime, ONLY: datetime
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: time_config
  TYPE t_time_config
    TYPE(datetime), POINTER :: tc_exp_startdate => NULL()
  END TYPE t_time_config
  TYPE(t_time_config), TARGET :: time_config
END MODULE mo_time_config

MODULE mo_scm_nml
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
  REAL(wp) :: lat_scm = 0._wp, lon_scm = 0._wp
END MODULE mo_scm_nml

MODULE mo_grid_config
  IMPLICIT NONE
  PUBLIC
  LOGICAL :: l_scm_mode = .FALSE.
END MODULE mo_grid_config

! set_acc_host_or_device as in fortran-support mo_fortran_tools.F90:2941-2951 without OpenACC;
! init is referenced by mo_o3_util only under _OPENACC.
MODULE mo_fortran_tools
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: set_acc_host_or_device, init
CONTAINS
  PURE SUBROUTINE set_acc_host_or_device(lzacc, lacc)
    LOGICAL, INTENT(OUT) :: lzacc
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
    lzacc = .FALSE.
  END SUBROUTINE set_acc_host_or_device
  SUBROUTINE init(a, lacc)
    REAL(wp), INTENT(INOUT) :: a(:,:)
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
    ERROR STOP 'oracle stub: init is OpenACC-only in mo_o3_util'
  END SUBROUTINE init
END MODULE mo_fortran_tools

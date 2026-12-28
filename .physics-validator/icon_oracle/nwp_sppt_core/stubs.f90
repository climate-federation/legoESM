! Framework stubs for the SPPT oracle: STORAGE ONLY, under ICON's own module names, so that mo_sppt_core.f90,
! mo_sppt_config.f90 and mo_sppt_types.f90 compile WHOLE and unchanged (RULES.md O1).  Each type holds the components those
! files touch and nothing else.  No physics arithmetic.  The one operator, datetime minus datetime, stands for the calendar
! library: a date here is a number of seconds.
MODULE mo_exception                      ! externals/fortran-support/src/mo_exception.F90
  IMPLICIT NONE
  PUBLIC
  CHARACTER(LEN=4096) :: message_text = ''
CONTAINS
  SUBROUTINE finish(name, text)
    CHARACTER(LEN=*), INTENT(IN) :: name
    CHARACTER(LEN=*), INTENT(IN), OPTIONAL :: text
    IF (PRESENT(text)) WRITE (0, '(3a)') name, ': ', text
    ERROR STOP 'nwp_sppt_core oracle: ICON called finish()'
  END SUBROUTINE finish
  SUBROUTINE message(name, text)
    CHARACTER(LEN=*), INTENT(IN) :: name, text
    WRITE (0, '(3a)') name, ': ', TRIM(text)
  END SUBROUTINE message
END MODULE mo_exception

MODULE mtime                             ! externals/mtime
  USE mo_kind, ONLY: dp, i8
  IMPLICIT NONE
  PUBLIC
  INTEGER, PARAMETER :: MAX_TIMEDELTA_STR_LEN = 32
  TYPE datetime
    REAL(dp) :: seconds = 0._dp
  END TYPE datetime
  TYPE timedelta
    REAL(dp) :: seconds = 0._dp
  END TYPE timedelta
  TYPE event
    INTEGER :: id = 0
  END TYPE event
  INTERFACE OPERATOR(-)
    MODULE PROCEDURE date_minus_date
  END INTERFACE
  TYPE(event), TARGET, SAVE :: the_event
  TYPE(timedelta), TARGET, SAVE :: the_interval
CONTAINS
  FUNCTION date_minus_date(a, b) RESULT(td)
    TYPE(datetime), INTENT(IN) :: a, b
    TYPE(timedelta) :: td
    td%seconds = a%seconds - b%seconds
  END FUNCTION date_minus_date
  FUNCTION getTotalSecondsTimedelta(td, base) RESULT(s)
    TYPE(timedelta), INTENT(IN) :: td
    TYPE(datetime), INTENT(IN) :: base
    REAL(dp) :: s
    s = td%seconds
  END FUNCTION getTotalSecondsTimedelta
  SUBROUTINE getPTStringFromMS(ms, string)
    INTEGER(i8), INTENT(IN) :: ms
    CHARACTER(LEN=*), INTENT(OUT) :: string
    string = ''
  END SUBROUTINE getPTStringFromMS
  FUNCTION newTimedelta(string) RESULT(p)
    CHARACTER(LEN=*), INTENT(IN) :: string
    TYPE(timedelta), POINTER :: p
    p => the_interval
  END FUNCTION newTimedelta
  FUNCTION newEvent(name, anchor, first, last, interval) RESULT(p)
    CHARACTER(LEN=*), INTENT(IN) :: name
    TYPE(datetime), INTENT(IN) :: anchor, first, last
    TYPE(timedelta), INTENT(IN) :: interval
    TYPE(event), POINTER :: p
    p => the_event
  END FUNCTION newEvent
END MODULE mtime

MODULE mo_util_mtime
  USE mo_kind, ONLY: dp
  USE mtime, ONLY: datetime, timedelta
  IMPLICIT NONE
CONTAINS
  SUBROUTINE mtime_timedelta_from_fseconds(dt, base, td)
    REAL(dp), INTENT(IN) :: dt
    TYPE(datetime), INTENT(IN) :: base
    TYPE(timedelta), INTENT(OUT) :: td
    td%seconds = dt
  END SUBROUTINE mtime_timedelta_from_fseconds
END MODULE mo_util_mtime

MODULE mo_time_config
  USE mtime, ONLY: datetime
  IMPLICIT NONE
  TYPE t_time_config
    TYPE(datetime) :: tc_exp_startdate, tc_exp_stopdate
  END TYPE t_time_config
  TYPE(t_time_config), SAVE :: time_config
END MODULE mo_time_config

MODULE mo_model_domain
  USE mo_kind, ONLY: wp
  USE mo_impl_constants, ONLY: min_rlcell, max_rlcell
  IMPLICIT NONE
  TYPE t_geographical_coordinates
    REAL(wp) :: lon = 0._wp, lat = 0._wp
  END TYPE t_geographical_coordinates
  TYPE t_grid_cells
    INTEGER :: start_block(min_rlcell:max_rlcell) = 1, end_block(min_rlcell:max_rlcell) = 1
    TYPE(t_geographical_coordinates), ALLOCATABLE :: center(:,:)
  END TYPE t_grid_cells
  TYPE t_patch
    INTEGER :: id = 1, nlev = 0
    TYPE(t_grid_cells) :: cells
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_loopindices                    ! the first and last cell of each block are set by the wrapper
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  INTEGER, ALLOCATABLE :: first_cell(:), last_cell(:)
CONTAINS
  SUBROUTINE get_indices_c(p_patch, i_blk, i_startblk, i_endblk, i_startidx, i_endidx, irl_start, irl_end)
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: i_blk, i_startblk, i_endblk, irl_start, irl_end
    INTEGER, INTENT(OUT) :: i_startidx, i_endidx
    i_startidx = first_cell(i_blk)
    i_endidx = last_cell(i_blk)
  END SUBROUTINE get_indices_c
END MODULE mo_loopindices

MODULE mo_nonhydro_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_nh_prog
    REAL(wp), POINTER, CONTIGUOUS :: tracer(:,:,:,:) => NULL()
  END TYPE t_nh_prog
END MODULE mo_nonhydro_types

MODULE mo_nwp_phy_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_nwp_phy_tend
    REAL(wp), POINTER, CONTIGUOUS :: ddt_tracer_pconv(:,:,:,:) => NULL()
  END TYPE t_nwp_phy_tend
END MODULE mo_nwp_phy_types

MODULE mo_nonhydrostatic_config
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  INTEGER :: kstart_moist(max_dom) = 1
END MODULE mo_nonhydrostatic_config

MODULE mo_atm_phy_nwp_config
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  TYPE t_atm_phy_nwp_config
    LOGICAL :: ldetrain_conv_prec = .FALSE.
    INTEGER :: inwp_gscp = 0
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config) :: atm_phy_nwp_config(max_dom)
END MODULE mo_atm_phy_nwp_config

MODULE mo_run_config
  IMPLICIT NONE
  INTEGER :: iqv = 0, iqc = 0, iqi = 0, iqr = 0, iqs = 0, iqg = 0, msg_level = 0
END MODULE mo_run_config

MODULE mo_vertical_coord_table
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp), ALLOCATABLE :: vct_a(:)
END MODULE mo_vertical_coord_table

MODULE mo_sync                           ! one process
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
CONTAINS
  REAL(wp) FUNCTION global_max(x)
    REAL(wp), INTENT(IN) :: x
    global_max = x
  END FUNCTION global_max
  REAL(wp) FUNCTION global_min(x)
    REAL(wp), INTENT(IN) :: x
    global_min = x
  END FUNCTION global_min
END MODULE mo_sync

MODULE mo_grid_config
  IMPLICIT NONE
  INTEGER :: n_dom = 1
  LOGICAL :: l_limited_area = .TRUE.
END MODULE mo_grid_config

MODULE mo_ls_forcing_nml
  IMPLICIT NONE
  LOGICAL :: is_ls_forcing = .FALSE.
END MODULE mo_ls_forcing_nml

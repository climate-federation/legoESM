! Minimal stand-ins for the ICON framework modules that mo_stoch_pattern_generator.f90 and
! mo_math_legendre.f90 USE (RULES.md O2, vote D3).  They carry STORAGE and serial-run plumbing only, no
! arithmetic of the scheme: the values are set by oracle_wrapper.f90 from the fixture settings.  Component and
! variable names are ICON 2026.10's, so both ICON files compile unedited.  Real ICON modules are used for
! everything that carries a number: mo_kind, mo_physical_constants, mo_impl_constants, mo_impl_constants_grf and
! libiconmath's mo_math_constants.
MODULE mtime                            ! kinds as in libmtime 9e4c2bf2, src/f90/mtime_c_bindings.f90:61-77
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_int64_t
  IMPLICIT NONE
  TYPE date
    INTEGER(c_int64_t) :: year = 0_c_int64_t
    INTEGER(c_int) :: month = 0, day = 0
  END TYPE date
  TYPE time
    INTEGER(c_int) :: hour = 0, minute = 0, second = 0, ms = 0
  END TYPE time
  TYPE datetime
    TYPE(date) :: date
    TYPE(time) :: time
  END TYPE datetime
END MODULE mtime

MODULE mo_exception
  IMPLICIT NONE
  CHARACTER(len=1024) :: message_text = ''
  INTEGER :: n_messages = 0             ! how many messages ICON issued (shows that the msg_level lines ran)
  INTEGER :: last_seed = 0              ! the seed ICON prints in '   iseed   = ...' (msg_level > 5)
CONTAINS
  SUBROUTINE finish(name, text)         ! the model aborts; the oracle never reaches it (UNCOVERED)
    CHARACTER(len=*), INTENT(IN) :: name
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: text
    WRITE (0, *) 'FINISH ', name
    IF (PRESENT(text)) WRITE (0, *) text
    ERROR STOP 'ICON finish() reached in the oracle'
  END SUBROUTINE finish
  SUBROUTINE message(name, text)
    CHARACTER(len=*), INTENT(IN) :: name, text
    n_messages = n_messages + 1
    IF (INDEX(text, 'iseed') > 0) READ (text(INDEX(text, '=') + 1:), *) last_seed
    WRITE (0, '(4a)') 'ICON-MESSAGE ', TRIM(name), ': ', TRIM(text)
  END SUBROUTINE message
END MODULE mo_exception

MODULE mo_gribout_config                ! mo_gribout_config.f90:126,170 (enters the seed only)
  IMPLICIT NONE
  TYPE t_gribout_config
    INTEGER :: perturbationNumber = 0
  END TYPE t_gribout_config
  TYPE(t_gribout_config), TARGET :: gribout_config(1)
END MODULE mo_gribout_config

MODULE mo_run_config                    ! mo_run_config.f90:97
  IMPLICIT NONE
  INTEGER :: msg_level = 0
END MODULE mo_run_config

MODULE mo_grid_config                   ! mo_grid_config.f90:82
  IMPLICIT NONE
  LOGICAL :: l_limited_area = .FALSE.
END MODULE mo_grid_config

MODULE mo_model_domain                  ! mo_model_domain.f90: only what stochastic_pattern_boundaries reads
  USE mo_kind, ONLY: wp
  USE mo_impl_constants, ONLY: min_rlcell, max_rlcell
  IMPLICIT NONE
  TYPE t_geographical_coordinates
    REAL(wp) :: lon, lat
  END TYPE t_geographical_coordinates
  TYPE t_grid_cells
    INTEGER :: start_block(min_rlcell:max_rlcell) = 1, end_block(min_rlcell:max_rlcell) = 1
    TYPE(t_geographical_coordinates), ALLOCATABLE :: center(:,:)
  END TYPE t_grid_cells
  TYPE t_patch
    INTEGER :: id = 1, nblks_c = 1
    TYPE(t_grid_cells) :: cells
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_loopindices                   ! one block, every cell belongs to the loop range
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
CONTAINS
  SUBROUTINE get_indices_c(p_patch, i_blk, i_startblk, i_endblk, i_startidx, i_endidx, irl_start, opt_rl_end)
    TYPE(t_patch), INTENT(IN) :: p_patch
    INTEGER, INTENT(IN) :: i_blk, i_startblk, i_endblk, irl_start
    INTEGER, INTENT(OUT) :: i_startidx, i_endidx
    INTEGER, INTENT(IN), OPTIONAL :: opt_rl_end
    i_startidx = 1
    i_endidx = SIZE(p_patch%cells%center, 1)
  END SUBROUTINE get_indices_c
END MODULE mo_loopindices

MODULE mo_sync                          ! a run with one process: the global extreme is the local one
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
CONTAINS
  REAL(wp) FUNCTION global_max(zfield)
    REAL(wp), INTENT(IN) :: zfield
    global_max = zfield
  END FUNCTION global_max
  REAL(wp) FUNCTION global_min(zfield)
    REAL(wp), INTENT(IN) :: zfield
    global_min = zfield
  END FUNCTION global_min
END MODULE mo_sync

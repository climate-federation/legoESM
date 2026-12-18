! Stand-in for ICON's mo_timer in the standalone oracle build: mo_cloud_mig only
! reads ltimer (always .FALSE. here) and passes timer ids to start/stop, so the
! physics is unaffected.  ICON's real mo_timer pulls in the model's run/time/grid
! configuration, which a column oracle cannot build.
MODULE mo_timer
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: ltimer, timer_start, timer_stop, timer_sat, timer_grp
  LOGICAL, PARAMETER :: ltimer = .FALSE.
  INTEGER :: timer_sat = 0, timer_grp = 0
CONTAINS
  SUBROUTINE timer_start(id)
    INTEGER, INTENT(IN) :: id
  END SUBROUTINE timer_start
  SUBROUTINE timer_stop(id)
    INTEGER, INTENT(IN) :: id
  END SUBROUTINE timer_stop
END MODULE mo_timer

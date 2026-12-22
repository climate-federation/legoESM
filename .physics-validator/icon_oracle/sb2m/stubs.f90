! Stand-ins for ICON modules the standalone 2-moment oracle cannot build (they pull in the
! model's run/grid/MPI configuration).  Each provides only the symbols mo_2mom_* reads, at
! the value an NWP inwp_gscp=4 run without LHN / ensemble perturbations / timers has.
MODULE mo_timer
  IMPLICIT NONE
  PUBLIC
  INTEGER, PARAMETER :: timers_level = 0
  INTEGER :: timer_phys_2mom_dmin_init = 0, timer_phys_2mom_prepost = 0, &
       &     timer_phys_2mom_proc = 0, timer_phys_2mom_sedi = 0, timer_phys_2mom_wetgrowth = 0
CONTAINS
  SUBROUTINE timer_start(id)
    INTEGER, INTENT(IN) :: id
  END SUBROUTINE timer_start
  SUBROUTINE timer_stop(id)
    INTEGER, INTENT(IN) :: id
  END SUBROUTINE timer_stop
END MODULE mo_timer

MODULE mo_run_config
  IMPLICIT NONE
  LOGICAL :: ldass_lhn = .FALSE.
END MODULE mo_run_config

MODULE mo_ensemble_pert_config
  IMPLICIT NONE
  LOGICAL :: use_ensemble_pert = .FALSE.
END MODULE mo_ensemble_pert_config

MODULE mo_atm_phy_nwp_config
  IMPLICIT NONE
  TYPE t_atm_phy_nwp_config_stub
    INTEGER :: inwp_gscp = 4
  END TYPE t_atm_phy_nwp_config_stub
  TYPE(t_atm_phy_nwp_config_stub) :: atm_phy_nwp_config(1)
END MODULE mo_atm_phy_nwp_config

MODULE mo_mpi
  IMPLICIT NONE
  INTEGER :: p_comm_work = 0, p_io = 0
CONTAINS
  LOGICAL FUNCTION my_process_is_stdio()
    my_process_is_stdio = .TRUE.
  END FUNCTION my_process_is_stdio
  SUBROUTINE p_bcast(buf, root, comm)   ! single process: no-op
    TYPE(*), DIMENSION(..), INTENT(INOUT) :: buf
    INTEGER, INTENT(IN) :: root, comm
  END SUBROUTINE p_bcast
END MODULE mo_mpi

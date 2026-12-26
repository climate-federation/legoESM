! Stand-ins for the ICON framework modules that the diagnostics of this unit and the microphysics chain below them
! read, but that cannot be built without the whole model (vote A3).  Each provides only the symbols and type
! components that are read; everything with arithmetic is ICON's own file.  The first four modules and the first
! half of mo_mpi are those of ../sb2m/stubs.f90, extended.  The tracer numbers are ICON's for inwp_gscp = 7
! (mo_advection_utils.f90:362-444); the mass tracers 1 to 7 have the same numbers in every scheme.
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
  INTEGER :: msg_level = 0
  INTEGER, PARAMETER :: iqv = 1, iqc = 2, iqi = 3, iqr = 4, iqs = 5, iqg = 6, iqh = 7, iqgl = 8, iqhl = 9, &
       &                iqni = 10, iqnr = 11, iqns = 12, iqng = 13, iqnh = 14, iqnc = 15
END MODULE mo_run_config

MODULE mo_ensemble_pert_config
  IMPLICIT NONE
  LOGICAL :: use_ensemble_pert = .FALSE.
END MODULE mo_ensemble_pert_config

MODULE mo_atm_phy_nwp_config
  USE mo_2mom_mcrph_config, ONLY: t_cfg_2mom
  IMPLICIT NONE
  TYPE t_atm_phy_nwp_config
    INTEGER :: inwp_gscp = 4, icpl_aero_gscp = 0
    LOGICAL :: lhave_graupel = .FALSE., l2moment = .FALSE.
    TYPE(t_cfg_2mom) :: cfg_2mom
  END TYPE t_atm_phy_nwp_config
  TYPE(t_atm_phy_nwp_config) :: atm_phy_nwp_config(1)
END MODULE mo_atm_phy_nwp_config

MODULE mo_mpi
  IMPLICIT NONE
  INTEGER :: p_comm_work = 0, p_io = 0
CONTAINS
  LOGICAL FUNCTION my_process_is_stdio()
    my_process_is_stdio = .TRUE.
  END FUNCTION my_process_is_stdio
  LOGICAL FUNCTION my_process_is_mpi_workroot()
    my_process_is_mpi_workroot = .TRUE.
  END FUNCTION my_process_is_mpi_workroot
  INTEGER FUNCTION get_my_mpi_work_id()
    get_my_mpi_work_id = 0
  END FUNCTION get_my_mpi_work_id
  SUBROUTINE p_bcast(buf, root, comm)   ! single process: no-op
    TYPE(*), DIMENSION(..), INTENT(INOUT) :: buf
    INTEGER, INTENT(IN) :: root, comm
  END SUBROUTINE p_bcast
END MODULE mo_mpi

MODULE mo_parallel_config
  IMPLICIT NONE
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_model_domain
  IMPLICIT NONE
  TYPE t_grid_part
    INTEGER, ALLOCATABLE :: start_index(:), end_index(:), start_block(:), end_block(:)
  END TYPE t_grid_part
  TYPE t_patch
    INTEGER :: id = 1, nlev = 0, nblks_c = 0
    TYPE(t_grid_part) :: cells, edges, verts
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_nonhydro_types
  USE mo_kind,          ONLY: wp
  USE mo_fortran_tools, ONLY: t_ptr_2d3d
  IMPLICIT NONE
  TYPE t_nh_prog
    REAL(wp), POINTER, CONTIGUOUS :: w(:,:,:) => NULL(), rho(:,:,:) => NULL(), tracer(:,:,:,:) => NULL()
    TYPE(t_ptr_2d3d), ALLOCATABLE :: tracer_ptr(:)
  END TYPE t_nh_prog
  TYPE t_nh_diag
    REAL(wp), POINTER, CONTIGUOUS :: temp(:,:,:) => NULL(), pres(:,:,:) => NULL(), u(:,:,:) => NULL(), v(:,:,:) => NULL()
  END TYPE t_nh_diag
  TYPE t_nh_metrics
    REAL(wp), POINTER, CONTIGUOUS :: ddqz_z_full(:,:,:) => NULL(), z_mc(:,:,:) => NULL(), z_ifc(:,:,:) => NULL()
  END TYPE t_nh_metrics
END MODULE mo_nonhydro_types

MODULE mo_nwp_phy_types
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_nwp_phy_diag
    REAL(wp), POINTER, CONTIGUOUS :: cloud_num(:,:) => NULL(), hail_gsp_rate(:,:) => NULL(), kef_hail_s(:,:) => NULL(), &
         &                           wdur(:,:) => NULL(), dhail_mx(:,:) => NULL(), dhail_av(:,:) => NULL(), &
         &                           dhail_sd(:,:) => NULL(), acdnc(:,:,:) => NULL(), dhail(:,:,:) => NULL()
  END TYPE t_nwp_phy_diag
END MODULE mo_nwp_phy_types

MODULE mo_nonhydrostatic_config
  IMPLICIT NONE
  INTEGER :: kstart_moist(1) = 1
END MODULE mo_nonhydrostatic_config

MODULE mo_io_config
  USE mo_kind,           ONLY: wp
  USE mo_impl_constants, ONLY: max_echotop
  IMPLICIT NONE
  REAL(wp) :: wdur_min_hailcast = 900.0_wp
  TYPE t_echotop_meta
    INTEGER  :: nechotop = 0
    REAL(wp) :: dbzthresh(max_echotop) = -999.99_wp
  END TYPE t_echotop_meta
  TYPE(t_echotop_meta) :: echotop_meta(1)
END MODULE mo_io_config

! hailcast is not converted: the expected diameters of the five hail embryos stay what the caller put into dhail,
! so they are plain inputs of compute_hail_statistics (vote A4)
MODULE mo_diag_hailcast
  USE mo_kind,           ONLY: wp
  USE mo_model_domain,   ONLY: t_patch
  USE mo_nonhydro_types, ONLY: t_nh_prog, t_nh_diag, t_nh_metrics
  IMPLICIT NONE
CONTAINS
  SUBROUTINE hailstone_driver(ptr_patch, p_metrics, p_prog, p_prog_rcf, p_diag, wdur, topography_c, wdur_min, dhail)
    TYPE(t_patch),      INTENT(IN)    :: ptr_patch
    TYPE(t_nh_metrics), INTENT(IN)    :: p_metrics
    TYPE(t_nh_prog),    INTENT(IN)    :: p_prog, p_prog_rcf
    TYPE(t_nh_diag),    INTENT(IN)    :: p_diag
    REAL(wp),           INTENT(IN)    :: wdur(:,:), topography_c(:,:), wdur_min
    REAL(wp),           INTENT(INOUT) :: dhail(:,:,:)
  END SUBROUTINE hailstone_driver
END MODULE mo_diag_hailcast

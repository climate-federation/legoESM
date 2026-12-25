! Stand-ins for the ICON framework modules that mo_aes_phy_diag.f90 and its real
! neighbours (mo_aes_phy_dims, mo_aes_sfc_indices, mo_aes_cop_config) USE (vote B1/B2).
! They carry STORAGE and CONFIGURATION only, no arithmetic.  Names, kinds and ranks are
! ICON 2026.10's, so the real sources compile unchanged against them.

MODULE mo_exception        ! fortran-support: only what the three real neighbours call
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: message, message_text, print_value, finish
  CHARACTER(len=1000) :: message_text = ''
  INTERFACE print_value
    MODULE PROCEDURE print_real, print_int
  END INTERFACE print_value
CONTAINS
  SUBROUTINE message(name, text)
    CHARACTER(len=*), INTENT(in) :: name, text
  END SUBROUTINE message
  SUBROUTINE print_real(name, val)
    CHARACTER(len=*), INTENT(in) :: name
    REAL(wp), INTENT(in) :: val
  END SUBROUTINE print_real
  SUBROUTINE print_int(name, val)
    CHARACTER(len=*), INTENT(in) :: name
    INTEGER, INTENT(in) :: val
  END SUBROUTINE print_int
  SUBROUTINE finish(name, text)
    CHARACTER(len=*), INTENT(in) :: name, text
    WRITE (0, '(4a)') 'FINISH ', name, ': ', text
    ERROR STOP 1
  END SUBROUTINE finish
END MODULE mo_exception

MODULE mtime               ! mo_aes_cop_config imports OPERATOR(>) and never uses it
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_mtime_stub, OPERATOR(>)
  TYPE t_mtime_stub
    INTEGER :: i = 0
  END TYPE t_mtime_stub
  INTERFACE OPERATOR(>)
    MODULE PROCEDURE stub_gt
  END INTERFACE
CONTAINS
  LOGICAL FUNCTION stub_gt(a, b)
    TYPE(t_mtime_stub), INTENT(in) :: a, b
    stub_gt = a%i > b%i
  END FUNCTION stub_gt
END MODULE mtime

MODULE mo_vertical_coord_table   ! vct_a: read by eval_aes_cop_config only, which the oracle never calls
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
  REAL(wp), ALLOCATABLE :: vct_a(:)
END MODULE mo_vertical_coord_table

MODULE mo_parallel_config
  IMPLICIT NONE
  PUBLIC
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_run_config             ! mo_run_config.f90:61, :70, :121-126
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  PUBLIC
  INTEGER :: ntracer = 0
  INTEGER :: num_lev(max_dom) = 0
  INTEGER :: iqv = 0, iqc = 0, iqi = 0, iqg = 0, iqr = 0, iqs = 0
END MODULE mo_run_config

MODULE mo_sea_ice_nml            ! mo_sea_ice_nml.f90:65, on the real Tf_const
  USE mo_kind, ONLY: wp
  USE mo_physical_constants, ONLY: Tf_const
  IMPLICIT NONE
  PUBLIC
  REAL(wp) :: Tf = Tf_const
END MODULE mo_sea_ice_nml

MODULE mo_aes_vdf_config         ! imported by mo_aes_phy_diag, never referenced
  IMPLICIT NONE
  PUBLIC
  INTEGER :: aes_vdf_config = 0
END MODULE mo_aes_vdf_config

MODULE mo_aes_phy_memory         ! only the components mo_aes_phy_diag touches (mo_aes_phy_memory.f90:120-440, :570-579)
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_aes_phy_field, prm_field, t_aes_phy_tend, prm_tend, cdimissval
  TYPE t_aes_phy_field
    REAL(wp), POINTER :: &
      & qtrc_phy(:,:,:,:) => NULL(), mair(:,:,:) => NULL(), pfull(:,:,:) => NULL(), &
      & acdnc(:,:,:) => NULL(), seaice(:,:) => NULL(), cvair(:,:,:) => NULL(), &
      & q_phy(:,:,:) => NULL(), q_phy_vi(:,:) => NULL(), sftlf(:,:) => NULL(), &
      & sftgif(:,:) => NULL(), lsmask(:,:) => NULL(), alake(:,:) => NULL(), &
      & lake_ice_frc(:,:) => NULL(), ts_tile(:,:,:) => NULL(), frac_tile(:,:,:) => NULL()
  END TYPE t_aes_phy_field
  TYPE t_aes_phy_tend
    REAL(wp), POINTER :: qtrc_phy(:,:,:,:) => NULL()
  END TYPE t_aes_phy_tend
  TYPE(t_aes_phy_field), ALLOCATABLE, TARGET :: prm_field(:)
  TYPE(t_aes_phy_tend),  ALLOCATABLE, TARGET :: prm_tend(:)
  REAL(wp), SAVE :: cdimissval
END MODULE mo_aes_phy_memory

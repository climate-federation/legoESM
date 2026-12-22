! Framework dependencies for valid standalone CPU columns.
module mo_exception
  implicit none
contains
  subroutine finish(routine, diagnostic)
    character(*), intent(in) :: routine, diagnostic
    print *, routine, diagnostic
    error stop 1
  end subroutine
  subroutine message(routine, diagnostic)
    character(*), intent(in) :: routine, diagnostic
    print *, routine, diagnostic
  end subroutine
end module

module mo_fortran_tools
  implicit none
contains
  subroutine assert_acc_device_only(routine, lacc)
    character(*), intent(in) :: routine
    logical, intent(in) :: lacc
  end subroutine
end module

module mo_model_domain
  use mo_kind, only: wp
  implicit none
  type :: t_location
    real(wp) :: lon, lat
  end type
  type :: t_decomp
    integer, allocatable :: glb_index(:)
  end type
  type :: t_cells
    type(t_decomp) :: decomp_info
    type(t_location), allocatable :: center(:,:)
  end type
  type :: t_patch
    type(t_cells) :: cells
  end type
  type(t_patch) :: p_patch(1)
end module

module mo_math_constants
  use mo_kind, only: wp
  implicit none
  ! Used exclusively by the invalid-table-lookup diagnostic.
  real(wp), parameter :: rad2deg = 180._wp / acos(-1._wp)
end module

module mo_grid_config
  use mo_kind, only: wp
  implicit none
  real(wp) :: grid_angular_velocity
end module

module mo_nh_testcases_nml
  use mo_kind, only: wp
  implicit none
  real(wp) :: ufric, shflx, lhflx
  integer :: isrfc_type
end module

module mo_sleve_config
  use mo_kind, only: wp
  implicit none
  real(wp) :: top_height
end module

module mo_run_config
  implicit none
  integer :: iforcing
end module

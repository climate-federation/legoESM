! Minimal CESM/CAM support stubs for the standalone gw_rdg oracle.  None of
! them touch the gravity-wave numerics:
!   shr_kind_mod  - shr_kind_r8 = selected_real_kind(12), exactly as cime.
!   shr_const_mod - shr_const_pi = 3.14159265358979323846, exactly as cime.
!   shr_log_mod / shr_sys_mod / cam_abortutils / cam_logfile - error paths.
!   spmd_utils    - single task: masterproc; the external mpi_bcast that
!                   gw_rdg_readnl calls is a no-op (one task).
!   namelist_utils/units - find_group_name rewinds (the Fortran namelist READ
!                   itself searches for the group), unit numbers fixed.
module shr_kind_mod
  implicit none
  integer, parameter :: shr_kind_r8 = selected_real_kind(12)
  integer, parameter :: shr_kind_cl = 256
end module shr_kind_mod
module shr_const_mod
  use shr_kind_mod, only: r8 => shr_kind_r8
  implicit none
  real(r8), parameter :: shr_const_pi = 3.14159265358979323846_r8
end module shr_const_mod
module shr_log_mod
  implicit none
contains
  function shr_log_errMsg(file, line) result(msg)
    character(len=*), intent(in) :: file
    integer, intent(in) :: line
    character(len=512) :: msg
    write(msg,'(a,":",i0)') trim(file), line
  end function shr_log_errMsg
end module shr_log_mod
module shr_sys_mod
  implicit none
contains
  subroutine shr_sys_abort(msg)
    character(len=*), intent(in), optional :: msg
    if (present(msg)) write(*,*) 'ABORT: ', trim(msg)
    stop 1
  end subroutine shr_sys_abort
end module shr_sys_mod
module cam_abortutils
  implicit none
contains
  subroutine endrun(msg)
    character(len=*), intent(in), optional :: msg
    if (present(msg)) write(*,*) 'ENDRUN: ', trim(msg)
    stop 1
  end subroutine endrun
end module cam_abortutils
module cam_logfile
  implicit none
  integer :: iulog = 6
end module cam_logfile
module spmd_utils
  use shr_kind_mod, only: r8 => shr_kind_r8
  implicit none
  logical, parameter :: masterproc = .true.
  integer, parameter :: mpicom = 0, masterprocid = 0
  integer, parameter :: mpi_real8 = 1, mpi_logical = 2
end module spmd_utils
module namelist_utils
  implicit none
contains
  subroutine find_group_name(unit, group, status)
    integer, intent(in) :: unit
    character(len=*), intent(in) :: group
    integer, intent(out) :: status
    rewind(unit)
    status = 0
  end subroutine find_group_name
end module namelist_utils
module units
  implicit none
contains
  integer function getunit()
    getunit = 71
  end function getunit
  subroutine freeunit(u)
    integer, intent(in) :: u
  end subroutine freeunit
end module units
! gw_rdg_readnl calls mpi_bcast through an implicit interface (CAM gets it
! from the MPI library); one task, so it only reports success.
subroutine mpi_bcast(buf, n, dtype, root, comm, ierr)
  implicit none
  type(*) :: buf
  integer, intent(in) :: n, dtype, root, comm
  integer, intent(out) :: ierr
  ierr = 0
end subroutine mpi_bcast

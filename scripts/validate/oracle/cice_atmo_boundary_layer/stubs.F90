! STUBS for CICE infrastructure needed to compile ice_atmo.F90 standalone.
! None of these touch the numerics of atmo_boundary_layer.
module ice_blocks
  integer, parameter :: nx_block = 1, ny_block = 1
end module ice_blocks

module ice_domain_size
  integer, parameter :: max_blocks = 1, n_iso = 0, max_iso = 3
end module ice_domain_size

module ice_fileunits
  integer :: nu_diag = 6
end module ice_fileunits

module ice_communicate
  integer :: my_task = 0, master_task = 0
end module ice_communicate

module ice_exit
contains
  subroutine abort_ice(msg)
    character(len=*), intent(in) :: msg
    write(*,*) 'ABORT_ICE: ', trim(msg)
    stop 99
  end subroutine abort_ice
end module ice_exit

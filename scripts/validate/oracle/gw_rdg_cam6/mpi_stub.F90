! Serial stand-in for the broadcasts in gw_rdg_readnl (the values are already
! set on the only process).
subroutine mpi_bcast(buf, n, typ, root, comm, ierr)
  implicit none
  integer :: buf(*), n, typ, root, comm, ierr
  ierr = 0
end subroutine mpi_bcast

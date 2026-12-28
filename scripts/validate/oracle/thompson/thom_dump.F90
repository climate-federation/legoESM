! Write-only dump buffers for the instrumented oracle copy (patch_dump.py,
! which holds the names of the ndmp arrays).
module thom_dump
  implicit none
  integer, parameter :: ndmp = 74
  real, allocatable :: dmp(:,:,:)
  real, allocatable :: dmp_ppt(:,:)
end module thom_dump

! Stand-ins for the ICON framework modules that mo_bc_aeropt_splumes.f90 and
! mo_bc_aeropt_splumes_opt.f90 USE (RULES.md O2-O4; votes D2, D3).  They carry storage and
! hand-over only: no arithmetic of the scheme, no calendar.  mo_kind (ICON) and
! mo_math_constants (libiconmath) are the real files.

! ICON: finish() aborts the model.  Here: message on stderr, then ERROR STOP (exit status 1).
MODULE mo_exception
  IMPLICIT NONE
  PUBLIC
CONTAINS
  SUBROUTINE finish(name, text)
    CHARACTER(LEN=*), INTENT(IN) :: name, text
    WRITE (0, '(4a)') 'FINISH ', name, ': ', text
    ERROR STOP 1
  END SUBROUTINE finish
END MODULE mo_exception

! The "file": named variables put there by the oracle wrapper before ICON's setup routines
! run.  A variable keeps the dimensions the netCDF Fortran interface would report (the file's
! dimension order reversed) and the file's data order, exactly as
! mo_read_netcdf_broadcast_2.f90:762-824 allocates and fills alloc_array.
MODULE mo_read_interface
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: openInputFile, closeFile, read_1D, read_bcast_real_2D, read_bcast_real_3D
  PUBLIC :: shim_put_var, shim_dim_years
  TYPE t_var
    CHARACTER(LEN=32) :: name = ''
    INTEGER :: rank = 0, dims(3) = 1
    REAL(wp), ALLOCATABLE :: v(:)
  END TYPE t_var
  INTEGER, PARAMETER :: max_vars = 32, the_file = 71
  TYPE(t_var), SAVE :: vars(max_vars)
  INTEGER, SAVE :: nvars = 0, shim_dim_years = -1
  LOGICAL, SAVE :: is_open = .FALSE.
CONTAINS
  SUBROUTINE shim_put_var(name, rank, dims, values)
    CHARACTER(LEN=*), INTENT(IN) :: name
    INTEGER, INTENT(IN) :: rank, dims(3)
    REAL(wp), INTENT(IN) :: values(:)
    INTEGER :: i
    IF (SIZE(values) /= PRODUCT(dims(1:rank))) ERROR STOP 'shim: dimensions do not match the number of values'
    DO i = 1, nvars
      IF (vars(i)%name == name) EXIT
    END DO
    IF (i > max_vars) ERROR STOP 'shim: too many variables'
    nvars = MAX(nvars, i)
    vars(i)%name = name
    vars(i)%rank = rank
    vars(i)%dims = dims
    vars(i)%v = values
  END SUBROUTINE shim_put_var

  FUNCTION find(file_id, name, rank) RESULT(i)
    INTEGER, INTENT(IN) :: file_id, rank
    CHARACTER(LEN=*), INTENT(IN) :: name
    INTEGER :: i
    IF (file_id /= the_file .OR. .NOT. is_open) ERROR STOP 'shim: read from a file that is not open'
    DO i = 1, nvars
      IF (vars(i)%name == name) EXIT
    END DO
    IF (i > nvars) THEN
      WRITE (0, '(2a)') 'shim: no variable ', name
      ERROR STOP 2
    END IF
    IF (vars(i)%rank /= rank) ERROR STOP 'shim: variable has another rank'
  END FUNCTION find

  SUBROUTINE openInputFile(file_id, filename)
    INTEGER, INTENT(OUT) :: file_id
    CHARACTER(LEN=*), INTENT(IN) :: filename
    IF (TRIM(filename) /= 'MACv2.0-SP_v1.nc') ERROR STOP 'shim: unexpected input file name'
    file_id = the_file
    is_open = .TRUE.
  END SUBROUTINE openInputFile

  SUBROUTINE closeFile(file_id)
    INTEGER, INTENT(IN) :: file_id
    IF (file_id /= the_file .OR. .NOT. is_open) ERROR STOP 'shim: close of a file that is not open'
    is_open = .FALSE.
  END SUBROUTINE closeFile

  SUBROUTINE read_1D(file_id, variable_name, alloc_array)
    INTEGER, INTENT(IN) :: file_id
    CHARACTER(LEN=*), INTENT(IN) :: variable_name
    REAL(wp), ALLOCATABLE, INTENT(OUT) :: alloc_array(:)
    INTEGER :: i
    i = find(file_id, variable_name, 1)
    ALLOCATE (alloc_array(vars(i)%dims(1)))
    alloc_array = vars(i)%v
  END SUBROUTINE read_1D

  SUBROUTINE read_bcast_real_2D(file_id, variable_name, alloc_array)
    INTEGER, INTENT(IN) :: file_id
    CHARACTER(LEN=*), INTENT(IN) :: variable_name
    REAL(wp), ALLOCATABLE, INTENT(OUT) :: alloc_array(:,:)
    INTEGER :: i
    i = find(file_id, variable_name, 2)
    ALLOCATE (alloc_array(vars(i)%dims(1), vars(i)%dims(2)))
    alloc_array = RESHAPE(vars(i)%v, vars(i)%dims(1:2))
  END SUBROUTINE read_bcast_real_2D

  SUBROUTINE read_bcast_real_3D(file_id, variable_name, alloc_array)
    INTEGER, INTENT(IN) :: file_id
    CHARACTER(LEN=*), INTENT(IN) :: variable_name
    REAL(wp), ALLOCATABLE, INTENT(OUT) :: alloc_array(:,:,:)
    INTEGER :: i
    i = find(file_id, variable_name, 3)
    ALLOCATE (alloc_array(vars(i)%dims(1), vars(i)%dims(2), vars(i)%dims(3)))
    alloc_array = RESHAPE(vars(i)%v, vars(i)%dims)
  END SUBROUTINE read_bcast_real_3D
END MODULE mo_read_interface

MODULE mo_read_netcdf_broadcast_2
  USE mo_read_interface, ONLY: shim_dim_years
  IMPLICIT NONE
  PUBLIC
CONTAINS
  FUNCTION netcdf_dimlen(file_id, dim_name) RESULT(res)
    INTEGER, INTENT(IN) :: file_id
    CHARACTER(LEN=*), INTENT(IN) :: dim_name
    INTEGER :: res
    IF (dim_name /= 'years' .OR. shim_dim_years < 0) ERROR STOP 'shim: unexpected dimension'
    res = shim_dim_years
  END FUNCTION netcdf_dimlen
END MODULE mo_read_netcdf_broadcast_2

! One domain, one block.  Only cells%center(jl,jb)%lon/%lat [rad] is read.
MODULE mo_model_domain
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
  TYPE t_geographical_coordinates
    REAL(wp) :: lon, lat
  END TYPE t_geographical_coordinates
  TYPE t_grid_cells
    TYPE(t_geographical_coordinates), ALLOCATABLE :: center(:,:)
  END TYPE t_grid_cells
  TYPE t_patch
    TYPE(t_grid_cells) :: cells
  END TYPE t_patch
  TYPE(t_patch), TARGET, SAVE :: p_patch(1)
END MODULE mo_model_domain

MODULE mo_fortran_tools
  IMPLICIT NONE
  PUBLIC
CONTAINS
  SUBROUTINE assert_acc_device_only(routine_name, lacc)
    CHARACTER(LEN=*), INTENT(IN) :: routine_name
    LOGICAL, OPTIONAL, INTENT(IN) :: lacc
  END SUBROUTINE assert_acc_device_only
END MODULE mo_fortran_tools

! libmtime is not in this checkout.  The calendar is NOT part of the oracle: a datetime carries
! the year and the three calendar numbers the scheme asks for, supplied by the caller.
MODULE mtime
  USE ISO_C_BINDING, ONLY: c_int, c_int64_t
  IMPLICIT NONE
  PUBLIC
  TYPE date
    INTEGER(c_int64_t) :: year = 0
  END TYPE date
  TYPE datetime
    TYPE(date) :: date
    INTEGER(c_int) :: stub_day_of_year = 0, stub_days_in_year = 0, stub_seconds_in_day = 0
  END TYPE datetime
CONTAINS
  FUNCTION getDayOfYearFromDateTime(dt) RESULT(n)
    TYPE(datetime), INTENT(IN) :: dt
    INTEGER(c_int) :: n
    n = dt%stub_day_of_year
  END FUNCTION getDayOfYearFromDateTime
  FUNCTION getNoOfDaysInYearDateTime(dt) RESULT(n)
    TYPE(datetime), INTENT(IN) :: dt
    INTEGER(c_int) :: n
    n = dt%stub_days_in_year
  END FUNCTION getNoOfDaysInYearDateTime
  FUNCTION getNoOfSecondsElapsedInDayDateTime(dt) RESULT(n)
    TYPE(datetime), INTENT(IN) :: dt
    INTEGER(c_int) :: n
    n = dt%stub_seconds_in_day
  END FUNCTION getNoOfSecondsElapsedInDayDateTime
  SUBROUTINE deallocateDatetime(dt)
    TYPE(datetime), POINTER :: dt
  END SUBROUTINE deallocateDatetime
END MODULE mtime

! Imported by the scheme files but never referenced in them: symbols only.
MODULE mo_atm_phy_nwp_config
  IMPLICIT NONE
  PUBLIC
  INTEGER :: atm_phy_nwp_config = 0
END MODULE mo_atm_phy_nwp_config

MODULE mo_mpi
  IMPLICIT NONE
  PUBLIC
  INTEGER :: p_io = 0, p_comm_work = 0, p_bcast = 0
END MODULE mo_mpi

! AES storage: ICON's own declarations (prepare.py copies mo_bc_aeropt_splumes_memory.f90
! :45-54 and :57-61 byte for byte into the include file).
MODULE mo_bc_aeropt_splumes_memory
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PUBLIC
#include "splumes_memory_decl.inc"
END MODULE mo_bc_aeropt_splumes_memory

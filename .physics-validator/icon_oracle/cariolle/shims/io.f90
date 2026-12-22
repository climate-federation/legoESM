! In-memory stand-ins for the only reads performed by mo_lcariolle:64-112.
MODULE mo_read_interface
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp), ALLOCATABLE :: table(:, :, :, :), lat(:), pressure_hpa(:)
CONTAINS
  SUBROUTINE openInputFile(id, name)
    INTEGER, INTENT(OUT) :: id
    CHARACTER(*), INTENT(IN) :: name
    IF (name /= 'cariolle_coeff.nc') ERROR STOP 'unexpected Cariolle input filename'
    id = 1
  END SUBROUTINE

  SUBROUTINE read_1d(id, name, fill_array)
    INTEGER, INTENT(IN) :: id
    CHARACTER(*), INTENT(IN) :: name
    REAL(wp), INTENT(OUT) :: fill_array(:)
    IF (id /= 1) ERROR STOP 'unexpected Cariolle file handle'
    SELECT CASE (name)
    CASE ('lat')
      fill_array = lat
    CASE ('plev')
      fill_array = pressure_hpa
    CASE DEFAULT
      ERROR STOP 'unexpected Cariolle 1D field'
    END SELECT
  END SUBROUTINE

  SUBROUTINE read_bcast_REAL_3D(id, name, fill_array)
    INTEGER, INTENT(IN) :: id
    CHARACTER(*), INTENT(IN) :: name
    REAL(wp), INTENT(OUT) :: fill_array(:,:,:)
    INTEGER :: i
    IF (id /= 1 .OR. name(1:1) /= 'a') ERROR STOP 'unexpected Cariolle 3D field'
    READ(name(2:), *) i
    fill_array = table(:,:,:,i)
  END SUBROUTINE

  SUBROUTINE closeFile(id)
    INTEGER, INTENT(IN) :: id
    IF (id /= 1) ERROR STOP 'unexpected Cariolle close'
    DEALLOCATE(table, lat, pressure_hpa)
  END SUBROUTINE
END MODULE

MODULE mo_fortran_tools
  IMPLICIT NONE
CONTAINS
  SUBROUTINE set_acc_host_or_device(on_device, requested)
    LOGICAL, INTENT(OUT) :: on_device
    LOGICAL, OPTIONAL, INTENT(IN) :: requested
    on_device = .FALSE.
  END SUBROUTINE
END MODULE

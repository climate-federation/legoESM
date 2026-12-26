! Stand-ins for the ICON framework modules that mo_bc_aeropt_kinne.f90 USEs (RULES.md O2, vote 1 Q2).
! They carry STORAGE and in-memory I/O only, no arithmetic: the "files" are arrays handed over by the
! wrapper, already in ICON's memory layout (nproma, levels, blocks, 12 monthly records), and the reads copy
! the requested records.  Names, argument lists and keywords are those of ICON 7de853356c, so the real
! mo_bc_aeropt_kinne.f90 compiles and runs unchanged against them.  Real ICON code is used for mo_kind,
! mo_impl_constants (max_dom, on_cells), mo_bcs_time_interpolation and the mtime library.
MODULE mo_model_domain
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_patch
  TYPE t_patch
    INTEGER :: id = 1
    INTEGER :: nblks_c = 1
  END TYPE t_patch
END MODULE mo_model_domain

MODULE mo_grid_config
  IMPLICIT NONE
  INTEGER :: n_dom = 1
END MODULE mo_grid_config

MODULE mo_parallel_config
  IMPLICIT NONE
  INTEGER :: nproma = 0
END MODULE mo_parallel_config

MODULE mo_io_config
  IMPLICIT NONE
  INTEGER :: default_read_method = 2   ! configure_model/mo_io_config.f90:248
END MODULE mo_io_config

MODULE mo_exception
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: finish, message, message_text
  CHARACTER(len=1024) :: message_text = ''
CONTAINS
  SUBROUTINE message(name, text)
    CHARACTER(len=*), INTENT(IN) :: name, text
    WRITE (*, '(4a)') 'ICON message ', TRIM(name), ': ', TRIM(text)
  END SUBROUTINE message
  SUBROUTINE finish(name, text)
    CHARACTER(len=*), INTENT(IN) :: name, text
    WRITE (*, '(4a)') 'ICON finish ', TRIM(name), ': ', TRIM(text)
    ERROR STOP 'ICON finish'
  END SUBROUTINE finish
END MODULE mo_exception

MODULE mo_time_config
  USE mtime, ONLY: datetime
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: t_time_config, time_config
  TYPE t_time_config   ! configure_model/mo_time_config.f90:86-87
    TYPE(datetime), POINTER :: tc_startdate => NULL()
    TYPE(datetime), POINTER :: tc_stopdate  => NULL()
  END TYPE t_time_config
  TYPE(t_time_config), TARGET, SAVE :: time_config
END MODULE mo_time_config

MODULE mo_timer
  IMPLICIT NONE
  LOGICAL :: ltimer = .FALSE.
  INTEGER :: timer_coupling = 0
CONTAINS
  SUBROUTINE timer_start(timer)
    INTEGER, INTENT(IN) :: timer
  END SUBROUTINE timer_start
  SUBROUTINE timer_stop(timer)
    INTEGER, INTENT(IN) :: timer
  END SUBROUTINE timer_stop
END MODULE mo_timer

MODULE mo_fortran_tools
  IMPLICIT NONE
CONTAINS
  ! libfortran-support mo_fortran_tools.F90:2941-2951 without _OPENACC
  PURE SUBROUTINE set_acc_host_or_device(lzacc, lacc)
    LOGICAL, INTENT(OUT) :: lzacc
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
    lzacc = .FALSE.
  END SUBROUTINE set_acc_host_or_device
END MODULE mo_fortran_tools

! In-memory replacement of the netCDF reads of mo_bc_aeropt_kinne.f90:806-808, :828-846.
MODULE mo_read_interface
  USE mo_kind,           ONLY: wp
  USE mo_model_domain,   ONLY: t_patch
  USE mo_impl_constants, ONLY: on_cells
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: openInputFile, closeFile, on_cells, t_stream_id, read_0D_real, read_3D_time
  PUBLIC :: stub_add_file

  TYPE t_stream_id
    INTEGER :: file_id = 0
  END TYPE t_stream_id

  TYPE t_mem_file
    CHARACTER(len=128) :: name = ''
    CHARACTER(len=32)  :: profile_name = ''
    REAL(wp), ALLOCATABLE :: aod(:,:,:,:), ssa(:,:,:,:), asy(:,:,:,:)   ! (nproma, bands, blocks, 12)
    REAL(wp), ALLOCATABLE :: profile(:,:,:,:)                           ! (nproma, levels, blocks, 12)
    REAL(wp) :: delta_z = 0._wp
  END TYPE t_mem_file

  INTEGER, PARAMETER :: max_files = 8
  TYPE(t_mem_file), SAVE :: files(max_files)
  INTEGER, SAVE :: nfiles = 0

  INTERFACE openInputFile
    MODULE PROCEDURE open_dist
    MODULE PROCEDURE open_bcast
  END INTERFACE openInputFile
  INTERFACE closeFile
    MODULE PROCEDURE close_dist
    MODULE PROCEDURE close_bcast
  END INTERFACE closeFile
CONTAINS
  SUBROUTINE stub_add_file(name, profile_name, aod, ssa, asy, profile, delta_z)
    CHARACTER(len=*), INTENT(IN) :: name, profile_name
    REAL(wp), INTENT(IN) :: aod(:,:,:,:), ssa(:,:,:,:), asy(:,:,:,:), profile(:,:,:,:), delta_z
    IF (nfiles == max_files) ERROR STOP 'stub: too many files'
    nfiles = nfiles + 1
    files(nfiles)%name = name
    files(nfiles)%profile_name = profile_name
    files(nfiles)%aod = aod
    files(nfiles)%ssa = ssa
    files(nfiles)%asy = asy
    files(nfiles)%profile = profile
    files(nfiles)%delta_z = delta_z
  END SUBROUTINE stub_add_file

  INTEGER FUNCTION find_file(filename)
    CHARACTER(len=*), INTENT(IN) :: filename
    DO find_file = 1, nfiles
      IF (TRIM(ADJUSTL(filename)) == TRIM(files(find_file)%name)) RETURN
    END DO
    WRITE (*, '(2a)') 'stub: no in-memory file named ', TRIM(filename)
    ERROR STOP 'stub: unexpected file name'
  END FUNCTION find_file

  SUBROUTINE open_dist(stream_id, filename, patch, input_method)
    TYPE(t_stream_id), INTENT(OUT) :: stream_id
    CHARACTER(len=*), INTENT(IN) :: filename
    TYPE(t_patch), TARGET, INTENT(IN) :: patch
    INTEGER, OPTIONAL, INTENT(IN) :: input_method
    stream_id%file_id = find_file(filename)
  END SUBROUTINE open_dist

  SUBROUTINE open_bcast(stream_id, filename)
    INTEGER, INTENT(OUT) :: stream_id
    CHARACTER(len=*), INTENT(IN) :: filename
    stream_id = find_file(filename)
  END SUBROUTINE open_bcast

  SUBROUTINE close_dist(stream_id)
    TYPE(t_stream_id), INTENT(INOUT) :: stream_id
    stream_id%file_id = 0
  END SUBROUTINE close_dist

  SUBROUTINE close_bcast(file_id)
    INTEGER, INTENT(IN) :: file_id
  END SUBROUTINE close_bcast

  REAL(wp) FUNCTION read_0D_real(file_id, variable_name)
    INTEGER, INTENT(IN) :: file_id
    CHARACTER(len=*), INTENT(IN) :: variable_name
    IF (variable_name /= 'delta_z') ERROR STOP 'stub: unexpected scalar'
    read_0D_real = files(file_id)%delta_z
  END FUNCTION read_0D_real

  ! fill_array(nproma, levels, blocks, time), io/shared/mo_read_interface.f90:1550
  SUBROUTINE read_3D_time(stream_id, location, variable_name, fill_array, start_timestep, end_timestep, &
    &                     levelsDimName)
    TYPE(t_stream_id), INTENT(INOUT) :: stream_id
    INTEGER, INTENT(IN) :: location
    CHARACTER(len=*), INTENT(IN) :: variable_name
    REAL(wp), INTENT(INOUT) :: fill_array(:,:,:,:)
    INTEGER, INTENT(IN) :: start_timestep, end_timestep
    CHARACTER(len=*), INTENT(IN) :: levelsDimName
    IF (location /= on_cells) ERROR STOP 'stub: location is not on_cells'
    IF (start_timestep < 1 .OR. end_timestep > 12 .OR. end_timestep < start_timestep) &
      & ERROR STOP 'stub: record range outside 1..12'
    ASSOCIATE (f => files(stream_id%file_id))
      IF (variable_name == 'aod') THEN
        CALL copy_records(f%aod, 'lnwl')
      ELSE IF (variable_name == 'ssa') THEN
        CALL copy_records(f%ssa, 'lnwl')
      ELSE IF (variable_name == 'asy') THEN
        CALL copy_records(f%asy, 'lnwl')
      ELSE IF (variable_name == TRIM(f%profile_name)) THEN
        CALL copy_records(f%profile, 'lev')
      ELSE
        ERROR STOP 'stub: unexpected variable'
      END IF
    END ASSOCIATE
  CONTAINS
    SUBROUTINE copy_records(src, dimname)
      REAL(wp), INTENT(IN) :: src(:,:,:,:)
      CHARACTER(len=*), INTENT(IN) :: dimname
      IF (levelsDimName /= dimname) ERROR STOP 'stub: unexpected level dimension name'
      IF (ANY(SHAPE(fill_array) /= [SIZE(src, 1), SIZE(src, 2), SIZE(src, 3), end_timestep - start_timestep + 1])) &
        & ERROR STOP 'stub: shape of fill_array'
      fill_array(:,:,:,:) = src(:,:,:,start_timestep:end_timestep)
    END SUBROUTINE copy_records
  END SUBROUTINE read_3D_time
END MODULE mo_read_interface

! In-memory replacement of the YAC receive of coupling/mo_atmo_aero_provider_coupling.f90:113-211:
! the ten coupled fields are copied into month slot 1, as cpl_get_field does (X(:,1:n,:,1)).
MODULE mo_atmo_aero_provider_coupling
  USE mo_kind,         ONLY: wp
  USE mo_model_domain, ONLY: t_patch
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: couple_atmo_to_aero_provider, stub_set_coupler_fields
  REAL(wp), ALLOCATABLE, SAVE :: c_aod_f_s(:,:,:), c_ssa_f_s(:,:,:), c_asy_f_s(:,:,:), c_aod_c_s(:,:,:), &
    & c_ssa_c_s(:,:,:), c_asy_c_s(:,:,:), c_aod_c_f(:,:,:), c_ssa_c_f(:,:,:), c_z_f(:,:,:), c_z_c(:,:,:)
CONTAINS
  SUBROUTINE stub_set_coupler_fields(aod_f_s, ssa_f_s, asy_f_s, aod_c_s, ssa_c_s, asy_c_s, aod_c_f, ssa_c_f, &
    &                                z_km_aer_f_mo, z_km_aer_c_mo)
    REAL(wp), INTENT(IN) :: aod_f_s(:,:,:), ssa_f_s(:,:,:), asy_f_s(:,:,:), aod_c_s(:,:,:), ssa_c_s(:,:,:), &
      & asy_c_s(:,:,:), aod_c_f(:,:,:), ssa_c_f(:,:,:), z_km_aer_f_mo(:,:,:), z_km_aer_c_mo(:,:,:)
    c_aod_f_s = aod_f_s
    c_ssa_f_s = ssa_f_s
    c_asy_f_s = asy_f_s
    c_aod_c_s = aod_c_s
    c_ssa_c_s = ssa_c_s
    c_asy_c_s = asy_c_s
    c_aod_c_f = aod_c_f
    c_ssa_c_f = ssa_c_f
    c_z_f = z_km_aer_f_mo
    c_z_c = z_km_aer_c_mo
  END SUBROUTINE stub_set_coupler_fields

  SUBROUTINE couple_atmo_to_aero_provider(p_patch, aod_f_s, ssa_f_s, asy_f_s, aod_c_s, ssa_c_s, asy_c_s, &
    &                                     aod_c_f, ssa_c_f, z_km_aer_f_mo, z_km_aer_c_mo)
    TYPE(t_patch), INTENT(IN) :: p_patch
    REAL(wp), TARGET, INTENT(INOUT) :: aod_f_s(:,:,:,:), ssa_f_s(:,:,:,:), asy_f_s(:,:,:,:), aod_c_s(:,:,:,:), &
      & ssa_c_s(:,:,:,:), asy_c_s(:,:,:,:), aod_c_f(:,:,:,:), ssa_c_f(:,:,:,:), z_km_aer_f_mo(:,:,:,:), &
      & z_km_aer_c_mo(:,:,:,:)
    IF (.NOT. ALLOCATED(c_aod_f_s)) ERROR STOP 'stub: coupler fields not set'
    CALL put(aod_f_s, c_aod_f_s)
    CALL put(ssa_f_s, c_ssa_f_s)
    CALL put(asy_f_s, c_asy_f_s)
    CALL put(aod_c_s, c_aod_c_s)
    CALL put(ssa_c_s, c_ssa_c_s)
    CALL put(asy_c_s, c_asy_c_s)
    CALL put(aod_c_f, c_aod_c_f)
    CALL put(ssa_c_f, c_ssa_c_f)
    CALL put(z_km_aer_f_mo, c_z_f)
    CALL put(z_km_aer_c_mo, c_z_c)
  CONTAINS
    SUBROUTINE put(dst, src)
      REAL(wp), INTENT(INOUT) :: dst(:,:,:,:)
      REAL(wp), INTENT(IN) :: src(:,:,:)
      IF (ANY(SHAPE(dst) /= [SIZE(src, 1), SIZE(src, 2), SIZE(src, 3), 1])) ERROR STOP 'stub: shape of coupled field'
      dst(:,:,:,1) = src
    END SUBROUTINE put
  END SUBROUTINE couple_atmo_to_aero_provider
END MODULE mo_atmo_aero_provider_coupling

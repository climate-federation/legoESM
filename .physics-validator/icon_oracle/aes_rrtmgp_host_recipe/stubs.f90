! Stand-ins (oracle build only) for everything the six ICON radiation-host files USE that this
! oracle must not or cannot compile: the RTE+RRTMGP library (coordinator rule: never compile or
! call it), ICON framework modules, and producers that belong to other schemes (ozone remap,
! aerosol optics).  They hold STORAGE only.  A stub either RECORDS what the host passes in
! (oracle_store keep), HANDS BACK fixture-supplied arrays (oracle_store fetch) or does nothing,
! and appends its name to a call log.  No arithmetic of the scheme is in this file.
MODULE oracle_store
  USE ISO_C_BINDING, ONLY: c_double
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: keep, fetch, have, find, scalar, store_clear, log_call, new_block, bkey, itoa
  PUBLIC :: t_slot, slot, nslot, call_log, sentinel, iblock, n_rte_lw, n_rte_sw, n_incr
  INTEGER, PARAMETER :: nmax = 1024, klen = 48
  REAL(c_double), PARAMETER :: sentinel = -7777.0_c_double   ! pre-fill of every output (vote V7)
  TYPE t_slot
    CHARACTER(len=klen) :: key = ''
    INTEGER :: rank = 0
    INTEGER :: shp(3) = 0
    REAL(c_double), ALLOCATABLE :: v(:)
  END TYPE t_slot
  TYPE(t_slot), SAVE :: slot(nmax)
  INTEGER, SAVE :: nslot = 0
  CHARACTER(len=16000), SAVE :: call_log = ''
  ! iblock counts the rte_rrtmgp_interface_onBlock calls of one driver call (column chunks);
  ! the other counters number the library calls inside one block.
  INTEGER, SAVE :: iblock = 0, n_rte_lw = 0, n_rte_sw = 0, n_incr = 0
  INTERFACE keep
    MODULE PROCEDURE keep1, keep2, keep3
  END INTERFACE keep
  INTERFACE fetch
    MODULE PROCEDURE fetch1, fetch2, fetch3
  END INTERFACE fetch
CONTAINS
  INTEGER FUNCTION find(key)
    CHARACTER(len=*), INTENT(IN) :: key
    INTEGER :: i
    find = 0
    DO i = 1, nslot
      IF (slot(i)%key == key) THEN
        find = i
        RETURN
      END IF
    END DO
  END FUNCTION find

  LOGICAL FUNCTION have(key)
    CHARACTER(len=*), INTENT(IN) :: key
    have = find(key) > 0
  END FUNCTION have

  SUBROUTINE put_slot(key, flat, shp)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double), INTENT(IN) :: flat(:)
    INTEGER, INTENT(IN) :: shp(:)
    INTEGER :: i
    IF (LEN_TRIM(key) > klen) THEN
      WRITE(0, '(2a)') 'oracle_store: key too long: ', key
      ERROR STOP 1
    END IF
    i = find(key)
    IF (i == 0) THEN
      IF (nslot == nmax) ERROR STOP 'oracle_store: full'
      nslot = nslot + 1
      i = nslot
      slot(i)%key = key
    END IF
    IF (ALLOCATED(slot(i)%v)) DEALLOCATE(slot(i)%v)
    ALLOCATE(slot(i)%v(SIZE(flat)))
    slot(i)%v = flat
    slot(i)%rank = SIZE(shp)
    slot(i)%shp = 0
    slot(i)%shp(1:SIZE(shp)) = shp
  END SUBROUTINE put_slot

  SUBROUTINE keep1(key, a)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double), INTENT(IN) :: a(:)
    CALL put_slot(key, a, SHAPE(a))
  END SUBROUTINE keep1

  SUBROUTINE keep2(key, a)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double), INTENT(IN) :: a(:,:)
    CALL put_slot(key, RESHAPE(a, [SIZE(a)]), SHAPE(a))
  END SUBROUTINE keep2

  SUBROUTINE keep3(key, a)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double), INTENT(IN) :: a(:,:,:)
    CALL put_slot(key, RESHAPE(a, [SIZE(a)]), SHAPE(a))
  END SUBROUTINE keep3

  INTEGER FUNCTION need(key, shp)
    CHARACTER(len=*), INTENT(IN) :: key
    INTEGER, INTENT(IN) :: shp(:)
    need = find(key)
    IF (need == 0) THEN
      WRITE(0, '(2a)') 'oracle_store: missing key ', key
      ERROR STOP 1
    END IF
    IF (slot(need)%rank /= SIZE(shp)) THEN
      WRITE(0, '(2a,2i4)') 'oracle_store: rank mismatch for ', key, slot(need)%rank, SIZE(shp)
      ERROR STOP 1
    END IF
    IF (ANY(slot(need)%shp(1:SIZE(shp)) /= shp)) THEN
      WRITE(0, '(2a,6i8)') 'oracle_store: shape mismatch for ', key, slot(need)%shp(1:SIZE(shp)), shp
      ERROR STOP 1
    END IF
  END FUNCTION need

  SUBROUTINE fetch1(key, a)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double), INTENT(INOUT) :: a(:)
    INTEGER :: i
    i = need(key, SHAPE(a))
    a = slot(i)%v
  END SUBROUTINE fetch1

  SUBROUTINE fetch2(key, a)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double), INTENT(INOUT) :: a(:,:)
    INTEGER :: i
    i = need(key, SHAPE(a))
    a = RESHAPE(slot(i)%v, SHAPE(a))
  END SUBROUTINE fetch2

  SUBROUTINE fetch3(key, a)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double), INTENT(INOUT) :: a(:,:,:)
    INTEGER :: i
    i = need(key, SHAPE(a))
    a = RESHAPE(slot(i)%v, SHAPE(a))
  END SUBROUTINE fetch3

  REAL(c_double) FUNCTION scalar(key)
    CHARACTER(len=*), INTENT(IN) :: key
    REAL(c_double) :: t(1)
    CALL fetch1(key, t)
    scalar = t(1)
  END FUNCTION scalar

  SUBROUTINE store_clear()
    INTEGER :: i
    DO i = 1, nslot
      slot(i)%key = ''
      slot(i)%rank = 0
      slot(i)%shp = 0
      IF (ALLOCATED(slot(i)%v)) DEALLOCATE(slot(i)%v)
    END DO
    nslot = 0
    call_log = ''
    iblock = 0
    n_rte_lw = 0
    n_rte_sw = 0
    n_incr = 0
  END SUBROUTINE store_clear

  SUBROUTINE log_call(name)
    CHARACTER(len=*), INTENT(IN) :: name
    IF (LEN_TRIM(call_log) + LEN_TRIM(name) + 1 > LEN(call_log)) ERROR STOP 'oracle_store: call log full'
    call_log = TRIM(call_log)//TRIM(name)//';'
  END SUBROUTINE log_call

  SUBROUTINE new_block()
    iblock = iblock + 1
    n_rte_lw = 0
    n_rte_sw = 0
    n_incr = 0
  END SUBROUTINE new_block

  FUNCTION itoa(i) RESULT(s)
    INTEGER, INTENT(IN) :: i
    CHARACTER(len=:), ALLOCATABLE :: s
    CHARACTER(len=12) :: c
    WRITE(c, '(i0)') i
    s = TRIM(c)
  END FUNCTION itoa

  FUNCTION bkey(name) RESULT(k)   ! key of a record made inside the current block
    CHARACTER(len=*), INTENT(IN) :: name
    CHARACTER(len=:), ALLOCATABLE :: k
    k = 'b'//itoa(iblock)//'_'//name
  END FUNCTION bkey
END MODULE oracle_store

! ---------------------------------------------------------------- ICON framework
MODULE mo_exception
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: finish, message, message_text, print_value, warning
  CHARACTER(len=1024) :: message_text = ''
  INTERFACE print_value
    MODULE PROCEDURE print_lvalue, print_ivalue, print_rvalue
  END INTERFACE print_value
CONTAINS
  SUBROUTINE finish(name, text)   ! ICON aborts the model here; the oracle aborts the job
    CHARACTER(len=*), INTENT(IN) :: name
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: text
    WRITE(0, '(2a)') 'FINISH ', TRIM(name)
    IF (PRESENT(text)) WRITE(0, '(a)') TRIM(text)
    ERROR STOP 1
  END SUBROUTINE finish
  SUBROUTINE message(name, text)
    CHARACTER(len=*), INTENT(IN) :: name, text
  END SUBROUTINE message
  SUBROUTINE warning(name, text)
    CHARACTER(len=*), INTENT(IN) :: name, text
  END SUBROUTINE warning
  SUBROUTINE print_lvalue(mstring, lvalue)
    CHARACTER(len=*), INTENT(IN) :: mstring
    LOGICAL, INTENT(IN) :: lvalue
  END SUBROUTINE print_lvalue
  SUBROUTINE print_ivalue(mstring, ivalue)
    CHARACTER(len=*), INTENT(IN) :: mstring
    INTEGER, INTENT(IN) :: ivalue
  END SUBROUTINE print_ivalue
  SUBROUTINE print_rvalue(mstring, rvalue)
    CHARACTER(len=*), INTENT(IN) :: mstring
    REAL(wp), INTENT(IN) :: rvalue
  END SUBROUTINE print_rvalue
END MODULE mo_exception

MODULE mo_fortran_tools
  IMPLICIT NONE
CONTAINS
  SUBROUTINE set_acc_host_or_device(lzacc, lacc)
    LOGICAL, INTENT(OUT) :: lzacc
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
    lzacc = .FALSE.
  END SUBROUTINE set_acc_host_or_device
END MODULE mo_fortran_tools

MODULE mtime
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: datetime, OPERATOR(>)
  TYPE datetime
    INTEGER :: stub = 0
  END TYPE datetime
  INTERFACE OPERATOR(>)
    MODULE PROCEDURE datetime_gt
  END INTERFACE
CONTAINS
  LOGICAL FUNCTION datetime_gt(a, b)
    TYPE(datetime), INTENT(IN) :: a, b
    datetime_gt = a%stub > b%stub
  END FUNCTION datetime_gt
END MODULE mtime

MODULE mo_vertical_coord_table
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp), ALLOCATABLE :: vct_a(:)   ! nominal half-level heights [m]; set by the wrapper
END MODULE mo_vertical_coord_table

MODULE mo_run_config   ! values of mo_run_config.f90:121-165 are set by the wrapper from the fixture
  IMPLICIT NONE
  INTEGER :: ntracer = 0, iqv = 0, iqc = 0, iqi = 0, iqs = 0, iqt = 0, ico2 = 0, io3 = 0
  LOGICAL :: lart = .FALSE.
END MODULE mo_run_config

MODULE mo_parallel_config
  IMPLICIT NONE
  INTEGER :: nproma = 0
  INTEGER :: nproma_sub = -1   ! mo_parallel_config.f90:53
END MODULE mo_parallel_config

MODULE mo_timer
  IMPLICIT NONE
  LOGICAL :: ltimer = .FALSE.
  INTEGER, PARAMETER :: timer_rte_rrtmgp_rad = 1, timer_rte_rrtmgp_int = 2, timer_rte_rrtmgp_int_onb = 3, &
    timer_gas_concs = 4, timer_clamp_pr_temp = 5, timer_source_lw = 6, timer_atmos_lw = 7, timer_k_dist_lw = 8, &
    timer_aerosol_lw = 9, timer_rte_lw_clrsky = 10, timer_clouds_bnd_lw = 11, timer_cloud_optics_lw = 12, &
    timer_rte_lw_allsky = 13, timer_atmos_sw = 14, timer_k_dist_sw = 15, timer_aerosol_sw = 16, &
    timer_rte_sw_clrsky = 17, timer_clouds_bnd_sw = 18, timer_cloud_optics_sw = 19, timer_rte_sw_allsky = 20
CONTAINS
  SUBROUTINE timer_start(it)
    INTEGER, INTENT(IN) :: it
  END SUBROUTINE timer_start
  SUBROUTINE timer_stop(it)
    INTEGER, INTENT(IN) :: it
  END SUBROUTINE timer_stop
END MODULE mo_timer

MODULE mo_aes_phy_config   ! only the component the scheme reads (mo_aes_phy_config.f90:123, :341-346)
  USE mo_impl_constants, ONLY: max_dom
  IMPLICIT NONE
  TYPE t_aes_phy_config
    INTEGER :: jks_cloudy = 1
  END TYPE t_aes_phy_config
  TYPE(t_aes_phy_config), TARGET :: aes_phy_config(max_dom)
END MODULE mo_aes_phy_config

! ---------------------------------------------------------------- inputs made by other schemes
MODULE mo_bc_greenhouse_gases   ! scenario scalars (mo_bc_greenhouse_gases.f90:58-59); set by the wrapper
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  REAL(wp) :: ghg_co2vmr = 0._wp, ghg_ch4vmr = 0._wp, ghg_n2ovmr = 0._wp
  REAL(wp) :: ghg_cfcvmr(2) = 0._wp
END MODULE mo_bc_greenhouse_gases

MODULE mo_bc_ozone   ! container only (mo_bc_ozone.f90:43-51)
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  TYPE t_ext_ozone
    REAL(wp), ALLOCATABLE :: o3_plev(:,:,:,:)
    REAL(wp), ALLOCATABLE :: plev_full_o3(:)
    REAL(wp), ALLOCATABLE :: plev_half_o3(:)
    INTEGER :: nplev_o3 = 0
  END TYPE t_ext_ozone
  TYPE(t_ext_ozone), ALLOCATABLE, TARGET :: ext_ozone(:)
END MODULE mo_bc_ozone

MODULE mo_o3_util   ! ozone remap = another scheme: hands back the fixture's ozone on model levels (vote V4)
  USE mo_kind, ONLY: wp
  USE mtime, ONLY: datetime
  USE oracle_store, ONLY: fetch, log_call
  IMPLICIT NONE
CONTAINS
  SUBROUTINE o3_timeint(jcs, jce, kbdim, nlev_pres, ext_o3, current_date, o3_time_int, opt_use_acc)
    INTEGER, INTENT(IN) :: jcs, jce, kbdim, nlev_pres
    REAL(wp), INTENT(IN) :: ext_o3(:,:,:)
    TYPE(datetime), INTENT(IN) :: current_date
    REAL(wp), INTENT(OUT) :: o3_time_int(:,:)
    LOGICAL, INTENT(IN), OPTIONAL :: opt_use_acc
    CALL log_call('o3_timeint')
    o3_time_int(:,:) = 0._wp   ! defined storage; the o3_pl2ml stand-in does not read it
  END SUBROUTINE o3_timeint
  SUBROUTINE o3_pl2ml(jcs, jce, kbdim, nlev_pres, klev, pfoz, phoz, ppf, pph, o3_time_int, o3_clim, &
                      opt_o3_initval, opt_use_acc)
    INTEGER, INTENT(IN) :: jcs, jce, kbdim, nlev_pres, klev
    REAL(wp), INTENT(IN) :: pfoz(:), phoz(:), ppf(:,:), pph(:,:), o3_time_int(:,:)
    REAL(wp), INTENT(INOUT) :: o3_clim(:,:)
    REAL(wp), INTENT(IN), OPTIONAL :: opt_o3_initval
    LOGICAL, INTENT(IN), OPTIONAL :: opt_use_acc
    CALL log_call('o3_pl2ml')
    CALL fetch('o3_model_levels', o3_clim)
  END SUBROUTINE o3_pl2ml
END MODULE mo_o3_util

MODULE mo_bc_aeropt_kinne   ! Kinne aerosol optics = another scheme: hands back fixture arrays (vote V4)
  USE mo_kind, ONLY: wp
  USE mtime, ONLY: datetime
  USE oracle_store, ONLY: fetch, log_call
  IMPLICIT NONE
CONTAINS
  SUBROUTINE set_bc_aeropt_kinne(current_date, jg, jcs, jce, kbdim, klev, jb, nb_sw, nb_lw, zf, dz, &
      paer_tau_sw_vr, paer_piz_sw_vr, paer_cg_sw_vr, paer_tau_lw_vr, opt_from_coupler, lacc)
    TYPE(datetime), INTENT(IN) :: current_date
    INTEGER, INTENT(IN) :: jg, jcs, jce, kbdim, klev, jb, nb_sw, nb_lw
    REAL(wp), INTENT(IN) :: zf(:,:), dz(:,:)
    REAL(wp), INTENT(INOUT) :: paer_tau_sw_vr(:,:,:), paer_piz_sw_vr(:,:,:), paer_cg_sw_vr(:,:,:), &
      paer_tau_lw_vr(:,:,:)
    LOGICAL, INTENT(IN), OPTIONAL :: opt_from_coupler, lacc
    CALL log_call('set_bc_aeropt_kinne')
    CALL fetch('kinne_tau_sw', paer_tau_sw_vr)
    CALL fetch('kinne_ssa_sw', paer_piz_sw_vr)
    CALL fetch('kinne_asy_sw', paer_cg_sw_vr)
    CALL fetch('kinne_tau_lw', paer_tau_lw_vr)
  END SUBROUTINE set_bc_aeropt_kinne
END MODULE mo_bc_aeropt_kinne

MODULE mo_bc_aeropt_splumes_opt   ! simple plumes = another scheme: call logged, arrays left as they are
  USE mo_kind, ONLY: wp
  USE mtime, ONLY: datetime
  USE oracle_store, ONLY: log_call
  IMPLICIT NONE
CONTAINS
  SUBROUTINE add_bc_aeropt_splumes_opt(jg, jcs, jce, nproma, klev, jb, nb_sw, this_datetime, zf, dz, z_sfc, &
      wavenum1, wavenum2, aer_tau_sw, aer_ssa_sw, aer_asy_sw, opt_use_acc)
    INTEGER, INTENT(IN) :: jg, jcs, jce, nproma, klev, jb, nb_sw
    TYPE(datetime), INTENT(IN) :: this_datetime
    REAL(wp), INTENT(IN) :: zf(:,:), dz(:,:), z_sfc(:), wavenum1(:), wavenum2(:)
    REAL(wp), INTENT(INOUT) :: aer_tau_sw(:,:,:), aer_ssa_sw(:,:,:), aer_asy_sw(:,:,:)
    LOGICAL, INTENT(IN), OPTIONAL :: opt_use_acc
    CALL log_call('add_bc_aeropt_splumes_opt')
  END SUBROUTINE add_bc_aeropt_splumes_opt
END MODULE mo_bc_aeropt_splumes_opt

MODULE mo_bc_aeropt_volc   ! volcanic aerosol = another scheme: call logged, arrays left as they are
  USE mo_kind, ONLY: wp
  USE mtime, ONLY: datetime
  USE oracle_store, ONLY: log_call
  IMPLICIT NONE
CONTAINS
  SUBROUTINE add_bc_aeropt_volc(current_date, jg, jcs, jce, kbdim, klev, jb, nb_sw, nb_lw, zf, dz, &
      paer_tau_sw_vr, paer_piz_sw_vr, paer_cg_sw_vr, paer_tau_lw_vr, lacc)
    TYPE(datetime), INTENT(IN) :: current_date
    INTEGER, INTENT(IN) :: jg, jcs, jce, kbdim, klev, jb, nb_sw, nb_lw
    REAL(wp), INTENT(IN) :: zf(:,:), dz(:,:)
    REAL(wp), INTENT(INOUT) :: paer_tau_sw_vr(:,:,:), paer_piz_sw_vr(:,:,:), paer_cg_sw_vr(:,:,:), &
      paer_tau_lw_vr(:,:,:)
    LOGICAL, INTENT(IN), OPTIONAL :: lacc
    CALL log_call('add_bc_aeropt_volc')
  END SUBROUTINE add_bc_aeropt_volc
END MODULE mo_bc_aeropt_volc

MODULE mo_rad_diag   ! aerosol diagnostics (atm_phy_schemes): call logged, outputs left unwritten
  USE mo_kind, ONLY: wp
  USE oracle_store, ONLY: log_call
  IMPLICIT NONE
CONTAINS
  SUBROUTINE rad_aero_diag(kcs, kce, kbdim, klev, kpband, kpsw, paer_tau_lw_vr, paer_tau_sw_vr, &
      paer_piz_sw_vr, paer_cg_sw_vr, aer_aod_533, aer_ssa_533, aer_asy_533, aer_aod_2325, aer_ssa_2325, &
      aer_asy_2325, aer_aod_9731, opt_use_acc)
    INTEGER, INTENT(IN) :: kcs, kce, kbdim, klev, kpband, kpsw
    REAL(wp), INTENT(IN) :: paer_tau_lw_vr(:,:,:), paer_tau_sw_vr(:,:,:), paer_piz_sw_vr(:,:,:), &
      paer_cg_sw_vr(:,:,:)
    REAL(wp), INTENT(INOUT) :: aer_aod_533(:,:), aer_ssa_533(:,:), aer_asy_533(:,:), aer_aod_2325(:,:), &
      aer_ssa_2325(:,:), aer_asy_2325(:,:), aer_aod_9731(:,:)
    LOGICAL, INTENT(IN), OPTIONAL :: opt_use_acc
    CALL log_call('rad_aero_diag')
  END SUBROUTINE rad_aero_diag
END MODULE mo_rad_diag

! ---------------------------------------------------------------- RTE+RRTMGP library types
MODULE mo_optical_props   ! spectral bookkeeping and array containers; increment/delta_scale do nothing
  USE mo_kind, ONLY: wp
  USE oracle_store, ONLY: keep, log_call, bkey, itoa, n_incr
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: ty_optical_props, ty_optical_props_arry, ty_optical_props_1scl, ty_optical_props_2str
  TYPE :: ty_optical_props
    INTEGER, ALLOCATABLE :: band2gpt(:,:)
    REAL(wp), ALLOCATABLE :: band_lims_wvn(:,:)
  CONTAINS
    PROCEDURE :: get_nband
    PROCEDURE :: get_ngpt
    PROCEDURE :: get_band_lims_wavenumber
    PROCEDURE :: get_band_lims_gpoint
    PROCEDURE :: finalize
  END TYPE ty_optical_props
  TYPE, EXTENDS(ty_optical_props) :: ty_optical_props_arry
    REAL(wp), ALLOCATABLE :: tau(:,:,:)
  CONTAINS
    PROCEDURE :: increment
    PROCEDURE :: delta_scale
  END TYPE ty_optical_props_arry
  TYPE, EXTENDS(ty_optical_props_arry) :: ty_optical_props_1scl
  CONTAINS
    PROCEDURE, PRIVATE :: alloc_1scl_desc
    PROCEDURE, PRIVATE :: alloc_1scl_lims
    GENERIC :: alloc_1scl => alloc_1scl_desc, alloc_1scl_lims
  END TYPE ty_optical_props_1scl
  TYPE, EXTENDS(ty_optical_props_arry) :: ty_optical_props_2str
    REAL(wp), ALLOCATABLE :: ssa(:,:,:), g(:,:,:)
  CONTAINS
    PROCEDURE, PRIVATE :: alloc_2str_desc
    PROCEDURE, PRIVATE :: alloc_2str_lims
    GENERIC :: alloc_2str => alloc_2str_desc, alloc_2str_lims
  END TYPE ty_optical_props_2str
CONTAINS
  PURE INTEGER FUNCTION get_nband(this)
    CLASS(ty_optical_props), INTENT(IN) :: this
    get_nband = SIZE(this%band_lims_wvn, 2)
  END FUNCTION get_nband
  PURE INTEGER FUNCTION get_ngpt(this)
    CLASS(ty_optical_props), INTENT(IN) :: this
    get_ngpt = MAXVAL(this%band2gpt)
  END FUNCTION get_ngpt
  PURE FUNCTION get_band_lims_wavenumber(this) RESULT(r)
    CLASS(ty_optical_props), INTENT(IN) :: this
    REAL(wp) :: r(SIZE(this%band_lims_wvn, 1), SIZE(this%band_lims_wvn, 2))
    r = this%band_lims_wvn
  END FUNCTION get_band_lims_wavenumber
  PURE FUNCTION get_band_lims_gpoint(this) RESULT(r)
    CLASS(ty_optical_props), INTENT(IN) :: this
    INTEGER :: r(SIZE(this%band2gpt, 1), SIZE(this%band2gpt, 2))
    r = this%band2gpt
  END FUNCTION get_band_lims_gpoint
  SUBROUTINE finalize(this)
    CLASS(ty_optical_props), INTENT(INOUT) :: this
  END SUBROUTINE finalize

  SUBROUTINE set_bands(this, band_lims_wvn, band2gpt)
    CLASS(ty_optical_props), INTENT(INOUT) :: this
    REAL(wp), INTENT(IN) :: band_lims_wvn(:,:)
    INTEGER, INTENT(IN), OPTIONAL :: band2gpt(:,:)
    INTEGER :: i
    IF (ALLOCATED(this%band_lims_wvn)) DEALLOCATE(this%band_lims_wvn)
    IF (ALLOCATED(this%band2gpt)) DEALLOCATE(this%band2gpt)
    ALLOCATE(this%band_lims_wvn(2, SIZE(band_lims_wvn, 2)), this%band2gpt(2, SIZE(band_lims_wvn, 2)))
    this%band_lims_wvn = band_lims_wvn
    IF (PRESENT(band2gpt)) THEN
      this%band2gpt = band2gpt
    ELSE   ! band-resolved container: one spectral point per band
      DO i = 1, SIZE(band_lims_wvn, 2)
        this%band2gpt(:, i) = i
      END DO
    END IF
  END SUBROUTINE set_bands

  SUBROUTINE alloc_arrays(this, ncol, nlay)
    CLASS(ty_optical_props_arry), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: ncol, nlay
    INTEGER :: n
    n = this%get_ngpt()
    IF (ALLOCATED(this%tau)) DEALLOCATE(this%tau)
    ALLOCATE(this%tau(ncol, nlay, n))
    this%tau = 0._wp
    SELECT TYPE (this)
    TYPE IS (ty_optical_props_2str)
      IF (ALLOCATED(this%ssa)) DEALLOCATE(this%ssa)
      IF (ALLOCATED(this%g)) DEALLOCATE(this%g)
      ALLOCATE(this%ssa(ncol, nlay, n), this%g(ncol, nlay, n))
      this%ssa = 0._wp
      this%g = 0._wp
    END SELECT
  END SUBROUTINE alloc_arrays

  FUNCTION alloc_1scl_desc(this, ncol, nlay, spectral_desc, name) RESULT(err)
    CLASS(ty_optical_props_1scl), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: ncol, nlay
    CLASS(ty_optical_props), INTENT(IN) :: spectral_desc
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: name
    CHARACTER(len=128) :: err
    err = ''
    CALL set_bands(this, spectral_desc%band_lims_wvn, spectral_desc%band2gpt)
    CALL alloc_arrays(this, ncol, nlay)
  END FUNCTION alloc_1scl_desc
  FUNCTION alloc_1scl_lims(this, ncol, nlay, band_lims_wvn, band_lims_gpt, name) RESULT(err)
    CLASS(ty_optical_props_1scl), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: ncol, nlay
    REAL(wp), INTENT(IN) :: band_lims_wvn(:,:)
    INTEGER, INTENT(IN), OPTIONAL :: band_lims_gpt(:,:)
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: name
    CHARACTER(len=128) :: err
    err = ''
    CALL set_bands(this, band_lims_wvn, band_lims_gpt)
    CALL alloc_arrays(this, ncol, nlay)
  END FUNCTION alloc_1scl_lims
  FUNCTION alloc_2str_desc(this, ncol, nlay, spectral_desc, name) RESULT(err)
    CLASS(ty_optical_props_2str), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: ncol, nlay
    CLASS(ty_optical_props), INTENT(IN) :: spectral_desc
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: name
    CHARACTER(len=128) :: err
    err = ''
    CALL set_bands(this, spectral_desc%band_lims_wvn, spectral_desc%band2gpt)
    CALL alloc_arrays(this, ncol, nlay)
  END FUNCTION alloc_2str_desc
  FUNCTION alloc_2str_lims(this, ncol, nlay, band_lims_wvn, band_lims_gpt, name) RESULT(err)
    CLASS(ty_optical_props_2str), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: ncol, nlay
    REAL(wp), INTENT(IN) :: band_lims_wvn(:,:)
    INTEGER, INTENT(IN), OPTIONAL :: band_lims_gpt(:,:)
    CHARACTER(len=*), INTENT(IN), OPTIONAL :: name
    CHARACTER(len=128) :: err
    err = ''
    CALL set_bands(this, band_lims_wvn, band_lims_gpt)
    CALL alloc_arrays(this, ncol, nlay)
  END FUNCTION alloc_2str_lims

  FUNCTION increment(op_in, op_io) RESULT(err)   ! records what the host hands over; adds nothing
    CLASS(ty_optical_props_arry), INTENT(IN) :: op_in
    CLASS(ty_optical_props_arry), INTENT(INOUT) :: op_io
    CHARACTER(len=128) :: err
    CHARACTER(len=:), ALLOCATABLE :: tag
    err = ''
    n_incr = n_incr + 1
    tag = 'increment'//itoa(n_incr)
    CALL log_call(tag)
    CALL keep(bkey(tag//'_tau'), op_in%tau)
    SELECT TYPE (op_in)
    TYPE IS (ty_optical_props_2str)
      CALL keep(bkey(tag//'_ssa'), op_in%ssa)
      CALL keep(bkey(tag//'_g'), op_in%g)
    END SELECT
  END FUNCTION increment
  FUNCTION delta_scale(this, for) RESULT(err)
    CLASS(ty_optical_props_arry), INTENT(INOUT) :: this
    REAL(wp), INTENT(IN), OPTIONAL :: for(:,:,:)
    CHARACTER(len=128) :: err
    err = ''
    CALL log_call('delta_scale')
  END FUNCTION delta_scale
END MODULE mo_optical_props

MODULE mo_gas_concentrations   ! records the volume mixing ratios the host sets
  USE mo_kind, ONLY: wp
  USE oracle_store, ONLY: keep, log_call, bkey, new_block
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: ty_gas_concs
  TYPE :: ty_gas_concs
    INTEGER :: ngas = 0
  CONTAINS
    PROCEDURE :: init => gas_init
    PROCEDURE :: set_vmr => gas_set_vmr_2d
  END TYPE ty_gas_concs
CONTAINS
  FUNCTION gas_init(this, gas_names) RESULT(err)   ! first library call of each onBlock call
    CLASS(ty_gas_concs), INTENT(INOUT) :: this
    CHARACTER(len=*), INTENT(IN) :: gas_names(:)
    CHARACTER(len=128) :: err
    err = ''
    this%ngas = SIZE(gas_names)
    CALL new_block()
    CALL log_call('gas_concs_init')
  END FUNCTION gas_init
  FUNCTION gas_set_vmr_2d(this, gas, w) RESULT(err)
    CLASS(ty_gas_concs), INTENT(INOUT) :: this
    CHARACTER(len=*), INTENT(IN) :: gas
    REAL(wp), INTENT(IN) :: w(:,:)
    CHARACTER(len=128) :: err
    err = ''
    CALL log_call('set_vmr_'//TRIM(gas))
    CALL keep(bkey('vmr_'//TRIM(gas)), w)
  END FUNCTION gas_set_vmr_2d
END MODULE mo_gas_concentrations

MODULE mo_source_functions
  USE mo_optical_props, ONLY: ty_optical_props
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: ty_source_func_lw
  TYPE :: ty_source_func_lw
    INTEGER :: ncol = 0
  CONTAINS
    PROCEDURE :: alloc => source_alloc
    PROCEDURE :: finalize => source_finalize
  END TYPE ty_source_func_lw
CONTAINS
  FUNCTION source_alloc(this, ncol, nlay, spectral_desc) RESULT(err)
    CLASS(ty_source_func_lw), INTENT(INOUT) :: this
    INTEGER, INTENT(IN) :: ncol, nlay
    CLASS(ty_optical_props), INTENT(IN) :: spectral_desc
    CHARACTER(len=128) :: err
    err = ''
    this%ncol = ncol
  END FUNCTION source_alloc
  SUBROUTINE source_finalize(this)
    CLASS(ty_source_func_lw), INTENT(INOUT) :: this
    this%ncol = 0
  END SUBROUTINE source_finalize
END MODULE mo_source_functions

MODULE mo_fluxes   ! parent of ICON's ty_fluxes_broadband_icon: pointers only; the spectral sum is the library's
  USE mo_kind, ONLY: wp
  USE mo_optical_props, ONLY: ty_optical_props
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: ty_fluxes_broadband
  TYPE :: ty_fluxes_broadband
    REAL(wp), DIMENSION(:,:), POINTER :: flux_up => NULL(), flux_dn => NULL()
  CONTAINS
    PROCEDURE, PUBLIC :: reduce => reduce_broadband
    PROCEDURE, PUBLIC :: are_desired => are_desired_broadband
  END TYPE ty_fluxes_broadband
CONTAINS
  FUNCTION reduce_broadband(this, gpt_flux_up, gpt_flux_dn, spectral_disc, top_at_1, gpt_flux_dn_dir) &
      RESULT(error_msg)
    CLASS(ty_fluxes_broadband), INTENT(INOUT) :: this
    REAL(kind=wp), DIMENSION(:,:,:), INTENT(IN) :: gpt_flux_up
    REAL(kind=wp), DIMENSION(:,:,:), INTENT(IN) :: gpt_flux_dn
    CLASS(ty_optical_props), INTENT(IN) :: spectral_disc
    LOGICAL, INTENT(IN) :: top_at_1
    REAL(kind=wp), DIMENSION(:,:,:), OPTIONAL, INTENT(IN) :: gpt_flux_dn_dir
    CHARACTER(len=128) :: error_msg
    error_msg = ''   ! the broadband profiles flux_up / flux_dn are supplied by the fixture
  END FUNCTION reduce_broadband
  FUNCTION are_desired_broadband(this)
    CLASS(ty_fluxes_broadband), INTENT(IN) :: this
    LOGICAL :: are_desired_broadband
    are_desired_broadband = ASSOCIATED(this%flux_up) .OR. ASSOCIATED(this%flux_dn)
  END FUNCTION are_desired_broadband
END MODULE mo_fluxes

MODULE mo_rte_lw   ! records the host's boundary condition, hands back fixture flux profiles
  USE mo_kind, ONLY: wp
  USE, INTRINSIC :: ieee_arithmetic, ONLY: ieee_value, ieee_quiet_nan
  USE mo_optical_props, ONLY: ty_optical_props_arry
  USE mo_source_functions, ONLY: ty_source_func_lw
  USE mo_fluxes, ONLY: ty_fluxes_broadband
  USE oracle_store, ONLY: keep, fetch, log_call, bkey, itoa, n_rte_lw
  IMPLICIT NONE
CONTAINS
  FUNCTION rte_lw(optical_props, top_at_1, sources, sfc_emis, fluxes) RESULT(error_msg)
    CLASS(ty_optical_props_arry), INTENT(IN) :: optical_props
    LOGICAL, INTENT(IN) :: top_at_1
    CLASS(ty_source_func_lw), INTENT(IN) :: sources
    REAL(wp), INTENT(IN) :: sfc_emis(:,:)
    CLASS(ty_fluxes_broadband), INTENT(INOUT) :: fluxes
    CHARACTER(len=128) :: error_msg
    CHARACTER(len=:), ALLOCATABLE :: tag
    REAL(wp), ALLOCATABLE :: g(:,:,:)
    n_rte_lw = n_rte_lw + 1
    tag = 'rte_lw'//itoa(n_rte_lw)
    CALL log_call(tag)
    CALL keep(bkey(tag//'_sfc_emis'), sfc_emis)
    CALL fetch(bkey(tag//'_flux_up'), fluxes%flux_up)
    CALL fetch(bkey(tag//'_flux_dn'), fluxes%flux_dn)
    ! The host never reads longwave g-point fluxes: NaN would surface in the banked outputs.
    ALLOCATE(g(SIZE(fluxes%flux_up, 1), SIZE(fluxes%flux_up, 2), 1))
    g = ieee_value(1._wp, ieee_quiet_nan)
    error_msg = fluxes%reduce(g, g, optical_props, top_at_1)
  END FUNCTION rte_lw
END MODULE mo_rte_lw

MODULE mo_rte_sw   ! records mu0, incident flux and band albedos, hands back fixture fluxes
  USE mo_kind, ONLY: wp
  USE, INTRINSIC :: ieee_arithmetic, ONLY: ieee_value, ieee_quiet_nan
  USE mo_optical_props, ONLY: ty_optical_props_arry
  USE mo_fluxes, ONLY: ty_fluxes_broadband
  USE oracle_store, ONLY: keep, fetch, have, log_call, bkey, itoa, n_rte_sw
  IMPLICIT NONE
CONTAINS
  FUNCTION rte_sw(atmos, top_at_1, mu0, inc_flux, sfc_alb_dir, sfc_alb_dif, fluxes) RESULT(error_msg)
    CLASS(ty_optical_props_arry), INTENT(IN) :: atmos
    LOGICAL, INTENT(IN) :: top_at_1
    REAL(wp), INTENT(IN) :: mu0(:), inc_flux(:,:), sfc_alb_dir(:,:), sfc_alb_dif(:,:)
    CLASS(ty_fluxes_broadband), INTENT(INOUT) :: fluxes
    CHARACTER(len=128) :: error_msg
    CHARACTER(len=:), ALLOCATABLE :: tag
    REAL(wp), ALLOCATABLE :: gup(:,:,:), gdn(:,:,:), gdir(:,:,:)
    INTEGER :: ncol, nlev, ngpt, isfc
    n_rte_sw = n_rte_sw + 1
    tag = 'rte_sw'//itoa(n_rte_sw)
    CALL log_call(tag)
    CALL keep(bkey(tag//'_mu0'), mu0)
    CALL keep(bkey(tag//'_inc_flux'), inc_flux)
    CALL keep(bkey(tag//'_sfc_alb_dir'), sfc_alb_dir)
    CALL keep(bkey(tag//'_sfc_alb_dif'), sfc_alb_dif)
    CALL fetch(bkey(tag//'_flux_up'), fluxes%flux_up)
    CALL fetch(bkey(tag//'_flux_dn'), fluxes%flux_dn)
    ncol = SIZE(fluxes%flux_up, 1)
    nlev = SIZE(fluxes%flux_up, 2)
    ngpt = SIZE(inc_flux, 2)
    ! g-point fluxes: only the surface level is supplied; every other level is NaN, so a host
    ! read of another level would surface in the banked outputs.
    ALLOCATE(gup(ncol, nlev, ngpt), gdn(ncol, nlev, ngpt), gdir(ncol, nlev, ngpt))
    gup = ieee_value(1._wp, ieee_quiet_nan)
    gdn = gup
    gdir = gup
    IF (have(bkey(tag//'_gpt_up_sfc'))) THEN
      isfc = MERGE(nlev, 1, top_at_1)
      CALL fetch(bkey(tag//'_gpt_up_sfc'), gup(:, isfc, :))
      CALL fetch(bkey(tag//'_gpt_dn_sfc'), gdn(:, isfc, :))
      CALL fetch(bkey(tag//'_gpt_dir_sfc'), gdir(:, isfc, :))
    END IF
    error_msg = fluxes%reduce(gup, gdn, atmos, top_at_1, gdir)
  END FUNCTION rte_sw
END MODULE mo_rte_sw

MODULE mo_rte_rrtmgp_setup   ! the library objects ICON keeps here; values come from the fixture
  USE mo_kind, ONLY: wp
  USE mo_optical_props, ONLY: ty_optical_props, ty_optical_props_arry
  USE mo_gas_concentrations, ONLY: ty_gas_concs
  USE mo_source_functions, ONLY: ty_source_func_lw
  USE oracle_store, ONLY: keep, log_call, bkey
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: k_dist_lw, k_dist_sw, cloud_optics_lw, cloud_optics_sw, stop_on_err
  PUBLIC :: ty_gas_optics_rrtmgp, ty_cloud_optics
  TYPE, EXTENDS(ty_optical_props) :: ty_gas_optics_rrtmgp
    REAL(wp) :: press_min = 0._wp, press_max = 0._wp, temp_min = 0._wp, temp_max = 0._wp
    REAL(wp), ALLOCATABLE :: solar_source(:)
  CONTAINS
    PROCEDURE :: get_press_min
    PROCEDURE :: get_press_max
    PROCEDURE :: get_temp_min
    PROCEDURE :: get_temp_max
    PROCEDURE, PRIVATE :: gas_optics_int
    PROCEDURE, PRIVATE :: gas_optics_ext
    GENERIC :: gas_optics => gas_optics_int, gas_optics_ext
  END TYPE ty_gas_optics_rrtmgp
  TYPE :: ty_cloud_optics
    CHARACTER(len=2) :: tag = '??'
    REAL(wp) :: radliq_lwr = 0._wp, radliq_upr = 0._wp, radice_lwr = 0._wp, radice_upr = 0._wp
  CONTAINS
    PROCEDURE :: get_min_radius_liq
    PROCEDURE :: get_max_radius_liq
    PROCEDURE :: get_min_radius_ice
    PROCEDURE :: get_max_radius_ice
    PROCEDURE :: cloud_optics => cloud_optics_record
  END TYPE ty_cloud_optics
  TYPE(ty_gas_optics_rrtmgp) :: k_dist_lw, k_dist_sw
  TYPE(ty_cloud_optics) :: cloud_optics_lw, cloud_optics_sw
CONTAINS
  SUBROUTINE stop_on_err(msg)   ! as mo_rte_rrtmgp_setup.f90:30-38
    CHARACTER(len=*), INTENT(IN) :: msg
    IF (msg /= '') THEN
      WRITE(0, '(a)') TRIM(msg)
      ERROR STOP 1
    END IF
  END SUBROUTINE stop_on_err

  PURE REAL(wp) FUNCTION get_press_min(this)
    CLASS(ty_gas_optics_rrtmgp), INTENT(IN) :: this
    get_press_min = this%press_min
  END FUNCTION get_press_min
  PURE REAL(wp) FUNCTION get_press_max(this)
    CLASS(ty_gas_optics_rrtmgp), INTENT(IN) :: this
    get_press_max = this%press_max
  END FUNCTION get_press_max
  PURE REAL(wp) FUNCTION get_temp_min(this)
    CLASS(ty_gas_optics_rrtmgp), INTENT(IN) :: this
    get_temp_min = this%temp_min
  END FUNCTION get_temp_min
  PURE REAL(wp) FUNCTION get_temp_max(this)
    CLASS(ty_gas_optics_rrtmgp), INTENT(IN) :: this
    get_temp_max = this%temp_max
  END FUNCTION get_temp_max

  FUNCTION gas_optics_int(this, play, plev, tlay, tsfc, gas_desc, optical_props, sources, col_dry, tlev) &
      RESULT(error_msg)
    CLASS(ty_gas_optics_rrtmgp), INTENT(IN) :: this
    REAL(wp), INTENT(IN) :: play(:,:), plev(:,:), tlay(:,:), tsfc(:)
    TYPE(ty_gas_concs), INTENT(IN) :: gas_desc
    CLASS(ty_optical_props_arry), INTENT(INOUT) :: optical_props
    CLASS(ty_source_func_lw), INTENT(INOUT) :: sources
    REAL(wp), INTENT(IN), OPTIONAL :: col_dry(:,:), tlev(:,:)
    CHARACTER(len=128) :: error_msg
    error_msg = ''
    CALL log_call('gas_optics_lw')
    CALL keep(bkey('lw_play'), play)
    CALL keep(bkey('lw_plev'), plev)
    CALL keep(bkey('lw_tlay'), tlay)
    CALL keep(bkey('lw_tsfc'), tsfc)
    IF (PRESENT(tlev)) CALL keep(bkey('lw_tlev'), tlev)
  END FUNCTION gas_optics_int

  FUNCTION gas_optics_ext(this, play, plev, tlay, gas_desc, optical_props, toa_src, col_dry) RESULT(error_msg)
    CLASS(ty_gas_optics_rrtmgp), INTENT(IN) :: this
    REAL(wp), INTENT(IN) :: play(:,:), plev(:,:), tlay(:,:)
    TYPE(ty_gas_concs), INTENT(IN) :: gas_desc
    CLASS(ty_optical_props_arry), INTENT(INOUT) :: optical_props
    REAL(wp), INTENT(OUT) :: toa_src(:,:)
    REAL(wp), INTENT(IN), OPTIONAL :: col_dry(:,:)
    CHARACTER(len=128) :: error_msg
    INTEGER :: i
    error_msg = ''
    CALL log_call('gas_optics_sw')
    CALL keep(bkey('sw_play'), play)
    CALL keep(bkey('sw_plev'), plev)
    CALL keep(bkey('sw_tlay'), tlay)
    ! The library returns its default solar source, the same in every column.  The values here are
    ! the fixture's (one positive number per g-point); the library's own default spectrum is NOT
    ! reproduced, and the host only rescales whatever it gets band by band.
    DO i = 1, SIZE(toa_src, 1)
      toa_src(i, :) = this%solar_source(:)
    END DO
  END FUNCTION gas_optics_ext

  PURE REAL(wp) FUNCTION get_min_radius_liq(this)
    CLASS(ty_cloud_optics), INTENT(IN) :: this
    get_min_radius_liq = this%radliq_lwr
  END FUNCTION get_min_radius_liq
  PURE REAL(wp) FUNCTION get_max_radius_liq(this)
    CLASS(ty_cloud_optics), INTENT(IN) :: this
    get_max_radius_liq = this%radliq_upr
  END FUNCTION get_max_radius_liq
  PURE REAL(wp) FUNCTION get_min_radius_ice(this)
    CLASS(ty_cloud_optics), INTENT(IN) :: this
    get_min_radius_ice = this%radice_lwr
  END FUNCTION get_min_radius_ice
  PURE REAL(wp) FUNCTION get_max_radius_ice(this)
    CLASS(ty_cloud_optics), INTENT(IN) :: this
    get_max_radius_ice = this%radice_upr
  END FUNCTION get_max_radius_ice

  FUNCTION cloud_optics_record(this, clwp, ciwp, reliq, reice, optical_props) RESULT(error_msg)
    CLASS(ty_cloud_optics), INTENT(IN) :: this
    REAL(wp), INTENT(IN) :: clwp(:,:), ciwp(:,:), reliq(:,:), reice(:,:)
    CLASS(ty_optical_props_arry), INTENT(INOUT) :: optical_props
    CHARACTER(len=128) :: error_msg
    error_msg = ''
    CALL log_call('cloud_optics_'//this%tag)
    CALL keep(bkey(this%tag//'_cld_lwp'), clwp)
    CALL keep(bkey(this%tag//'_cld_iwp'), ciwp)
    CALL keep(bkey(this%tag//'_cld_reliq'), reliq)
    CALL keep(bkey(this%tag//'_cld_reice'), reice)
  END FUNCTION cloud_optics_record
END MODULE mo_rte_rrtmgp_setup

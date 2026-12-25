! BIND(C) entries of the ICON 2026.10 NWP diagnosis oracle (ForTress, CLAUDE.md RULE 6;
! .physics-validator/icon_oracle/nwp_diagnosis_column/RULES.md).
!
! NO ARITHMETIC IS TYPED HERE.  Every computing line is ICON's own, in the generated module diagnosis_icon_x
! (six whole routines, sha256 per span in banked/extract_manifest.txt).  This file (1) points the state
! components at the arrays Python passes BY NAME (bind.inc, generated from extract.py FIELDS), (2) sets the
! configuration variables BY NAME, (3) calls.  An unknown name stops the process.  A component that was not
! bound stays NULL, so a routine that touches it crashes instead of reading something else.
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_double, c_ptr, c_char, C_F_POINTER
  USE mo_kind,               ONLY: wp
  USE mo_impl_constants,     ONLY: itccov, itconv, itradheat, itturb, itfastphy, itsfc
  USE mo_physical_constants, ONLY: tmelt, grav, cpd, rd, vtmpc1, dtdz_standardatm, rdv, o_m_rdv
  USE mo_math_constants,     ONLY: pi
  USE mo_granules_phys,      ONLY: init_satpres_coeffs, c1es, c3les, c4les
  USE mo_nwp_tuning_config,  ONLY: lcalib_clcov, max_calibfac_clcl, itune_gust_diag, tune_gustlim_fac, tune_gust_factor, &
    &                              tune_gustsso_lim
  USE diagnosis_stubs
  USE diagnosis_icon_x,      ONLY: nwp_statistics, calc_filtered_gusts, calc_moist_integrals, nwp_diag_for_output, calcmod, &
    &                              calc_gs_tke
  USE diagnosis_overlap1_x,  ONLY: moist_integrals_overlap1 => calc_moist_integrals
  IMPLICIT NONE
  PRIVATE
  ! the state; names on the left of % are those of FIELDS
  TYPE(t_nwp_phy_diag), SAVE, TARGET :: prm_diag
  TYPE(t_nh_diag),      SAVE, TARGET :: pt_diag
  TYPE(t_nh_prog),      SAVE, TARGET :: pt_prog
  TYPE(t_nh_metrics),   SAVE, TARGET :: p_metrics
  TYPE(t_lnd_diag),     SAVE, TARGET :: lnd_diag
  TYPE(t_lnd_prog),     SAVE, TARGET :: lnd_prog
  TYPE(t_wtr_prog),     SAVE, TARGET :: wtr_prog
  TYPE(t_external_atmos), SAVE, TARGET :: ext_atm
  TYPE(t_patch),        SAVE, TARGET :: patch
CONTAINS

  FUNCTION text(name, n) RESULT(s)
    INTEGER(c_int), INTENT(IN) :: n
    CHARACTER(KIND=c_char), INTENT(IN) :: name(n)
    CHARACTER(LEN=n) :: s
    INTEGER :: i
    DO i = 1, n
      s(i:i) = name(i)
    END DO
  END FUNCTION text

  SUBROUTINE oracle_constants(c) BIND(C, name="oracle_constants")
    REAL(c_double), INTENT(OUT) :: c(14)
    IF (init_satpres_coeffs(2) /= 0) ERROR STOP 'init_satpres_coeffs'      ! IFS coefficients
    c(13:14) = (/ c3les, c4les /)
    IF (init_satpres_coeffs(1) /= 0) ERROR STOP 'init_satpres_coeffs'      ! DWD coefficients (namelist default)
    c(1:12) = (/ tmelt, grav, cpd, rd, vtmpc1, dtdz_standardatm, rdv, o_m_rdv, pi, c1es, c3les, c4les /)
  END SUBROUTINE oracle_constants

  ! Forget every binding; one block of ncol columns, nlev levels; cell-centre latitudes [rad].
  SUBROUTINE oracle_reset(ncol, nlev, nshift, lat) BIND(C, name="oracle_reset")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, nshift
    REAL(c_double), INTENT(IN) :: lat(ncol)
    prm_diag = t_nwp_phy_diag(); pt_prog = t_nh_prog(); p_metrics = t_nh_metrics()
    lnd_diag = t_lnd_diag(); lnd_prog = t_lnd_prog(); wtr_prog = t_wtr_prog(); ext_atm = t_external_atmos()
    IF (ASSOCIATED(pt_diag%tracer_vi_ptr)) DEALLOCATE(pt_diag%tracer_vi_ptr)
    pt_diag = t_nh_diag()
    ALLOCATE(pt_diag%tracer_vi_ptr(0))
    NULLIFY(vct_a)
    nproma = ncol
    patch%nlev = nlev; patch%nlevp1 = nlev + 1; patch%nshift_total = nshift
    IF (ALLOCATED(patch%cells%center)) DEALLOCATE(patch%cells%center)
    ALLOCATE(patch%cells%center(ncol,1))
    patch%cells%center(:,1)%lat = lat
  END SUBROUTINE oracle_reset

  ! shp: ICON's shape, block dimension included.
  SUBROUTINE oracle_bind(n, name, p, shp) BIND(C, name="oracle_bind")
    INTEGER(c_int), VALUE, INTENT(IN) :: n
    CHARACTER(KIND=c_char), INTENT(IN) :: name(n)
    TYPE(c_ptr), VALUE, INTENT(IN) :: p
    INTEGER(c_int), INTENT(IN) :: shp(4)
    REAL(wp), POINTER, CONTIGUOUS :: vi(:,:,:)
    INTEGER :: jt
    SELECT CASE (text(name, n))
#include "bind.inc"
    CASE ("vct_a"); CALL C_F_POINTER(p, vct_a, shp(1:1))
    CASE ("tracer_vi")                       ! (column, block, tracer): one 2-D pointer per tracer, as ICON holds them
      CALL C_F_POINTER(p, vi, shp(1:3))
      DEALLOCATE(pt_diag%tracer_vi_ptr)
      ALLOCATE(pt_diag%tracer_vi_ptr(shp(3)))
      DO jt = 1, shp(3)
        pt_diag%tracer_vi_ptr(jt)%p_2d => vi(:,:,jt)
      END DO
    CASE DEFAULT
      ERROR STOP 'oracle_bind: unknown component'
    END SELECT
  END SUBROUTINE oracle_bind

  ! Configuration variable name(i), value x (integers and logicals as 0., 1., 2.).
  SUBROUTINE oracle_set(n, name, i, x) BIND(C, name="oracle_set")
    INTEGER(c_int), VALUE, INTENT(IN) :: n, i
    CHARACTER(KIND=c_char), INTENT(IN) :: name(n)
    REAL(c_double), VALUE, INTENT(IN) :: x
    LOGICAL :: l
    INTEGER :: k
    k = NINT(x); l = (k /= 0)
    SELECT CASE (text(name, n))
    CASE ("lcalib_clcov");      lcalib_clcov = l
    CASE ("max_calibfac_clcl"); max_calibfac_clcl = x
    CASE ("itune_gust_diag");   itune_gust_diag = k
    CASE ("tune_gustlim_fac");  tune_gustlim_fac(1) = x
    CASE ("tune_gust_factor");  tune_gust_factor = x
    CASE ("tune_gustsso_lim");  tune_gustsso_lim = x
    CASE ("decorr_pole");       decorr_pole = x
    CASE ("decorr_equator");    decorr_equator = x
    CASE ("ff10m_interval");    ff10m_interval(1) = x
    CASE ("gstke_interval");    gstke_interval(1) = x
    CASE ("ldiagnose_tke");     ldiagnose_tke(1) = l
    CASE ("lflux_avg");         lflux_avg = l
    CASE ("islope_rad");        islope_rad(1) = k
    CASE ("itype_hzerocl");     itype_hzerocl = k
    CASE ("itype_satpres_coeffs")              ! ICON calls this once at start-up (mo_atmo_nonhydrostatic.f90:331)
      IF (init_satpres_coeffs(k) /= 0 .OR. k < 1 .OR. k > 2) ERROR STOP 'init_satpres_coeffs'
    CASE ("lenabled_ccov");     atm_phy_nwp_config(1)%lenabled(itccov) = l
    CASE ("lenabled_conv");     atm_phy_nwp_config(1)%lenabled(itconv) = l
    CASE ("inwp_convection");   atm_phy_nwp_config(1)%inwp_convection = k
    CASE ("inwp_sso");          atm_phy_nwp_config(1)%inwp_sso = k
    CASE ("is_les_phy");        atm_phy_nwp_config(1)%is_les_phy = l
    CASE ("lcalc_extra_avg");   atm_phy_nwp_config(1)%lcalc_extra_avg = l
    CASE ("out_freez_rain_prec"); var_in_output(1)%freez_rain_prec = l
    CASE ("out_hpbl");          var_in_output(1)%hpbl = l
    CASE ("out_ke_hail_s");     var_in_output(1)%ke_hail_s = l
    CASE ("out_kef_hail_max_s"); var_in_output(1)%kef_hail_max_s = l
    CASE ("out_tot_pr_max");    var_in_output(1)%tot_pr_max = l
    CASE ("prev_v10mavg_reset"); prm_diag%prev_v10mavg_reset = x
    CASE ("prev_gstkeavg_reset"); prm_diag%prev_gstkeavg_reset = x
    CASE ("iadv_slev");         advection_config(1)%iadv_slev(i) = k
    CASE ("tracer_off")                        ! no integral requested for tracer i
      IF (i < 1 .OR. i > SIZE(pt_diag%tracer_vi_ptr)) ERROR STOP 'oracle_set: tracer_off before tracer_vi is bound'
      NULLIFY(pt_diag%tracer_vi_ptr(i)%p_2d)
    CASE DEFAULT
      ERROR STOP 'oracle_set: unknown name'
    END SELECT
  END SUBROUTINE oracle_set

  ! dt: physics time step [s], the same for every process; the land call (itsfc) stays off (votes Q5, Q6).
  SUBROUTINE oracle_run(n, name, kstart_moist, ih_clch, ih_clcm, p_sim_time, dt, ilturb, ilradheat) BIND(C, name="oracle_run")
    INTEGER(c_int), VALUE, INTENT(IN) :: n, kstart_moist, ih_clch, ih_clcm, ilturb, ilradheat
    CHARACTER(KIND=c_char), INTENT(IN) :: name(n)
    REAL(c_double), VALUE, INTENT(IN) :: p_sim_time, dt
    TYPE(t_external_data) :: ext_data
    TYPE(t_phy_params) :: phy_params
    TYPE(datetime), TARGET :: now
    TYPE(datetime), POINTER :: mtime_current
    REAL(wp) :: dt_phy_jg(20)
    LOGICAL :: lcall_phy_jg(20)
    dt_phy_jg = dt
    lcall_phy_jg = .FALSE.
    lcall_phy_jg(itturb) = (ilturb /= 0)
    lcall_phy_jg(itradheat) = (ilradheat /= 0)
    lcall_phy_jg(itsfc) = .FALSE.
    ext_data%atm = ext_atm                   ! copies the pointers, not the arrays
    mtime_current => now
    SELECT CASE (text(name, n))
    CASE ("statistics")                      ! keywords: a wrong argument order cannot compile
      CALL nwp_statistics(lcall_phy_jg=lcall_phy_jg, dt_phy_jg=dt_phy_jg, p_sim_time=p_sim_time, ext_data=ext_data, &
        & kstart_moist=kstart_moist, ih_clch=ih_clch, ih_clcm=ih_clcm, pt_patch=patch, p_metrics=p_metrics, pt_prog=pt_prog, &
        & pt_prog_rcf=pt_prog, lnd_prog_now=lnd_prog, pt_diag=pt_diag, prm_diag=prm_diag, lnd_diag=lnd_diag, lacc=.FALSE.)
    CASE ("filtered_gusts")
      CALL calc_filtered_gusts(dt_phy_jg=dt_phy_jg, p_sim_time=p_sim_time, ext_data=ext_data, pt_patch=patch, p_metrics=p_metrics, &
        & pt_diag=pt_diag, prm_diag=prm_diag, lacc=.FALSE.)
    CASE ("moist_integrals")
      CALL calc_moist_integrals(pt_patch=patch, p_metrics=p_metrics, pt_prog=pt_prog, pt_prog_rcf=pt_prog, ext_data=ext_data, &
        & kstart_moist=kstart_moist, ih_clch=ih_clch, ih_clcm=ih_clcm, pt_diag=pt_diag, prm_diag=prm_diag, lacc=.FALSE.)
    CASE ("moist_integrals_overlap1")
      CALL moist_integrals_overlap1(pt_patch=patch, p_metrics=p_metrics, pt_prog=pt_prog, pt_prog_rcf=pt_prog, ext_data=ext_data, &
        & kstart_moist=kstart_moist, ih_clch=ih_clch, ih_clcm=ih_clcm, pt_diag=pt_diag, prm_diag=prm_diag, lacc=.FALSE.)
    CASE ("diag_for_output")
      CALL nwp_diag_for_output(mtime_current=mtime_current, kstart_moist=kstart_moist, ih_clch=ih_clch, ih_clcm=ih_clcm, &
        & phy_params=phy_params, pt_patch=patch, p_metrics=p_metrics, pt_prog=pt_prog, pt_prog_rcf=pt_prog, pt_diag=pt_diag, &
        & lnd_diag=lnd_diag, p_prog_lnd_now=lnd_prog, p_prog_wtr_now=wtr_prog, ext_data=ext_data, prm_diag=prm_diag, lacc=.FALSE.)
    CASE ("calcmod")
      CALL calcmod(pt_patch=patch, pt_diag=pt_diag, prm_diag=prm_diag, lacc=.FALSE.)
    CASE ("gs_tke")
      CALL calc_gs_tke(dt_phy_jg=dt, p_sim_time=p_sim_time, pt_patch=patch, pt_prog=pt_prog, pt_diag=pt_diag, prm_diag=prm_diag, &
        & lacc=.FALSE.)
    CASE DEFAULT
      ERROR STOP 'oracle_run: unknown routine'
    END SELECT
  END SUBROUTINE oracle_run
END MODULE oracle_wrapper

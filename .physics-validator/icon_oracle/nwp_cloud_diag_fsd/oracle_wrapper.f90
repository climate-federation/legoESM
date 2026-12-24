! BIND(C) entry points for the compiled ICON oracle of cloud_diag (mo_cloud_diag.f90)
! and calculate_fsd_mod (mo_fsd.f90), called via ctypes (run_oracle.py).
!
! Scalars by VALUE (logicals as c_int 0/1), arrays as explicit-shape column-major
! buffers owned by the caller.  No arithmetic here: the wrapper only converts the
! integer flags to LOGICAL and forwards to ICON's own routines.
!   cloud_diag is called as mo_nwp_cldcov_interface.f90:392-418 calls it: rank-2
!   (nproma, nlev) arrays on the rank-3 (ie, je, ke) dummies with je = 1 and
!   ijs = ije = 1.  p0 and itype_wcld are passed through (ICON: p0 = 0, itype_wcld = 2).
!   calculate_fsd_mod is called as mo_nwp_cldcov_interface.f90:478-499, lacc = .FALSE.
! clc / clwc are INTENT(OUT) in ICON and assigned only for iis:iie, iks:ike; fsd is
! INTENT(INOUT) and assigned for kidia:kfdia.  The caller pre-fills all three, so the
! cells ICON never assigns keep the caller's values (pinned initialisation).
MODULE icon_cloud_diag_fsd_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp, rp, i4
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_cloud_diag, ONLY: cloud_diag
  USE mo_fsd, ONLY: calculate_fsd_mod
  IMPLICIT NONE
  PRIVATE

CONTAINS

  ! 1 when ICON's working (wp), radiation (rp) and integer (i4) kinds are the C ones
  INTEGER(c_int) FUNCTION oracle_kinds_ok() BIND(C, name='oracle_kinds_ok')
    oracle_kinds_ok = MERGE(1, 0, wp == c_double .AND. rp == c_double .AND. i4 == c_int)
  END FUNCTION oracle_kinds_ok

  ! saturation-pressure coefficients (c3les, c4les, c5les, ...) are run-time variables
  INTEGER(c_int) FUNCTION oracle_satpres(itype) BIND(C, name='oracle_satpres')
    INTEGER(c_int), VALUE :: itype
    oracle_satpres = init_satpres_coeffs(INT(itype))
  END FUNCTION oracle_satpres

  SUBROUTINE oracle_cloud_diag(ie, ke, iis, iie, iks, ike, itype_wcld, clc_diag, q_crit, &
       t, qv, qc, pp, p0, rcld, ps, clc, clwc) BIND(C, name='oracle_cloud_diag')
    INTEGER(c_int), VALUE :: ie, ke, iis, iie, iks, ike, itype_wcld
    REAL(c_double), VALUE :: clc_diag, q_crit
    REAL(c_double), INTENT(IN) :: t(ie, ke), qv(ie, ke), qc(ie, ke), pp(ie, ke), p0(ie, ke), &
         rcld(ie, ke+1), ps(ie)
    REAL(c_double), INTENT(INOUT) :: clc(ie, ke), clwc(ie, ke)
    CALL cloud_diag(clc, clwc, iis, iie, 1, 1, iks, ike, ie, 1, ke, t, qv, qc, pp, p0, rcld, &
         ps, clc_diag, q_crit, itype_wcld)
  END SUBROUTINE oracle_cloud_diag

  SUBROUTINE oracle_fsd(klon, klev, kidia, kfdia, kstart, lcalculate_ice_fsd, fsd_background, &
       fsd_gridlen, zcldlim, deltaz, qv, qi, cc_tot, qv_tot, qc_tot, qi_tot, qx_conv, &
       stratocumulus, fsd) BIND(C, name='oracle_fsd')
    INTEGER(c_int), VALUE :: klon, klev, kidia, kfdia, kstart, lcalculate_ice_fsd
    REAL(c_double), VALUE :: fsd_background, fsd_gridlen, zcldlim
    REAL(c_double), INTENT(IN) :: deltaz(klon, klev), qv(klon, klev), qi(klon, klev), &
         cc_tot(klon, klev), qv_tot(klon, klev), qc_tot(klon, klev), qi_tot(klon, klev), &
         qx_conv(klon, klev)
    INTEGER(c_int), INTENT(IN) :: stratocumulus(klon)
    REAL(c_double), INTENT(INOUT) :: fsd(klon, klev)
    LOGICAL :: lstrato(klon)
    lstrato(:) = stratocumulus(:) /= 0
    CALL calculate_fsd_mod(kidia=kidia, kfdia=kfdia, klon=klon, kstart=kstart, klev=klev, &
         lacc=.FALSE., lcalculate_ice_fsd=lcalculate_ice_fsd /= 0, deltaz=deltaz, qv=qv, qi=qi, &
         fsd_background=fsd_background, fsd_gridlen=fsd_gridlen, cc_tot=cc_tot, qv_tot=qv_tot, &
         qc_tot=qc_tot, qi_tot=qi_tot, qx_conv=qx_conv, stratocumulus=lstrato, zcldlim=zcldlim, &
         fsd=fsd)
  END SUBROUTINE oracle_fsd

END MODULE icon_cloud_diag_fsd_oracle

! BIND(C) entry points for the compiled ICON aerosol / cloud-droplet-number oracle (via ctypes).
!
! Every entry only forwards to a routine of ICON's mo_cpl_aerosol_microphys (pinned commit, compiled from
! the verbatim file with one access line added, see the job file) or copies module data out.  No
! arithmetic is done here: the DO loops call ICON's scalar routines once per element.
! Scalars are passed by VALUE, arrays are explicit-shape column-major buffers owned by the caller.
! INTENT(INOUT) buffers hold the caller's pre-call content wherever ICON writes nothing (vote A5).
MODULE icon_cpl_aerosol_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp, i4
  USE mo_impl_constants, ONLY: n_camsaermr
  USE mo_cpl_aerosol_microphys, ONLY: lookupt_2D, lookupt_4D, ltab4D, ltab2D, &
       lookupcreate_segalkhain, nccn_lookupcreate_segalkhain_2D, &
       interpol_nccn_segalkhain_4D, interpol_nccn_segalkhain_2D, &
       specccn_segalkhain_simple, specccn_segalkhain_cams, ncn_from_tau_aerosol_speccnconst, &
       ncn_from_tau_aerosol_speccnconst_dust, ice_nucleation_cooper, ice_nucleation_demott, &
       aerosol_prepare_inas_dust, init_cloud_num_cdnc, update_cloud_num, calc_cloud_num_cdnc, &
       calc_cdnc_from_cloud_num
  IMPLICIT NONE
  PRIVATE

CONTAINS

  ! info = (1 if wp is c_double, n_camsaermr, 1 if i4 is c_int)
  SUBROUTINE oracle_info(info) BIND(C, name='oracle_info')
    INTEGER(c_int), INTENT(INOUT) :: info(3)
    info = (/ MERGE(1, 0, wp == c_double), n_camsaermr, MERGE(1, 0, i4 == c_int) /)
  END SUBROUTINE oracle_info

  SUBROUTINE copy4(t, nn, x1, x2, x3, x4, d4, tab4)
    TYPE(lookupt_4D), INTENT(IN) :: t
    INTEGER(c_int), INTENT(INOUT) :: nn(4)
    REAL(c_double), INTENT(INOUT) :: x1(3), x2(5), x3(8), x4(11), d4(8), tab4(3, 5, 8, 11)
    nn = (/ t%n1, t%n2, t%n3, t%n4 /)
    IF (ANY(nn /= (/ 3, 5, 8, 11 /))) RETURN   ! caller checks nn; buffers stay untouched
    x1 = t%x1; x2 = t%x2; x3 = t%x3; x4 = t%x4
    d4 = (/ t%dx1, t%dx2, t%dx3, t%dx4, t%odx1, t%odx2, t%odx3, t%odx4 /)
    tab4 = t%ltable
  END SUBROUTINE copy4

  SUBROUTINE copy2(t, nn, y1, y2, d2, tab2)
    TYPE(lookupt_2D), INTENT(IN) :: t
    INTEGER(c_int), INTENT(INOUT) :: nn(2)
    REAL(c_double), INTENT(INOUT) :: y1(8), y2(11), d2(4), tab2(8, 11)
    nn = (/ t%n1, t%n2 /)
    IF (ANY(nn /= (/ 8, 11 /))) RETURN
    y1 = t%x1; y2 = t%x2
    d2 = (/ t%dx1, t%dx2, t%odx1, t%odx2 /)
    tab2 = t%ltable
  END SUBROUTINE copy2

  ! lookupcreate_segalkhain (fills the module tables ltab4D and ltab2D), then both tables copied out.
  ! d4 = dx1..dx4, odx1..odx4;  d2 = dx1, dx2, odx1, odx2.
  SUBROUTINE oracle_lookupcreate(nn4, x1, x2, x3, x4, d4, tab4, nn2, y1, y2, d2, tab2) &
       BIND(C, name='oracle_lookupcreate')
    INTEGER(c_int), INTENT(INOUT) :: nn4(4), nn2(2)
    REAL(c_double), INTENT(INOUT) :: x1(3), x2(5), x3(8), x4(11), d4(8), tab4(3, 5, 8, 11)
    REAL(c_double), INTENT(INOUT) :: y1(8), y2(11), d2(4), tab2(8, 11)
    CALL lookupcreate_segalkhain()
    CALL copy4(ltab4D, nn4, x1, x2, x3, x4, d4, tab4)
    CALL copy2(ltab2D, nn2, y1, y2, d2, tab2)
  END SUBROUTINE oracle_lookupcreate

  ! nccn_lookupcreate_segalkhain_2D for one (lsigs, r2) from the module 4-D table.
  SUBROUTINE oracle_create2d(lsigs, r2, nn2, y1, y2, d2, tab2) BIND(C, name='oracle_create2d')
    REAL(c_double), VALUE :: lsigs, r2
    INTEGER(c_int), INTENT(INOUT) :: nn2(2)
    REAL(c_double), INTENT(INOUT) :: y1(8), y2(11), d2(4), tab2(8, 11)
    TYPE(lookupt_2D) :: t
    CALL nccn_lookupcreate_segalkhain_2D(ltab4D, lsigs, r2, t)
    CALL copy2(t, nn2, y1, y2, d2, tab2)
  END SUBROUTINE oracle_create2d

  SUBROUTINE oracle_interp4d(n, r2, lsigs, ncn, wcb, nccn) BIND(C, name='oracle_interp4d')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: r2(n), lsigs(n), ncn(n), wcb(n)
    REAL(c_double), INTENT(INOUT) :: nccn(n)
    INTEGER :: i
    DO i = 1, n
      CALL interpol_nccn_segalkhain_4D(ltab4D, r2(i), lsigs(i), ncn(i), wcb(i), nccn(i))
    END DO
  END SUBROUTINE oracle_interp4d

  ! mode 0: the module table ltab2D (r2_fix, lsigs_fix);  mode 1: a table built for (lsigs, r2).
  SUBROUTINE oracle_interp2d(n, mode, lsigs, r2, ncn, wcb, nccn) BIND(C, name='oracle_interp2d')
    INTEGER(c_int), VALUE :: n, mode
    REAL(c_double), VALUE :: lsigs, r2
    REAL(c_double), INTENT(IN) :: ncn(n), wcb(n)
    REAL(c_double), INTENT(INOUT) :: nccn(n)
    TYPE(lookupt_2D) :: t
    INTEGER :: i
    IF (mode == 0) THEN
      DO i = 1, n
        CALL interpol_nccn_segalkhain_2D(ltab2D, ncn(i), wcb(i), nccn(i))
      END DO
    ELSE
      CALL nccn_lookupcreate_segalkhain_2D(ltab4D, lsigs, r2, t)
      DO i = 1, n
        CALL interpol_nccn_segalkhain_2D(t, ncn(i), wcb(i), nccn(i))
      END DO
    END IF
  END SUBROUTINE oracle_interp2d

  SUBROUTINE oracle_specccn_simple(ie, istart, iend, ncn, cloud_num) BIND(C, name='oracle_specccn_simple')
    INTEGER(c_int), VALUE :: ie, istart, iend
    REAL(c_double), INTENT(IN) :: ncn(ie)
    REAL(c_double), INTENT(INOUT) :: cloud_num(ie)
    CALL specccn_segalkhain_simple(ie, istart, iend, ncn, cloud_num)
  END SUBROUTINE oracle_specccn_simple

  SUBROUTINE oracle_specccn_cams(ie, ke, istart, iend, kend, ncn, w, qc, rho, hhl, qnc, cloud_num) &
       BIND(C, name='oracle_specccn_cams')
    INTEGER(c_int), VALUE :: ie, ke, istart, iend, kend
    REAL(c_double), INTENT(IN) :: ncn(ie, ke, n_camsaermr), w(ie, ke+1), qc(ie, ke), rho(ie, ke), hhl(ie, ke+1)
    REAL(c_double), INTENT(INOUT) :: qnc(ie, ke), cloud_num(ie)
    CALL specccn_segalkhain_cams(ie, ke, istart, iend, kend, ncn, w, qc, rho, hhl, qnc, cloud_num)
  END SUBROUTINE oracle_specccn_cams

  SUBROUTINE oracle_ncn_tegen(ie, ke, istart, iend, kstart, kend, hhl, aer_ss, aer_so4, aer_org, aer_dust, ncn) &
       BIND(C, name='oracle_ncn_tegen')
    INTEGER(c_int), VALUE :: ie, ke, istart, iend, kstart, kend
    REAL(c_double), INTENT(IN) :: hhl(ie, ke+1), aer_ss(ie), aer_so4(ie), aer_org(ie), aer_dust(ie)
    REAL(c_double), INTENT(INOUT) :: ncn(ie, ke)
    CALL ncn_from_tau_aerosol_speccnconst(ie, ke, istart, iend, kstart, kend, hhl, &
         aer_ss, aer_so4, aer_org, aer_dust, ncn)
  END SUBROUTINE oracle_ncn_tegen

  ! lacc = .FALSE. (CPU).
  SUBROUTINE oracle_cdnc(ie, nlev, istart, iend, pres_sfc, pres, acdnc, cloud_num, kc_inv, eis, tune_sc_eis) &
       BIND(C, name='oracle_cdnc')
    INTEGER(c_int), VALUE :: ie, nlev, istart, iend
    REAL(c_double), INTENT(IN) :: pres_sfc(ie), pres(ie, nlev), eis(ie)
    REAL(c_double), INTENT(INOUT) :: acdnc(ie, nlev), cloud_num(ie)
    INTEGER(c_int), INTENT(IN) :: kc_inv(ie)
    REAL(c_double), VALUE :: tune_sc_eis
    CALL calc_cdnc_from_cloud_num(istart, iend, nlev, pres_sfc, pres, acdnc, cloud_num, kc_inv, eis, &
         tune_sc_eis, .FALSE.)
  END SUBROUTINE oracle_cdnc

  ! form 1: ICON's call with the four Tegen optical depths (mo_nwp_phy_init.f90:2130-2133);
  ! form 2: ICON's call with the CAMS mixing ratios (mo_nwp_phy_init.f90:2125-2127).
  SUBROUTINE oracle_init_cloud_num_cdnc(icpl_aero_gscp, icpl_aero_conv, form, ie, ke, istart, iend, kend, &
       w, qc, rho, hhl, cdnc, cloud_num, ncn, aer_ss, aer_so4, aer_org, aer_dust) &
       BIND(C, name='oracle_init_cloud_num_cdnc')
    INTEGER(c_int), VALUE :: icpl_aero_gscp, icpl_aero_conv, form, ie, ke, istart, iend, kend
    REAL(c_double), INTENT(IN) :: w(ie, ke+1), qc(ie, ke), rho(ie, ke), hhl(ie, ke+1)
    REAL(c_double), INTENT(INOUT) :: cdnc(ie, ke), cloud_num(ie)
    REAL(c_double), INTENT(IN) :: ncn(ie, ke, n_camsaermr), aer_ss(ie), aer_so4(ie), aer_org(ie), aer_dust(ie)
    IF (form == 2) THEN
      CALL init_cloud_num_cdnc(icpl_aero_gscp, icpl_aero_conv, ie, ke, istart, iend, kend, &
           w, qc, rho, hhl, cdnc, cloud_num, ncn=ncn)
    ELSE
      CALL init_cloud_num_cdnc(icpl_aero_gscp, icpl_aero_conv, ie, ke, istart, iend, kend, &
           w, qc, rho, hhl, cdnc, cloud_num, aer_ss=aer_ss, aer_so4=aer_so4, aer_org=aer_org, aer_dust=aer_dust)
    END IF
  END SUBROUTINE oracle_init_cloud_num_cdnc

  SUBROUTINE oracle_update_cloud_num(ie, ke, istart, iend, kend, hhl, aer_ss, aer_so4, aer_org, aer_dust, &
       cloud_num) BIND(C, name='oracle_update_cloud_num')
    INTEGER(c_int), VALUE :: ie, ke, istart, iend, kend
    REAL(c_double), INTENT(IN) :: hhl(ie, ke+1), aer_ss(ie), aer_so4(ie), aer_org(ie), aer_dust(ie)
    REAL(c_double), INTENT(INOUT) :: cloud_num(ie)
    CALL update_cloud_num(ie, ke, istart, iend, kend, hhl, aer_ss, aer_so4, aer_org, aer_dust, cloud_num)
  END SUBROUTINE oracle_update_cloud_num

  ! ICON's only call form (mo_nh_interface_nwp.f90:1023-1026): ncn present, lacc = .FALSE. here.
  SUBROUTINE oracle_calc_cloud_num_cdnc(icpl_aero_gscp, ie, ke, istart, iend, kend, pres_sfc, pres, w, qc, rho, &
       hhl, kc_inv, eis, tune_sc_eis, cdnc, cloud_num, ncn) BIND(C, name='oracle_calc_cloud_num_cdnc')
    INTEGER(c_int), VALUE :: icpl_aero_gscp, ie, ke, istart, iend, kend
    REAL(c_double), INTENT(IN) :: pres_sfc(ie), pres(ie, ke), w(ie, ke+1), qc(ie, ke), rho(ie, ke), hhl(ie, ke+1)
    INTEGER(c_int), INTENT(IN) :: kc_inv(ie)
    REAL(c_double), INTENT(IN) :: eis(ie)
    REAL(c_double), VALUE :: tune_sc_eis
    REAL(c_double), INTENT(INOUT) :: cdnc(ie, ke), cloud_num(ie)
    REAL(c_double), INTENT(IN) :: ncn(ie, ke, n_camsaermr)
    CALL calc_cloud_num_cdnc(icpl_aero_gscp, ie, ke, istart, iend, kend, pres_sfc, pres, w, qc, rho, &
         hhl, kc_inv, eis, tune_sc_eis, cdnc, cloud_num, .FALSE., ncn=ncn)
  END SUBROUTINE oracle_calc_cloud_num_cdnc

  SUBROUTINE oracle_cooper(n, t, znin) BIND(C, name='oracle_cooper')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(INOUT) :: znin(n)
    INTEGER :: i
    DO i = 1, n
      CALL ice_nucleation_cooper(t(i), znin(i))
    END DO
  END SUBROUTINE oracle_cooper

  SUBROUTINE oracle_demott(n, t, aerncn, znin) BIND(C, name='oracle_demott')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n), aerncn(n)
    REAL(c_double), INTENT(INOUT) :: znin(n)
    INTEGER :: i
    DO i = 1, n
      CALL ice_nucleation_demott(t(i), aerncn(i), znin(i))
    END DO
  END SUBROUTINE oracle_demott

  SUBROUTINE oracle_dust(n, hhl, hhl1, aer_dust, ncn_dust) BIND(C, name='oracle_dust')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: hhl(n), hhl1(n), aer_dust(n)
    REAL(c_double), INTENT(INOUT) :: ncn_dust(n)
    INTEGER :: i
    DO i = 1, n
      CALL ncn_from_tau_aerosol_speccnconst_dust(hhl(i), hhl1(i), aer_dust(i), ncn_dust(i))
    END DO
  END SUBROUTINE oracle_dust

  SUBROUTINE oracle_inas_dust(ie, ke, istart, iend, kstart, kend, rho, ndusta, ndustb, ndustc, aod, &
       ndust, sdust, aod_crit) BIND(C, name='oracle_inas_dust')
    INTEGER(c_int), VALUE :: ie, ke, istart, iend, kstart, kend
    REAL(c_double), INTENT(IN) :: rho(ie, ke), ndusta(ie, ke), ndustb(ie, ke), ndustc(ie, ke), aod(ie)
    REAL(c_double), INTENT(INOUT) :: ndust(ie, ke), sdust(ie, ke)
    REAL(c_double), VALUE :: aod_crit
    CALL aerosol_prepare_inas_dust(istart, iend, kstart, kend, rho, ndusta, ndustb, ndustc, aod, &
         ndust, sdust, aod_crit)
  END SUBROUTINE oracle_inas_dust

END MODULE icon_cpl_aerosol_oracle

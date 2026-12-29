! Compile against the visibility-only main module from the init oracle recipe.
MODULE oracle_sb2m_init
  USE iso_c_binding, ONLY: c_int, c_double
  USE mo_atm_phy_nwp_config, ONLY: atm_phy_nwp_config
  USE mo_2mom_mcrph_config, ONLY: t_cfg_2mom
  USE mo_2mom_mcrph_config_default, ONLY: cfg_2mom_default
  USE mo_2mom_mcrph_driver, ONLY: two_moment_mcrph_init, ccn_type, cloud_type
  USE mo_2mom_mcrph_main, ONLY: init_2mom_types_base, get_diag_coeffs_2mom, &
       gshedc_coeffs, gshedr_coeffs, hshedc_coeffs, hshedr_coeffs, &
       gshedc_ltab_dgg_03, gshedc_ltab_dgr_02, gshedc_ltab_drr_01, &
       gshedc_ltab_tgg_05, gshedc_ltab_tgg_03, gshedc_ltab_tgr_04, &
       gshedr_ltab_dgg_03, gshedr_ltab_dgr_02, gshedr_ltab_drr_01, &
       gshedr_ltab_tgg_05, gshedr_ltab_tgg_03, gshedr_ltab_tgr_04, &
       hshedc_ltab_dhh_03, hshedc_ltab_dhr_02, hshedc_ltab_drr_01, &
       hshedc_ltab_thh_05, hshedc_ltab_thh_03, hshedc_ltab_thr_04, &
       hshedr_ltab_dhh_03, hshedr_ltab_dhr_02, hshedr_ltab_drr_01, &
       hshedr_ltab_thh_05, hshedr_ltab_thh_03, hshedr_ltab_thr_04
  USE mo_2mom_mcrph_types, ONLY: particle, t_diag_coeffs_2mom, coll_coeffs_ir_pm, ltabdminwgh
  USE mo_2mom_mcrph_util, ONLY: tab, gamlookuptable
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE oracle_sb2m, ONLY: put_particle
  IMPLICIT NONE
CONTAINS
  SUBROUTINE oracle_init_case(profile, ids, base, diag) BIND(C)
    REAL(c_double), INTENT(OUT) :: profile(6), base(132), diag(3)
    INTEGER(c_int), INTENT(OUT) :: ids(3)
    TYPE(t_cfg_2mom) :: cfg
    TYPE(t_diag_coeffs_2mom) :: d
    TYPE(particle) :: p(6)
    INTEGER :: gscp, msg_level, unit, i, offset
    LOGICAL :: supply_cfg
    NAMELIST /init_case/ gscp, msg_level, supply_cfg, cfg

    cfg = cfg_2mom_default
    OPEN(NEWUNIT=unit, FILE='init.nml', STATUS='old')
    READ(unit, NML=init_case)
    CLOSE(unit)
    atm_phy_nwp_config(1)%inwp_gscp = gscp
    IF (init_satpres_coeffs(1) /= 0) ERROR STOP 'init_satpres_coeffs'
    profile = 0
    IF (gscp == 5) THEN
      CALL two_moment_mcrph_init(gscp, profile(1), profile(2), profile(3), profile(4), &
                                profile(5), profile(6), msg_level, cfg)
    ELSEIF (supply_cfg) THEN
      CALL two_moment_mcrph_init(gscp, msg_level=msg_level, cfg_2mom=cfg)
    ELSE
      CALL two_moment_mcrph_init(gscp, msg_level=msg_level)
    ENDIF

    ids = [ccn_type, cloud_type, MERGE(1, 0, ASSOCIATED(tab%ltable))]
    CALL init_2mom_types_base(p(1), p(2), p(3), p(4), p(5), p(6))
    offset = 0
    DO i=1,6
      CALL put_particle(base, offset, p(i))
    ENDDO
    d = get_diag_coeffs_2mom()
    diag = [d%coeff_v3_kef_hail, d%coeff_v2_kef_hail, d%coeff_v1_kef_hail]
  END SUBROUTINE oracle_init_case

  SUBROUTINE oracle_init_shedding(pair, co, sc, x, xhr, igf, igfhr) BIND(C)
    INTEGER(c_int), VALUE :: pair
    REAL(c_double), INTENT(OUT) :: co(46), sc(5,6), x(2000,6), xhr(10,6), igf(2000,6), igfhr(10,6)
    TYPE(coll_coeffs_ir_pm) :: c
    TYPE(gamlookuptable) :: t(6)
    INTEGER :: i

    SELECT CASE(pair)
    CASE(1)
      c = gshedc_coeffs
      t = [gshedc_ltab_dgg_03, gshedc_ltab_dgr_02, gshedc_ltab_drr_01, &
           gshedc_ltab_tgg_05, gshedc_ltab_tgg_03, gshedc_ltab_tgr_04]
    CASE(2)
      c = gshedr_coeffs
      t = [gshedr_ltab_dgg_03, gshedr_ltab_dgr_02, gshedr_ltab_drr_01, &
           gshedr_ltab_tgg_05, gshedr_ltab_tgg_03, gshedr_ltab_tgr_04]
    CASE(3)
      c = hshedc_coeffs
      t = [hshedc_ltab_dhh_03, hshedc_ltab_dhr_02, hshedc_ltab_drr_01, &
           hshedc_ltab_thh_05, hshedc_ltab_thh_03, hshedc_ltab_thr_04]
    CASE(4)
      c = hshedr_coeffs
      t = [hshedr_ltab_dhh_03, hshedr_ltab_dhr_02, hshedr_ltab_drr_01, &
           hshedr_ltab_thh_05, hshedr_ltab_thh_03, hshedr_ltab_thr_04]
    CASE DEFAULT
      ERROR STOP 'shedding pair'
    END SELECT
    ! Pack in logical row order, matching the moment and collision axes.
    co = [RESHAPE(TRANSPOSE(c%moma), [10]), RESHAPE(TRANSPOSE(c%momb), [10]), &
          RESHAPE(TRANSPOSE(c%delta_aa), [4]), RESHAPE(TRANSPOSE(c%delta_ab), [4]), &
          RESHAPE(TRANSPOSE(c%delta_bb), [4]), RESHAPE(TRANSPOSE(c%theta_aa), [4]), &
          RESHAPE(TRANSPOSE(c%theta_ab), [4]), RESHAPE(TRANSPOSE(c%theta_bb), [4]), c%lamfakt_a, c%lamfakt_b]
    DO i=1,6
      IF (t(i)%n /= 2000 .OR. t(i)%nhr /= 10 .OR. .NOT. t(i)%is_initialized) ERROR STOP 'shedding table size'
      sc(:,i) = [t(i)%a, t(i)%dx, t(i)%dxhr, t(i)%odx, t(i)%odxhr]
      x(:,i) = t(i)%x
      xhr(:,i) = t(i)%xhr
      igf(:,i) = t(i)%igf
      igfhr(:,i) = t(i)%igfhr
    ENDDO
  END SUBROUTINE oracle_init_shedding

  SUBROUTINE oracle_init_hail_dmin_sizes(n) BIND(C)
    INTEGER(c_int), INTENT(OUT) :: n(4)
    IF (.NOT. ltabdminwgh%is_initialized) ERROR STOP 'hail table uninitialized'
    n = [ltabdminwgh%n1, ltabdminwgh%n2, ltabdminwgh%n3, ltabdminwgh%n4]
  END SUBROUTINE oracle_init_hail_dmin_sizes

  SUBROUTINE oracle_init_hail_dmin(n1, n2, n3, n4, sc, x1, x2, x3, x4, table) BIND(C)
    INTEGER(c_int), VALUE :: n1,n2,n3,n4
    REAL(c_double), INTENT(OUT) :: sc(8), x1(n1), x2(n2), x3(n3), x4(n4), table(n1,n2,n3,n4)
    ASSOCIATE (t => ltabdminwgh)
      sc = [t%dx1, t%dx2, t%dx3, t%dx4, t%odx1, t%odx2, t%odx3, t%odx4]
      x1 = t%x1; x2 = t%x2; x3 = t%x3; x4 = t%x4; table = t%ltable
    END ASSOCIATE
  END SUBROUTINE oracle_init_hail_dmin
END MODULE oracle_sb2m_init

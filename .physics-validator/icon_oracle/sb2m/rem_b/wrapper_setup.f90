! Public entry points use the original ICON modules.
MODULE oracle_rem_b_setup
  USE ISO_C_BINDING, ONLY: C_INT, C_DOUBLE
  USE mo_kind, ONLY: wp
  USE mo_atm_phy_nwp_config, ONLY: atm_phy_nwp_config
  USE mo_2mom_mcrph_config, ONLY: t_cfg_2mom
  USE mo_2mom_mcrph_config_default, ONLY: cfg_2mom_default
  USE mo_2mom_mcrph_types, ONLY: particle, particle_coeffs, aerosol_ccn, coll_coeffs_ir_pm, t_diag_coeffs_2mom
  USE mo_2mom_mcrph_main, ONLY: init_2mom_types_base, init_2mom_scheme_once, rain_coeffs, ccn_coeffs
  USE mo_2mom_mcrph_setup, ONLY: cfg_params, particle_mass, particle_normdiameter, particle_lwf_idx, &
       rain_mue_dm_relation, fracmoment_gamma_explog, setup_cloud_autoconversion_sb, setup_particle_coeffs, &
       setup_particle_coll_pm_type1, setup_particle_coll_pm_type1_bfull, set_ccn_cloud_type, setup_diag_coeffs
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: base_particles
CONTAINS
  SUBROUTINE base_particles(gscp, p)
    INTEGER, INTENT(IN) :: gscp
    TYPE(particle), INTENT(OUT) :: p(6)
    atm_phy_nwp_config(1)%inwp_gscp = gscp
    CALL init_2mom_types_base(p(1), p(2), p(3), p(4), p(5), p(6))
  END SUBROUTINE

  SUBROUTINE setup_particles(gscp, values) BIND(C)
    INTEGER(C_INT), VALUE :: gscp
    REAL(C_DOUBLE), INTENT(OUT) :: values(11,6)
    TYPE(particle) :: p(6)
    INTEGER :: i
    CALL base_particles(gscp, p)
    DO i=1,6
      values(:,i) = [p(i)%nu, p(i)%mu, p(i)%x_max, p(i)%x_min, p(i)%a_geo, p(i)%b_geo, p(i)%a_vel, p(i)%b_vel, &
                     p(i)%lwf_cnorm1, p(i)%lwf_cnorm2, p(i)%lwf_cnorm3]
    END DO
  END SUBROUTINE

  SUBROUTINE setup_rain_coefficients(values) BIND(C)
    REAL(C_DOUBLE), INTENT(OUT) :: values(5)
    TYPE(particle) :: p(6)
    INTEGER :: ccn_type, cloud_type
    atm_phy_nwp_config(1)%inwp_gscp = 4
    cfg_params = cfg_2mom_default
    CALL set_ccn_cloud_type(ccn_type, cloud_type, ccn_coeffs, zcfg_2mom=cfg_params)
    CALL init_2mom_scheme_once(p(1), p(2), p(3), p(4), p(5), p(6), cloud_type + cfg_params%iwarmrain, 0)
    values = [rain_coeffs%cmu0, rain_coeffs%cmu1, rain_coeffs%cmu2, rain_coeffs%cmu3, rain_coeffs%cmu4]
  END SUBROUTINE

  SUBROUTINE setup_mass(sp, n, d, values) BIND(C)
    INTEGER(C_INT), VALUE :: sp, n
    REAL(C_DOUBLE), INTENT(IN) :: d(n)
    REAL(C_DOUBLE), INTENT(OUT) :: values(n)
    TYPE(particle) :: p(6)
    CALL base_particles(4, p)
    values = particle_mass(p(sp), d)
  END SUBROUTINE

  SUBROUTINE setup_normdiameter(sp, n, d, values) BIND(C)
    INTEGER(C_INT), VALUE :: sp, n
    REAL(C_DOUBLE), INTENT(IN) :: d(n)
    REAL(C_DOUBLE), INTENT(OUT) :: values(n)
    TYPE(particle) :: p(6)
    INTEGER :: i
    CALL base_particles(7, p)
    DO i=1,n
      values(i) = particle_normdiameter(p(sp), d(i))
    END DO
  END SUBROUTINE

  SUBROUTINE setup_lwf_idx(ni, nj, q, l, n, i, j, values) BIND(C)
    INTEGER(C_INT), VALUE :: ni, nj, n
    REAL(C_DOUBLE), TARGET, INTENT(IN) :: q(ni,nj), l(ni,nj)
    INTEGER(C_INT), INTENT(IN) :: i(n), j(n)
    REAL(C_DOUBLE), INTENT(OUT) :: values(n)
    TYPE(particle) :: p
    INTEGER :: k
    p%q => q
    p%l => l
    DO k=1,n
      values(k) = particle_lwf_idx(p, i(k), j(k))
    END DO
  END SUBROUTINE

  SUBROUTINE setup_rain_relation(n, d, values) BIND(C)
    INTEGER(C_INT), VALUE :: n
    REAL(C_DOUBLE), INTENT(IN) :: d(n)
    REAL(C_DOUBLE), INTENT(OUT) :: values(n)
    INTEGER :: i
    DO i=1,n
      values(i) = rain_mue_dm_relation(rain_coeffs, d(i))
    END DO
  END SUBROUTINE

  SUBROUTINE setup_fracmoment_explog(sp, fexp, value) BIND(C)
    INTEGER(C_INT), VALUE :: sp
    REAL(C_DOUBLE), VALUE :: fexp
    REAL(C_DOUBLE), INTENT(OUT) :: value
    TYPE(particle) :: p(6)
    CALL base_particles(4, p)
    value = fracmoment_gamma_explog(p(sp), fexp)
  END SUBROUTINE

  SUBROUTINE setup_autoconversion(mu, nu, x_max, values) BIND(C)
    REAL(C_DOUBLE), VALUE :: mu, nu, x_max
    REAL(C_DOUBLE), INTENT(OUT) :: values(3)
    TYPE(particle) :: p(6)
    TYPE(particle_coeffs) :: c
    CALL base_particles(4, p)
    p(1)%mu = mu
    p(1)%nu = nu
    p(1)%x_max = x_max
    CALL setup_particle_coeffs(p(1), c)
    CALL setup_cloud_autoconversion_sb(p(1), c)
    values = [c%k_au, c%k_sc, c%c_z]
  END SUBROUTINE

  SUBROUTINE setup_collisions(spa, spb, bfull, values) BIND(C)
    INTEGER(C_INT), VALUE :: spa, spb, bfull
    REAL(C_DOUBLE), INTENT(OUT) :: values(46)
    TYPE(particle) :: p(6)
    TYPE(coll_coeffs_ir_pm) :: c
    CALL base_particles(4, p)
    IF (bfull == 0) THEN
      CALL setup_particle_coll_pm_type1(p(spa), p(spb), c)
    ELSE
      CALL setup_particle_coll_pm_type1_bfull(p(spa), p(spb), c)
    END IF
    ! Use Fortran column-major ordering at the ABI boundary.
    values = [RESHAPE(c%moma,[10]), RESHAPE(c%momb,[10]), RESHAPE(c%delta_aa,[4]), RESHAPE(c%delta_bb,[4]), &
              RESHAPE(c%delta_ab,[4]), RESHAPE(c%theta_aa,[4]), RESHAPE(c%theta_bb,[4]), RESHAPE(c%theta_ab,[4]), &
              c%lamfakt_a, c%lamfakt_b]
  END SUBROUTINE

  SUBROUTINE setup_ccn(has_n_cn0, has_cfg, ccn_type, n_cn0, wcb_min, values) BIND(C)
    INTEGER(C_INT), VALUE :: has_n_cn0, has_cfg, ccn_type
    REAL(C_DOUBLE), VALUE :: n_cn0, wcb_min
    REAL(C_DOUBLE), INTENT(OUT) :: values(10)
    TYPE(t_cfg_2mom) :: cfg
    TYPE(t_cfg_2mom), POINTER :: cfg_opt
    REAL(wp), TARGET :: n_cn0_target
    REAL(wp), POINTER :: n_cn0_opt
    TYPE(aerosol_ccn) :: c
    INTEGER :: typ, cloud_type
    TARGET :: cfg
    cfg_params = cfg_2mom_default
    cfg_params%ccn_wcb_min = wcb_min
    cfg = cfg_2mom_default
    cfg%ccn_type = ccn_type
    cfg_opt => NULL()
    IF (has_cfg /= 0) cfg_opt => cfg
    n_cn0_target = n_cn0
    n_cn0_opt => NULL()
    IF (has_n_cn0 /= 0) n_cn0_opt => n_cn0_target
    CALL set_ccn_cloud_type(typ, cloud_type, c, n_cn0_opt, cfg_opt)
    values = [REAL(typ,wp), REAL(cloud_type,wp), c%Ncn0, c%Nmin, c%lsigs, c%R2, c%etas, c%wcb_min, c%z0, c%z1e]
  END SUBROUTINE

  SUBROUTINE setup_diag(sp, values) BIND(C)
    INTEGER(C_INT), VALUE :: sp
    REAL(C_DOUBLE), INTENT(OUT) :: values(3)
    TYPE(particle) :: p(6)
    TYPE(t_diag_coeffs_2mom) :: c
    CALL base_particles(4, p)
    CALL setup_diag_coeffs(p(sp), c)
    values = [c%coeff_v3_kef_hail, c%coeff_v2_kef_hail, c%coeff_v1_kef_hail]
  END SUBROUTINE
END MODULE

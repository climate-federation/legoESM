! Private entry points use only the accessibility copy of ICON setup.
MODULE oracle_rem_b_setup_acc
  USE ISO_C_BINDING, ONLY: C_INT, C_DOUBLE
  USE mo_2mom_mcrph_types, ONLY: particle
  USE oracle_rem_b_setup, ONLY: base_particles
  USE mo_2mom_mcrph_setup_acc, ONLY: fracmoment_gamma, lambda_gamma, D_average_factor, &
       coll_delta_aa_pm_fix, coll_delta_ab_pm_fix, coll_theta_aa_pm_fix, coll_theta_ab_pm_fix, &
       coll_delta_aa_pm_bfull_fix, coll_delta_bb_pm_bfull_fix, coll_delta_ab_pm_bfull_fix, &
       coll_theta_aa_pm_bfull_fix, coll_theta_bb_pm_bfull_fix, coll_theta_ab_pm_bfull_fix, &
       momarg_coll, momargs_coll_gam
  IMPLICIT NONE
CONTAINS
  SUBROUTINE setup_moments(sp, n, fexp, x, arg, values) BIND(C)
    INTEGER(C_INT), VALUE :: sp, n
    REAL(C_DOUBLE), VALUE :: fexp, x
    REAL(C_DOUBLE), INTENT(IN) :: arg(4)
    REAL(C_DOUBLE), INTENT(OUT) :: values(9)
    TYPE(particle) :: p(6)
    CALL base_particles(4, p)
    values = [fracmoment_gamma(p(sp), fexp), lambda_gamma(p(sp), x), D_average_factor(p(sp)), &
              momarg_coll(p(sp), n, arg(1), arg(2), arg(3), arg(4)), momargs_coll_gam(p(sp), n)]
  END SUBROUTINE

  SUBROUTINE setup_collision_helpers(spa, spb, n, m, values) BIND(C)
    INTEGER(C_INT), VALUE :: spa, spb, n, m
    REAL(C_DOUBLE), INTENT(OUT) :: values(10)
    TYPE(particle) :: p(6), a, b
    CALL base_particles(4, p)
    a = p(spa)
    b = p(spb)
    values = [coll_delta_aa_pm_fix(a,b,n,m), coll_delta_ab_pm_fix(a,b,n,m), &
              coll_theta_aa_pm_fix(a), coll_theta_ab_pm_fix(a,b), &
              coll_delta_aa_pm_bfull_fix(a,b,n,m), coll_delta_bb_pm_bfull_fix(a,b,n,m), &
              coll_delta_ab_pm_bfull_fix(a,b,n,m), coll_theta_aa_pm_bfull_fix(a), &
              coll_theta_bb_pm_bfull_fix(b,m), coll_theta_ab_pm_bfull_fix(a,b,m)]
  END SUBROUTINE
END MODULE

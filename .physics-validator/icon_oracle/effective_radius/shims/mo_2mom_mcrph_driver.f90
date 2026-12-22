! Oracle shim (vote E5): the Seifert-Beheng two-moment coefficients
! (mo_2mom_mcrph_driver.f90:1400) are not ported (vote E3); the oracle aborts if
! a fixture ever reaches them.
MODULE mo_2mom_mcrph_driver
  USE mo_reff_types, ONLY: t_reff_calc
  USE mo_exception, ONLY: finish
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: two_mom_reff_coefficients
CONTAINS
  SUBROUTINE two_mom_reff_coefficients(reff_calc, return_fct)
    TYPE(t_reff_calc), INTENT(INOUT) :: reff_calc
    LOGICAL,           INTENT(INOUT) :: return_fct
    CALL finish('oracle shim', 'two_mom_reff_coefficients is not part of this oracle')
  END SUBROUTINE two_mom_reff_coefficients
END MODULE mo_2mom_mcrph_driver

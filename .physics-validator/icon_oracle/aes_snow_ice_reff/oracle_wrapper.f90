! BIND(C) entry points for the compiled ICON oracle of mo_snow_ice_reff (called via ctypes).
!
! No arithmetic here: every value written to an output comes from an ICON routine or an
! ICON module variable. Arrays are explicit-shape buffers owned by the caller.
! reff_coeff_fu_ice / reff_coeff_fu_snow / reff_funeedles_snow / reff_funeedles_ice are
! PRIVATE in ICON; the build copy of the module exposes them with one PUBLIC statement
! (build_run_snow_ice_reff_oracle.sbatch checks that this is the only difference).
MODULE icon_snow_ice_reff_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_physical_constants, ONLY: tmelt
  USE mo_snow_ice_reff, ONLY: init_reff_funeedles, snow_reff_funeedles, ice_reff_funeedles, &
       snow_x, ice_x, ice_reff_moss, reff_coeff_fu_ice, reff_coeff_fu_snow, &
       reff_funeedles_snow, reff_funeedles_ice
  USE mo_aes_graupel, ONLY: snow_number, snow_lambda, ice_number
  IMPLICIT NONE
  PRIVATE

CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  ! 4 in ICON's build, 8 under -fdefault-real-8: lets the job check which build it loaded.
  INTEGER(c_int) FUNCTION oracle_default_real_kind() BIND(C, name='oracle_default_real_kind')
    oracle_default_real_kind = KIND(1.0)
  END FUNCTION oracle_default_real_kind

  ! ICON's melting temperature, so the fixture generator builds its temperature ties from
  ! the compiled constant instead of a retyped literal.
  REAL(c_double) FUNCTION oracle_tmelt() BIND(C, name='oracle_tmelt')
    oracle_tmelt = tmelt
  END FUNCTION oracle_tmelt

  ! The module's two coefficient arrays (call oracle_init first: ICON leaves them unset).
  SUBROUTINE oracle_coeff(coeff_ice, coeff_snow) BIND(C, name='oracle_coeff')
    REAL(c_double), INTENT(OUT) :: coeff_ice(5), coeff_snow(5)
    coeff_ice = reff_coeff_fu_ice
    coeff_snow = reff_coeff_fu_snow
  END SUBROUTINE oracle_coeff

  SUBROUTINE oracle_init() BIND(C, name='oracle_init')
    CALL init_reff_funeedles
  END SUBROUTINE oracle_init

  ! The five public ELEMENTAL functions of (temp, rho, q); q is qi for the ice functions and
  ! qs for the snow functions.
  SUBROUTINE oracle_reff(n, temp, rho, q, o_ice_x, o_ice_reff_moss, o_ice_reff_funeedles, &
       o_snow_x, o_snow_reff_funeedles) BIND(C, name='oracle_reff')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: temp(n), rho(n), q(n)
    REAL(c_double), INTENT(OUT) :: o_ice_x(n), o_ice_reff_moss(n), o_ice_reff_funeedles(n), &
         o_snow_x(n), o_snow_reff_funeedles(n)
    o_ice_x = ice_x(temp, rho, q)
    o_ice_reff_moss = ice_reff_moss(temp, rho, q)
    o_ice_reff_funeedles = ice_reff_funeedles(temp, rho, q)
    o_snow_x = snow_x(temp, rho, q)
    o_snow_reff_funeedles = snow_reff_funeedles(temp, rho, q)
  END SUBROUTINE oracle_reff

  ! The two private radius functions of the mean particle mass x.
  SUBROUTINE oracle_fu_x(n, x, o_reff_funeedles_ice, o_reff_funeedles_snow) BIND(C, name='oracle_fu_x')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: x(n)
    REAL(c_double), INTENT(OUT) :: o_reff_funeedles_ice(n), o_reff_funeedles_snow(n)
    o_reff_funeedles_ice = reff_funeedles_ice(x)
    o_reff_funeedles_snow = reff_funeedles_snow(x)
  END SUBROUTINE oracle_fu_x

  ! Traces of the three mo_aes_graupel functions the module calls, with the arguments
  ! snow_x / ice_x pass: rho_s = rho*qs is supplied by the caller, snow_lambda gets
  ! ICON's own snow_number as ns.
  SUBROUTINE oracle_helpers(n, temp, rho, rho_s, o_ice_number, o_snow_number, o_snow_lambda) &
       BIND(C, name='oracle_helpers')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: temp(n), rho(n), rho_s(n)
    REAL(c_double), INTENT(OUT) :: o_ice_number(n), o_snow_number(n), o_snow_lambda(n)
    INTEGER :: i
    DO i = 1, n
      o_ice_number(i) = ice_number(temp(i), rho(i))
      o_snow_number(i) = snow_number(temp(i), rho_s(i))
      o_snow_lambda(i) = snow_lambda(rho_s(i), o_snow_number(i))
    END DO
  END SUBROUTINE oracle_helpers

END MODULE icon_snow_ice_reff_oracle

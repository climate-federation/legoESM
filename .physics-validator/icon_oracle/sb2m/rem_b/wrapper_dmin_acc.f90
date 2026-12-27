! Access-build-only bindings. All numeric helper outputs call the sed copy.
MODULE wrapper_dmin_acc
  USE iso_c_binding, ONLY: c_double, c_int, c_int64_t
  USE mo_2mom_mcrph_dmin_wetgrowth_acc, ONLY: dwg_fpi, vent_v, e_colli, e_collw, vfall_graupel, &
       Cice, Cwater, diff_vap_air, dyn_visc_air, esat_i, esat_w, esat_w_bolton, Lh_m, Lh_s, Lh_e, &
       conduct_air, conduct_water, locate, linint, miss_value
  IMPLICIT NONE
  PRIVATE
CONTAINS
  SUBROUTINE dmin_oracle_helper(which, n, nargs, x, y) BIND(C)
    INTEGER(c_int), VALUE :: which, n, nargs
    REAL(c_double), INTENT(in) :: x(nargs,n)
    REAL(c_double), INTENT(out) :: y(n)
    INTEGER :: i

    DO i=1,n
      ASSOCIATE (a => x(:,i))
        SELECT CASE(which)
        CASE(1)
          y(i) = dwg_fpi(a(1),a(2),a(3),a(4),a(5),a(6),a(7),a(8),a(9))
        CASE(2)
          y(i) = vent_v(a(1),a(2),a(3),a(4))
        CASE(3)
          y(i) = e_colli(a(1))
        CASE(4)
          y(i) = e_collw(a(1))
        CASE(5)
          y(i) = vfall_graupel(a(1),a(2),a(3),a(4),a(5),a(6),a(7))
        CASE(6)
          y(i) = Cice(a(1))
        CASE(7)
          y(i) = Cwater(a(1))
        CASE(8)
          y(i) = diff_vap_air(a(1),a(2))
        CASE(9)
          y(i) = dyn_visc_air(a(1))
        CASE(10)
          y(i) = esat_i(a(1))
        CASE(11)
          y(i) = esat_w(a(1))
        CASE(12)
          y(i) = esat_w_bolton(a(1))
        CASE(13)
          y(i) = Lh_m(a(1))
        CASE(14)
          y(i) = Lh_s(a(1))
        CASE(15)
          y(i) = Lh_e(a(1))
        CASE(16)
          y(i) = conduct_air(a(1))
        CASE(17)
          y(i) = conduct_water(a(1))
        CASE(18)
          y(i) = linint(a(1),a(2),a(3),a(4),a(5))
        CASE DEFAULT
          ERROR STOP 'dmin oracle: unknown helper'
        END SELECT
      END ASSOCIATE
    END DO
  END SUBROUTINE

  SUBROUTINE dmin_oracle_locate(n, m, axis, x, y) BIND(C)
    INTEGER(c_int), VALUE :: n, m
    REAL(c_double), INTENT(in) :: axis(n), x(m)
    INTEGER(c_int64_t), INTENT(out) :: y(m)
    INTEGER :: i, j

    DO i=1,m
      CALL locate(axis, n, x(i), j)
      y(i) = j
    END DO
  END SUBROUTINE

  SUBROUTINE dmin_oracle_iterations(np, nt, nw, ni, p, t, w, ice, a, counts, before_fill) BIND(C)
    INTEGER(c_int), VALUE :: np, nt, nw, ni
    REAL(c_double), INTENT(in) :: p(np), t(nt), w(nw), ice(ni), a(4)
    INTEGER(c_int64_t), INTENT(out) :: counts(np,nt,nw,ni)
    REAL(c_double), INTENT(out) :: before_fill(np,nt,nw,ni)
    INTEGER :: i, j, k, l, iteration, calls
    INTEGER, PARAMETER :: maxiter = 100
    REAL(c_double) :: old, new, change

    ! Diagnostic replay of the scalar loop in dmin_wetgrowth_lookupcreate.
    ! Counts are actual calls (including the call that triggers the sentinel).
    ! The public lookup result is obtained independently from liboracle.
    counts = 0
    before_fill = 0
    DO j=1,nt
      IF (t(j) >= 0.0_c_double) CYCLE
      DO i=1,np
        DO l=1,ni
          DO k=1,nw
            iteration = 0
            calls = 0
            old = 5.e-3_c_double
            change = 1.0_c_double
            DO WHILE (ABS(change) > 1.e-4_c_double .AND. iteration < maxiter)
              iteration = iteration + 1
              calls = calls + 1
              new = dwg_fpi(a(1),a(2),a(3),a(4),old,t(j),p(i),w(k),ice(l))
              IF (new <= 0.0_c_double) iteration = maxiter + 1
              change = (new - old) / old
              old = new
            END DO
            counts(i,j,k,l) = calls
            IF (ABS(change) > 1.e-4_c_double) THEN
              before_fill(i,j,k,l) = miss_value
            ELSE
              before_fill(i,j,k,l) = MIN(new,999.99_c_double)
            END IF
          END DO
        END DO
      END DO
    END DO
  END SUBROUTINE
END MODULE wrapper_dmin_acc

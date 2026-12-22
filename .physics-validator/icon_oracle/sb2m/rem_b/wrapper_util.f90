! Public utility entry points from the unmodified ICON module.
MODULE wrapper_util
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_2mom_mcrph_types, ONLY: particle
  USE mo_2mom_mcrph_util, ONLY: dmin_wetgrowth_fun, dmin_wetgrowth_fit_check, e_stick, &
    rat2do3, dyn_visc_sutherland, Dv_Rasmussen, ka_Rasmussen, lh_evap_RH87, &
    lh_melt_RH87, set_qnh_Dmean
  IMPLICIT NONE
CONTAINS
  SUBROUTINE util_fit(n,p,t,qw,qi,out) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: p(n), t(n), qw(n), qi(n)
    REAL(c_double), INTENT(OUT) :: out(n)
    out = dmin_wetgrowth_fun(p,t,qw,qi)
  END SUBROUTINE

  SUBROUTINE util_fit_check(n,coeff,out) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: coeff(4,n)
    REAL(c_double), INTENT(OUT) :: out(n)
    TYPE(particle) :: part
    INTEGER :: i
    DO i=1,n
      part%a_geo = coeff(1,i)
      part%b_geo = coeff(2,i)
      part%a_vel = coeff(3,i)
      part%b_vel = coeff(4,i)
      out(i) = MERGE(1.0_c_double,0.0_c_double,dmin_wetgrowth_fit_check(part))
    END DO
  END SUBROUTINE

  SUBROUTINE util_stick(n,istick,t,out) BIND(C)
    INTEGER(c_int), VALUE :: n, istick
    REAL(c_double), INTENT(IN) :: t(n)
    REAL(c_double), INTENT(OUT) :: out(n)
    INTEGER :: i
    DO i=1,n
      out(i) = e_stick(t(i),istick)
    END DO
  END SUBROUTINE

  SUBROUTINE util_rational(n,x,y,a,b,out) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: x(n), y(n), a(10), b(9)
    REAL(c_double), INTENT(OUT) :: out(n)
    INTEGER :: i
    DO i=1,n
      out(i) = rat2do3(x(i),y(i),a,b)
    END DO
  END SUBROUTINE

  SUBROUTINE util_transport(n,t,p,visc,dv,ka,evap,melt) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: t(n), p(n)
    REAL(c_double), INTENT(OUT) :: visc(n), dv(n), ka(n), evap(n), melt(n)
    visc = dyn_visc_sutherland(t)
    dv = Dv_Rasmussen(t,p)
    ka = ka_Rasmussen(t)
    evap = lh_evap_RH87(t)
    melt = lh_melt_RH87(t)
  END SUBROUTINE

  SUBROUTINE util_hail_number(n,qh,rho,d,out) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: qh(n), rho(n), d(n)
    REAL(c_double), INTENT(OUT) :: out(n)
    INTEGER :: i
    DO i=1,n
      out(i) = set_qnh_Dmean(qh(i),rho(i),d(i))
    END DO
  END SUBROUTINE
END MODULE wrapper_util

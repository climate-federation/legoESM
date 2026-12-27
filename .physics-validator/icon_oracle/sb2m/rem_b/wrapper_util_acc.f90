! Private utility entry points from the visibility-only access copy.
MODULE wrapper_util_acc
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_2mom_mcrph_util_acc, ONLY: gamma_q, incgfct_upper, incgfct, gamlookuptable, &
    incgfct_lower_lookup_parabolic, incgfct_upper_lookup_parabolic, dmin_wetgrowth_graupel, &
    pvec_wg_g, Tvec_wg_g, qwvec_wg_g, qivec_wg_g, dmin_wg_g, anzp_wg, anzT_wg, anzw_wg, anzi_wg
  IMPLICIT NONE
CONTAINS
  SUBROUTINE util_gamma(n,a,x,x1,out_q,out_gln,out_upper,out_interval) BIND(C)
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: a(n), x(n), x1(n)
    REAL(c_double), INTENT(OUT) :: out_q(n), out_gln(n), out_upper(n), out_interval(n)
    INTEGER :: i
    DO i=1,n
      out_q(i) = gamma_q(a(i),x(i),out_gln(i))
      out_upper(i) = incgfct_upper(a(i),x(i))
      out_interval(i) = incgfct(a(i),x1(i),x(i))
    END DO
  END SUBROUTINE

  SUBROUTINE util_parabolic(n,nl,nh,x,lo,hi,g,gh,odx,odxhr,lower,upper) BIND(C)
    INTEGER(c_int), VALUE :: n,nl,nh
    REAL(c_double), VALUE :: odx,odxhr
    REAL(c_double), INTENT(IN) :: x(n)
    REAL(c_double), INTENT(IN), TARGET :: lo(nl), hi(nh), g(nl), gh(nh)
    REAL(c_double), INTENT(OUT) :: lower(n), upper(n)
    TYPE(gamlookuptable) :: tab
    INTEGER :: i
    tab%n = nl
    tab%nhr = nh
    tab%x => lo
    tab%xhr => hi
    tab%igf => g
    tab%igfhr => gh
    tab%odx = odx
    tab%odxhr = odxhr
    DO i=1,n
      lower(i) = incgfct_lower_lookup_parabolic(x(i),tab)
      upper(i) = incgfct_upper_lookup_parabolic(x(i),tab)
    END DO
  END SUBROUTINE

  SUBROUTINE util_legacy(n,np,nt,nw,ni,paxis,taxis,waxis,iaxis,table,p,t,qw,qi,out) BIND(C)
    INTEGER(c_int), VALUE :: n,np,nt,nw,ni
    REAL(c_double), INTENT(IN) :: paxis(np), taxis(nt), waxis(nw), iaxis(ni), table(np,nt,nw,ni)
    REAL(c_double), INTENT(IN) :: p(n), t(n), qw(n), qi(n)
    REAL(c_double), INTENT(OUT) :: out(n)
    INTEGER :: i
    ! Supply the existing S2 table to the legacy routine's module storage.
    ! The obsolete ASCII reader and its unavailable data are unnecessary.
    anzp_wg = np
    anzT_wg = nt
    anzw_wg = nw
    anzi_wg = ni
    pvec_wg_g = paxis
    Tvec_wg_g = taxis
    qwvec_wg_g = waxis
    qivec_wg_g = iaxis
    dmin_wg_g = table
    DO i=1,n
      out(i) = dmin_wetgrowth_graupel(p(i),t(i),qw(i),qi(i))
    END DO
  END SUBROUTINE
END MODULE wrapper_util_acc

! PUBLIC dmin oracle entry points. The linked ICON modules are unmodified.
MODULE wrapper_dmin
  USE iso_c_binding, ONLY: c_char, c_double, c_int
  USE mo_2mom_mcrph_dmin_wetgrowth, ONLY: dmin_wetgrowth_lookupcreate, get_filebase_dmin_lut_file
  USE mo_2mom_mcrph_main, ONLY: init_2mom_types_base
  USE mo_2mom_mcrph_types, ONLY: particle, ltabdminwgh
  USE mo_2mom_mcrph_util, ONLY: init_dmin_wg_gr_ltab_equi
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: dmin_oracle_particle
CONTAINS
  FUNCTION dmin_oracle_particle(kind) RESULT(p)
    INTEGER(c_int), INTENT(in) :: kind
    TYPE(particle) :: p, cl, ra, ic, sn, gr, ha
    CALL init_2mom_types_base(cl, ra, ic, sn, gr, ha)
    SELECT CASE (kind)
    CASE (1)
      p = ha
    CASE (2)
      p = gr
    CASE DEFAULT
      ERROR STOP 'dmin oracle: unknown particle'
    END SELECT
  END FUNCTION

  SUBROUTINE dmin_oracle_lookup(kind, np, nt, nw, ni, op, ot, ow, oi, table, params) BIND(C)
    INTEGER(c_int), VALUE :: kind, np, nt, nw, ni
    REAL(c_double), INTENT(out) :: op(np), ot(nt), ow(nw), oi(ni), table(np,nt,nw,ni), params(4)
    REAL(c_double), ALLOCATABLE :: p(:), t(:), w(:), ice(:), lut(:,:,:,:)
    INTEGER :: n1, n2, n3, n4
    TYPE(particle) :: phail

    phail = dmin_oracle_particle(kind)
    CALL dmin_wetgrowth_lookupcreate(phail, lut, n1, n2, n3, n4, p, t, w, ice)
    IF (ANY([np,nt,nw,ni] /= [n1,n2,n3,n4])) ERROR STOP 'dmin oracle: lookup size'
    op = p
    ot = t
    ow = w
    oi = ice
    table = lut
    params = [phail%a_geo, phail%b_geo, phail%a_vel, phail%b_vel]
  END SUBROUTINE

  SUBROUTINE dmin_oracle_filebase(n, basename, params, out) BIND(C)
    INTEGER(c_int), VALUE :: n
    CHARACTER(c_char), INTENT(in) :: basename(n)
    REAL(c_double), INTENT(in) :: params(4)
    CHARACTER(c_char), INTENT(out) :: out(300)
    CHARACTER(n) :: base
    CHARACTER(300) :: name
    TYPE(particle) :: p
    INTEGER :: i

    DO i=1,n
      base(i:i) = basename(i)
    END DO
    p%a_geo = params(1)
    p%b_geo = params(2)
    p%a_vel = params(3)
    p%b_vel = params(4)
    name = get_filebase_dmin_lut_file(base, p)
    DO i=1,LEN(name)
      out(i) = name(i:i)
    END DO
  END SUBROUTINE

  SUBROUTINE dmin_oracle_resampled_hail(np, nt, nw, ni, op, ot, ow, oi, table, spacing) BIND(C)
    INTEGER(c_int), VALUE :: np, nt, nw, ni
    REAL(c_double), INTENT(out) :: op(np), ot(nt), ow(nw), oi(ni), table(np,nt,nw,ni), spacing(8)
    TYPE(particle) :: hail

    ! Called in a fresh job-private directory. The real initializer generates,
    ! writes and rereads its own temporary NetCDF before populating ltabdminwgh.
    hail = dmin_oracle_particle(1_c_int)
    CALL init_dmin_wg_gr_ltab_equi('dmin_wetgrowth_lookup', hail, 11, nt, ltabdminwgh, 0)
    ASSOCIATE (lut => ltabdminwgh)
      IF (ANY([np,nt,nw,ni] /= [lut%n1,lut%n2,lut%n3,lut%n4])) ERROR STOP 'dmin oracle: resampled size'
      op = lut%x1
      ot = lut%x2
      ow = lut%x3
      oi = lut%x4
      table = lut%ltable
      spacing = [lut%dx1,lut%dx2,lut%dx3,lut%dx4,lut%odx1,lut%odx2,lut%odx3,lut%odx4]
    END ASSOCIATE
  END SUBROUTINE
END MODULE wrapper_dmin

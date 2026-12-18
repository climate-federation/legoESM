! gfortran -O0 -ffp-contract=off -fdump-tree-original: how MIN/MAX and integer powers are lowered
SUBROUTINE probe(a, b, c, r)
  REAL(8), INTENT(IN) :: a, b, c
  REAL(8), INTENT(OUT) :: r(8)
  r(1) = MIN(a, b)
  r(2) = MAX(a, b)
  r(3) = MAX(a, b, c)
  r(4) = a**2
  r(5) = a**3
  r(6) = a**4
  r(7) = SQRT((a-b)**3)
  r(8) = EXP(a*LOG(b))
END SUBROUTINE

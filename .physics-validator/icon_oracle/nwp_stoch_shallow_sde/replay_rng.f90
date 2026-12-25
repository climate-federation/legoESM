! Copy of ../nwp_stoch_deep_sde/replay_rng.f90 (sister unit), module name in the comments changed.
! Control build "replay" (RULES.md, vote A4): takes the place of ICON's cloud_random_numbers.f90 and hands out recorded
! uniforms instead of generating them.  The wrapper passes the column number as seed; element k of the stream of
! column i is replay_u(i, k).  Same type, components and calls as far as mo_stoch_sde.f90 uses them.
MODULE cloud_random_numbers
  USE mo_kind, ONLY: wp, i4
  IMPLICIT NONE
  ENUM, BIND(c)
    ENUMERATOR IRngNative, IRngMinstdVector
  END ENUM
  REAL(wp), POINTER :: replay_u(:,:) => NULL()
  TYPE rng_type
    INTEGER(i4) :: column = 0, nmaxstreams = 0
  CONTAINS
    PROCEDURE :: initialize
    PROCEDURE :: uniform_distribution
  END TYPE rng_type
CONTAINS
  SUBROUTINE initialize(this, itype, iseed, nmaxstreams)
    CLASS(rng_type), INTENT(inout) :: this
    INTEGER(i4), INTENT(in) :: itype, iseed, nmaxstreams
    IF (itype /= IRngMinstdVector) ERROR STOP 'replay: the native generator was requested'
    IF (nmaxstreams > SIZE(replay_u, 2)) ERROR STOP 'replay: more numbers requested than recorded'
    this%column = iseed
    this%nmaxstreams = nmaxstreams
  END SUBROUTINE initialize
  SUBROUTINE uniform_distribution(this, randnum)
    CLASS(rng_type), INTENT(inout) :: this
    REAL(wp), INTENT(out) :: randnum(:)
    IF (SIZE(randnum) /= MAX(this%nmaxstreams, 0)) ERROR STOP 'replay: length differs from nmaxstreams'
    randnum(:) = replay_u(this%column, 1:SIZE(randnum))
  END SUBROUTINE uniform_distribution
END MODULE cloud_random_numbers

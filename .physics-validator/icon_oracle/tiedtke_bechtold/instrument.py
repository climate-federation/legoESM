"""Write-only stage dumps for ICON's CUMASTRN (ForTress in-situ trace).

usage: python instrument.py SRC/mo_cumaster.f90 OUT/mo_cumaster_instr.f90 OUT/tb_dump.f90

Before and after every CALL to the routines in ``TARGETS`` (n-th call -> stage
``<name>_<n>``) every plain-variable actual argument (``x`` or ``a%b``) is dumped with
``CALL tbd('<stage>_pre|post', '<arg>', x)``.  ``tbd`` writes raw Fortran-order bytes plus
an index line ``stage arg type shape`` when a dump directory is set (oracle_set_dump), else
returns at once.  Nothing else changes: the script asserts every source line survives in
order, and the instrumented library's CUMASTRN outputs are checked bitwise against the
uninstrumented oracle (run_oracle.py instr).
"""
import re
import sys

TARGETS = ("cuinin", "cubasen", "cuascn", "cudlfsn", "cuddrafn", "cuflxn", "cudtdqn", "cududv")
SKIP = {"paer_ss"}     # OPTIONAL, absent in the oracle call
IDENT = re.compile(r"^[a-z_][a-z0-9_]*(%[a-z0-9_]+)?$", re.I)

DUMP_MOD = """MODULE tb_dump
  USE, INTRINSIC :: iso_c_binding
  USE mo_kind, ONLY: wp
  IMPLICIT NONE
  PRIVATE
  PUBLIC :: tbd, oracle_set_dump
  CHARACTER(LEN=1024) :: ddir = ''
  INTERFACE tbd
    MODULE PROCEDURE tbd_r0, tbd_r1, tbd_r2, tbd_r3, tbd_i0, tbd_i1, tbd_i2, tbd_l0, tbd_l1, tbd_l2
  END INTERFACE
CONTAINS
  SUBROUTINE oracle_set_dump(path, n) BIND(C, name='oracle_set_dump')
    INTEGER(c_int), VALUE :: n
    CHARACTER(KIND=c_char), INTENT(IN) :: path(n)
    INTEGER :: i
    ddir = ''
    DO i = 1, n
      ddir(i:i) = path(i)
    END DO
  END SUBROUTINE oracle_set_dump
  SUBROUTINE put(stage, nm, typ, shp, u)
    CHARACTER(*), INTENT(IN) :: stage, nm, typ
    INTEGER, INTENT(IN) :: shp(:)
    INTEGER, INTENT(OUT) :: u
    INTEGER :: ui
    OPEN(NEWUNIT=ui, FILE=TRIM(ddir)//'/index.txt', POSITION='APPEND', ACTION='WRITE')
    WRITE(ui, '(A,1X,A,1X,A,*(1X,I0))') stage, nm, typ, shp
    CLOSE(ui)
    OPEN(NEWUNIT=u, FILE=TRIM(ddir)//'/'//stage//'__'//nm//'.bin', ACCESS='STREAM', &
         FORM='UNFORMATTED', STATUS='REPLACE', ACTION='WRITE')
  END SUBROUTINE put
#define BODY(T, SH) IF (LEN_TRIM(ddir) == 0) RETURN; CALL put(stage, nm, T, SH, u); WRITE(u) x; CLOSE(u)
  SUBROUTINE tbd_r0(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; REAL(wp), INTENT(IN) :: x; INTEGER :: u
    BODY('f8', [INTEGER ::])
  END SUBROUTINE
  SUBROUTINE tbd_r1(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; REAL(wp), INTENT(IN) :: x(:); INTEGER :: u
    BODY('f8', SHAPE(x))
  END SUBROUTINE
  SUBROUTINE tbd_r2(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; REAL(wp), INTENT(IN) :: x(:,:); INTEGER :: u
    BODY('f8', SHAPE(x))
  END SUBROUTINE
  SUBROUTINE tbd_r3(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; REAL(wp), INTENT(IN) :: x(:,:,:); INTEGER :: u
    BODY('f8', SHAPE(x))
  END SUBROUTINE
  SUBROUTINE tbd_i0(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; INTEGER, INTENT(IN) :: x; INTEGER :: u
    BODY('i4', [INTEGER ::])
  END SUBROUTINE
  SUBROUTINE tbd_i1(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; INTEGER, INTENT(IN) :: x(:); INTEGER :: u
    BODY('i4', SHAPE(x))
  END SUBROUTINE
  SUBROUTINE tbd_i2(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; INTEGER, INTENT(IN) :: x(:,:); INTEGER :: u
    BODY('i4', SHAPE(x))
  END SUBROUTINE
  SUBROUTINE tbd_l0(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; LOGICAL, INTENT(IN) :: x; INTEGER :: u
    BODY('b4', [INTEGER ::])
  END SUBROUTINE
  SUBROUTINE tbd_l1(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; LOGICAL, INTENT(IN) :: x(:); INTEGER :: u
    BODY('b4', SHAPE(x))
  END SUBROUTINE
  SUBROUTINE tbd_l2(stage, nm, x)
    CHARACTER(*), INTENT(IN) :: stage, nm; LOGICAL, INTENT(IN) :: x(:,:); INTEGER :: u
    BODY('b4', SHAPE(x))
  END SUBROUTINE
END MODULE tb_dump
"""


def call_args(stmt):
    """Top-level comma-separated arguments of 'CALL name ( ... )'."""
    body = stmt[stmt.index("(") + 1: stmt.rindex(")")]
    out, depth, cur = [], 0, ""
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return out


def main(src, dst, dmod):
    lines = open(src).read().split("\n")
    out, count, i = [], {}, 0
    used = False
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^(\s*)CALL\s+(\w+)\b", ln, re.I)
        if not used and re.match(r"^\s*USE mo_adjust", ln, re.I):
            out.append("  USE tb_dump, ONLY: tbd")
            used = True
        if m and m.group(2).lower() in TARGETS:
            name = m.group(2).lower()
            j, stmt_lines = i, []
            while True:
                stmt_lines.append(lines[j])
                code = re.sub(r"!.*", "", lines[j]).rstrip()
                if not code.endswith("&") and code.strip():
                    break
                j += 1
            stmt = " ".join(re.sub(r"!.*", "", s).replace("&", " ") for s in stmt_lines)
            args = [a for a in call_args(stmt) if IDENT.match(a) and a.lower() not in SKIP]
            count[name] = count.get(name, 0) + 1
            stage = f"{name}_{count[name]}"
            ind = m.group(1)
            dump = lambda ph: [f"{ind}CALL tbd('{stage}_{ph}', '{a.replace('%', '.')}', {a})" for a in args]  # noqa: E731
            out += dump("pre") + stmt_lines + dump("post")
            i = j + 1
            continue
        out.append(ln)
        i += 1
    assert used
    # write-only: every source line survives, in order
    it = iter(out)
    assert all(any(o == s for o in it) for s in lines), "a source line was lost"
    open(dst, "w").write("\n".join(out))
    open(dmod, "w").write(DUMP_MOD)
    print("instrumented:", ", ".join(f"{k} x{v}" for k, v in count.items()))


if __name__ == "__main__":
    main(*sys.argv[1:4])

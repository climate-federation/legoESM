"""List the executable Fortran the oracle fixtures never reach (ForTress: UNCOVERED, never
"passing"): contiguous runs of '#####' lines in the gcov files, each with its first
source line, plus per-file line totals.

    python uncovered.py GCOV_DIR > UNCOVERED.txt
"""
import re
import sys
from pathlib import Path

FILES = ("turb_transfer", "turb_diffusion", "turb_utilities", "turb_vertdiff")
LINE = re.compile(r"^\s*([^:]+):\s*(\d+):(.*)$")


def runs(gcov):
    out, cur, ex, un = [], None, 0, 0
    for raw in gcov.read_text().splitlines():
        m = LINE.match(raw)
        if not m or m.group(2) == "0":
            continue
        cnt, ln, src = m.group(1).strip(), int(m.group(2)), m.group(3).strip()
        if cnt == "-":
            continue
        ex += 1
        if cnt.startswith("#####") or cnt.startswith("====="):
            un += 1
            if cur and ln - cur[1] <= 3:
                cur[1] = ln
            else:
                cur = [ln, ln, src]
                out.append(cur)
        elif cur and ln > cur[1]:
            cur = None
    return out, ex, un


def main():
    d = Path(sys.argv[1])
    tot = []
    for f in FILES:
        rs, ex, un = runs(d / f"{f}.f90.gcov")
        if ex == 0:
            sys.exit(f"{f}: no executable lines parsed")
        print(f"== {f}.f90: {un} of {ex} executable lines UNCOVERED, {len(rs)} runs")
        for a, b, src in rs:
            print(f"  {a}-{b}: {src[:100]}")
        tot.append(f"{f} {un}/{ex}")
    print("TOTAL UNCOVERED " + ", ".join(tot))


if __name__ == "__main__":
    main()

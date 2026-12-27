"""List every maxsd / minsd of compiled oracle objects with the instructions before it (RULES.md E5).

gfortran 10.2 -O0 compiles MAX(a, b) / MIN(a, b) of two reals to one maxsd / minsd and chooses per call
site which operand is the destination.  AT&T ``maxsd src,dst`` = (dst > src) ? dst : src and
``minsd src,dst`` = (dst < src) ? dst : src, so the order shows for a NaN operand and for a +0 / -0 tie.

    python minmax_sites.py OBJ [OBJ ...]      (objdump only; nothing is compiled or run)
"""
import subprocess
import sys
from pathlib import Path

CONTEXT = 14


def main(objs):
    n = 0
    for obj in objs:
        txt = subprocess.run(["objdump", "-dr", "--no-show-raw-insn", obj], capture_output=True, text=True,
                             check=True).stdout.splitlines()
        fn = "?"
        for i, ln in enumerate(txt):
            if ln.endswith(">:"):
                fn = ln.split()[-1][:-1]
            if "maxsd" in ln or "minsd" in ln or "maxss" in ln or "minss" in ln:
                n += 1
                print(f"== site {n}: {Path(obj).name} {fn}")
                print("\n".join(txt[max(0, i - CONTEXT): i + 1]))
    print(f"RESULT minmax sites: {n}")


if __name__ == "__main__":
    main(sys.argv[1:])

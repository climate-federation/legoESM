"""Copy of ICON's mo_diag_hailcast.f90 with trace lines inserted (the `trace` control build; RULES.md, "Undefined reads").

    python trace.py <mo_diag_hailcast.f90> <out file>

Only whole lines are inserted: the poison line gives every variable that ICON declares PRIVATE to the embryo loop a chosen
value before each embryo, the CALL lines copy values out.  Without the inserted lines the copy is ICON's pinned file."""
import hashlib
import pathlib
import sys

SHA = "04d9fc6b52b4a21bedb4116b5479c7a0e6fd755a278a0a91b82f2231b07b13a5"
MARK = "  !<hc_trace>\n"
PRIVATE = ("dhails RTIME TFZL FRACT WFZLP PDIFF VDIFF VERH ZFZL RFZL VUFZL DENSAFZL sec P RS TC VU Z LDEPTH DENSA D DENSE FW DELRW "
           "TAU VUMAX VUCORE secdel VT V RI RW XI XW PC DGMV GM1 DGM GM GMW GMI DGMW DGMI DI ANU RE AE D_ICE WATER CRIT TSUM RSUM "
           "PSUM TLAYER PLAYER RLAYER").split()     # the !$ACC PRIVATE lists of lines 274-282 without the integers, DD and tk_embryo
INSERT = {   # the line before which the text goes (must be unique) -> inserted text
    "            ! Set some initial default values": "; ".join(f"{v} = hc_poison" for v in PRIVATE),
    "            !Begin hail simulation time (seconds)":
        "IF (hs == 1) CALL hc_column(jc, KBAS(jc,jb), ZBAS(jc,jb), RWA_new(jc,:,jb), RIA(jc,:,jb)); "
        "CALL hc_start(jc, hs, IFOUT, LEV(jc,hs,jb), [VERH, WFZLP, ZFZL, RFZL, VUFZL, DENSAFZL])",
    "                !move values to previous timestep value":
        "CALL hc_step(jc, hs, IFOUT, LEV(jc,hs,jb), ITYPE, CLOUDON, [sec, VERH, P, Z, TC, RS, VU, VT, DENSA, XW, XI, DELRW, "
        "TS(jc,hs,jb), D, DENSE, FW, GM])",
    "            !Check to make sure something hasn't gone horribly wrong":
        "CALL hc_end(jc, hs, [D, FW, Z, P, LDEPTH, VT, TLAYER, PLAYER, RLAYER])",
}


def main(src, out):
    text = pathlib.Path(src).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != SHA:
        raise SystemExit("mo_diag_hailcast.f90 is not the pinned file")
    new, seen = [], []
    for no, line in enumerate(text.splitlines(keepends=True), 1):
        key = line.rstrip("\n")
        if key in INSERT:
            new.append(INSERT[key] + MARK)
            seen.append(key)
        new.append(line)
        if no == 57:                                 # the last line of ICON's USE list
            new.append("  USE hc_trace, ONLY: hc_poison, hc_column, hc_start, hc_step, hc_end" + MARK)
    if sorted(seen) != sorted(INSERT):
        raise SystemExit(f"anchors found: {seen}")
    if "".join(x for x in new if not x.endswith(MARK)) != text:
        raise SystemExit("the copy without the inserted lines is not ICON's file")
    pathlib.Path(out).write_text("".join(new))
    print(f"RESULT trace copy: {len(seen) + 1} inserted lines, the rest is ICON's file sha256 {SHA}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

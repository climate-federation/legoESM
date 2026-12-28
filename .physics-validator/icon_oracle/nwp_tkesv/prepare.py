"""Write the three source variants of mo_turb_tkesv.f90 the TKESV oracle job compiles.

    python prepare.py PINNED_mo_turb_tkesv.f90 OUT_DIR

Every edit replaces one exact, asserted line (line numbers stay ICON's):
  oracle/  the visibility line `PRIVATE` also makes the six private routines and two private
           constants PUBLIC.  Nothing else.  The banked outputs come from this file.
  lit/     oracle/ with the default-REAL literal of :794 written in working precision
           (the literal control of the -fdefault-real-8 build).
  instr/   oracle/ with MAX / MIN of the reached routines called through counting functions
           that return the same intrinsic, the masks of MERGE counted, and two inserted lines
           of calls that copy local arrays out.  sites.json lists every numbered call.
Each directory also gets tkesv_local_const.inc: its lines 791-799 (PARAMETERs local to
turb_tkesv), which the wrapper compiles only to report their values.
"""
import json
import re
import sys
from pathlib import Path

VIS_LINE, USE_LINE, LIT_LINE, TRACE_A, TRACE_B = 305, 303, 794, 2028, 2690
LOCAL_CONST = (791, 799)
PUBLIC = ("PRIVATE ; PUBLIC :: stabfun_tkesv_light, tridiag, coef_tridiag, sgscld_b95, Pstab2_5, Qstab2_5, "
          "Rvd, cpd_o_rd")
LIT = "REAL(KIND=wp), PARAMETER :: c_tke = d_m**(1./3.)"
LIT_WP = "REAL(KIND=wp), PARAMETER :: c_tke = d_m**(1._wp/3._wp)"
RULER = "!" + "-" * 99
# routines reached with ICON's compile-time switches: (first line, last line, name)
SPANS = [(343, 2694, "turb_tkesv"), (2716, 3406, "init_turb_tkesv"), (4489, 4646, "stabfun_tkesv_light"),
         (4786, 4873, "tridiag"), (4886, 5133, "coef_tridiag"), (5150, 5256, "sgscld_b95"),
         (5820, 5844, "Pstab2_5"), (5853, 5882, "Qstab2_5")]
# not reached: only called under switches ICON's PARAMETERs turn off, or never called
DEAD = [(3459, 4471, "init_light_turb_tkesv"), (4662, 4778, "cubic_equation"), (5272, 5393, "sgscld_dblgauss"),
        (5404, 5494, "sgscld_gauss"), (5510, 5595, "sgscld_cnb95"), (5604, 5632, "Rstab3"), (5641, 5672, "Pstab3a"),
        (5681, 5709, "Pstab3b"), (5719, 5747, "Qstab3"), (5756, 5778, "QQ3"), (5787, 5811, "Rstab2_5")]
# local arrays copied out just before the prognostic part ...
FULL = "q_t th_l t_l th temp_sgs th_sgs th_v svar cld q_l_sgs beta r_tau".split()                      # 1..ke
HALF = ("grad_th_l grad_q_t grad_u grad_v S2 bvf dry_part wet_part th_l_th_v q_t_th_v c_eps_var length tau "
        "tau_diss Ri Pt N2tau2 S2tau2 T2tau2 c_tb tke2 stab_mom stab_sclr stab_sclr_ng diff_sclr buo_factor "
        "w_th_l w_q_t w_th_v u_w v_w tkvm val1 val2 xri hwght").split()                                # k_st..ke
SFC = "P_th_hl Q_th_hl ss tau_e".split()                                                               # k_st..ke+1


def trace_a():
    c = [f"CALL trc('{n}', {n}, 1, ke)" for n in FULL] + [f"CALL trc('{n}', {n}, k_st, ke)" for n in HALF]
    c += [f"CALL trc('{n}', {n}, k_st, ke+1)" for n in SFC] + ["CALL trc('rho_hl', rho_hl, 1, ke+1)"]
    c += [f"CALL trc('{n}', {n}, k_st-1, ke)" for n in ("diff_tke", "diff_sv")]
    c += [f"CALL trc('{n}_{i}', {n}(:,:,{i}), k_st, ke)" for n in ("buo", "div_buo") for i in (1, 2, 3)]
    return " ; ".join(c)


def trace_b():
    """tke = 6, tt = 7, qt = 8, qq = 9 (all k_st..ke); mean fields 1..5, qc (3) from k_st_cld;
    the lower / upper boundary values of the nine equations; tau_e, tkvm, diff_sclr of the new TKE."""
    c = [f"CALL trc('{n}_{i}', {n}(:,:,{i}), k_st, ke)" for n in ("source", "lin_term") for i in (6, 7, 8, 9)]
    c += [f"CALL trc('sol_{i}', output_field(:,:,{i}), {'k_st_cld' if i == 3 else 'k_st'}, ke)" for i in range(1, 10)]
    c += ["CALL trc('lower', lower, 1, 9)", "CALL trc('upper', upper, 1, 9)", "CALL trc('tau_e_new', tau_e, k_st, ke)",
          "CALL trc('diff_sclr_new', diff_sclr, k_st, ke)"]
    return " ; ".join(c)


def swap(lines, n, old, new):
    got = lines[n - 1]
    if got.rstrip() != old:
        raise SystemExit(f"line {n}: expected {old!r}, found {got!r}")
    lines[n - 1] = new


def number_calls(lines):
    """Outside comments in SPANS: MAX( / MIN( -> cmax(id, / cmin(id, ; MERGE(a, b, mask) ->
    MERGE(a, b, cmask(id, mask)), so that the side MERGE does not select stays unevaluated as in
    ICON's object code.  Returns the site table."""
    sites, edits = [], []                    # edits: (line, column, characters replaced, new text)
    for lo, hi, name in SPANS:
        for n in range(lo, hi + 1):
            code = lines[n - 1].partition("!")[0]
            for m in re.finditer(r"\b(MAX|MIN|MERGE)\(", code, flags=re.I):
                op, sid = m.group(1).upper(), len(sites) + 1
                sites.append({"id": sid, "line": n, "routine": name, "op": op,
                              "nth": sum(s["line"] == n for s in sites) + 1, "text": code.strip()})
                if op != "MERGE":
                    edits.append((n, m.start(), m.end() - m.start(), f"c{op.lower()}({sid}, "))
                    continue
                depth, commas, row, col = 1, 0, n, m.end()
                while depth:                 # to the closing parenthesis, over continuation lines
                    text = lines[row - 1].partition("!")[0]
                    if col >= len(text):
                        row, col = row + 1, 0
                        continue
                    ch = text[col]
                    depth += (ch == "(") - (ch == ")")
                    if ch == "," and depth == 1:
                        commas += 1
                        if commas == 2:
                            edits.append((row, col + 1, 0, f" cmask({sid}, "))
                    col += 1
                if commas != 2:
                    raise SystemExit(f"MERGE at line {n}: {commas + 1} arguments")
                edits.append((row, col - 1, 0, ")"))
    for n, col, k, new in sorted(edits, reverse=True):
        lines[n - 1] = lines[n - 1][:col] + new + lines[n - 1][col + k:]
    return sites


def main():
    src = Path(sys.argv[1]).read_text().splitlines()
    out = Path(sys.argv[2])
    for lo, hi, name in SPANS + DEAD:
        if not re.search(rf"(SUBROUTINE|FUNCTION) {name}\b", src[lo - 1]) or f"END {name}" not in src[hi - 1].replace(
                "SUBROUTINE ", "").replace("FUNCTION ", ""):
            raise SystemExit(f"span {name} {lo}-{hi} does not match the source")
    base = list(src)
    swap(base, VIS_LINE, "PRIVATE", PUBLIC)
    lit = list(base)
    swap(lit, LIT_LINE, LIT, LIT_WP)
    ins = list(base)
    swap(ins, USE_LINE, "IMPLICIT NONE", "USE mo_tkesv_instr, ONLY: trc, cmax, cmin, cmask ; IMPLICIT NONE")
    sites = number_calls(ins)
    swap(ins, TRACE_A, RULER, trace_a())
    swap(ins, TRACE_B, RULER, trace_b())
    for d, lines in (("oracle", base), ("lit", lit), ("instr", ins)):
        (out / d).mkdir(parents=True, exist_ok=True)
        (out / d / "mo_turb_tkesv.f90").write_text("\n".join(lines) + "\n")
        (out / d / "tkesv_local_const.inc").write_text("\n".join(lines[LOCAL_CONST[0] - 1:LOCAL_CONST[1]]) + "\n")
        moved = [i + 1 for i, (a, b) in enumerate(zip(src, lines)) if a != b]
        print(f"RESULT prepare {d}: {len(moved)} of {len(src)} lines differ from ICON" + (
            f" ({moved})" if len(moved) < 5 else ""))
    (out / "sites.json").write_text(json.dumps(sites, indent=0))
    print(f"RESULT prepare sites: {len(sites)} MAX / MIN / MERGE calls numbered")


if __name__ == "__main__":
    main()

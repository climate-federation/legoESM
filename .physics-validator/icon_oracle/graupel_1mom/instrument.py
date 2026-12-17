"""Generate trace-instrumented copies of ICON Fortran sources for the graupel oracle.

Usage: python instrument.py <icon_src_root> <out_dir> <gfortran>

For each file in FILES the source is first run through the C preprocessor
(gfortran -E -cpp, same defines as the pristine build: none), so chains in
inactive #ifdef branches never appear.  Then, inside the named subroutine only:

* before every IF chain (IF-chain arms only: MIN/MAX/MERGE selections and the atomic
  predicates of compound conditions are NOT counted) (block IF ... ELSE IF ... ELSE ... END IF, or a
  one-line logical IF) a ``CALL trc_chain(id, i, k, [c1, ..., cn])`` is
  inserted carrying ALL conditions of the chain (see icon_trace.f90 for why
  this records exactly the arm the original takes);
* at the SNAPS anchors a ``CALL trc_snap(stage, iv, k, [...])`` is inserted.

(i, k) is the cell index inside the CELL_REGION (original line range where the
column-loop indices are valid), otherwise (0, 0).  The original source is never
modified; outputs: <out_dir>/<file>.traced.f90 and <out_dir>/branch_map.json
(chain id -> original file:line, conditions, arm labels; snapshot names).

The traced library must reproduce the pristine library bitwise on every
fixture (checked by run_oracle.py) -- that check, not this docstring, is what
certifies the insertion is non-perturbing.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

# file -> (subroutine to instrument, cell-indexed original line range (lo, hi, idx_i, idx_k, text_at_lo))
FILES = {
    "physics_granules/microphys_1mom/gscp_graupel.f90": ("graupel", (673, 1487, "iv", "k", "DO iv = iv_start, iv_end  !loop over horizontal domain")),
    "atm_phy_schemes/mo_satad.f90": ("satad_v_3D", (132, 188, "i", "k", "DO k = klo, kup")),
    "physics_granules/microphys_1mom/gscp_data.f90": ("gscp_set_coefficients", None),
}
MODULE_OF = {"physics_granules/microphys_1mom/gscp_graupel.f90": "gscp_graupel",
             "atm_phy_schemes/mo_satad.f90": "mo_satad",
             "physics_granules/microphys_1mom/gscp_data.f90": "gscp_data"}

RATES = ["scau", "scac", "snuc", "scfrz", "simelt", "sidep", "ssdep", "sgdep", "sdau", "srim",
         "srim2", "sconsg", "sshed", "sicri", "srcri", "sagg", "sagg2", "siau", "ssmelt", "sgmelt",
         "sev", "sconr", "srfrz"]
# Stage 5 is taken after the cell update; at k == ke the zprv*/zvz* entries are NOT updated by
# ICON (the bottom arm writes pr*_gsp instead), so there they hold the values carried from k-1.
# (stage, file, position, anchor regex on the whitespace-normalised UPPER-CASE statement, variables)
SNAPS = [
    (1, "physics_granules/microphys_1mom/gscp_graupel.f90", "after", r"^ZQVSI = SAT_PRES_ICE\(TG\)",
     ["zzar", "zzas", "zzag", "zzai", "zimr", "zims", "zimg", "zimi", "zpkr(iv)", "zpks(iv)",
      "zpkg(iv)", "zpki(iv)", "zvzr(iv)", "zvzs(iv)", "zvzg(iv)", "zvzi(iv)", "zqrk", "zqsk",
      "zqgk", "zqik", "zqvsi", "zn0s", "zcrim", "zcagg", "zbsdep", "zvz0s", "zrho1o2",
      "zrhofac_qi", "zdtdh", "zcev", "zbev", "zvz0r"]),
    (2, "physics_granules/microphys_1mom/gscp_graupel.f90", "before", r"^ZSRSUM = SEV \+ SRFRZ \+ SRCRI$",
     RATES + ["zcidep", "zcsdep", "zcslam", "reduce_dep", "dist_cldtop(iv)", "zqvsw", "zsrmax",
              "zssmax", "zsgmax"]),
    (3, "physics_granules/microphys_1mom/gscp_graupel.f90", "before", r"^ZQVT = ", RATES),
    (4, "physics_granules/microphys_1mom/gscp_graupel.f90", "after", r"^ZTT = Z_HEAT_CAP_R\*",
     ["zqvt", "zqct", "zqit", "zqrt", "zqst", "zqgt", "ztt", "zlhv(iv)", "zlhs(iv)"]),
    (5, "physics_granules/microphys_1mom/gscp_graupel.f90", "after", r"^QC \(IV,K\) = MAX",
     ["qrg", "qsg", "qgg", "qig", "zprvr(iv)", "zprvs(iv)", "zprvg(iv)", "zprvi(iv)", "zvzr(iv)",
      "zvzs(iv)", "zvzg(iv)", "zvzi(iv)", "t(iv,k)", "qv(iv,k)", "qc(iv,k)"]),
]


def strip_comment(s):
    q = None
    for j, ch in enumerate(s):
        if q:
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
        elif ch == "!":
            return s[:j]
    return s


def match_paren(s, start):
    depth = 0
    for j in range(start, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(f"unbalanced parentheses: {s!r}")


def preprocess(gfortran, path):
    out = subprocess.run([gfortran, "-E", "-cpp", str(path)], check=True, capture_output=True, text=True).stdout
    lines, orig = [], []
    cur = None
    for ln in out.splitlines():
        m = re.match(r'^# (\d+) "([^"]*)"', ln)
        if m:
            cur = int(m.group(1)) if m.group(2) == str(path) else None
            continue
        lines.append(ln)
        orig.append(cur)
        if cur is not None:
            cur += 1
    return lines, orig


def statements(lines):
    """Yield (first_idx, last_idx, joined_text) for each Fortran statement."""
    i = 0
    while i < len(lines):
        code = strip_comment(lines[i]).strip()
        if not code:
            i += 1
            continue
        first, parts = i, []
        while True:
            c = strip_comment(lines[i]).strip()
            if c:
                cont = c.endswith("&")
                c = c.rstrip("&").strip()
                if c.startswith("&"):
                    c = c[1:].strip()
                parts.append(c)
            else:
                cont = True  # comment/blank line inside a continuation
            if not cont:
                break
            i += 1
        yield first, i, " ".join(parts)
        i += 1


def instrument(src_root, out_dir, gfortran):
    out_dir.mkdir(parents=True, exist_ok=True)
    bmap = {"chains": {}, "snaps": {}}
    next_id = 1
    for rel, (sub, region) in FILES.items():
        path = (src_root / rel).resolve()
        src = path.read_text().splitlines()
        if region:
            lo, hi, ii, kk, txt = region
            assert src[lo - 1].strip().startswith(txt), (rel, lo, src[lo - 1])
        lines, orig = preprocess(gfortran, path)
        before = {}  # line idx -> list of inserted lines
        after = {}
        in_sub = False
        stack = []
        used_snaps = set()
        mod_line = None
        for first, last, stmt in statements(lines):
            up = re.sub(r"\s+", " ", stmt).upper()
            if mod_line is None and re.match(rf"^MODULE {MODULE_OF[rel].upper()}$", up):
                mod_line = first
            if re.match(rf"^(ELEMENTAL |PURE |RECURSIVE )*SUBROUTINE {sub.upper()}\b", up):
                in_sub = True
                continue
            if in_sub and re.match(rf"^END SUBROUTINE {sub.upper()}$", up):
                in_sub = False
                assert not stack, f"unterminated IF chain in {rel}"
                continue
            if not in_sub:
                continue
            assert "SELECT CASE" not in up and not re.match(r"^\w+ ?: ?IF\b", up), (rel, orig[first], stmt)
            ol = orig[first]
            cell = bool(region) and ol is not None and region[0] <= ol <= region[1]
            idx = (region[2], region[3]) if cell else ("0", "0")
            indent = re.match(r"^\s*", lines[first]).group(0)
            for stage, f, pos, rx, names in SNAPS:
                if f == rel and re.search(rx, up):
                    assert cell and stage not in used_snaps, (rel, stage, ol)
                    used_snaps.add(stage)
                    call = f"{indent}CALL trc_snap({stage}, {idx[0]}, {idx[1]}, [REAL(KIND=wp) :: {', '.join(names)}])"
                    (before.setdefault(first, []) if pos == "before" else after.setdefault(last, [])).append(call)
                    bmap["snaps"][str(stage)] = {"file": rel, "line": ol, "position": pos, "vars": names}
            m_if = re.match(r"^IF\s*\(", stmt, re.I)
            m_elif = re.match(r"^ELSE\s*IF\s*\(", stmt, re.I)
            if m_if:
                p0 = stmt.index("(")
                p1 = match_paren(stmt, p0)
                cond, rest = stmt[p0 + 1:p1].strip(), stmt[p1 + 1:].strip()
                chain = {"id": next_id, "file": rel, "line": ol, "conds": [cond], "cond_lines": [ol],
                         "first": first, "idx": idx, "indent": indent, "has_else": False}
                next_id += 1
                if rest.upper() == "THEN":
                    stack.append(chain)
                else:
                    chain["single_line"] = True
                    emit(chain, before, bmap)
            elif m_elif:
                p0 = stmt.index("(")
                p1 = match_paren(stmt, p0)
                assert stmt[p1 + 1:].strip().upper() == "THEN", stmt
                stack[-1]["conds"].append(stmt[p0 + 1:p1].strip())
                stack[-1]["cond_lines"].append(ol)
            elif up == "ELSE":
                stack[-1]["has_else"] = True
            elif up in ("END IF", "ENDIF"):
                emit(stack.pop(), before, bmap)
        assert len(used_snaps) == len([s for s in SNAPS if s[1] == rel]), (rel, used_snaps)
        assert mod_line is not None, rel
        out = []
        for j, ln in enumerate(lines):
            out.extend(before.get(j, []))
            out.append(ln)
            if j == mod_line:
                out.append("USE icon_trace, ONLY: trc_chain, trc_snap  ! oracle trace (instrument.py)")
            out.extend(after.get(j, []))
        (out_dir / (Path(rel).stem + ".traced.f90")).write_text("\n".join(out) + "\n")
    (out_dir / "branch_map.json").write_text(json.dumps(bmap, indent=1))
    print(f"instrumented {next_id - 1} IF chains, {len(bmap['snaps'])} snapshot stages")


def emit(chain, before, bmap):
    n = len(chain["conds"])
    conds = ", ".join(f"({c})" for c in chain["conds"])
    i, k = chain["idx"]
    before.setdefault(chain["first"], []).insert(
        0, f"{chain['indent']}CALL trc_chain({chain['id']}, {i}, {k}, [{conds}])")
    arms = [f"{chain['cond_lines'][j]}: {chain['conds'][j]}" for j in range(n)]
    arms.append("ELSE" if chain["has_else"] else "(no arm taken)")
    bmap["chains"][str(chain["id"])] = {"file": chain["file"], "line": chain["line"],
                                        "cell_indexed": i != "0", "arms": arms}


if __name__ == "__main__":
    instrument(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

"""Make a WRITE-ONLY instrumented copy of WRF's module_mp_thompson.F.

The copy differs from the shipped file only by insertions: ``USE thom_dump``
in the module header; immediately before mp_thompson's final "apply and pass
back" loop, copies of the arrays ``TEN`` and ``RATES`` into
``thom_dump::dmp(ii, k, :)`` and of the four surface precipitation amounts
into ``dmp_ppt(ii, :)``; and one line in each of the branches of ``FLAGS``.  Nothing is read back, so the scheme's results cannot change; the
fixture scripts check that the dump build's final state is bitwise identical
to the unpatched build on every column.

usage: python patch_dump.py <WRF>/phys/module_mp_thompson.F <out.F>
"""
import re
import sys
from pathlib import Path

# mp_thompson's tendencies just before the final update ...
TEN = ("tten", "qvten", "qcten", "qiten", "qrten", "qsten", "qgten", "niten",
       "nrten", "ncten", "nwfaten", "nifaten")
# ... its process rates (per m^3 and s; *_wcd, *_vcd, *_rev per kg and s), the
# droplets' fall speeds for mass and number [m/s] and the updated air density
# [kg/m^3] (0 where mp_thompson returned early)
RATES = tuple("""
    prw_vcd pnc_wcd pnc_wau pnc_rcw pnc_scw pnc_gcw
    pna_rca pna_sca pna_gca pnd_rcd pnd_scd pnd_gcd
    prr_wau prr_rcw prr_rcs prr_rcg prr_sml prr_gml prr_rci prv_rev
    pnr_wau pnr_rcs pnr_rcg pnr_rci pnr_sml pnr_gml pnr_rev pnr_rcr pnr_rfz
    pri_inu pni_inu pri_ihm pni_ihm pri_wfz pni_wfz pri_rfz pni_rfz
    pri_ide pni_ide pri_rci pni_rci pni_sci pni_iau pri_iha pni_iha
    prs_iau prs_sci prs_rcs prs_scw prs_sde prs_ihm prs_ide
    prg_scw prg_rfz prg_gde prg_gcw prg_rci prg_rcs prg_rcg prg_ihm
    vtck vtnck rho""".split())
# Branches no rate tells apart: {name: (line of the branch, what to note)}
FLAGS = {
    "evap_all": ("           pnc_wcd(k) = -nc(k)*orho*odt\n", "1."),       # all cloud water gone
    "melt_qi": ("          qcten(k) = qcten(k) + xri*odt\n", "xri*odt"),   # ice melts above T_0
    "frz_qc": ("          qiten(k) = qiten(k) + xrc*odt\n", "xrc*odt"),    # cloud freezes below HGFR
    # last subscripts of the rain-graupel table read, as one number: it must not
    # pass 37*37, the end of the table (see make_aerosol_fixture.py)
    "racg_row": ("          if (rg(k).ge. r_g(1)) then\n",
                 "idx_bg(k)-1 + idx_r1 + ntb_r1*(idx_r-1)")}
NAMES = TEN + RATES + tuple(FLAGS)


def main(src, out):
    s = open(src).read()
    use = "      USE module_mp_radar\n"
    anchor = "!.. All tendencies computed, apply and pass back final values to parent.\n"
    assert s.count(use) == 1 and s.count(anchor) == 1
    ndmp = re.search(r"ndmp = (\d+)", Path(__file__).with_name("thom_dump.F90").read_text())
    assert int(ndmp.group(1)) == len(NAMES), (ndmp.group(1), len(NAMES))
    dump = ["      if (allocated(dmp)) then\n"]
    for j, v in enumerate(TEN + RATES, start=1):
        dump.append(f"         dmp(ii,kts:kte,{j}) = {v}(kts:kte)\n")
    dump.append("      endif\n")
    dump.append("      if (allocated(dmp_ppt)) dmp_ppt(ii,:) = "
                "(/pptrain, pptsnow, pptgraul, pptice/)\n")
    i = s.index(anchor)
    i = s.rindex("!+---+", 0, i)          # insert before the banner line
    s = s[:i] + "".join(dump) + s[i:]
    s = s.replace(use, use + "      USE thom_dump\n")
    for v, (line, x) in FLAGS.items():
        assert s.count(line) == 1, line
        s = s.replace(line, f"{line}          if (allocated(dmp)) dmp(ii,k,{NAMES.index(v) + 1}) = {x}\n")
    open(out, "w").write(s)
    print("PATCH_OK", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])

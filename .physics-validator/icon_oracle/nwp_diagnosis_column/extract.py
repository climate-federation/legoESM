"""Verbatim extraction of ICON 2026.10 routines for the NWP diagnosis oracle (RULES.md O1, O2).

``mo_nwp_diagnosis.f90`` USEs about 45 ICON modules (patch, state types, mtime, MPI) and cannot be
compiled as it is.  Its six arithmetic routines are copied BYTE FOR BYTE and WHOLE (declarations, block
loops, index calls included) into the generated module ``diagnosis_icon_x``; so are three small
functions of other files they call.  Only the module head is new: its USE lines name ICON's real modules
where those compile alone, and ``diagnosis_stubs`` (storage only) for the framework.

``diagnosis_overlap1_x`` holds a second copy of ``calc_moist_integrals`` in which ONE line is changed,
the PARAMETER ``i_overlap = 2`` -> ``1``: it runs the maximum-random overlap arm that ICON ships as dead
code (vote Q3).

FIELDS is the one list of the state components the six routines touch: name and dimension pattern.
Pattern letters: ``c`` column, ``b`` block (always 1 here), any other letter another dimension.  The derived
types (``stub_types.inc``) and the binding by name (``bind.inc``) are generated from it, and
``run_oracle.py`` reads the same list.

    python extract.py <icon_src_dir> <out_dir>
"""
import hashlib
import json
import pathlib
import re
import sys

DIAG = "atm_phy_nwp/mo_nwp_diagnosis.f90"
UTIL = "atm_phy_nwp/mo_util_phys.f90"
STAT = "shared/mo_statistics.f90"

ICON_SHA256 = {  # pinned release-2026.10-public 7de853356c97db40d9f57105c58e72c3bf822cb0
    "atm_phy_nwp/mo_nwp_diagnosis.f90": "03288d81cb04f8ec00718c804bca0284c7067a8489ca0b20a6edd53e8941dc95",
    "atm_phy_nwp/mo_util_phys.f90": "17437f885171e5ad9e3ad486922595d1a85abc9c4a2c156134748ed631d39e37",
    "shared/mo_statistics.f90": "8d7ed09f3e7eda5e7b94b1014964f7d2f6bf7f6b069dc7daf8d2144b3b4e614d",
    "shared/mo_kind.f90": "da4c4ea4a01569d543a7e586b4a48e117d73d51e1143f1b3ced64badc004a768",
    "physics_granules/common/mo_granules_kind.f90": "164e4a37e104d083f082817d2277afbcfe7905df3ec8ed04bbb891f2e6d04998",
    "physics_granules/common/mo_granules_phys.f90": "6b890d75903a6857fb621c40bc6726b3e5cca3f5eb4ccbd64bff4cfdd4ff3fbc",
    "shared/mo_physical_constants.f90": "6c33c30f481995e8e0af87a6d83b40457e591f3d916642dcc5360eaec0e1c00e",
    "atm_phy_schemes/mo_lookup_tables_constants.f90": "3f7005923e0a8eea0ce85da6548b5743dd242c12c8d444b90d9ebf96f9ffb07f",
    "shared/mo_impl_constants_grf.f90": "756a85ef10ec3d91e3adde91eb278dc6732eec9d3bdcc44df3aa293bce74eee6",
    "shared/mo_impl_constants.f90": "a0f9a86c1c562f46b0383f6ecef38c86e0c54e600847e3c662d7f6b3de73a9c1",
    "atm_phy_schemes/mo_thdyn_functions.f90": "0cfa0b361607e8d0ac11a8ee17f75e9125674ec7639f6ebcbc49ccba7fab6dab",
    "configure_model/mo_nwp_tuning_config.f90": "201940bd191afb0534181f6ad3162bffd856e5e373864ac0ba4d19306a46c889",
}

# (file, routine): copied whole, in this order
ROUTINES = [(DIAG, "nwp_statistics"), (DIAG, "calc_filtered_gusts"), (DIAG, "calc_moist_integrals"),
            (DIAG, "nwp_diag_for_output"), (DIAG, "calcmod"), (DIAG, "calc_gs_tke"),
            (STAT, "time_avg"), (UTIL, "nwp_dyn_gust"), (UTIL, "calc_ustar")]
MODULE_LINES = (DIAG, 93, 97)          # modname, ptype_datetime, ptype_datetime_initialized
OVERLAP = ("INTEGER,  PARAMETER :: i_overlap = 2 ", "INTEGER,  PARAMETER :: i_overlap = 1 ")

HEAD = """\
  USE mo_kind,               ONLY: wp
  USE mo_impl_constants,     ONLY: itccov, itconv, itradheat, itturb, itsfc, itfastphy, min_rlcell_int, max_dom
  USE mo_impl_constants_grf, ONLY: grf_bdywidth_c
  USE mo_physical_constants, ONLY: tmelt, grav, cpd, vtmpc1, dtdz_standardatm
  USE mo_math_constants,     ONLY: pi
  USE mo_thdyn_functions,    ONLY: sat_pres_water, spec_humi
  USE mo_nwp_tuning_config,  ONLY: lcalib_clcov, max_calibfac_clcl, itune_gust_diag, tune_gustlim_fac, &
    &                              tune_gust_factor, tune_gustsso_lim
  USE diagnosis_stubs
  IMPLICIT NONE
  PUBLIC
"""

_W = str.split
FIELDS = {  # (Fortran type, object): {(kind, pattern): component names}
    ("t_nwp_phy_diag", "prm_diag"): {
        ("real", "cb"): _W("""
            adrag_u_grid adrag_v_grid alhfl_bs alhfl_s aqhfl_s ashfl_s asod_s asod_s_os asod_s_tan_os asod_t asodifd_s
            asodifu_s asodifu_s_os asodifu_s_tan_os asodird_s asodird_s_os asodird_s_tan_os asou_t astr_u_sso astr_v_sso
            aswflx_par_sfc aswflx_par_sfc_tan_os athd_s athu_s aumfl_s avmfl_s cape_3km cape_ml cape_mu cin_ml cin_mu
            clch clcl clcm clct clct_mod cldepth cloudtop con_gust drag_u_grid drag_v_grid dyn_gust flxdwswtoa
            freez_rain_prec graupel_gsp_rate gust10 gust_lim hail_gsp_rate hbas_con hpbl htop_con htop_dc hzerocl
            ke_hail_s kef_hail_max_s kef_hail_s lcl_ml lfc_ml lhfl_bs lhfl_s lwflx_up_sfc lwflxclr_sfc lwflxclrsfc_a
            lwflxsfc lwflxsfc_a lwflxtoa_a pbas_con prec_con prec_con_d prec_con_rate_avg prec_gsp prec_gsp_d
            prec_gsp_rate prec_gsp_rate_avg ptop_con ptype_tot_prec0 qhfl_s rain_con rain_con0 rain_con_rate_corr
            rain_gsp rain_gsp0 rain_gsp_rate shfl_s si sli snow_con snow_con0 snow_con_rate_corr snow_gsp snow_gsp0
            snow_gsp_rate snowlmt str_u_sso str_v_sso swflx_dn_sfc_diff swflx_par_sfc swflx_par_sfc_tan_os swflx_up_sfc
            swflx_up_sfc_os swflx_up_sfc_tan_os swflxclr_sfc swflxclrsfc_a swflxsfc swflxsfc_a swflxsfc_a_os
            swflxsfc_a_tan_os swflxsfc_os swflxsfc_tan_os swflxtoa swflxtoa_a swiss00 swiss12 t_2m t_tilemax_inst_2m
            t_tilemin_inst_2m tcm tcm_a td_2m tmax_2m tmin_2m tot_pr_max tot_prec tot_prec_d tot_prec_rate
            tot_prec_rate_avg u_10m u_10m_a umfl_s v_10m v_10m_a vmfl_s"""),
        ("real", "ckb"): _W("alhfl_pl lhfl_pl clc edr avg_edr gs_tke sgs_tke lwflxall"),
        ("real", "ckbt"): _W("tot_cld pop_mean pop_var"),
        ("real", "cbt"): _W("tot_cld_vi"),
        ("integer", "cb"): _W("k400 k800 mbas_con mtop_con ktop_envel ptype iww"),
        ("logical", "cb"): _W("locum"),
        ("scalar", ""): _W("prev_v10mavg_reset prev_gstkeavg_reset")},
    ("t_nh_diag", "pt_diag"): {("real", "ckb"): _W("u v temp tempv pres pres_ifc dpres_mc")},
    ("t_nh_prog", "pt_prog"): {("real", "ckb"): _W("rho theta_v tke w"), ("real", "ckbt"): _W("tracer")},
    ("t_nh_metrics", "p_metrics"): {("real", "ckb"): _W("ddqz_z_full z_ifc z_mc"), ("real", "cb"): _W("mask_mtnpoints_g"),
                                    ("real", "k"): _W("deepatmo_vol_mc")},
    ("t_lnd_diag", "lnd_diag"): {("real", "cb"): _W("t_s resid_wso runoff_g runoff_s snow_melt"),
                                 ("real", "ckb"): _W("t_so"),
                                 ("real", "cbt"): _W("""resid_wso_inst_t resid_wso_t runoff_g_inst_t runoff_g_t runoff_s_inst_t
                                                     runoff_s_t snow_melt_flux_t""")},
    ("t_lnd_prog", "lnd_prog"): {("real", "cb"): _W("t_g")},
    ("t_wtr_prog", "wtr_prog"): {("real", "cb"): _W("h_ice t_ice")},
    ("t_external_atmos", "ext_atm"): {("real", "cb"): _W("fr_lake fr_land inv_frland_from_tiles topography_c"),
                                      ("real", "cbt"): _W("frac_t lc_frac_t"), ("real", "xcb"): _W("grad_topo")},
}


def patterns():
    """{'prm_diag%clc': ('real', 'ckb'), ...} for the Python side."""
    return {f"{obj}%{n}": key for (_, obj), groups in FIELDS.items() for key, names in groups.items() for n in names}


def stub_types():
    out = []
    for (typ, _), groups in FIELDS.items():
        out.append(f"  TYPE {typ}")
        for (kind, pat), names in groups.items():
            for n in names:
                if kind == "scalar":
                    out.append(f"    REAL(wp) :: {n} = 0._wp")
                else:
                    decl = {"real": "REAL(wp)", "integer": "INTEGER", "logical": "LOGICAL"}[kind]
                    out.append(f"    {decl}, POINTER, CONTIGUOUS :: {n}({','.join(':' * len(pat))}) => NULL()")
        if typ == "t_nh_diag":          # mo_nonhydro_types.f90:266, one 2-D pointer per tracer
            out.append("    TYPE(t_ptr_2d3d), POINTER :: tracer_vi_ptr(:) => NULL()")
        out.append(f"  END TYPE {typ}")
    return "\n".join(out) + "\n"


def bind_lines():
    out = []
    for name, (kind, pat) in patterns().items():
        if kind != "scalar":
            out.append(f'    CASE ("{name}"); CALL C_F_POINTER(p, {name}, shp(1:{len(pat)}))')
    return "\n".join(out) + "\n"


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def pinned_lines(src, rel):
    raw = (src / rel).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != ICON_SHA256[rel]:
        raise SystemExit(f"{rel}: sha256 {sha} != pinned {ICON_SHA256[rel]}")
    return raw.decode().splitlines(keepends=True)


def span(lines, name):
    beg = [i for i, l in enumerate(lines) if re.match(rf"\s*((ELEMENTAL|PURE)\s+)?(SUBROUTINE|FUNCTION)\s+{name}\s*\(", l, re.I)]
    end = [i for i, l in enumerate(lines) if re.match(rf"\s*END\s+(SUBROUTINE|FUNCTION)\s+{name}\b", l, re.I)]
    if len(beg) != 1 or len(end) != 1 or end[0] < beg[0]:
        raise SystemExit(f"routine {name}: start {beg} end {end}")
    return beg[0], end[0]


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for rel in ICON_SHA256:
        pinned_lines(src, rel)
        print(f"file {rel} sha256 {ICON_SHA256[rel]}")
    rel, b, e = MODULE_LINES
    decl = "".join(pinned_lines(src, rel)[b - 1:e])
    print(f"declarations {rel}:{b}-{e} sha256 {_sha(decl)}")
    text = ("! GENERATED by extract.py from ICON src -- do not edit\n"
            f"MODULE diagnosis_icon_x\n{HEAD}{decl}CONTAINS\n")
    linemap, moist = [], None                 # [first generated line, ICON file, first ICON line, count] per span
    for rel, name in ROUTINES:
        lines = pinned_lines(src, rel)
        b, e = span(lines, name)
        code = "".join(lines[b:e + 1])
        print(f"span {rel}:{b + 1}-{e + 1} {name} sha256 {_sha(code)}")
        linemap.append([text.count("\n") + 1, rel, b + 1, e + 1 - b])
        text += code + "\n"
        if name == "calc_moist_integrals":
            moist, moist_at = code, (rel, b + 1, e + 1 - b)
    (out / "diagnosis_icon_x.f90").write_text(text + "END MODULE diagnosis_icon_x\n")
    if moist.count(OVERLAP[0]) != 1:
        raise SystemExit("i_overlap PARAMETER line not found exactly once")
    variant = moist.replace(*OVERLAP)
    print(f"variant calc_moist_integrals with i_overlap = 1 (one line changed) sha256 {_sha(variant)}")
    head = ("! GENERATED by extract.py from ICON src, one PARAMETER changed (i_overlap 2 -> 1) -- do not edit\n"
            f"MODULE diagnosis_overlap1_x\n{HEAD}CONTAINS\n")
    (out / "diagnosis_overlap1_x.f90").write_text(f"{head}{variant}END MODULE diagnosis_overlap1_x\n")
    (out / "linemap.json").write_text(json.dumps({
        "diagnosis_icon_x.f90": linemap, "diagnosis_overlap1_x.f90": [[head.count("\n") + 1, *moist_at]]}))
    (out / "stub_types.inc").write_text(stub_types())
    (out / "bind.inc").write_text(bind_lines())
    print(f"generated {len(patterns())} state components (stub_types.inc, bind.inc)")


if __name__ == "__main__":
    main(*sys.argv[1:3])

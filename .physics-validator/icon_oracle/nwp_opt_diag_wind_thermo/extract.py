"""Verbatim extraction of the wind, thermodynamic and convection diagnostics of ICON (RULES.md, vote Q1).

mo_opt_nwp_diagnostics.f90 USEs about 40 model modules and cannot be compiled alone.  Fifteen WHOLE routines and two of
their callees are copied BYTE FOR BYTE into one generated module; the third callee, inversion_height_index, comes from
mo_util_phys.f90 the same way.  The USE lists name ICON's real constants and configuration modules, the real
fortran-support library, and the storage-only types of stubs.f90.  The sha256 of both source files is pinned; the sha256
of every span is printed for the manifest.

    python extract.py <icon_src_dir> <out_dir>

writes mo_util_phys.f90 and opt_diag_x.f90, and a second pair *_kind4.f90 in which the only two default-REAL objects of
the eighteen routines carry their kind: ``-log(0.02)`` of compute_field_visibility is ``-log(0.02_4)`` and ``REAL ::
lapse_lim`` of inversion_height_index is ``REAL(4) :: lapse_lim``.  Under -fdefault-real-8 they stay REAL(4): the
control r8k (vote Q8).
"""
import hashlib
import pathlib
import re
import sys

OPT, UTIL = "atm_phy_nwp/mo_opt_nwp_diagnostics.f90", "atm_phy_nwp/mo_util_phys.f90"
SHA256 = {  # ICON release-2026.10-public 7de853356c97db40d9f57105c58e72c3bf822cb0
    OPT: "39e5f10bee04272a4e8b5dcec274bb8b8298c0240f4468e737da380ef7efff99",
    UTIL: "17437f885171e5ad9e3ad486922595d1a85abc9c4a2c156134748ed631d39e37",
}
SPANS = {   # file: (first line, last line, routine)
    OPT: ((305, 371, "compute_field_omega"), (1130, 1541, "compute_field_lpi"), (1610, 1710, "compute_field_ceiling"),
          (1718, 1774, "compute_field_hbas_sc"), (1782, 1837, "compute_field_htop_sc"),
          (2394, 2485, "compute_field_uh_max"), (2493, 2571, "compute_field_vorw_ctmax"),
          (2579, 2629, "compute_field_w_ctmax"), (4043, 4056, "esat_water"), (5263, 5384, "compute_field_dursun"),
          (5386, 5473, "compute_updraft_duration"), (5555, 5610, "compute_field_wshear"),
          (5617, 5726, "compute_field_lapserate"), (5737, 5920, "compute_field_srh"),
          (5933, 5996, "vert_integral_vec_1d"), (6044, 6299, "compute_field_visibility"),
          (6306, 6387, "compute_field_inversion_height")),
    UTIL: ((848, 942, "inversion_height_index"),),
}
START = re.compile(r"\s*(?:ELEMENTAL\s+)?(?:SUBROUTINE|FUNCTION)\s+(\w+)\s*\(", re.I)
END = re.compile(r"\s*END\s+(?:SUBROUTINE|FUNCTION)\s+(\w+)", re.I)
HEAD = {
    OPT: """\
  USE mo_kind,                    ONLY: wp
  USE mo_parallel_config,         ONLY: nproma
  USE mo_math_constants,          ONLY: pi
  USE mo_physical_constants,      ONLY: o_m_rdv, rdv, grav, tmelt
  USE mo_lookup_tables_constants, ONLY: c1es, c3les, c4les
  USE mo_exception,               ONLY: finish
  USE mo_fortran_tools,           ONLY: assign_if_present, set_acc_host_or_device, assert_acc_device_only, init
  USE mo_impl_constants,          ONLY: min_rlcell_int, min_rlcell
  USE mo_impl_constants_grf,      ONLY: grf_bdywidth_c, grf_bdyintp_start_c, grf_ovlparea_start_c, grf_fbk_start_c
  USE mo_model_domain,            ONLY: t_patch
  USE mo_nonhydro_types,          ONLY: t_nh_prog, t_nh_diag, t_nh_metrics
  USE mo_nwp_phy_types,           ONLY: t_nwp_phy_diag
  USE mo_run_config,              ONLY: iqv, iqc, iqi, iqr, iqs, iqg, iqh, iqgl, iqhl, dtime
  USE mo_loopindices,             ONLY: get_indices_c
  USE mo_atm_phy_nwp_config,      ONLY: atm_phy_nwp_config
  USE mo_nonhydrostatic_config,   ONLY: kstart_moist
  USE mo_intp_data_strc,          ONLY: t_int_state
  USE mo_sync,                    ONLY: sync_patch_array, SYNC_C
  USE mo_communication,           ONLY: exchange_data
  USE mo_grid_config,             ONLY: l_limited_area
  USE mo_util_phys,               ONLY: inversion_height_index
  USE mo_nwp_tuning_config,       ONLY: tune_dursun_scaling, itune_vis_diag, itune_ceiling_diag
  IMPLICIT NONE
  CHARACTER(LEN=*), PARAMETER :: modname = 'mo_opt_nwp_diagnostics'
""",
    UTIL: """\
  USE mo_kind,               ONLY: wp
  USE mo_parallel_config,    ONLY: nproma
  USE mo_physical_constants, ONLY: cpd, grav, alvdcp
  USE mo_fortran_tools,      ONLY: set_acc_host_or_device
  IMPLICIT NONE
""",
}
KIND4 = {OPT: ("-log(0.02)/beta", "-log(0.02_4)/beta"),
         UTIL: ("REAL    ::     lapse_lim ", "REAL(4) ::     lapse_lim ")}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def spans(src, rel):
    raw = (src / rel).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[rel]:
        raise SystemExit(f"{rel}: sha256 is not the pinned {SHA256[rel]}")
    print(f"file {rel} sha256 {SHA256[rel]}")
    lines = raw.decode().splitlines(keepends=True)
    body = []
    for first, last, name in SPANS[rel]:
        span = lines[first - 1:last]
        starts, ends = ([m[1] for m in map(rx.match, span) if m] for rx in (START, END))
        if starts != [name] or ends != [name] or not START.match(span[0]) or not END.match(span[-1]):
            raise SystemExit(f"{rel}:{first}-{last}: holds {starts} / {ends}, expected exactly {name}")
        text = "".join(span)
        print(f"  span {rel}:{first}-{last} sha256 {sha(text)}\n    routine {name} line {first}")
        body.append(text)
    return "\n".join(body)


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    body = {rel: spans(src, rel) for rel in SPANS}
    for rel, (old, _) in KIND4.items():
        if body[rel].count(old) != 1:
            raise SystemExit(f"{old!r} is not unique in the spans of {rel}")
    for name, module, rel, text in (
            ("mo_util_phys", "mo_util_phys", UTIL, body[UTIL]), ("opt_diag_x", "opt_diag_x", OPT, body[OPT]),
            ("mo_util_phys_kind4", "mo_util_phys", UTIL, body[UTIL].replace(*KIND4[UTIL])),
            ("opt_diag_x_kind4", "opt_diag_x", OPT, body[OPT].replace(*KIND4[OPT]))):
        full = (f"! GENERATED by extract.py from ICON src/{rel} -- do not edit\nMODULE {module}\n{HEAD[rel]}CONTAINS\n"
                f"{text}\nEND MODULE {module}\n")
        (out / f"{name}.f90").write_text(full)
        print(f"  wrote {name}.f90 sha256 {sha(full)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

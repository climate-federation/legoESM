"""Verbatim extraction of ICON routines into harness modules (RULES.md O1, vote V2).

mo_vdf_atmo.f90 and mo_nh_vert_interp_les.f90 USE modules this tree cannot build
(memman is not checked out; mo_intp / mo_nonhydro_state pull the whole model), so
the routines the port needs are copied BYTE FOR BYTE (from the ``SUBROUTINE name``
line to ``END SUBROUTINE name``) out of the pinned files into a module whose USE
list supplies the real ICON constants and the framework stubs (stubs.f90).  The
sha256 of each source file and of each copied span is printed to the manifest.

    python extract.py <icon_src_dir> <out_dir>
"""
import hashlib
import pathlib
import re
import sys

ICON_SHA256 = {  # pinned release-2026.10-public 7de853356c
    "atm_phy_aes/tmx/mo_vdf_atmo.f90":
        "17a5c4915b3a605401d81883c1e7bca84dbc41f4138f9c57bc880ee33c58162b",
    "atm_dyn_iconam/mo_nh_vert_interp_les.f90":
        "c0e984de842463911ccf51004d5f35196daf2ae19f72145eaab59a6071601643",
    "atm_phy_aes/tmx/mo_vdf.f90":
        "ef5c5287bdbd76445039f6d8ffcc23093e2b8abd94e5817eecb94810a43d9d1f",
}

# Line ranges copied byte for byte into <name>.inc, which oracle_horizontal.f90 #includes
# with local variables of ICON's names (RULES.md O5).
INCLUDES = {
    "diagnostics": ("atm_phy_aes/tmx/mo_vdf_atmo.f90", 364, 430),
    "tracer": ("atm_phy_aes/tmx/mo_vdf.f90", 835, 875),
    "energy": ("atm_phy_aes/tmx/mo_vdf.f90", 1116, 1159),
    "hor_wind": ("atm_phy_aes/tmx/mo_vdf.f90", 1324, 1430),
    "stress": ("atm_phy_aes/tmx/mo_vdf.f90", 1482, 1490),
    "vert_wind": ("atm_phy_aes/tmx/mo_vdf.f90", 1774, 1893),
}

MODULES = {
    "tmx_vdf_atmo_x": ("atm_phy_aes/tmx/mo_vdf_atmo.f90", [
        "compute_flux_x", "compute_static_energy", "compute_temp_from_static_energy",
        "compute_geopotential_height_above_ground", "compute_internal_energy",
        "compute_temperature_from_internal_energy", "compute_internal_energy_vi",
        "get_virtual_potential_temperature", "interpolate_eddy_viscosity2cell",
        "prepare_diffusion_matrix_wp", "Assign_constant_eddy_viscosity"], """\
  USE mo_kind,               ONLY: wp, vp
  USE mo_fortran_tools,      ONLY: init
  USE mo_physical_constants, ONLY: grav, rd, cpd, cpv, cvd, rd_o_cpd, p0ref, rgrav
  USE mo_impl_constants,     ONLY: min_rlcell_int
  USE mo_model_domain,       ONLY: t_patch
  USE mo_loopindices,        ONLY: get_indices_c
  USE mo_tmx_field_class,    ONLY: t_domain
  USE mo_vdf_atmo_memory,    ONLY: t_vdf_atmo_config
  IMPLICIT NONE
  PUBLIC
  CHARACTER(len=*), PARAMETER :: modname = 'mo_vdf_atmo'
  TYPE t_vdf_atmo
    TYPE(t_vdf_atmo_config) :: config
    TYPE(t_domain), POINTER :: domain
  END TYPE t_vdf_atmo
"""),
    "tmx_vdf_atmo_h_x": ("atm_phy_aes/tmx/mo_vdf_atmo.f90", [
        "compute_normal_velocity_edge", "interpolate_normal_velocity_edge_interface",
        "compute_velocity_gradient_tensor", "compute_shear",
        "get_horizontal_divergence_strain_rate_cell", "interpolate_rate_of_strain_full2half_edge2cell",
        "interpolate_eddy_viscosity2half_vertex", "interpolate_eddy_viscosity2half_edge"], """\
  USE mo_kind,               ONLY: wp, vp
  USE mo_impl_constants,     ONLY: min_rlvert_int, min_rledge_int
  USE mo_impl_constants_grf, ONLY: grf_bdywidth_e
  USE mo_model_domain,       ONLY: t_patch
  USE mo_loopindices,        ONLY: get_indices_c, get_indices_e
  USE mo_nonhydro_types,     ONLY: t_nh_metrics
  USE mo_intp_data_strc,     ONLY: t_int_state
  USE mo_vdf_atmo_memory,    ONLY: t_vel_grad_tensor
  USE mo_icon_interpolation_scalar, ONLY: cells2verts_scalar, cells2edges_scalar
  IMPLICIT NONE
  PUBLIC
"""),
    "tmx_vert_interp_les_x": ("atm_dyn_iconam/mo_nh_vert_interp_les.f90", [
        "vert_intp_full2half_cell_3d", "brunt_vaisala_freq"], """\
  USE mo_kind,               ONLY: wp, vp
  USE mo_fortran_tools,      ONLY: set_acc_host_or_device
  USE mo_physical_constants, ONLY: grav
  USE mo_impl_constants,     ONLY: min_rlcell_int
  USE mo_model_domain,       ONLY: t_patch
  USE mo_loopindices,        ONLY: get_indices_c
  USE mo_nonhydro_types,     ONLY: t_nh_metrics
  IMPLICIT NONE
  PUBLIC
"""),
}


def span(lines, name):
    beg = [i for i, l in enumerate(lines)
           if re.match(rf"\s*(SUBROUTINE|FUNCTION)\s+{name}\s*\(", l, re.I)]
    end = [i for i, l in enumerate(lines)
           if re.match(rf"\s*END\s+(SUBROUTINE|FUNCTION)\s+{name}\b", l, re.I)]
    if len(beg) != 1 or len(end) != 1 or end[0] < beg[0]:
        raise SystemExit(f"routine {name}: start {beg} end {end}")
    return beg[0], end[0]


def pinned_lines(src, rel):
    raw = (src / rel).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != ICON_SHA256[rel]:
        raise SystemExit(f"{rel}: sha256 {sha} != pinned {ICON_SHA256[rel]}")
    print(f"file {rel} sha256 {sha}")
    return raw.decode().splitlines(keepends=True)


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (rel, b, e) in INCLUDES.items():
        text = "".join(pinned_lines(src, rel)[b - 1:e])
        print(f"  include {rel}:{b}-{e} {name} sha256 {hashlib.sha256(text.encode()).hexdigest()}")
        (out / f"{name}.inc").write_text(text)
    for mod, (rel, names, head) in MODULES.items():
        lines = pinned_lines(src, rel)
        body = []
        for n in names:
            b, e = span(lines, n)
            text = "".join(lines[b:e + 1])
            print(f"  span {rel}:{b + 1}-{e + 1} {n} sha256 {hashlib.sha256(text.encode()).hexdigest()}")
            body.append(text)
        (out / f"{mod}.f90").write_text(
            f"! GENERATED by extract.py from ICON src/{rel} -- do not edit\n"
            f"MODULE {mod}\n{head}CONTAINS\n" + "\n".join(body) + f"END MODULE {mod}\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])

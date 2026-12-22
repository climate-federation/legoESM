"""Check the release source bytes and extract the CPU column procedures verbatim."""
from hashlib import sha256
from pathlib import Path
import sys

# The full files are pinned even where only a subset of procedures is compiled.
SOURCE_HASHES = {
    "shared/mo_kind.f90": "da4c4ea4a01569d543a7e586b4a48e117d73d51e1143f1b3ced64badc004a768",
    "physics_granules/common/mo_granules_kind.f90": "164e4a37e104d083f082817d2277afbcfe7905df3ec8ed04bbb891f2e6d04998",
    "physics_granules/common/mo_granules_phys.f90": "6b890d75903a6857fb621c40bc6726b3e5cca3f5eb4ccbd64bff4cfdd4ff3fbc",
    "shared/mo_physical_constants.f90": "6c33c30f481995e8e0af87a6d83b40457e591f3d916642dcc5360eaec0e1c00e",
    "shared/mo_impl_constants_grf.f90": "756a85ef10ec3d91e3adde91eb278dc6732eec9d3bdcc44df3aa293bce74eee6",
    "shared/mo_impl_constants.f90": "a0f9a86c1c562f46b0383f6ecef38c86e0c54e600847e3c662d7f6b3de73a9c1",
    "atm_phy_schemes/mo_turb_vdiff.f90": "4093a9a1b6ac0ff5599d531452084a74a6d84a3b0b3f646f58ec454dd0fe217e",
    "atm_phy_schemes/mo_turb_vdiff_diag.f90": "08162fc3350e67e22f1adcddf8b019923511b25da9ce4f1a4c9a289f9d7d6c3e",
    "atm_phy_schemes/mo_turb_vdiff_params.f90": "d43cc3a328227eaeb5d9f09daddb2695de56533dad32055b807fe104cb4a521a",
    "atm_phy_schemes/mo_thdyn_functions.f90": "0cfa0b361607e8d0ac11a8ee17f75e9125674ec7639f6ebcbc49ccba7fab6dab",
    "atm_phy_schemes/mo_convect_tables.f90": "9b0167b98325a2f1240d012c5a80c4d95b9a2472a6755e0bae6c8524a48b0ea7",
    "atm_phy_schemes/mo_lookup_tables_constants.f90": "3f7005923e0a8eea0ce85da6548b5743dd242c12c8d444b90d9ebf96f9ffb07f",
    "configure_model/mo_turb_vdiff_config.f90": "b057b9f4c97172362ec346d2a1617e2483ed2514bb1fef19c6d1c857c2438d3a",
    "include/fsel.inc": "a15cef9684b28658783b48545c12d30d63c7b7491f733f41dd77124476da3b28",
}
SOLVER = {
    "solver declarations": (35, 67),
    "vdiff_surface_flux": (757, 780),
    "vdiff_mixed_time_value": (784, 795),
    "vdiff_new_time_value": (799, 824),
    "vdiff_get_richtmyer_coeff_momentum": (831, 889),
    "vdiff_update_boundary": (906, 1016),
    "vdiff_get_tke": (1019, 1069),
    "vdiff_up": (1072, 1197),
    "init_vdiff_solver": (1216, 1298),
    "cleanup_vdiff_solver": (1302, 1310),
    "matrix_setup_elim": (1320, 1692),
    "rhs_setup": (1698, 1939),
    "rhs_elim": (1957, 2051),
    "matrix_to_richtmyer_coeff": (2061, 2216),
    "rhs_bksub": (2235, 2261),
    "vdiff_tendencies": (2265, 2586),
}
DIAG = {"atm_exchange_coeff": (64, 576)}


def spans(src, rel, names):
    lines = (src / rel).read_bytes().splitlines(keepends=True)
    for name, (start, end) in names.items():
        raw = b"".join(lines[start - 1:end])
        print(f"span {rel}:{start}-{end} {name} sha256 {sha256(raw).hexdigest()}")
        yield raw.decode()


def main(src, out):
    for rel, expected in SOURCE_HASHES.items():
        actual = sha256((src / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"{rel}: sha256 {actual} != {expected}")
        print(f"file {rel} sha256 {actual}")
    declarations, *routines = spans(src, "atm_phy_schemes/mo_turb_vdiff.f90", SOLVER)
    diag, = spans(src, "atm_phy_schemes/mo_turb_vdiff_diag.f90", DIAG)
    (out / "vdiff_solver.f90").write_text("""module vdiff_solver
  use mo_kind, only: wp
  use mo_exception, only: finish
  use mo_impl_constants, only: SUCCESS
  use mo_nh_testcases_nml, only: isrfc_type, shflx, lhflx
  use mo_physical_constants, only: rgrav, cpd, nu
  use mo_turb_vdiff_config, only: t_vdiff_config
  use mo_turb_vdiff_params, only: VDIFF_TURB_3DSMAGORINSKY, cchar, totte_min, &
                                tpfac1, tpfac2, tpfac3, viscous_coeff
  use mo_fortran_tools, only: assert_acc_device_only
  implicit none
  character(len=*), parameter :: thismodule = 'mo_turb_vdiff'
""" + declarations + "\ncontains\n" + "\n".join(routines) + "end module vdiff_solver\n")
    (out / "vdiff_diag.f90").write_text("""#include "fsel.inc"
module vdiff_diag
  use mo_kind, only: wp
  use mo_convect_tables, only: prepare_ua_index_spline, lookup_ua_spline
  use mo_thdyn_functions, only: spec_humi, sat_pres_water, sat_pres_ice
  use mo_sleve_config, only: top_height
  use mo_turb_vdiff_config, only: t_vdiff_config
  use mo_turb_vdiff_params, only: ckap, cb, chneu, da1, eps_shear, eps_corio, totte_min, cons5
  use mo_physical_constants, only: grav, rd, cpd, rd_o_cpd, rv, vtmpc1, tmelt, alv, als, p0ref
  use mo_grid_config, only: grid_angular_velocity
  use mo_nh_testcases_nml, only: isrfc_type, ufric
  use mo_fortran_tools, only: assert_acc_device_only
  use mo_run_config, only: iforcing
  use mo_impl_constants, only: iaes
  implicit none
  real(wp), parameter :: THERMOSPHERE_HEIGHT = 100e3_wp
contains
""" + diag + "end module vdiff_diag\n")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))

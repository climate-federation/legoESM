"""Verbatim ICON 2026.10 lines for the upper-atmosphere drag / diffusion / inputs oracle (RULES.md, "The oracle").

The three kernels are compiled as whole, unmodified files.  The routines that prepare their inputs and use their outputs
take the whole model state (t_patch, t_upatmo, mtime), so the lines the port is converted from are copied BYTE FOR BYTE
out of the pinned files into ``<name>.inc``, which ``oracle_wrapper.f90`` includes between variables that carry ICON's
names (storage types in ``stubs.f90``).  The sha256 of every file is pinned here; the sha256 of every span is printed and
banked (``banked/extract_manifest.txt``).

    python extract.py <icon src dir> <out dir>
"""
import hashlib
import pathlib
import sys

CONFIG = "upatmo/physics/mo_upatmo_phy_config.f90"
CHEM = "upatmo/physics/mo_upatmo_phy_chemheat.f90"
DIAG = "upatmo/physics/mo_upatmo_phy_diag.f90"
SETUP = "upatmo/physics/mo_upatmo_phy_setup.f90"
INTERFACE = "upatmo/physics/mo_nwp_upatmo_interface.f90"

SHA256 = {

    "upatmo/physics/mo_upatmo_phy_iondrag.f90": "6378a8b5c3628159bc3d4c28f1ba808fb8e5d3893e976973b293601177de0d58",
    "upatmo/physics/mo_upatmo_phy_vdfmol.f90": "736cc7ea32d468c21d8380a3e84278bb16b69f9a7f97651fb16deb22fa30f26f",
    "upatmo/physics/mo_upatmo_phy_fric.f90": "d24a93d16da23df4e8486f8b656d6f941a8fc2931c4159f13b4344a1a0961007",
    "upatmo/physics/mo_upatmo_phy_config.f90": "866dd0db17f2d125bdc5ef6db2c2fd2f9acff42751aa03e7a2e1db524e89ede5",
    "upatmo/physics/mo_upatmo_phy_chemheat.f90": "2fee9d3ea379df47a114d1c87ba8e9021db2b188687d3e849850a54d1298f833",
    "upatmo/physics/mo_upatmo_phy_diag.f90": "4fe604e8162dec18065c2d26107505e684fe6ae87a6d66687ba05f2aa93b194b",
    "upatmo/physics/mo_upatmo_phy_setup.f90": "41eea6d89c229b7fa16ceccc0bbc3236f1458fbc5e7122a33f809b0a8e0fd130",
    "upatmo/physics/mo_nwp_upatmo_interface.f90": "7a5edad6795883adaac7f2f4699ce155bb8c58f0e415c1f602e0bc5253f50467",
    "upatmo/interface/mo_upatmo_impl_const.f90": "78fc7ec4299c286ec062e8d391e6921452ceaba067f06a82ff2d9328118a4e33",
    "atm_phy_schemes/mo_turb_vdiff_params.f90": "d43cc3a328227eaeb5d9f09daddb2695de56533dad32055b807fe104cb4a521a",
    "shared/mo_kind.f90": "da4c4ea4a01569d543a7e586b4a48e117d73d51e1143f1b3ced64badc004a768",
    "physics_granules/common/mo_granules_kind.f90": "164e4a37e104d083f082817d2277afbcfe7905df3ec8ed04bbb891f2e6d04998",
    "physics_granules/common/mo_granules_phys.f90": "6b890d75903a6857fb621c40bc6726b3e5cca3f5eb4ccbd64bff4cfdd4ff3fbc",
    "shared/mo_physical_constants.f90": "6c33c30f481995e8e0af87a6d83b40457e591f3d916642dcc5360eaec0e1c00e",
    "shared/mo_impl_constants_grf.f90": "756a85ef10ec3d91e3adde91eb278dc6732eec9d3bdcc44df3aa293bce74eee6",
    "shared/mo_impl_constants.f90": "a0f9a86c1c562f46b0383f6ecef38c86e0c54e600847e3c662d7f6b3de73a9c1",
}

# name -> (file, first line, last line), 1-based inclusive
SPANS = {
    "chem_par": (CHEM, 57, 59),             # zeroz, onez, effrswmin
    "diag_ids": (DIAG, 49, 54),             # ngas, igasDiag, ...
    "diag_par": (DIAG, 129, 129),           # cpv_m_cpd
    "interface_ids": (INTERFACE, 64, 86),   # group and tendency numbers
    "interface_par": (INTERFACE, 168, 169),  # inv_vtmpc1, cvd_o_cpd
    "update_par": (INTERFACE, 1480, 1480),  # eps
    "config_gas": (CONFIG, 1397, 1453),     # amd / am_gas, avo / am_gas
    "config_cpl": (CONFIG, 1057, 1138),     # coupling factor 1 or cpd / cvd
    "air_prepare": (DIAG, 288, 297),        # kstart_moist, pointers to qv, qc, qi
    "air": (DIAG, 318, 338),                # dry air mass, heat capacity
    "gas_start": (DIAG, 349, 353),          # N2 = 1 ...
    "gas_minus": (DIAG, 457, 469),          # ... minus every other gas
    "gas_factors": (DIAG, 518, 520),        # conversion factors of one gas
    "gas_derive": (DIAG, 537, 562),         # volume mixing ratio, column of the layer, column from the top
    "setup_factors": (SETUP, 187, 194),     # scale and range of the efficiency ramp
    "setup_grav": (SETUP, 208, 220),        # gravity, molar mass
    "setup_effrsw": (SETUP, 227, 240),      # short-wave efficiency factor
    "merge": (INTERFACE, 963, 1035),        # sum of the temperature tendencies
    "exner_factor": (INTERFACE, 1153, 1153),
    "exner": (INTERFACE, 1161, 1198),       # Exner pressure tendency, three cases
    "update": (INTERFACE, 1817, 1851),      # water vapour update
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for rel, want in SHA256.items():
        if sha((src / rel).read_bytes()) != want:
            raise SystemExit(f"{rel}: sha256 differs from the pinned {want}")
        print(f"file {rel} sha256 {want}")
    for name, (rel, first, last) in SPANS.items():
        raw = b"".join((src / rel).read_bytes().splitlines(keepends=True)[first - 1:last])
        (out / f"{name}.inc").write_bytes(raw)
        print(f"span {rel}:{first}-{last} {name}.inc sha256 {sha(raw)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

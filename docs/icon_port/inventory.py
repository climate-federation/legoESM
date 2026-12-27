import re, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
S = {
 "nwp_graupel_1mom": ["src/physics_granules/microphys_1mom/*.f90", "src/atm_phy_schemes/mo_satad.f90"],
 "nwp_2mom_seifert_beheng": ["src/atm_phy_schemes/mo_2mom_*.f90"],
 "nwp_turbdiff_turbtran": ["src/atm_phy_schemes/turb_*.f90"],
 "nwp_vdiff": ["src/atm_phy_schemes/mo_turb_vdiff*.f90", "src/atm_phy_schemes/mo_vdftofdc.f90"],
 "nwp_tiedtke_bechtold": ["src/atm_phy_schemes/mo_cu*.f90", "src/atm_phy_schemes/mo_adjust.f90"],
 "nwp_sso_lott_miller": ["src/atm_phy_schemes/mo_sso_cosmo.f90"],
 "nwp_gwd_orr_ern_bechtold": ["src/atm_phy_schemes/mo_gwd_wms.f90", "src/atm_phy_schemes/data_gwd.f90"],
 "nwp_cloud_cover": ["src/atm_phy_schemes/mo_cover_cosmo.f90", "src/atm_phy_schemes/mo_cloud_cover.f90", "src/physics_granules/cldcov_koe/*.f90"],
 "nwp_effective_radius": ["src/atm_phy_schemes/mo_reff_*.f90"],
 "aes_muphys_graupel": ["src/atm_phy_aes/mo_cloud_mig/mo_aes_graupel.f90", "src/atm_phy_aes/mo_cloud_mig/mo_cloud_mig.f90", "src/atm_phy_aes/mo_aes_thermo.f90"],
 "aes_tmx_vdf": ["src/atm_phy_aes/tmx/mo_tmx_numerics.f90", "src/atm_phy_aes/tmx/mo_tmx_smagorinsky.f90", "src/atm_phy_aes/tmx/mo_tmx_surface.f90", "src/atm_phy_aes/tmx/mo_vdf*.f90"],
 "aes_cariolle_ozone": ["src/atm_phy_aes/mo_lcariolle.f90"],
}
rx = re.compile(r"^\s*(?:(?:pure|elemental|recursive|impure|module)\s+)*(?:(?:real|integer|logical|type)\b[^!]*?\s+)?(subroutine|function)\s+(\w+)", re.I)
out = {}
for k, globs in S.items():
    rs = []
    for g in globs:
        for f in sorted(root.glob(g)):
            for i, l in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                m = rx.match(l)
                if m and not re.match(r"^\s*end\b", l, re.I):
                    rs.append({"file": str(f.relative_to(root)), "line": i, "name": m.group(2).lower(), "ported": False, "oracle_match": False, "differentiable": False, "tested": False})
    out[k] = rs
json.dump({"icon_commit": "7de853356c97db40d9f57105c58e72c3bf822cb0", "schemes": out}, open(sys.argv[2], "w"), indent=1)
for k, v in out.items(): print(f"{k:28s} {len(v)}")
print("TOTAL", sum(map(len, out.values())))

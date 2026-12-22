"""Bank compiled ICON initializer results, one fresh process per namelist.

Run from an empty case directory: run_init.py LIB CASE OUT.json.
Large lookup tables use the existing rem-b little-endian word digests.
"""
import ctypes as C
import json
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from rem_b.run_dmin import _binding, resampled_digests
from run_oracle import Oracle, S2_PARTICLE, S2_SPECIES, _I, _P

BASE = "dmin_wetgrowth_lookup"
RELEASE = (Path(__file__).resolve().parents[3] / "packages/atmosphere/legoesm/atmosphere/physics"
           / "microphysics/data/dmin_wetgrowth_graupelhail_cosmo5.nc")
PAIRS = ("gshedc", "gshedr", "hshedc", "hshedr")
GAMMA_SCALARS = ("a", "dx", "dxhr", "odx", "odxhr")
SHED_FIELDS = ("moma", "momb", "delta_aa", "delta_ab", "delta_bb", "theta_aa", "theta_ab",
               "theta_bb", "lamfakt_a", "lamfakt_b")
DIAG_FIELDS = tuple(f"coeff_v{i}_kef_hail" for i in (3, 2, 1))
GEOMETRY = ("a_geo", "b_geo", "a_vel", "b_vel")
# Explicit alternatives test every particle override with a physically valid argument.
OVERRIDES = dict(
    nu_r=0.75, nu_i=0.25, mu_i=0.4, ageo_i=0.84, bgeo_i=0.38, avel_i=30.0, bvel_i=0.22,
    cap_ice=2.9, nu_s=0.25, mu_s=0.45, ageo_s=5.2, bgeo_s=0.48, avel_s=410.0,
    bvel_s=0.34, cap_snow=2.8, vsedi_max_s=3.2, nu_g=1.25, mu_g=0.35, ageo_g=0.15,
    bgeo_g=0.32, avel_g=101.0, bvel_g=0.35, nu_h=1.3, mu_h=0.36, ageo_h=0.13,
    bgeo_h=0.34, avel_h=40.0, bvel_h=0.17, xmax_h=0.0006, rain_cmu0=5.0, rain_cmu1=29.0,
    rain_cmu3=0.001, rain_cmu4=1.25, ccn_type=6, ccn_ncn0=125e6, ccn_wcb_min=0.15,
    iwarmrain=0, iice_stick=0, isnow_stick=1, iparti_stick=2, itype_shedding_gh=2,
)
CASES = {
    "g4_default": (4, None, "release", 0),
    "g5_profiles": (5, {}, "alternate_ascii", 8),
    "g5_ccn_override": (5, dict(ccn_ncn0=125e6), "ascii", 0),
    "g7_vivek": (7, {}, "generate", 0),
    "g7_overrides": (7, OVERRIDES, "alternates", 0),
    "g4_polluted": (4, dict(ccn_type=9, iwarmrain=1, itype_shedding_gh=1,
                          iice_stick=3, isnow_stick=4, iparti_stick=6), "ascii", 6),
    "g4_intermediate": (4, dict(ccn_type=7, iwarmrain=2, nu_r=-900.0, ccn_ncn0=-901.0,
                              iice_stick=7, isnow_stick=8, iparti_stick=9), "ascii", 0),
    "g4_continental": (4, dict(ccn_type=8, iwarmrain=4, iice_stick=42), "ascii", 0),
}


def write_case_tables(directory, kind):
    """Make the file-choice arms observable with distinct table contents."""
    if kind == "release":
        (directory / f"{BASE}.nc").symlink_to(RELEASE)
    elif kind in ("ascii", "alternate_ascii"):
        # Already SI. Two levels in each dimension, then 16 values in Fortran order.
        stems = (BASE,) if kind == "ascii" else (
            f"{BASE}_0.1420_0.3140_100.0_0.3400", f"{BASE}_0.1366_0.3333_39.3000_0.1667")
        for offset, stem in enumerate(stems):
            (directory / f"{stem}.dat").write_text(
                "4*2\n30000\n40000\n240, 260\n1.0D-3 2.0D-3\n0.003 0.004\n"
                + "".join(f"{(i + offset) / 1000:.3f}\n" for i in range(1, 17)))
    elif kind == "alternates":
        (directory / f"{BASE}.nc").symlink_to(RELEASE)
        for sp, prefix in (("g", "_0.1500_0.3200_101.0_0.3500"),
                           ("h", "_0.1300_0.3400_40.0_0.1700")):
            geom = [OVERRIDES[f"{key.replace('_', '')}_{sp}"] for key in GEOMETRY]
            fmt = "NETCDF3_CLASSIC" if sp == "g" else "NETCDF4"
            with Dataset(directory / f"{BASE}{prefix}.nc", "w", format=fmt) as f:
                f.hydrometeorType = "alternate"
                for key, value in zip(GEOMETRY, geom):
                    setattr(f, key, np.float64(value))
                axes = (("p", "npres", [300., 400.]), ("T", "ntemp", [-20., -10.]),
                        ("qw", "nqw", [1., 2.]), ("qi", "nqi", [3., 4.]))
                for key, dim, values in axes:
                    f.createDimension(dim, 2)
                    f.createVariable(key, "d", (dim,))[:] = values
                lut = f.createVariable("Dmin_wetgrowth_table", "d", tuple(a[1] for a in axes[::-1]),
                                       fill_value=-999.99)
                lut[:] = np.arange(16).reshape(2, 2, 2, 2) + (1 if sp == "g" else 10)
                lut[0, 0, 0, 0] = lut._FillValue


def _base_words(particles):
    return np.array([particles[sp][key] for sp in S2_SPECIES for key in S2_PARTICLE])


def _oracle_snapshot(library, case):
    gscp, cfg, table_kind, msg_level = CASES[case]
    write_case_tables(Path.cwd(), table_kind)
    settings = [f"gscp={gscp}", f"msg_level={msg_level}",
                "supply_cfg=.true." if cfg is not None else "supply_cfg=.false."]
    settings.extend(f"cfg%{k}={v!r}" for k, v in (cfg or {}).items())
    Path("init.nml").write_text("&init_case\n" + "\n".join(settings) + "\n/\n")

    # Reuse the readers without calling the old default-only initializer.
    reader = Oracle.__new__(Oracle)
    reader.lib = lib = C.CDLL(str(library))
    reader.path = library
    ints = np.ctypeslib.ndpointer(dtype=np.int32)
    profile, ids, base, diag = np.empty(6), np.empty(3, np.int32), np.empty(132), np.empty(3)
    _binding(lib, "oracle_init_case", [_P, ints, _P, _P])(profile, ids, base, diag)
    _binding(lib, "oracle_s2_coefficients", [_I, _P])
    _binding(lib, "oracle_s2_ints", [ints])
    _binding(lib, "oracle_s2_gamtab", [_I, _I, _I] + [_P] * 5)
    _binding(lib, "oracle_s2_estick", [_I, _I] + [_P] * 3)
    _binding(lib, "oracle_sk_table", [_P] * 6)
    _binding(lib, "oracle_dmin_sizes", [ints])
    _binding(lib, "oracle_dmin", [_I] * 4 + [_P] * 6)
    out = dict(base=dict(fields=base), coefficients=reader.s2_coefficients(),
               ints=reader.s2_ints() | dict(zip(("ccn_type", "cloud_type", "sk_initialized"),
                                               ids.astype(np.int64))),
               gamma=reader.s2_gamtab(), estick=reader.s2_estick(),
               diagnostics=dict(zip(DIAG_FIELDS, diag)), sk=reader.sk_table(),
               profile=dict(values=profile if gscp == 5 else np.empty(0)),
               dmin_graupel=reader.s2_dmin())
    # The hail table has the same layout as graupel. Use the same reader.
    lib.oracle_dmin_sizes = _binding(lib, "oracle_init_hail_dmin_sizes", [ints])
    lib.oracle_dmin = _binding(lib, "oracle_init_hail_dmin", [_I] * 4 + [_P] * 6)
    out["dmin_hail"] = reader.s2_dmin()
    shedding = _binding(lib, "oracle_init_shedding", [_I] + [_P] * 6)
    out["shedding_coefficients"], out["shedding_gamma"] = {}, {}
    for i, pair in enumerate(PAIRS, 1):
        co = np.empty(46)
        arrays = [np.empty((n, 6), order="F") for n in (5, 2000, 10, 2000, 10)]
        shedding(i, co, *arrays)
        out["shedding_coefficients"][pair] = co
        out["shedding_gamma"][pair] = np.concatenate(arrays, axis=0)
    return out


def _port_snapshot(directory, case):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom_setup_ext as setup
    from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables

    gscp, cfg, table_kind, _ = CASES[case]
    write_case_tables(directory, table_kind)
    state = setup.two_moment_mcrph_init(gscp, table_directory=directory, cfg_2mom=cfg)
    lt, axes, odx = state["segal_khain"]
    out = dict(base=dict(fields=_base_words(tables.init_2mom_types_base(gscp))),
               coefficients=state["coefficients"], ints=state["ints"] | dict(sk_initialized=1),
               diagnostics=state["diagnostics"], profile=dict(values=state["aerosol_profiles"]),
               sk=dict(ltable=lt, odx=odx, **{f"x{i}": x for i, x in enumerate(axes, 1)}),
               dmin_graupel=state["dmin"]["graupel"], dmin_hail=state["dmin"]["hail"])
    for group in ("gamma", "estick"):
        out[group] = {f"{name}_{k}": v for name, table in state[group].items() for k, v in table.items()}
    out["shedding_coefficients"], out["shedding_gamma"] = {}, {}
    for pair in PAIRS:
        co = state["shedding_coefficients"][pair]
        out["shedding_coefficients"][pair] = np.concatenate([np.ravel(co[k]) for k in SHED_FIELDS])
        p = pair[0]
        suffixes = (f"d{p}{p}_03", f"d{p}r_02", "drr_01", f"t{p}{p}_05", f"t{p}{p}_03", f"t{p}r_04")
        luts = [state["shedding_gamma"][f"{pair}_ltab_{suffix}"] for suffix in suffixes]
        out["shedding_gamma"][pair] = np.column_stack([
            np.concatenate(([lut[k] for k in GAMMA_SCALARS], *(lut[k] for k in ("x", "xhr", "igf", "igfhr"))))
            for lut in luts])
    return out


def snapshot_digests(snapshot):
    return {group: resampled_digests(fields) for group, fields in snapshot.items()}


if __name__ == "__main__":
    library, case, out = sys.argv[1:]
    digests = snapshot_digests(_oracle_snapshot(Path(library).resolve(), case))
    Path(out).write_text(json.dumps(digests, sort_keys=True, separators=(",", ":")) + "\n")

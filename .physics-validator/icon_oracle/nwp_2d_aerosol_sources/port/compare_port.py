"""JAX port (atmosphere/physics/microphysics/icon_aerosol_2d.py) vs the banked compiled-ICON outputs, bitwise.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \\
        python compare_port.py FIXTURE_DIR [--mutants | --sites | [--jit] [--shipped]]

Default: every banked output array against the port at its hard limit (all smoothing widths 0) with glibc ``exp`` /
``log`` / ``pow`` (host callbacks); one line per fixture file, exit status 4 unless every array has identical bytes.  A
NaN counts as equal where ICON has a NaN (vote P11); how many NaNs have other bytes is printed.  ``diffusion_memory``
holds the memory of ICON's coefficients: the port reproduces it with all switches on, and must not with the file's own
switches, all off (vote P12).
--jit      the same through ``jax.jit``, with every array and scalar of the case traced but the options, levels and date
           (STATIC)
--mutants  controls: single changes of the port's source text (a constant, the order of two operations, the operand
           order), each of which must change exactly the files listed for it; exit status 4 if not
--sites    swaps the two operands of one MAX / MIN call site at a time and lists which files notice; a site no file
           notices has its operand order from the disassembly alone (RULES.md, S2); exit status 4 unless these are the
           recorded sites (SITES) and the module has no other call of a MAX, MIN or clip
--shipped  the hard limit with JAX's own functions (run it without XLA_FLAGS); prints how far it is from ICON, no pass
           or fail
"""
import argparse
import ast
import importlib.util
import os
import pathlib
import platform
import subprocess
import sys
import types

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics import icon_nwp_util_phys as nup  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_aerosol_2d as port  # noqa: E402
from legoesm.core.operators_icon import nabla2_cell  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "nwp_2d_aerosol_sources_aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
_aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_aes)
glibc_hook, stats = _aes.glibc_hook, _aes.stats

MISMATCH_EXIT = 4
N_FILES = 32
# MAX and MIN call sites of the port, top to bottom: function, kind, does a swap of the operands change a bank file (RULES.md, S2)
SITES = (("calc_hsnow_fac", "MAX", True), ("calc_aerosol_dust_correta_fecan1998", "MAX", True),
         ("calc_aerosol_dust_mflux_kok2014", "MAX", True), ("<lambda>", "MIN", True),         # the minimum over the levels
         ("calc_so4_nucleation", "MAX", False), ("calc_so4_nucleation", "MIN", False),
         ("calc_so4_nucleation", "MAX", True), ("calc_so4_nucleation", "MIN", False), ("calc_so4_nucleation", "MAX", True),
         ("_washout_and_floor", "MAX", True), ("fire", "MAX", True), ("prog_aerosol_2d_anthro", "MIN", True),
         ("prog_aerosol_2d_anthro", "MIN", True), ("aerosol_2d_diffusion", "MAX", True))
MAX_MIN = {"fmax_gf10", "fmin_gf10", "_max", "_min", "max", "min", "maximum", "minimum", "clip", "clamp", "amax", "amin",
           "fmax", "fmin", "nanmax", "nanmin"}
LANDUSE = {(11, 12, 13, 19, 14): "GLC2000", (12, 13, 14, 20, 15): "GLOBCOVER2009"}      # ICON's five class numbers
CALENDAR = {1: "proleptic gregorian", 2: "365 day year", 3: "360 day year"}             # mtime's calendar numbers
SWITCHES = ("i2daero_dust", "i2daero_seas", "i2daero_anthro", "i2daero_fire")
STATIC = {*SWITCHES, "kstart", "kend", "calendar", "date", "i_lc", "label"}


def rows(fx, *names):
    return [fx[k] for k in names]


def port_outputs(name, fx, ia=port, wrap=lambda f: f, memory=True, widths=port.ICON_AEROSOL_2D_HARD_LIMIT):
    """The port's counterpart of every ``out_*`` array of a fixture file, by the same names."""
    st = {k: v for k, v in fx.items() if k in STATIC}
    J = {k: jnp.asarray(v) for k, v in fx.items() if k not in STATIC}
    family = name.split("_")[0]
    # the dust and sea-salt cases have no switch in their file: ICON's caller tests it (vote P7)
    cfg = ia.IconAerosol2DConfig(**{k: int(st.get(k, k in ("i2daero_dust", "i2daero_seas"))) for k in SWITCHES}, **widths)
    source = ia.init_aerosol_dust_aod_source(LANDUSE[tuple(int(i) for i in st["i_lc"])]) if "i_lc" in st else None

    if name == "tables":
        sets = {k: ia.init_aerosol_dust_aod_source(LANDUSE[tuple(int(i) for i in fx[f"i_lc_{k}"])])
                for k in ("glc2000", "globcover")}
        c = nup._satpres(ia._util_config(cfg))
        const = dict(rd=constants.R_d_icon, grav=constants.g_icon, cpd=constants.c_pd, p0ref=constants.p0ref_icon,
                     tmelt=constants.T_freeze, **{k: c[k] for k in ("rdv", "o_m_rdv", "c1es", "c3les", "c4les")})
        return {**{f"f_bare_{k}": np.array(s.f_bare) for k, s in sets.items()},
                "f_clay": np.array(sets["glc2000"].f_clay), **{f"const_{k}": np.float64(v) for k, v in const.items()}}

    if name == "time_weights":
        w = [ia.get_time_weights(d, CALENDAR[int(c)]) for c, d in zip(fx["calendar"], fx["date"], strict=True)]
        return dict(idx=np.array([s[:3] for s in w], dtype=np.int32), time_weight=np.array([s[3] for s in w]))

    if family == "dust":
        def dust(f):
            aod_flux, dust_flux = ia.aerosol_dust_aod_source(cfg, source, *rows(
                f, "dzsoil", "w_so", "h_snow", "w_so_ice", "soiltyp", "plcov", "lc_class", "rho_a", "tcm", "u", "v"))
            f_bare = jnp.asarray(source.f_bare, f["rho_a"].dtype)[f["lc_class"] - 1]
            f_clay = jnp.asarray(source.f_clay, f["rho_a"].dtype)[f["soiltyp"]]
            wgrav = ia.calc_wgrav(*rows(f, "w_so", "w_so_ice", "dzsoil"))
            f_eta = ia.calc_aerosol_dust_correta_fecan1998(cfg, wgrav, f_clay)
            f_z0 = ia.calc_aerosol_dust_corrz0_raupach1993(f["plcov"])
            ustart = ia.calc_aerosol_dust_ustart_shaolu2000(f_eta, f_z0, f["rho_a"])
            ustar = ia.calc_ustar(ia._util_config(cfg), *rows(f, "tcm", "u", "v"))
            mflux = ia.calc_aerosol_dust_mflux_kok2014(cfg, ustar, ustart, f_bare, f_clay, f["rho_a"])
            return dict(aod_flux=aod_flux, dust_flux=dust_flux, aod_flux_alone=aod_flux, wgrav=wgrav,
                        h_snow_fac=ia.calc_hsnow_fac(cfg, f["h_snow"]), f_eta=f_eta, f_z0=f_z0, ustar=ustar, ustart=ustart,
                        mflux=mflux, aod_mflux=ia.calc_dust_aod(cfg, mflux))
        return wrap(dust)(J)

    if family == "ssa":
        return wrap(lambda f: dict(aod_flux=ia.aerosol_ssa_aod_source(cfg, f["sst"], f["sp_10m"]),
                                   temp_wgt=ia.calc_ssa_sst_weighting(f["sst"] - constants.T_freeze),
                                   ssa_aod=ia.calc_ssa_aod(f["sp_10m"])))(J)

    if family == "so4":
        k = int(st["kstart"]), int(st["kend"])
        return wrap(lambda f: dict(
            aod_so4=ia.calc_so4_nucleation(cfg, *k, *rows(f, "temp", "relhum", "cosmu0", "aod_so4")),
            ccrit=ia.calc_ccrit(f["temp"], f["relhum"])))(J)

    if name == "scalars":
        return wrap(lambda f: dict(val_now=ia.calc_regression(*rows(f, "x", "val_pre", "val_cur", "val_post")),
                                   aod_flux=ia.calc_anthro_aod(f["val_cur"], f["scale_fac"])))(J)

    if name == "rel_hum":
        return wrap(lambda f: dict(rel_hum=ia.rel_hum(ia._util_config(cfg), *rows(f, "temp", "qv", "exner"))))(J)

    if family == "dust2d":
        return dict(aerosol=wrap(lambda f: ia.prog_aerosol_2d_dust(cfg, source, **f))(J))

    if family == "seas":
        return dict(aerosol=wrap(lambda f: ia.prog_aerosol_2d_seas(cfg, **f))(J))

    if family == "anthro":
        k, out = (int(st["kstart"]), int(st["kend"])), {}
        season = ia.get_time_weights(st["date"], CALENDAR[int(st["calendar"])]) if cfg.i2daero_fire == 2 else None
        clim = {k: J.pop(f"{k}_clim") for k in ("bcfire", "ocfire", "so2fire")}
        if season is not None:
            out = dict(idx=np.array(season[:3], dtype=np.int32), time_weight=np.float64(season.time_weight))
            J.update(clim)
        step = wrap(lambda f, s: ia.prog_aerosol_2d_anthro(cfg, **f, kstart=k[0], kend=k[1], season=s))
        return dict(out, aerosol=step(J, season))

    if family == "diffusion":
        if name == "diffusion_memory" and memory:       # ICON's coefficients of the call before, all on
            cfg = cfg._replace(i2daero_dust=1, i2daero_seas=1, i2daero_anthro=1)
        n = J["area"].shape[0]

        def diffusion(f):
            grid = types.SimpleNamespace(geofac_n2s=f["geofac_n2s"], cell_area=f["area"],
                                         c2e2co=jnp.concatenate([jnp.arange(n)[:, None], f["neighbor"]], axis=1))
            return dict(nabla2=nabla2_cell(f["aerosol"], grid),
                        aerosol=ia.aerosol_2d_diffusion(cfg, f["aerosol"], grid))
        return wrap(diffusion)(J)
    raise ValueError(f"no port runner for fixture {name!r}")


def load(path):
    with np.load(path) as z:
        return tuple({k[len(p):]: z[k] for k in z.files if k.startswith(p)} for p in ("in_", "out_"))


def files(fixdir):
    out = {p.stem: load(p) for p in sorted(pathlib.Path(fixdir).glob("*.npz"))}
    if len(out) != N_FILES:
        raise SystemExit(f"{len(out)} fixture files in {fixdir}, expected {N_FILES}")
    return out


def one_nan(x):
    return np.where(np.isnan(x), np.nan, x) if np.issubdtype(x.dtype, np.floating) else x


def pairs(bank, ia=port, wrap=lambda f: f):
    """``(file, array name, port, ICON)`` of every banked output array."""
    for name, (fx, ref) in bank.items():
        res = port_outputs(name, fx, ia, wrap)
        if set(res) != set(ref):
            raise SystemExit(f"{name}: port gives {sorted(res)}, oracle banked {sorted(ref)}")
        for k, b in ref.items():
            a = np.asarray(res[k])
            if a.shape != b.shape or a.dtype != b.dtype or a.size == 0:
                raise SystemExit(f"{name}/{k}: port {a.dtype}{a.shape}, oracle {b.dtype}{b.shape}")
            yield name, k, a, b


def compare(bank, ia=port, wrap=lambda f: f):
    """``{file: {array: stats}}`` of the arrays that differ, the number compared, the NaNs whose bytes differ."""
    bad, n, nan_bytes = {}, 0, 0
    for name, k, a, b in pairs(bank, ia, wrap):
        n += 1
        if one_nan(a).tobytes() != one_nan(b).tobytes():
            bad.setdefault(name, {})[k] = stats(a, b)
        elif a.tobytes() != b.tobytes():
            nan_bytes += int((a.view(np.int64) != b.view(np.int64)).sum())
    return bad, n, nan_bytes


def _up(x):
    return repr(float(np.nextafter(x, np.inf)))


def _anthro(*cases):
    return tuple(f"anthro_{c}" for c in cases)


STEPS = ("fire0", "fire1", "fire2", "fire2dec")
# One change of the port's text -> the files that must notice, and no other.  One unit in the last place (ulp) where
# that shows in a bank file; the emission caps change by 1e-9 of their value, because the optical depth added in a step
# is some 1000 times smaller than the optical depth itself.
MUTANTS = [
    ("soil-moisture exponent, 1 ulp",
     "_FECAN_POWER = 1.21, 0.68", f"_FECAN_POWER = 1.21, {_up(0.68)}", ("dust_edges", "dust_random")),
    ("Kok's exponent C_a, 1 ulp", "_C_A = 3.9e-5, 2.3, 1.7", f"_C_A = 3.9e-5, 2.3, {_up(1.7)}",
     ("dust2d_edges", "dust2d_nan_probe", "dust2d_random", "dust_edges", "dust_random")),
    ("cubic coefficient of the sea temperature, 1 ulp",
     "0.0076, 0.00021)", f"0.0076, {_up(0.00021)})", ("ssa_edges", "ssa_random")),
    ("humidity coefficient of the critical concentration, 1 ulp",
     "0.16, 0.1, 3.5, 27.7", f"0.16, 0.1, {_up(3.5)}, 27.7", (*_anthro("fire2dec"), "so4_onelevel", "so4_random")),
    ("washout scale, 1 ulp", "washout_scale_m2_kg: float = 0.2 ", f"washout_scale_m2_kg: float = {_up(0.2)} ",
     (*_anthro(*STEPS, "nan_probe"), "dust2d_random", "seas_random")),
    ("floor fraction, 1 ulp", "minfrac: float = 0.025", f"minfrac: float = {_up(0.025)}",
     (*_anthro(*STEPS, "nan_probe", "edges"), "dust2d_random", "seas_edges", "seas_random")),
    ("cap of the organic emission, 1e-9", "maxemi_oc_kg_m2_s: float = 5.0e-11",
     "maxemi_oc_kg_m2_s: float = 5.000000005e-11", _anthro(*STEPS, "nan_probe")),
    ("cap of the sulphate precursors, 1e-9", "maxemi_kg_m2_s: float = 1.0e-10",
     "maxemi_kg_m2_s: float = 1.000000001e-10", _anthro(*STEPS, "nan_probe")),
    ("diffusion coefficient of black carbon, 1 ulp",
     "diff_coeff_bc: float = 0.05", f"diff_coeff_bc: float = {_up(0.05)}",
     ("diffusion_001", "diffusion_111", "diffusion_memory", "diffusion_nan_probe")),
    ("tiles added in reverse order",
     "in range(tile_mask.shape[1])", "in reversed(range(tile_mask.shape[1]))", ("dust2d_random",)),
    ("sea salt emitted before the relaxation to the climatology",
     "    sea = aod + dtime * relax_ss * (aercl_ss - aod)\n"
     "    sea = sea + aerosol_ssa_aod_source(cfg, t_seasfc, sp_10m) * frac_water * dtime\n",
     "    sea = aod + aerosol_ssa_aod_source(cfg, t_seasfc, sp_10m) * frac_water * dtime\n"
     "    sea = sea + dtime * relax_ss * (aercl_ss - sea)\n", ("seas_edges", "seas_nan_probe", "seas_random")),
    ("floor before the washout",
     "    aod = aod - dtime * cfg.washout_scale_m2_kg * (rr_gsp + sr_gsp + rcucov * (rr_con + sr_con)) * aod\n"
     '    return _max(cfg.minfrac * aercl, aod, _switch_widths(cfg)["floor"])\n',
     "    aod = fmax_gf10(cfg.minfrac * aercl, aod)\n"
     "    return aod - dtime * cfg.washout_scale_m2_kg * (rr_gsp + sr_gsp + rcucov * (rr_con + sr_con)) * aod\n",
     (*_anthro(*STEPS, "nan_probe", "edges"), "dust2d_edges", "dust2d_random", "seas_edges", "seas_random")),
    ("nucleation after the washout and the floor",
     "    so4 = calc_so4_nucleation(cfg, 1, relhum.shape[1], temp[:, levels], relhum, cosmu0, so4)\n\n"
     "    rain = (dtime, rcucov, rr_gsp, sr_gsp, rr_con, sr_con)\n",
     "    rain = (dtime, rcucov, rr_gsp, sr_gsp, rr_con, sr_con)\n"
     "    so4 = calc_so4_nucleation(cfg, 1, relhum.shape[1], temp[:, levels], relhum, cosmu0,\n"
     "                              _washout_and_floor(cfg, so4, *rain, aercl_su))\n"
     "    return aerosol.at[:, _ISO4].set(so4).at[:, _IBC].set(_washout_and_floor(cfg, bc, *rain, aercl_bc)).at[\n"
     "        :, _IORG].set(_washout_and_floor(cfg, oc, *rain, aercl_or))\n", _anthro(*STEPS, "nan_probe", "edges")),
    ("true day count before mid-season", "    if days <= -mid:  ", "    if False:  ",
     (*_anthro("fire2", "nan_probe", "edges"), "time_weights")),
    ("true day count after mid-season", "    elif days >= before and not gregorian:", "    elif False:",
     ("time_weights",)),
    ("MAX operands swapped", "import fmax_gf10, fmin_gf10\n",
     "import fmax_gf10 as _fmax, fmin_gf10\n\n\ndef fmax_gf10(a, b):\n    return _fmax(b, a)\n\n\n",
     (*_anthro("nan_probe"), "diffusion_nan_probe", "diffusion_nan_probe_010", "dust2d_edges", "dust2d_nan_probe",
      "dust_edges", "dust_random", "seas_nan_probe", "so4_edges")),
    ("MIN operands swapped", "import fmax_gf10, fmin_gf10\n",
     "import fmax_gf10, fmin_gf10 as _fmin\n\n\ndef fmin_gf10(a, b):\n    return _fmin(b, a)\n\n\n",
     (*_anthro("nan_probe"), "so4_edges")),
]


def mutant_module(old, new):
    """The port with ``old``, which must occur once in its source, replaced by ``new``; same libm hooks."""
    src = pathlib.Path(port.__file__).read_text()
    if src.count(old) != 1:
        raise SystemExit(f"mutant text occurs {src.count(old)} times in the port: {old!r}")
    m = types.ModuleType("icon_aerosol_2d_mutant")
    exec(compile(src.replace(old, new), "icon_aerosol_2d_mutant.py", "exec"), m.__dict__)
    m._exp, m._log, m._pow = port._exp, port._log, port._pow
    return m


def run_mutants(bank):
    caught = 0
    for what, old, new, expect in MUTANTS:
        bad, _, _ = compare(bank, mutant_module(old, new))
        ok = set(bad) == set(expect) and bool(bad)
        caught += ok
        verdict = "caught" if ok else f"NOT AS EXPECTED: {sorted(expect)}"
        print(f"mutant '{what}': differs in {sorted(bad)} -> {verdict}", flush=True)
    print(f"RESULT mutants {caught} of {len(MUTANTS)} caught in exactly the expected files")
    return caught == len(MUTANTS)


def run_sites(bank):
    """Operand order of every MAX / MIN call site of the port (one source line and kind = one site)."""
    m = mutant_module("from __future__ import annotations\n", "from __future__ import annotations\n")
    orig, seen, target = (m.fmax_gf10, m.fmin_gf10), {}, [None]

    def patched(f, what):
        def g(a, b):
            caller = sys._getframe(1)
            caller = caller.f_back if caller.f_code.co_name in ("_max", "_min") else caller
            site = caller.f_lineno, what, caller.f_code.co_name
            seen.setdefault(site, {})
            return f(b, a) if target[0] == site else f(a, b)
        return g
    src = pathlib.Path(port.__file__).read_text().splitlines()
    m.fmax_gf10, m.fmin_gf10 = patched(orig[0], "MAX"), patched(orig[1], "MIN")
    if compare(bank, m)[0]:
        raise SystemExit("the unswapped port is not bitwise")
    for site in sorted(seen):
        target[0] = site
        seen[site] = sorted(compare(bank, m)[0])
    for (line, what, _), hit in sorted(seen.items()):
        verdict = f"noticed by {hit}" if hit else "NOT OBSERVABLE"
        print(f"site {what} line {line}: {verdict}: {src[line - 1].strip()[:90]}")
    calls = [n.func for top in ast.parse("\n".join(src)).body if getattr(top, "name", "") not in ("_max", "_min")
             for n in ast.walk(top) if isinstance(n, ast.Call)]
    in_text = sum(getattr(f, "attr", getattr(f, "id", "")) in MAX_MIN for f in calls)
    n = sum(map(bool, seen.values()))
    print(f"RESULT sites {len(seen)} (MAX or MIN calls in the module: {in_text}), of which {n} observable")
    return in_text == len(SITES) and SITES == tuple((where, what, bool(hit)) for (_, what, where), hit in sorted(seen.items()))


def shipped(bank, wrap):
    """Per output array over all files: elements that differ and the largest difference relative to the element; the
    elements that are NaN on one side only are listed."""
    worst, total, same, nan_moved = {}, 0, 0, 0

    def where(name, i):
        label = bank[name][0].get("label")
        return f"{name}{i.tolist()}" + (f" ({label[i[0]]})" if label is not None and i.size else "")
    for name, k, a, b in pairs(bank, wrap=wrap):
        total, same = total + 1, same + (one_nan(a).tobytes() == one_nan(b).tobytes())
        for i in np.argwhere(np.isnan(a) != np.isnan(b)):
            nan_moved += 1
            print(f"{k} of {where(name, i)}: port {a[tuple(i)]}, ICON {b[tuple(i)]}")
        d = np.abs(a.astype(np.float64) - b)
        rel = np.nan_to_num(np.atleast_1d(d / np.where(b == 0.0, np.inf, np.abs(b))))
        w = worst.setdefault(f"{name.split('_')[0]}/{k}", [0, 0.0, 0, "-", 0.0])
        w[0] += int((d > 0.0).sum())
        if rel.max() > w[1]:
            w[1], w[3] = float(rel.max()), where(name, np.argwhere(rel == rel.max())[0][:a.ndim])
        at_zero = np.nan_to_num(np.where(b == 0.0, d, 0.0))
        w[2] += int((at_zero > 0.0).sum())
        w[4] = max(w[4], float(at_zero.max()))
    for k, (n, rel, zero, at, top) in worst.items():
        if n:
            print(f"{k}: {n} elements differ, largest relative difference {rel:.3e} at {at}; "
                  f"{zero} non-zero where ICON has 0, at most {top:.3e}")
    print(f"RESULT as shipped: {same} of {total} arrays BITWISE, largest relative difference "
          f"{max(w[1] for w in worst.values()):.3e}, {sum(w[2] for w in worst.values())} non-zero where ICON has 0, "
          f"{nan_moved} elements NaN on one side only")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    ap.add_argument("--shipped", action="store_true")
    one = ap.add_mutually_exclusive_group()              # the controls run the eager comparison
    for flag in ("--jit", "--mutants", "--sites"):
        one.add_argument(flag, action="store_true")
    a = ap.parse_args()
    if a.shipped and (a.mutants or a.sites):
        ap.error("--shipped measures the unchanged port")
    if not a.shipped:
        for m in (port, nup):
            m._exp, m._log = glibc_hook("exp", 1), glibc_hook("log", 1)
        port._pow = glibc_hook("pow", 2)
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"glibc {platform.libc_ver()[1]} node {platform.node()} jit={a.jit}")
    bank, wrap = files(a.fixdir), jax.jit if a.jit else (lambda f: f)
    if a.shipped:
        shipped(bank, wrap)
        return 0
    if a.sites:
        return 0 if run_sites(bank) else MISMATCH_EXIT
    if a.mutants:
        return 0 if run_mutants(bank) else MISMATCH_EXIT
    bad, n, nan_bytes = compare(bank, wrap=wrap)
    for name in bank:
        print(f"{name}: {'DIFF ' + str(bad[name]) if name in bad else 'BITWISE'}")
    ndiff = sum(map(len, bad.values()))
    print(f"NaNs equal in place but not in their bytes: {nan_bytes}")
    fx, ref = bank["diffusion_memory"]
    off = np.asarray(port_outputs("diffusion_memory", fx, wrap=wrap, memory=False)["aerosol"])
    memory = off.tobytes() != ref["aerosol"].tobytes()
    verdict = "differs from ICON, as recorded" if memory else "EQUAL"
    print(f"diffusion_memory with its own switches (all off): {verdict}")
    print(f"RESULT port-vs-oracle hard, jit={a.jit}: {n} arrays of {len(bank)} files, "
          f"{n - ndiff} BITWISE, {ndiff} differ")
    return 0 if memory and not bad else MISMATCH_EXIT


if __name__ == "__main__":
    raise SystemExit(main())

"""JAX port (atmosphere/physics/icon_nwp_diagnosis.py) vs the banked compiled-ICON outputs, bitwise.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \\
        python compare_port.py FIXTURE_DIR [--jit] [--mutants | --sites | --replaced | --shipped]

Default: the hard form with glibc ``exp`` / ``log`` / ``cos`` (host callbacks); one line per banked call, exit status 4 unless every
compared array has identical bytes.  The arrays, the time and the time step enter as arguments, so ``--jit`` traces all of them.
--jit       the same through ``jax.jit``
--mutants   controls: one place of the port's source is changed at a time (MUTANTS); exactly the listed calls must notice, else exit
            status 4 (a comparison that cannot fail proves nothing); the calls band_* are left out
--sites     swaps the two operands of one MIN / MAX of the port at a time and lists the calls that notice; a site nobody notices
            has its operand order from the disassembly alone
--replaced  how far three functions of the repository are from ICON on the same inputs (RULES.md, scope)
--shipped   the hard configuration with the module's own functions: JAX's exp / log / cos (run it without XLA_FLAGS); no pass or fail.
            Not the default configuration: its gust formula is smooth
Not compared: ``alhfl_bs`` (land surface, not ported), the tracer without an integral, and the four covers of the
``overlap1_*`` calls (dead code in ICON, not ported: see --replaced).
"""
import argparse
import importlib.util
import json
import os
import pathlib
import platform
import re
import subprocess
import types

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics import icon_nwp_diagnosis as nd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
_aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_aes)
glibc_hook, stats = _aes.glibc_hook, _aes.stats

HARD = nd.IconNwpDiagnosisConfig(**nd.ICON_NWP_DIAGNOSIS_HARD_LIMIT)
MISMATCH_EXIT = 4
N_CALLS = 52                                      # 7 of them are band_*: columns inside the smoothing bands of the default
COVERS = ("clct", "clch", "clcm", "clcl")
HOOKS = ("exp", "log", "cos")


# ---------------------------------------------------------------- the port on one banked call
def config(c, base=HARD):
    """The port's configuration from ICON's variables (meta.json)."""
    return base._replace(
        lcalib_clcov=bool(c["lcalib_clcov"]), max_calibfac_clcl=c["max_calibfac_clcl"], decorr_pole_m=c["decorr_pole"],
        decorr_equator_m=c["decorr_equator"], lflux_avg=bool(c["lflux_avg"]), tune_gustlim_fac=c["tune_gustlim_fac"],
        gust=base.gust._replace(tune_gust_factor=c["tune_gust_factor"], tune_gustsso_lim=c["tune_gustsso_lim"]),
        ff10m_interval_s=c["ff10m_interval"], gstke_interval_s=c["gstke_interval"], itype_hzerocl=c["itype_hzerocl"],
        itype_satpres=c["itype_satpres_coeffs"])


def _moist(nd, cfg, m, a):
    mass, out = nd.layer_mass(a["ddqz_z_full"], a["rho"], a["deepatmo_vol_mc"]), {}
    if m["config"]["lenabled_ccov"]:
        out["tot_cld_vi"] = nd.column_integral(mass, a["tot_cld"], m["kstart_moist"])
        factor = nd.overlap_height_factor(cfg, a["vct_a"], a["clc"].shape[1], m["nshift_total"])
        if m["entry"] != "moist_integrals_overlap1":
            out.update(nd.cloud_cover(cfg, a["clc"], a["z_mc"], a["lat"], factor, a["k400"], a["k800"], a["fr_land"], a["fr_lake"],
                                      kstart_moist=m["kstart_moist"])._asdict())
    if "iadv_slev" in m:
        out["tracer_vi"] = jnp.stack([nd.column_integral(mass, a["tracer"][:, :, i], k) for i, k in enumerate(m["iadv_slev"])], axis=1)
    return out


def _calcmod(nd, cfg, a):
    return {"cldepth": nd.cloud_depth(cfg, a["clc"], a["dpres_mc"]),
            "clct_mod": nd.modified_cloud_cover(cfg, a["clc"], a["pres"], a["pres_ifc"][:, -1])}


def _output(nd, cfg, m, a):
    out, c, k = _moist(nd, cfg, m, a), m["config"], m["kstart_moist"]
    if c["lenabled_conv"]:
        out.update(nd.convective_heights(a["z_ifc"], a["pres_ifc"], a["locum"], a["mbas_con"], a["mtop_con"])._asdict())
        out["htop_dc"] = nd.dry_convection_top(cfg, a["temp"], a["tempv"], a["pres"], a["tracer"][:, :, 0], a["z_mc"], a["z_ifc"],
                                               out["hbas_con"], ih_clch=m["ih_clch"], ih_clcm=m["ih_clcm"])
    out["hzerocl"] = nd.freezing_level(cfg, a["temp"], a["z_mc"], a["z_ifc"], kstart_moist=k)
    out["drag_u_grid"], out["drag_v_grid"] = nd.surface_drag(a["pres_ifc"][:, -1], a["grad_topo"])
    if c["out_hpbl"]:
        out["hpbl"] = nd.boundary_layer_height(cfg, a["theta_v"], a["u"], a["v"], a["z_mc"], a["topography_c"], kstart_moist=k)
    return {**out, **_calcmod(nd, cfg, a)}


def _gusts(nd, cfg, m, a):
    n = a["u_10m"].shape
    state = nd.IconGustState(*(a.get(k, jnp.full(n, jnp.nan)) for k in nd.IconGustState._fields))
    return nd.filtered_gusts(
        cfg, state, a["u_10m"], a["v_10m"], a["tcm"], a["u"], a["v"], a["mask_mtnpoints_g"], a["lc_frac_t"][:, 0], a["gust_lim"],
        a["ktop_envel"] if m["config"]["inwp_sso"] else None, dt=a["dt"], p_sim_time=a["p_sim_time"],
        prev_reset=m["config"]["prev_v10mavg_reset"], start=m["p_sim_time"] <= 1.0e-6)._asdict()


def _tke(nd, cfg, m, a):
    state = nd.IconTkeState(*(a[k] for k in nd.IconTkeState._fields))
    return nd.grid_scale_tke(cfg, state, a["u"], a["v"], a["w"], a["tke"], a["edr"], dt=a["dt"], p_sim_time=a["p_sim_time"],
                             prev_reset=m["config"]["prev_gstkeavg_reset"], start=m["p_sim_time"] <= 1.0e-6)._asdict()


def _statistics(nd, cfg, m, a):
    """With ICON's sub-calls in ICON's order; the statistics read what those wrote."""
    c, out = m["config"], {}
    if c["itune_gust_diag"] == 4:
        out.update(_gusts(nd, cfg, m, a))
    if c["ldiagnose_tke"]:
        out.update(_tke(nd, cfg, m, a))
    if c["is_les_phy"]:
        out.update(_moist(nd, cfg, m, a))
    setup = nd.IconStatisticsSetup(
        start=m["p_sim_time"] <= 1.0e-6, turb=bool(m["turb"]), rad=bool(m["rad"]), convection=c["inwp_convection"] > 0,
        extra_avg=bool(c["lcalc_extra_avg"]), slope_rad=c["islope_rad"] > 0,
        **{k: bool(c[f"out_{k}"]) for k in ("tot_pr_max", "kef_hail_max_s", "ke_hail_s", "freez_rain_prec")})
    return {**out, **nd.nwp_statistics(cfg, {**a, **out}, dt=a["dt"], p_sim_time=a["p_sim_time"], setup=setup)}


RUN = {"moist_integrals": _moist, "moist_integrals_overlap1": _moist, "calcmod": lambda nd, cfg, m, a: _calcmod(nd, cfg, a),
       "diag_for_output": _output, "filtered_gusts": _gusts, "gs_tke": _tke, "statistics": _statistics}


def port_outputs(m, arrays, wrap=lambda f: f, module=nd, base=HARD):
    """``{ICON component: array}`` of everything the port writes for the banked call ``m`` (meta.json) on ``arrays``."""
    a = {k: jnp.asarray(v) for k, v in {**arrays, "dt": m["dt"], "p_sim_time": m["p_sim_time"]}.items()}
    return wrap(lambda a: RUN[m["entry"]](module, config(m["config"], base), m, a))(a)


# ---------------------------------------------------------------- bank and comparison
def load(fixdir):
    """``{call: (meta, inputs, outputs)}``; the outputs without what is not ported."""
    fixdir = pathlib.Path(fixdir)
    meta, bank = json.loads((fixdir / "meta.json").read_text()), {}
    for name, m in meta.items():
        if name in ("constants", "icon"):
            continue
        z = np.load(fixdir / f"{name}.npz")
        ref = {k[4:]: z[k] for k in z.files if k.startswith("out_") and k != "out_alhfl_bs"}
        if "tracer_vi" in ref:
            ref["tracer_vi"] = ref["tracer_vi"][:, :len(m["iadv_slev"])]
        if m["entry"] == "moist_integrals_overlap1":
            ref = {k: v for k, v in ref.items() if k not in COVERS}
        bank[name] = (m, {k[3:]: z[k] for k in z.files if k.startswith("in_")}, ref)
    if len(bank) != N_CALLS:
        raise SystemExit(f"{len(bank)} banked calls in {fixdir}, expected {N_CALLS}")
    return bank


def pairs(bank, wrap=lambda f: f, module=nd):
    """``(call, component, port, oracle)`` for every array; both sides must have the same names, shapes and types."""
    for name, (m, arrays, ref) in bank.items():
        res = port_outputs(m, arrays, wrap, module)
        if set(res) != set(ref):
            raise SystemExit(f"{name}: written by one side only: {sorted(set(res) ^ set(ref))}")
        for k, v in res.items():
            a, b = np.asarray(v), np.ascontiguousarray(ref[k])
            if a.shape != b.shape or a.dtype != b.dtype or a.size == 0:
                raise SystemExit(f"{name}/{k}: port {a.dtype}{a.shape}, oracle {b.dtype}{b.shape}")
            yield name, k, a, b


def compare(bank, wrap=lambda f: f, module=nd):
    """``{call: {component: stats}}`` of the arrays that are not bitwise, and the number compared."""
    bad, n = {}, 0
    for name, k, a, b in pairs(bank, wrap, module):
        n += 1
        if a.tobytes() != b.tobytes():
            bad.setdefault(name, {})[k] = stats(a, b)
    return bad, n


# ---------------------------------------------------------------- controls
SOURCE = pathlib.Path(nd.__file__).read_text()


def variant(source):
    """The port compiled from a changed source text, with the same hooks."""
    mod = types.ModuleType("icon_nwp_diagnosis_variant")
    exec(compile(source, "icon_nwp_diagnosis_variant", "exec"), mod.__dict__)
    for h in HOOKS:
        setattr(mod, f"_{h}", getattr(nd, f"_{h}"))
    return mod


def _up(x):
    return f"math.nextafter({x}, math.inf)"


# calls that share a reason to notice
_EDGES = " output_edges_hzerocl1 output_edges_hzerocl2 output_edges_hzerocl3 output_edges_satpres2"
_OUTPUT = _EDGES + " output_hzerocl1 output_hzerocl2 output_hzerocl3 output_noconv chain_2_output"
_CHAIN = " chain_1_statistics chain_2_output"
_DEEP = "moist_latdep moist_nocalib moist_nocloud moist_nest" + _CHAIN          # volume factor of the deep atmosphere not 1
_DIRECT = "stat_avg stat_acc stat_avg_all stat_acc_all stat_avg_rad_only stat_acc_rad_only stat_first_step chain_1_statistics"
MUTANTS = {     # what: (text in the port, its replacement, the calls that must notice)
    "average as old + w (new - old)": (
        "(1.0 - weight) * old + weight * new", "old + weight * (new - old)",
        "gusts_3_t480 gstke_2_t120 gstke_3_t180 stat_avg stat_avg_all stat_avg_turb_only stat_avg_rad_only stat_first_step chain_1_statistics"),
    "accumulation, time step one ulp up": (
        "f[avg] + x * dt", "f[avg] + x * (dt * (1.0 + 2.0**-52))", "stat_acc stat_acc_all stat_acc_turb_only stat_acc_rad_only"),
    "freezing rain limit one ulp up": (
        "_T_FREEZING_RAIN = _TMELT - 0.5", f"_T_FREEZING_RAIN = {_up('_TMELT - 0.5')}", "stat_avg_all stat_acc_all chain_1_statistics"),
    "direct shortwave, MAX operands swapped": (
        "fmax_gf10(x, 0.0), x, jnp.abs(out[net])", "fmax_gf10(0.0, x), x, jnp.abs(out[net])", _DIRECT),
    "interval complete only after its end": (">= interval", "> interval", "gusts_3_t480"),
    "mountain mask limit one ulp up": (
        "_MASK_MIN, _MASK_RANGE = 0.25,", f"_MASK_MIN, _MASK_RANGE = {_up(0.25)},",
        "gusts_1_t120 gusts_3_t480 gusts_4_t600 gusts_edges_nolimit gusts_edges_limit gusts_edges_nosso chain_1_statistics"),
    "gust limit regrouped": ("ff + fac * (gust_lim - ff)", "(1.0 - fac) * ff + fac * gust_lim", "gusts_3_t480 gusts_edges_limit"),
    "variance from the old mean": (
        "departure * (wind - mean)", "departure * departure", "gstke_1_t60 gstke_2_t120 gstke_3_t180 gstke_4_t240 chain_1_statistics"),
    "layer mass grouped from the right": ("ddqz_z_full * rho * deepatmo_vol_mc", "ddqz_z_full * (rho * deepatmo_vol_mc)", _DEEP),
    "sums from the ground up": (
        "0.0 + seqsum(x, 1)", "0.0 + seqsum(x[:, ::-1], 1)", _DEEP + _OUTPUT + " moist_base overlap1_base calcmod_base calcmod_edges"),
    "decorrelation slope one ulp up": ("_DECORR_REF = 800.0, 0.4,", f"_DECORR_REF = 800.0, {_up(0.4)},", "moist_edges"),
    "eps_clc one ulp up": ("_EPS_CLC = 1.0e-7", f"_EPS_CLC = {_up(1.0e-7)}", "moist_edges moist_edges_lowtop"),
    "high cloud one level deeper": (
        "level <= k400 - 1", "level <= k400", "moist_base moist_latdep moist_nocalib moist_edges moist_edges_lowtop moist_nest" + _CHAIN),
    "calibration over sea one ulp up": (
        "_CALIBFAC_MID_LAND = 1.5,", f"_CALIBFAC_MID_LAND = {_up(1.5)},", "moist_base moist_latdep moist_edges moist_edges_lowtop moist_nest"),
    "convection exactly 100 m deep dropped": ("h_top - h_bas < _MIN_DEPTH", "h_top - h_bas <= _MIN_DEPTH", _EDGES),
    "parcel rises at zero buoyancy": ("tgt(buoyancy > 0.0,", "tgt(buoyancy >= 0.0,", _EDGES),
    "0 C reached only above 0 C": ("subzero = t < _TMELT", "subzero = t <= _TMELT", _EDGES),
    "surface drag one ulp up": ("return pres_sfc * grad_topo", "return pres_sfc * grad_topo * (1.0 + 2.0**-52)", _OUTPUT),
    "critical Richardson number one ulp up": ("_RI_CRIT = 0.28", f"_RI_CRIT = {_up(0.28)}", _EDGES),
    "cloud depth times 1 / 700 hPa": (
        "_sum_down(clc * dpres_mc) / _P_DEPTH", "_sum_down(clc * dpres_mc) * (1.0 / _P_DEPTH)", _OUTPUT + " calcmod_base calcmod_edges"),
    "cover of exactly 0.5 not significant": ("clc >= _CLC_SIGNIFICANT", "clc > _CLC_SIGNIFICANT", "calcmod_edges"),
}


def run_mutants(bank):
    caught, bank = 0, {k: v for k, v in bank.items() if not k.startswith("band_")}
    for what, (old, new, expect) in MUTANTS.items():
        if SOURCE.count(old) != 1:
            raise SystemExit(f"mutant '{what}': text occurs {SOURCE.count(old)} times")
        bad, _ = compare(bank, module=variant(SOURCE.replace(old, new)))
        ok = set(bad) == set(expect.split())
        caught += ok
        print(f"mutant '{what}': {'caught' if ok else 'NOT AS EXPECTED'} by {sorted(bad)}", flush=True)
    print(f"RESULT mutants {caught} of {len(MUTANTS)} caught in exactly the expected calls")
    return caught == len(MUTANTS) and caught > 0


def run_sites(bank):
    names = "fmax_gf10 fmin_gf10 _max _min _larger".split()
    swap = "".join(f"\n_swapped_{f} = lambda {a}a, b: {f}({a}b, a)" for f in names for a in ["" if f[0] == "f" else "sw, "])
    body = SOURCE.index("def time_average")                                 # not the helpers themselves
    sites = [x for x in re.finditer(rf"(?<!\w)({'|'.join(names)})\(", SOURCE) if x.start() > body]
    seen = 0
    for x in sites:
        line = SOURCE.count("\n", 0, x.start()) + 1
        hit = compare(bank, module=variant(f"{SOURCE[:x.start()]}_swapped_{SOURCE[x.start():]}{swap}\n"))[0]
        seen += bool(hit)
        print(f"site {x.group(1)} line {line}: {f'noticed by {sorted(hit)}' if hit else 'NOT OBSERVABLE'}: "
              f"{SOURCE.splitlines()[line - 1].strip()[:100]}", flush=True)
    print(f"RESULT sites {len(sites)}, of which {seen} observable on the bank")


# ---------------------------------------------------------------- measurements
def replaced(fixdir, bank):
    """Repository functions against ICON on the same inputs: {what: largest difference}."""
    from legoesm import constants
    from legoesm.atmosphere.physics.radiation.ecrad_ifs.mcica_generator import cum_cloud_cover_exp_ran
    from legoesm.diagnostics.cloud_overlap import maximum_random_overlap
    from legoesm.diagnostics.column_integrals import column_mass_integral
    out = {}
    for name in ("overlap1_base", "overlap1_edges"):                       # dead arm of ICON, one repo call per class of levels
        m, a, _ = bank[name]
        z, k, h, mid = np.load(pathlib.Path(fixdir) / f"{name}.npz"), m["kstart_moist"] - 1, m["ih_clch"], m["ih_clcm"]
        for cover, levels in zip(COVERS, (slice(k, None), slice(k, h), slice(h, mid), slice(mid, None))):
            d = np.abs(np.asarray(maximum_random_overlap(jnp.asarray(a["clc"][:, levels]))) - z[f"out_{cover}"])
            out[f"maximum_random_overlap {name} {cover} [1]"] = float(d.max())
    m, a, ref = bank["moist_nocalib"]                                      # height factor 1, one decorrelation length, no calibration
    k, c = m["kstart_moist"] - 1, jnp.asarray(a["clc"])
    alpha = nd._overlap_parameter(nd._switches(HARD), c[:, k:-1], c[:, k + 1:], jnp.asarray(a["z_mc"][:, k:-1] - a["z_mc"][:, k + 1:]), m["config"]["decorr_pole"])
    cum, _ = jax.vmap(lambda f, p: cum_cloud_cover_exp_ran(f, p, np.inf))(c[:, k:], alpha)
    out["cum_cloud_cover_exp_ran moist_nocalib clct [1]"] = float(np.abs(np.asarray(cum[:, -1]) - ref["clct"]).max())
    m, a, ref = bank["moist_base"]
    mass = nd.layer_mass(*(jnp.asarray(a[k]) for k in ("ddqz_z_full", "rho", "deepatmo_vol_mc")))
    x = np.asarray(column_mass_integral(jnp.asarray(a["tracer"][:, :, 0]), None, None, dp=mass * constants.g))
    out["column_mass_integral moist_base vapour, relative"] = float(np.abs(x / ref["tracer_vi"][:, 0] - 1.0).max())
    return out


def shipped(bank, wrap):
    """Per component over all calls: elements that differ, the largest difference relative to the array's largest value (``inf``
    where that is not a finite number: one side not finite, or ICON's array all 0 or NaN)."""
    worst, total, same, zeros = {}, 0, 0, 0
    for name, k, a, b in pairs(bank, wrap):
        total, same = total + 1, same + (a.tobytes() == b.tobytes())
        ne = (a != b) & ~(np.isnan(a) & np.isnan(b))
        zeros += int(((a == b) & (np.signbit(a) != np.signbit(b))).sum())
        if ne.any():
            with np.errstate(all="ignore"):
                d = np.abs(a - b)[ne] / np.nanmax(np.abs(b))
            d = np.where(np.isfinite(d), d, np.inf).max()
            w = worst.setdefault(k, [0, 0.0, ""])
            w[0] += int(ne.sum())
            if d > w[1]:
                w[1:] = float(d), name
    for k, (n, rel, name) in sorted(worst.items(), key=lambda x: -x[1][1]):
        print(f"{k}: {n} elements differ, largest difference {rel:.3e} of the array's largest value ({name})")
    print(f"RESULT as shipped: {same} of {total} arrays BITWISE, largest difference {max([w[1] for w in worst.values()], default=0.0):.3e} "
          f"of the array's largest value; {zeros} zeros of the other sign")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    for flag in ("jit", "mutants", "sites", "replaced", "shipped"):
        ap.add_argument(f"--{flag}", action="store_true")
    o = ap.parse_args()
    if not o.shipped:
        for h in HOOKS:
            setattr(nd, f"_{h}", glibc_hook(h, 1))
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} glibc {platform.libc_ver()[1]} "
          f"node {platform.node()} jit={o.jit}")
    bank, wrap = load(o.fixdir), jax.jit if o.jit else (lambda f: f)
    if o.shipped:
        return shipped(bank, wrap)
    if o.replaced:
        for what, d in replaced(o.fixdir, bank).items():
            print(f"replaced: {what}: {d:.9e}")
        return 0
    if o.sites:
        return run_sites(bank)
    if o.mutants:
        return 0 if run_mutants(bank) else MISMATCH_EXIT
    bad, n = compare(bank, wrap)
    for name in bank:
        print(f"{name}: {'DIFF ' + str(bad[name]) if name in bad else 'BITWISE'}")
    differ = sum(map(len, bad.values()))
    print(f"RESULT port-vs-oracle hard, jit={o.jit}: {n} arrays of {len(bank)} calls, {n - differ} BITWISE, {differ} differ")
    return MISMATCH_EXIT if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

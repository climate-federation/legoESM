"""Compare every rem-a output to the banked ICON 7de853356c fixture bits."""
import argparse
import json
import sys
from functools import cache, partial
from itertools import islice
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import compare_port as base
from legoesm.atmosphere.physics.microphysics import _icon_2mom_lwf as lwf_kernel
from legoesm.atmosphere.physics.microphysics import _icon_2mom_setup_ext as setup
from legoesm.atmosphere.physics.microphysics import _icon_2mom_sedi_explicit as sedi
from legoesm.atmosphere.physics.microphysics import _icon_2mom_nuc_alt as nuc
from legoesm.atmosphere.physics.microphysics import _icon_2mom_warm_alt as warm
from legoesm.atmosphere.physics.microphysics.config import SeifertBehengConfig
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches
from legoesm.core.conservation import bound_particle_liquid

m = base.m
WARM_OUT = ("qc", "qnc", "qr", "qnr")
CCN_OUT = ("qv", "qc", "qnc")
ICE_OUT = ("qv", "qi", "qni", "ninact", "nuc_na")
ONISHI_OUT = ("coeffs", "diss", "au", "ac")
HARD = m.ICON_2MOM_HARD_LIMIT
WHOLE_CASES = ("as", "as_turb", "kb", "kb_turb", "kk", "kk_turb", "sb_turb", "warm_off",
               *(f"explicit_{phase}_dt{dt}" for phase in ("warm", "ice") for dt in (30, 60)),
               "explicit_ice_lhn",
               "rain_mu_solver0", "rain_mu_solver1",
               *(f"{kind}_{i}" for kind in ("ccn", "ice") for i in range(1, 6)))
PROCESS_CASES = ("onishi", *(f"proc_{name}" for name in (
    "accretionAS", "accretionAS_turb", "accretionKB", "accretionKK", "accretionSB_turb",
    "autoconversionAS", "autoconversionAS_turb", "autoconversionKB", "autoconversionKK",
    "autoconversionSB_turb", "ccn_activation_hdcp2", "rain_selfcollectionSB_turb",
    *(f"ccn_activation_sk_{i}" for i in (6, 8, 9)),
    "rain_evaporation_mu", "sedi_vel_rain_mu_cloud", "sedi_vel_rain_mu_no_cloud_arg",
    *(f"ice_nucleation_het_hdcp2_{i}" for i in range(1, 6)),
)))
SEDI_CASES = ("rain", "ice", "snow", "graupel", "hail", "core", "box_core",
              "rain_substep", "graupel_substep", "hail_substep", "rain_mu")
LWF_CASES = {"lwf_prepare_melting", "lwf_core", "lwf_box_core", "lwf_velocity_bounds",
             *(f"lwf_{op}_{sp}" for sp in ("graupel", "hail")
               for op in ("velocity", "melting", "sphere", "sphere_substep")),
             *(f"whole_lwf_{solver}{lhn}" for solver in ("explicit", "implicit") for lhn in ("", "_lhn"))}
NEW_MODULES = ("_icon_2mom_warm_alt.py", "_icon_2mom_nuc_alt.py", "_icon_2mom_sedi_explicit.py")


@cache
def _position(code, byte_offset):
    _, end_line, _, end_col = next(islice(code.co_positions(), byte_offset // 2, None))
    return end_line - code.co_firstlineno, end_col


class _SiteWidths(dict):
    """Instrument widths at their actual source site in the new routines.

    Hardening one site leaves every other default switch and the inactive
    operand safeguards active. Inherited SB switches use the existing S6 tests.
    """

    def __init__(self, original, seen, harden, lwf_only):
        super().__init__(original)
        self.seen = seen
        self.harden = harden
        self.lwf_only = lwf_only

    def __getitem__(self, field):
        value = super().__getitem__(field)
        frame = sys._getframe(1)
        primitive = frame.f_code.co_name
        while frame.f_code.co_filename.endswith("/icon_switches.py"):
            frame = frame.f_back
        if self.lwf_only:
            if not frame.f_code.co_filename.endswith("/_icon_2mom_lwf.py") or primitive == "clip_q":
                return value
        elif not (frame.f_code.co_filename.endswith(NEW_MODULES) or
                frame.f_code.co_name in ("_sedi_vel_rain", "_sedi_vel_sphere", "_rain_sedi_shape") or
                (frame.f_code.co_name == "_meanmass" and frame.f_back.f_code.co_name.startswith("_sedi_vel_"))):
            return value
        line, end_col = _position(frame.f_code, frame.f_lasti)
        site = f"{frame.f_code.co_name}+{line}:{end_col}/{primitive}/{field}"
        if frame.f_code.co_name in ("_temperature_floor", "_mean_mass", "_number_positive", "_meanmass",
                                    "_conversion"):
            caller = frame.f_back
            line, end_col = _position(caller.f_code, caller.f_lasti)
            site += f"@{caller.f_code.co_name}+{line}:{end_col}"
        self.seen.add(site)
        return 0.0 if site == self.harden else value


def site_switches(seen, harden=None, *, lwf_only=False):
    def make(widths):
        sw = Switches(widths)
        sw.w = _SiteWidths(sw.w, seen, harden, lwf_only)
        return sw

    return make


def install_libm():
    for name, nargs in (("exp", 1), ("log", 1), ("pow", 2), ("tanh", 1), ("atan", 1)):
        hook = base.glibc_hook(name, nargs)
        for module in (m, nuc, warm):
            if hasattr(module, "_" + name):
                setattr(module, "_" + name, hook)
    setup._log10 = base.glibc_hook("log10", 1)


def process(c, a, dt, turb_len, *, pid, nuc_typ=1, turbulent=False, widths=None, switches=Switches, mu_dm=False):
    sw = switches(m.icon_2mom_widths() if widths is None else widths)
    if pid in range(1, 9):
        qc, nc, qr, nr = (a[k] for k in WARM_OUT)
        tke = (a["tke"][:, :-1], a["tke"][:, 1:]) if turbulent else None
        if pid in (1, 3, 5):
            vals = warm.autoconversion(c, dt, a["rhocld"], qc, nc, qr, nr, sw, (4 if pid == 5 else (pid + 1) // 2), tke, turb_len)
        elif pid in (2, 4, 6):
            typ = 4 if pid == 6 else pid // 2
            vals = (*warm.accretion(c, dt, qc, nc, qr, nr, sw, typ, tke, turb_len), nr)
        elif pid == 7:
            vals = m._autoconversion_sb(c, dt, a["rhocld"], qc, nc, qr, nr, sw, tke_pair=tke, turb_len=turb_len)
        else:
            vals = (*m._accretion_sb(c, dt, qc, nc, qr, sw, nr=nr, tke_pair=tke, turb_len=turb_len), nr)
        return dict(zip(WARM_OUT, vals))
    if pid == 9:
        vals = nuc.ccn_activation_hdcp2(c, a["pres"], a["w"][:, :-1], a["qv"], a["qc"], a["qnc"], sw)
        return dict(zip(CCN_OUT, vals))
    if pid == 10:
        vals = nuc.ice_nucleation_het_hdcp2(c, a["tk"], a["qv"], a["qc"], a["qi"], a["qni"],
                                         a["ninact"], sw, nuc_typ)
        return dict(zip(ICE_OUT, vals))
    if pid == 11:
        tke = (a["tke"][:, :-1], a["tke"][:, 1:])
        nr = m._rain_selfcollection_sb(c, dt, a["rhocorr"], a["qr"], a["qnr"], sw,
                                      tke_pair=tke, turb_len=turb_len)
        return dict(qr=a["qr"], qnr=nr)
    if pid == 12:
        vals = m._rain_evaporation(c, dt, *(a[k] for k in ("rhocorr", "tk", "pres", "qv", "qc", "qr", "qnr")),
                                   sw, luse_mu_Dm_rain=mu_dm)
        return dict(zip(("qv", "qr", "qnr"), vals))
    if pid == 13:
        vn, vq = m._sedi_vel_rain(c, a["qr"], a["qnr"], a["rhocorr"], sw,
                                 luse_mu_Dm_rain=mu_dm, qc=a.get("qc"))
        return dict(vn=vn, vq=vq)
    if pid != 0:
        raise ValueError(f"unknown process {pid}")
    coeffs = warm.init_onishi(a["nu"])
    return dict(coeffs=jnp.stack(coeffs, axis=-1),
                diss=warm.eddy_dissipation_rate(a["tke"], turb_len, sw),
                au=warm.kturb_onishi_au(c, a["tke"], a["dc"], turb_len, coeffs, sw),
                ac=warm.kturb_onishi_ac(c, a["tke"], a["xr"], turb_len, sw))


def sedimentation(c, a, dt, turb_len, *, sedi_id, ntsedi, widths=None, switches=Switches, mu_dm=False):
    sw = switches(m.icon_2mom_widths() if widths is None else widths)
    q, n, adz = (a[k] for k in ("q", "n", "adz"))
    if sedi_id == 1:
        qc = a["qc"] if mu_dm else None
        values = sedi.sedi_icon_rain(q, n, adz, dt, sw, lambda q, n: m._sedi_vel_rain(
            c, q, n, a["rhocorr"], sw, explicit=True, luse_mu_Dm_rain=mu_dm, qc=qc), substeps=ntsedi)
    elif sedi_id in (2, 3, 4, 5):
        sp = ("ice", "snow", "graupel", "hail")[sedi_id - 2]
        values = sedi.sedi_icon_sphere(q, n, adz, dt, sw,
                                      lambda q, n: m._sedi_vel_sphere(c, sp, q, n, a["rhocorr"], sw),
                                      c[f"{sp}_x_min"], c[f"{sp}_x_max"], substeps=ntsedi)
    else:
        core = sedi.sedi_icon_core if sedi_id == 6 else sedi.sedi_icon_box_core
        values = core(q, n, a["vn"], a["vq"], adz, dt, sw)
        amount = values[2] * dt
        if not sw.diff:
            # The oracle probe accumulates into an initially positive zero.
            amount = jnp.where(amount == 0.0, 0.0, amount)
        values = (*values, amount)
    return dict(zip(("q", "n", "prec", "prec3d", "cmax", "amount"), values))


def whole(c, a, dt, turb_len, *, options, lhn=False, mu_dm=False, lwf=False, raw_icon=False, widths=HARD):
    auto, ccn, ice, turbulent, solver = options
    a = dict(a)
    tke = a.pop("tke")
    out = m.icon_2mom(a, c, dt, ldass_lhn=lhn, widths=widths, auto_typ=auto, nuc_c_typ=ccn,
                      nuc_typ=ice, i2mom_solver=solver, lturb_enhc=bool(turbulent), tke=tke, turb_len=turb_len,
                      luse_mu_Dm_rain=mu_dm, lprogmelt=lwf, lwf_raw_icon=raw_icon)
    return {k: out[k] for k in tuple(base.OUT_MCRPH) + (lwf_kernel.LIQUID_KEYS if lwf else ())}


def ccn_sk(c, a, dt, turb_len, *, ccn_sk_type, widths=None, switches=Switches):
    c, sk_ij = m._sk_ccn_setup(c, ccn_sk_type)
    sw = switches(m.icon_2mom_widths() if widths is None else widths)
    ncol, nlev = a["rho"].shape
    kp1 = jnp.minimum(jnp.arange(nlev) + 1, nlev - 1)
    lev = dict(
        rho=a["rho"], rho_kp1=a["rho"][:, kp1], qc_kp1=a["qc"][:, kp1],
        w_lo=a["w"][:, 1:], zh_hi=a["hhl"][:, :-1], zh_lo=a["hhl"][:, 1:],
        is_bottom=jnp.broadcast_to(jnp.arange(nlev) == nlev - 1, (ncol, nlev)),
    )
    keys = ("qv", "qc", "qnc")
    values = m._ccn_activation(
        c, jax.tree.map(jnp.ravel, lev), *(a[k].ravel() for k in keys), sw, sk_ij=sk_ij)
    return {k: v.reshape(ncol, nlev) for k, v in zip(keys, values)}


def lwf_process(c, a, dt, turb_len, *, lwf_kind, lwf_species="graupel", substeps=1,
                raw_icon=False, widths=None, switches=Switches, speed_bounds=None):
    sw = switches(m.icon_2mom_widths() if widths is None else widths)
    c = lwf_kernel.use_lwf_hail(c)
    sp = lwf_species
    if speed_bounds is not None:
        c = c | {f"{sp}_vsedi_min": speed_bounds[0], f"{sp}_vsedi_max": speed_bounds[1]}
    if lwf_kind == "prepare_melting":
        return {"gta": lwf_kernel.prepare_melting_lwf(c, *(a[k] for k in ("tk", "pres", "rho", "qv")), sw)}
    if lwf_kind == "melting":
        keys = ("q", "n", "ql", "qr", "nr")
        result = lwf_kernel.particle_melting_lwf(c, sp, dt, *(a[k] for k in keys), a["gta"], sw, raw_icon=raw_icon)
        return dict(zip(keys, result))
    q, n, ql = (a[k] for k in ("q", "n", "ql"))
    if lwf_kind == "velocity":
        return dict(zip(("vn", "vq", "vl"), lwf_kernel.sedi_vel_lwf(c, sp, q, n, ql, a["rhocorr"], sw)))
    if lwf_kind == "sphere":
        values = lwf_kernel.sedi_icon_sphere_lwf(
            c, sp, q, n, ql, a["rhocorr"], a["adz"], dt, sw, raw_icon=raw_icon, substeps=substeps)
    else:
        core = {"core": lwf_kernel.sedi_icon_core_lwf, "box_core": lwf_kernel.sedi_icon_box_core_lwf}[lwf_kind]
        values = core(q, n, ql, *(a[k] for k in ("vn", "vq", "vl", "adz")), dt, sw, raw_icon=raw_icon)
        amount = values[3] * dt
        if not sw.diff:
            amount = jnp.where(amount == 0.0, 0.0, amount)
        values = (*values, amount)
    return dict(zip(("q", "n", "ql", "prec", "prec3d", "cmax", "amount"), values))


def read(path):
    with np.load(path) as f:
        a = {k[3:]: f[k] for k in f.files if k.startswith("in_")}
        ref = {k[4:]: f[k] for k in f.files if k.startswith("out_")}
        if "options" in f.files:
            opts = dict(options=tuple(int(x) for x in f["options"]), lhn=bool(f.get("lhn", False)))
            if bool(f.get("lwf", False)):
                opts["lwf"] = True
        elif "ccn_sk_type" in f.files:
            opts = dict(ccn_sk_type=int(f["ccn_sk_type"]))
        elif "lwf_kind" in f.files:
            opts = dict(lwf_kind=str(f["lwf_kind"]), lwf_species=str(f.get("lwf_species", "graupel")),
                        substeps=int(f.get("substeps", 1)))
            if "speed_bounds" in f.files:
                opts["speed_bounds"] = tuple(f["speed_bounds"])
        elif "sedi_id" in f.files:
            opts = dict(sedi_id=int(f["sedi_id"]), ntsedi=int(f["ntsedi"]))
        elif "pid" in f.files:
            opts = dict(pid=int(f["pid"]), nuc_typ=int(f["nuc_typ"]), turbulent=bool(f["turbulent"]))
        else:
            opts = dict(pid=0)
        if "mu_dm" in f.files:
            opts["mu_dm"] = bool(f["mu_dm"])
        return a, ref, f["dt"], f["turb_len"], opts


def routine(opts):
    if "ccn_sk_type" in opts:
        return ccn_sk
    if "lwf_kind" in opts:
        return lwf_process
    return sedimentation if "sedi_id" in opts else process


def compare(path, c):
    a, ref, dt, length, opts = read(path)
    if "lwf_kind" in opts or opts.get("lwf", False):
        opts["raw_icon"] = True
    fn = partial(whole if "options" in opts else routine(opts), widths=HARD, **opts)
    out = jax.jit(fn)(c, a, dt, length)
    if set(out) != set(ref):
        raise ValueError(f"{path.stem}: outputs {sorted(out)} != expected {sorted(ref)}")
    details = {}
    for k in ref:
        x = np.asarray(out[k])
        if x.shape != ref[k].shape or x.dtype != np.float64 or ref[k].dtype != np.float64:
            raise ValueError(f"{path.stem}/{k}: invalid shape or dtype")
        if not np.isfinite(x).all() or not np.isfinite(ref[k]).all():
            raise FloatingPointError(f"{path.stem}/{k}: non-finite values")
        if not np.array_equal(x.view(np.uint64), ref[k].view(np.uint64)):
            details[k] = base.stats(x, ref[k])
    n = sum(s["n_not_bitwise"] for s in details.values())
    print(f"RESULT {path.stem}: {str(n) + ' cells differ ' + str(details) if n else 'BITWISE'}", flush=True)
    return n


def column_gaps(path, c):
    """Per-column relative gaps for each field alone and for the actual defaults."""
    a, _, dt, length, opts = read(path)
    process = routine(opts)
    widths = m.icon_2mom_widths()
    hard = jax.jit(partial(process, widths=HARD, **opts))(c, a, dt, length)
    runs = {field: dict(HARD, **{field: value}) for field, value in widths.items()}
    runs["all_default"] = None
    def gaps(soft, baseline, normalize):
        delta = []
        for k, reference in baseline.items():
            x, y = np.asarray(soft[k]), np.asarray(reference)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise FloatingPointError(f"{path.stem}/{k}: non-finite values")
            rel = np.abs(x - y) / max(float(np.abs(normalize[k]).max()), 1e-300)
            delta.append(rel.reshape(x.shape[0], -1).max(axis=1))
        return np.maximum.reduce(delta).tolist()

    result = {}
    for field, setup in runs.items():
        soft = jax.jit(partial(process, widths=setup, **opts))(c, a, dt, length)
        result[field] = gaps(soft, hard, hard)

    seen = set()
    soft = jax.jit(partial(process, switches=site_switches(seen), **opts))(c, a, dt, length)
    result["sites"] = {}
    for site in sorted(seen):
        alternate = jax.jit(partial(process, switches=site_switches(set(), site), **opts))(c, a, dt, length)
        result["sites"][site] = gaps(soft, alternate, hard)
    return result


def lwf_column_budget(a, out, dt, opts):
    """Return per-column water residual and initial total, in kg/m²."""
    kind = opts.get("lwf_kind")
    if kind in ("velocity", "prepare_melting"):
        # These kernels return diagnostics only and leave the state unchanged.
        return np.zeros(len(a["q"])), np.ones(len(a["q"]))
    if kind == "melting":
        keys, weight, precip = ("q", "qr"), a["dz"], 0.0
    elif kind:
        keys, weight, precip = ("q",), 1.0 / a["adz"], out["amount"]
    else:
        keys = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")
        weight = a["rho"] * a["dz"]
        precip = dt * sum(np.asarray(out[f"prec_{sp}"]) for sp in ("r", "i", "s", "g", "h"))
    change = sum(np.asarray(out[k]) - a[k] for k in keys)
    return np.sum(change * weight, axis=1) + precip, np.sum(sum(a[k] for k in keys) * weight, axis=1)


def lwf_gap(out, ref, scale):
    """Largest fixture-scaled absolute difference per column."""
    fields = []
    for k, y in ref.items():
        x, y = np.asarray(out[k]), np.asarray(y)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise FloatingPointError(f"LWF field {k} contains nonfinite values")
        value = np.abs(x - y) / max(np.abs(scale[k]).max(), 1e-300)
        fields.append(value.reshape(len(x), -1).max(axis=1))
    return np.maximum.reduce(fields).tolist()


def lwf_host_bound_inputs(out):
    """Map corrected kernel outputs to the host's parent/subset names."""
    if "ql" in out:
        return {"q_g": out["q"], "qgl": out["ql"]}
    return {host: out[kernel] for host, kernel in (
        ("q_g", "qg"), ("qgl", "qgl"), ("q_h", "qh"), ("qhl", "qhl"))
            if kernel in out}


def lwf_host_bound(out, width_rel):
    host = lwf_host_bound_inputs(out)
    bounded = bound_particle_liquid(host, width_rel=width_rel)
    if "ql" in out:
        return out | {"ql": bounded["qgl"]}
    return out | {key: value for key, value in bounded.items() if key in ("qgl", "qhl")}


def lwf_bound_gap_by_column(out, width_rel):
    liquid_keys = [key for key in ("ql", "qgl", "qhl") if key in out]
    if not liquid_keys:
        return [0.0] * len(next(iter(out.values())))
    smooth = lwf_host_bound(out, width_rel)
    hard = lwf_host_bound(out, 0.0)
    return np.maximum.reduce([
        np.max(np.abs(np.asarray(smooth[key]) - np.asarray(hard[key])), axis=1)
        for key in liquid_keys
    ]).tolist()


def lwf_column_evidence(path, c):
    a, raw, dt, length, opts = read(path)
    fn = whole if opts.get("lwf") else lwf_process
    hard = jax.jit(partial(fn, widths=HARD, **opts))(c, a, dt, length)
    sites = set()
    soft_kwargs = {} if opts.get("lwf") else dict(switches=site_switches(sites, lwf_only=True))
    soft = jax.jit(partial(fn, widths=None, **soft_kwargs, **opts))(c, a, dt, length)
    bound_width = SeifertBehengConfig().icon_2mom_lwf_bound_width_rel
    bounded = lwf_host_bound(soft, bound_width)
    modes = (("raw_icon", raw), ("corrected_hard", hard), ("corrected_default", soft),
             ("host_bound_default", bounded))
    residuals = {mode: np.asarray(lwf_column_budget(a, out, dt, opts)[0]).tolist()
                 for mode, out in modes}
    counts = {}
    for q, ql in (("q", "ql"), ("qg", "qgl"), ("qh", "qhl")):
        if ql in raw:
            counts[ql] = {mode: np.count_nonzero(np.asarray(out[ql]) > np.asarray(out[q]), axis=1).tolist()
                          for mode, out in modes}
    by_site = {}
    for site in sorted(sites):
        switches = site_switches(set(), site, lwf_only=True)
        hardened = jax.jit(partial(fn, switches=switches, **opts))(c, a, dt, length)
        by_site[site] = lwf_gap(soft, hardened, hard)
    print(f"RESULT {path.stem} water residual kg/m² "
          f"raw={max(map(abs, residuals['raw_icon'])):.10g} "
          f"corrected={max(map(abs, residuals['corrected_default'])):.10g}, "
          f"subset overflow raw={sum(sum(v['raw_icon']) for v in counts.values())}, "
          f"corrected={sum(sum(v['corrected_default']) for v in counts.values())}", flush=True)
    return {
        "default_vs_corrected_hard": lwf_gap(soft, hard, hard),
        "default_vs_raw_icon": lwf_gap(soft, raw, raw),
        "corrected_hard_vs_raw_icon": lwf_gap(hard, raw, raw),
        "water_residual_kg_m2": residuals, "subset_overflow_count": counts, "sites": by_site,
        "host_bound_default": {
            "width_rel": bound_width,
            "reason": "RV32–RV36 remeasure the corrected default with the smooth host subset bound.",
            "max_abs_gap_vs_host_hard": lwf_bound_gap_by_column(soft, bound_width),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--mutant", action="store_true")
    parser.add_argument("--sedi-mutant", action="store_true")
    parser.add_argument("--ccn-mutant", action="store_true")
    parser.add_argument("--mu-mutant", action="store_true")
    parser.add_argument("--lwf-fixtures", type=Path)
    parser.add_argument("--lwf-mutant", action="store_true")
    parser.add_argument("--process-only", action="store_true")
    parser.add_argument("--write-gaps", type=Path)
    parser.add_argument("--write-lwf-evidence", type=Path)
    args = parser.parse_args()
    if not (args.write_gaps or args.write_lwf_evidence):
        install_libm()
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    expected = {*PROCESS_CASES, *(f"whole_{name}" for name in WHOLE_CASES),
                *(f"sedi_{name}" for name in SEDI_CASES)}
    paths = sorted(args.fixtures.glob("*.npz"))
    if {p.stem for p in paths} != expected:
        raise ValueError("rem-a fixture set differs from the required process and whole cases")
    lwf_paths = []
    if args.lwf_fixtures:
        lwf_paths = sorted(args.lwf_fixtures.glob("*.npz"))
        if {p.stem for p in lwf_paths} != LWF_CASES:
            raise ValueError("rem-a LWF fixture set differs from the required cases")
        c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants(lprogmelt=True).items()}
    if args.write_lwf_evidence:
        if not lwf_paths:
            raise ValueError("missing LWF fixtures for gap and water budget measurement")
        data = {p.stem: lwf_column_evidence(p, c) for p in lwf_paths}
        args.write_lwf_evidence.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0
    if args.write_gaps:
        gaps = {p.stem: column_gaps(p, c) for p in paths if not p.stem.startswith("whole_")}
        if not gaps:
            raise ValueError("no rem-a process fixtures for gap measurement")
        args.write_gaps.write_text(json.dumps(gaps, indent=2, sort_keys=True) + "\n")
        print(f"RESULT rem-a smooth gaps: {len(gaps)} fixtures, max "
              f"{max(max(g['all_default']) for g in gaps.values()):.6g}")
        return 0
    if args.mutant:
        warm._KB_AC *= 1.0 + 2.0 ** -50
        paths = [args.fixtures / "proc_accretionKB.npz"]
    elif args.sedi_mutant:
        update = sedi._flux_update

        def omit_flux_divergence(moments, proposal, incoming, adz, dz, dt, odt, sw):
            return update(moments, proposal, 0.0 * incoming, adz, dz, dt, odt, sw)

        sedi._flux_update = omit_flux_divergence
        paths = [args.fixtures / "sedi_box_core.npz"]
    elif args.ccn_mutant:
        setup_ccn = m._setup_ext.set_ccn_cloud_type

        def perturb_etas(**kwargs):
            ccn_type, cloud_type, coeffs = setup_ccn(**kwargs)
            if ccn_type == 8:
                coeffs["etas"] *= 1.01
            return ccn_type, cloud_type, coeffs

        m._setup_ext.set_ccn_cloud_type = perturb_etas
        paths = [args.fixtures / "proc_ccn_activation_sk_8.npz"]
    elif args.mu_mutant:
        c["cmu0"] *= 1.0 + 2.0 ** -50
        paths = [args.fixtures / "proc_sedi_vel_rain_mu_no_cloud_arg.npz"]
    elif args.lwf_mutant:
        mutated = np.array(c["lwf_graupel_melt_a"], copy=True)
        mutated[0] *= 1.01
        c["lwf_graupel_melt_a"] = jnp.asarray(mutated)
        paths = [p for p in lwf_paths if p.stem == "lwf_melting_graupel"]
    elif args.process_only:
        paths = [p for p in paths if not p.stem.startswith("whole_")]
    else:
        paths += lwf_paths
    if not paths:
        raise ValueError("no rem-a fixtures")
    mismatches = sum(compare(p, c) > 0 for p in paths)
    print(f"RESULT rem-a lane {'mutant' if args.mutant or args.sedi_mutant or args.mu_mutant or args.lwf_mutant or args.ccn_mutant else 'B'}: "
          f"{len(paths) - mismatches}/{len(paths)} fixtures BITWISE", flush=True)
    return base.MISMATCH_EXIT if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())

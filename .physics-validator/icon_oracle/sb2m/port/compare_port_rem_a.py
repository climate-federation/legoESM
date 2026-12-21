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
from legoesm.atmosphere.physics.microphysics import _icon_2mom_sedi_explicit as sedi
from legoesm.atmosphere.physics.microphysics import _icon_2mom_nuc_alt as nuc
from legoesm.atmosphere.physics.microphysics import _icon_2mom_warm_alt as warm
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches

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
    "rain_evaporation_mu", "sedi_vel_rain_mu_cloud", "sedi_vel_rain_mu_no_cloud_arg",
    *(f"ice_nucleation_het_hdcp2_{i}" for i in range(1, 6)),
)))
SEDI_CASES = ("rain", "ice", "snow", "graupel", "hail", "core", "box_core",
              "rain_substep", "graupel_substep", "hail_substep", "rain_mu")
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

    def __init__(self, original, seen, harden):
        super().__init__(original)
        self.seen = seen
        self.harden = harden

    def __getitem__(self, field):
        value = super().__getitem__(field)
        frame = sys._getframe(1)
        primitive = frame.f_code.co_name
        while frame.f_code.co_filename.endswith("/icon_switches.py"):
            frame = frame.f_back
        if not (frame.f_code.co_filename.endswith(NEW_MODULES) or
                frame.f_code.co_name in ("_sedi_vel_rain", "_sedi_vel_sphere", "_rain_sedi_shape") or
                (frame.f_code.co_name == "_meanmass" and frame.f_back.f_code.co_name.startswith("_sedi_vel_"))):
            return value
        line, end_col = _position(frame.f_code, frame.f_lasti)
        site = f"{frame.f_code.co_name}+{line}:{end_col}/{primitive}/{field}"
        if frame.f_code.co_name in ("_temperature_floor", "_mean_mass", "_number_positive", "_meanmass"):
            caller = frame.f_back
            line, end_col = _position(caller.f_code, caller.f_lasti)
            site += f"@{caller.f_code.co_name}+{line}:{end_col}"
        self.seen.add(site)
        return 0.0 if site == self.harden else value


def site_switches(seen, harden=None):
    def make(widths):
        sw = Switches(widths)
        sw.w = _SiteWidths(sw.w, seen, harden)
        return sw

    return make


def install_libm():
    for name, nargs in (("exp", 1), ("log", 1), ("pow", 2), ("tanh", 1), ("atan", 1)):
        hook = base.glibc_hook(name, nargs)
        for module in (m, nuc, warm):
            if hasattr(module, "_" + name):
                setattr(module, "_" + name, hook)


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


def whole(c, a, dt, turb_len, *, options, lhn=False, mu_dm=False):
    auto, ccn, ice, turbulent, solver = options
    a = dict(a)
    tke = a.pop("tke")
    out = m.icon_2mom(a, c, dt, ldass_lhn=lhn, widths=HARD, auto_typ=auto, nuc_c_typ=ccn,
                      nuc_typ=ice, i2mom_solver=solver, lturb_enhc=bool(turbulent), tke=tke, turb_len=turb_len,
                      luse_mu_Dm_rain=mu_dm)
    return {k: out[k] for k in base.OUT_MCRPH}


def read(path):
    with np.load(path) as f:
        a = {k[3:]: f[k] for k in f.files if k.startswith("in_")}
        ref = {k[4:]: f[k] for k in f.files if k.startswith("out_")}
        if "options" in f.files:
            opts = dict(options=tuple(int(x) for x in f["options"]), lhn=bool(f.get("lhn", False)))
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
    return sedimentation if "sedi_id" in opts else process


def compare(path, c):
    a, ref, dt, length, opts = read(path)
    fn = partial(whole, **opts) if "options" in opts else partial(routine(opts), widths=HARD, **opts)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--mutant", action="store_true")
    parser.add_argument("--sedi-mutant", action="store_true")
    parser.add_argument("--mu-mutant", action="store_true")
    parser.add_argument("--process-only", action="store_true")
    parser.add_argument("--write-gaps", type=Path)
    args = parser.parse_args()
    if not args.write_gaps:
        install_libm()
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    expected = {*PROCESS_CASES, *(f"whole_{name}" for name in WHOLE_CASES),
                *(f"sedi_{name}" for name in SEDI_CASES)}
    paths = sorted(args.fixtures.glob("*.npz"))
    if {p.stem for p in paths} != expected:
        raise ValueError("rem-a fixture set differs from the required process and whole cases")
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
    elif args.mu_mutant:
        c["cmu0"] *= 1.0 + 2.0 ** -50
        paths = [args.fixtures / "proc_sedi_vel_rain_mu_no_cloud_arg.npz"]
    elif args.process_only:
        paths = [p for p in paths if not p.stem.startswith("whole_")]
    if not paths:
        raise ValueError("no rem-a fixtures")
    mismatches = sum(compare(p, c) > 0 for p in paths)
    print(f"RESULT rem-a lane {'mutant' if args.mutant or args.sedi_mutant or args.mu_mutant else 'B'}: "
          f"{len(paths) - mismatches}/{len(paths)} fixtures BITWISE", flush=True)
    return base.MISMATCH_EXIT if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())

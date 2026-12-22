"""Targeted LWF fixtures for the rem-a compiled ICON harness."""
import ctypes

import numpy as np

from legoesm import constants
from run_oracle import _D, _I, _P
from run_oracle_rem_a import DT, Q_CRIT, bank_input, bind_whole, invoke_whole, mutable, require_live, save

MELT_KEYS = ("q", "n", "ql", "qr", "nr")
MELT_ARGS = ("tk", "pres", "rho", "qv", "gta", *MELT_KEYS)
SEDI_ARGS = ("adz", "rhocorr", "vn", "vq", "vl", "q", "n", "ql", "prec", "prec3d", "cmax", "amount")
SEDI_OUT = ("q", "n", "ql", "prec", "prec3d", "cmax", "amount")
LWF_CASES = ("lwf_prepare_melting", "lwf_core", "lwf_box_core", "lwf_velocity_bounds",
             *(f"lwf_{op}_{sp}" for sp in ("graupel", "hail")
               for op in ("velocity", "melting", "sphere", "sphere_substep")),
             *(f"whole_lwf_{solver}{lhn}" for solver in ("explicit", "implicit") for lhn in ("", "_lhn")))


def targeted_moments(sp):
    """Columns live near the velocity, high-LWF and early and full melt boundaries."""
    max_mass = 5.30e-4 if sp == "graupel" else 5.40e-4
    min_mass = 4.19e-9 if sp == "graupel" else 2.60e-9
    dlim, ageo, bgeo = (1e-2, 0.142, 0.314) if sp == "graupel" else (8e-3, 0.128, 0.333333)
    shed_mass = (dlim * 1.005 / ageo) ** (1.0 / np.float32(bgeo).item())
    # Each row explores a different mean size. Columns include clear cells,
    # the velocity cutoff, and both sides of the high-liquid conversion gate.
    target_q = np.array([
        0., 0.75 * Q_CRIT, Q_CRIT, 1.2 * Q_CRIT, 1.8 * Q_CRIT, 2e-4,
        6e-4, 9e-4, 7e-4, 2e-6, 4e-4, 5e-4,
    ])
    masses = np.array([min_mass, min_mass * 1.002, 8e-7, shed_mass, max_mass * 0.998, max_mass, max_mass * 1.15])
    q = np.broadcast_to(target_q, (len(masses), len(target_q)))
    fractions = np.array([0., 0.5, 0.5, 0.4, 0.5, 0.0, 0.301, 0.601, 0.852, 0.4, 0.96, 0.999])
    return dict(q=q, ql=q * fractions, n=q / masses[:, None])


def melt_inputs(sp):
    a = targeted_moments(sp)
    shape = a["q"].shape
    # Prescribed thermodynamic factors isolate the melting closure. The last
    # two slots guarantee full melt and the inactive thermal arm.
    gta = np.array([2e-4, 3e-4, 3e-4, 5e-5, 0., 8e-7, 8e-7, 8e-7, 8e-7, 3e-3, 0.001, -1e-4])
    a.update(gta=np.broadcast_to(gta, shape), qr=np.full(shape, 3e-5), nr=np.full(shape, 500.))
    a.update(tk=np.full(shape, constants.T_freeze), pres=np.full(shape, 8.0e4),
             qv=np.full(shape, 4e-3), rho=np.full(shape, 1.0),
             dz=np.broadcast_to(np.linspace(24., 120., shape[1]), shape))
    a = mutable(a)
    a["gta"][1, 7] = 0.6e-9
    a["ql"][1, 6] = 0.05 * a["q"][1, 6]
    a["ql"][3, 7] = 0.858 * a["q"][3, 7]
    return a


def thermal_inputs():
    a = melt_inputs("graupel")
    # Near T_3 on either side of the saturation-at-freezing threshold,
    # plus cold, warm, and humidity-only melt environments.
    offsets = np.array([-12., -0.05, 0., 0.02, 0.07, 0.5, 2.])
    a["tk"] = constants.T_freeze + offsets[:, None] + np.zeros_like(a["q"])
    a["qv"] = np.linspace(0.997, 1.005, a["q"].shape[1])[None, :] * (610.78 / constants.R_v / constants.T_freeze)
    a["qv"] = np.broadcast_to(a["qv"], a["q"].shape).copy()
    a["qv"][:, -1] *= 1.2
    a["rho"] = np.broadcast_to(np.linspace(0.65, 1.18, a["q"].shape[1]), a["q"].shape)
    return a


def sedi_inputs(sp):
    a = mutable(targeted_moments(sp))
    shape = a["q"].shape
    a.update(adz=np.broadcast_to(1.0 / np.linspace(24., 120., shape[1]), shape),
             rhocorr=np.broadcast_to(np.linspace(1.15, .94, shape[1]), shape))
    return a


def native_speeds(a):
    """Artificial separate moment speeds to exercise exact and multi-face CFLs."""
    shape = a["q"].shape
    a = mutable(a)
    a["vn"] = np.broadcast_to(np.linspace(-2.5, -6.0, shape[1]), shape)
    a["vq"] = np.broadcast_to(np.array([0., -2.3, -3.1, -5., -8., -10., -5.5, -2., -2.5, -4., -1.5, -3.]), shape)
    a["vl"] = np.broadcast_to(np.array([0., -3.9, -3.2, -5., -8., -1., -1., -3., -4., -6., -0.1, -2.]), shape)
    a["q"][:, 5] = 5e-4
    a["ql"][:, 5] = 4.99e-4
    a["q"][:, 6:9] *= 1e-3
    a["ql"][:, 6:9] *= 1e-3
    return a


def whole_lwf_inputs():
    a = bank_input("mcrph_ice_dt30")
    ncol, nlev = a["tk"].shape
    levels = np.linspace(0.0, 1.0, nlev)[None, :]
    rows = np.arange(8)[:, None]
    t = {k: np.repeat(v[:1], len(rows), axis=0) for k, v in a.items()}
    t["dz"] = np.broadcast_to(35. + 90. * levels, (len(rows), nlev))
    t["hhl"] = np.concatenate([t["dz"].sum(axis=1, keepdims=True),
                               t["dz"].sum(axis=1, keepdims=True) - np.cumsum(t["dz"], axis=1)], axis=1)
    t["tk"] = constants.T_freeze + np.where(rows < 2, -3.0, -0.3) + (3.0 + rows) * levels
    t["rho"] = np.broadcast_to(0.71 + 0.4 * levels, t["tk"].shape)
    t["pres"] = np.broadcast_to(60000. + 35000. * levels, t["tk"].shape)
    t["qv"] = np.broadcast_to((0.84 + 0.3 * levels) * 610.78 / (constants.R_v * constants.T_freeze),
                              t["tk"].shape) / t["rho"]
    for k in ("w", "qi", "qni", "qs", "qns", "qc", "qnc", "qr", "qnr", "ninact"):
        t[k] = np.zeros_like(t[k])
    for q, n, ql, max_mass, shift in (("qg", "qng", "qgl", 5.3e-4, 0.0),
                                       ("qh", "qnh", "qhl", 5.4e-4, 0.05)):
        t[q] = (1e-4 + rows * 5e-5) * (0.25 + np.sin(np.pi * levels) ** 2)
        t[q][:, :2] = 0.0
        t[q][:, 2] = 0.75 * Q_CRIT / t["rho"][:, 2]
        t[ql] = t[q] * np.minimum(0.99, 0.25 + rows * .105 + shift)
        t[n] = t[q] / (max_mass * (0.42 + rows * .07))
        a[ql] = a[q] * (np.arange(ncol)[:, None] * 0.025)
    a = {k: np.concatenate((v, t[k])) for k, v in a.items()}
    a["tke"] = np.zeros_like(a["w"])
    a["qrsflux"] = np.full_like(a["tk"], 0.012)
    return a


def bank_lwf(libpath, out):
    # A new process gives gscp=7 its own Fortran module storage and S2 initialization.
    lib = ctypes.CDLL(str(libpath.resolve()))
    bind_whole(lib)
    lib.oracle_rem_a_init_lwf.argtypes = []
    lib.oracle_rem_a_init_lwf.restype = None
    lib.oracle_rem_a_lwf_melt.argtypes = [_I] * 3 + [_D] + [_P] * len(MELT_ARGS)
    lib.oracle_rem_a_lwf_melt.restype = None
    lib.oracle_rem_a_lwf_sedi.argtypes = [_I] * 4 + [_D, _I] + [_P] * len(SEDI_ARGS) + [_D, _D]
    lib.oracle_rem_a_lwf_sedi.restype = None
    lib.oracle_rem_a_init_lwf()
    out.mkdir(parents=True, exist_ok=True)

    def melt(a, pid):
        r = mutable(a)
        lib.oracle_rem_a_lwf_melt(pid, *r["q"].shape, DT, *(r[k] for k in MELT_ARGS))
        return r

    a = thermal_inputs()
    r = melt(a, 0)
    for label, mask in (("off", r["gta"] == 0.0), ("warm", (a["tk"] > constants.T_freeze) & (r["gta"] > 0.)),
                        ("humidity", (a["tk"] <= constants.T_freeze) & (r["gta"] > 0.))):
        require_live("prepare_melting_lwf/" + label, mask)
    save(out, "lwf_prepare_melting", a, {"gta": r["gta"]}, lwf_kind="prepare_melting")

    def sedi(a, sid, isp, dt, substeps=1, *, speed_min=0., speed_max=0.):
        r = mutable(a)
        shape = r["q"].shape
        for key in ("vn", "vq", "vl", "prec3d"):
            r.setdefault(key, np.empty(shape, dtype=np.float64, order="F"))
        for key in ("prec", "cmax", "amount"):
            r[key] = np.empty(shape[0], dtype=np.float64)
        lib.oracle_rem_a_lwf_sedi(sid, isp, *shape, dt, substeps, *(r[k] for k in SEDI_ARGS), speed_min, speed_max)
        return r

    for isp, sp in enumerate(("graupel", "hail"), 1):
        a = melt_inputs(sp)
        # Two ice-only cells sample the near-cap rate limiter and the upper
        # edge of the full-conversion ramp. Calibrate from partial melt.
        a["gta"][2:4, 5] = 1e-8
        partial = melt(a, isp)["ql"][2:4, 5]
        if not np.all((partial > 0.0) & (partial < a["q"][2:4, 5])):
            raise RuntimeError(f"unreached calibration cell for {sp} melt cap")
        a["gta"][2:4, 5] *= np.array([1.01923, 1.002]) * a["q"][2:4, 5] / partial
        # Near the corrected crossover of requested shedding and the
        # residual liquid after the smoothed all-to-rain conversion.
        a["ql"][6, 8] = (0.8598 if isp == 1 else 0.85952) * a["q"][6, 8]
        r = melt(a, isp)
        # Exact zero is a full melt in this constructed direct probe.
        loss = a["q"] - r["q"]
        gain = r["qr"] - a["qr"]
        changed = gain > 0.
        active = (a["q"] > a["ql"]) & (a["gta"] > 0.)
        targets = {
            "inactive": ~active & (r["q"] == a["q"]),
            "full": active & changed & (r["q"] <= 4 * np.spacing(a["q"])),
            "partial": active & changed & (r["q"] > 4 * np.spacing(a["q"])),
            "high_liquid": active & changed & (a["ql"] > 0.85 * a["q"]) & (r["q"] > 1e-9),
            "shedding": gain - loss > 1e-12,
            "partial_no_shedding": active & changed & (r["q"] > 1e-9) & (np.abs(gain - loss) < 1e-14),
        }
        for label, mask in targets.items():
            require_live(f"particle_melting_lwf/{sp}/{label}", mask)
        save(out, f"lwf_melting_{sp}", a, {k: r[k] for k in MELT_KEYS}, lwf_kind="melting", lwf_species=sp)
        a = sedi_inputs(sp)
        r = sedi(a, 0, isp, DT)
        for label, mask in (("below", a["q"] < Q_CRIT), ("tie", a["q"] == Q_CRIT), ("above", a["q"] > Q_CRIT)):
            require_live(f"sedi_vel_lwf/{sp}/{label}", mask & ((r["vl"] > 0.) if label == "above" else (r["vl"] == 0.)))
        np.testing.assert_array_equal(r["vl"][a["q"] <= Q_CRIT], 0.)
        save(out, f"lwf_velocity_{sp}", a, {k: r[k] for k in ("vn", "vq", "vl")}, lwf_kind="velocity", lwf_species=sp)
        if isp == 1:
            speed_keys = ("vn", "vq", "vl")
            speeds = np.stack([r[k] / a["rhocorr"] for k in speed_keys])
            active = a["q"] > 2.0 * Q_CRIT
            baseline = np.sort(speeds[:, active].ravel())
            lower, upper = baseline[7] * 1.002, baseline[-8] * 0.998
            bounded = sedi(a, 0, isp, DT, speed_min=lower, speed_max=upper)
            require_live("sedi_vel_lwf/planted minimum", (speeds[:, active] < lower))
            require_live("sedi_vel_lwf/planted maximum", (speeds[:, active] > upper))
            expected = np.clip(speeds[:, active], lower, upper) * a["rhocorr"][active]
            np.testing.assert_allclose(np.stack([bounded[k][active] for k in speed_keys]), expected, rtol=2e-15)
            save(out, "lwf_velocity_bounds", a, {k: bounded[k] for k in speed_keys},
                 lwf_kind="velocity", lwf_species=sp, speed_bounds=(lower, upper))
        for label, dt, substeps in (("sphere", DT, 1), ("sphere_substep", 90., 4)):
            r = sedi(a, 1, isp, dt, substeps)
            require_live(f"sedi_icon_{label}_lwf/{sp}/liquid flux", r["ql"] != a["ql"])
            save(out, f"lwf_{label}_{sp}", a, {k: r[k] for k in SEDI_OUT}, dt,
                 lwf_kind="sphere", lwf_species=sp, substeps=substeps)

    a = native_speeds(sedi_inputs("graupel"))
    for sid, label in ((2, "core"), (3, "box_core")):
        r = sedi(a, sid, 1, DT)
        require_live(f"sedi_icon_{label}_lwf/super-CFL", r["cmax"] > 1.)
        require_live(f"sedi_icon_{label}_lwf/sub-CFL", (np.abs(a["vq"]) * a["adz"] * DT < 1.) & (r["q"] != a["q"]))
        require_live(f"sedi_icon_{label}_lwf/subset overflow", r["ql"] > r["q"])
        save(out, f"lwf_{label}", a, {k: r[k] for k in SEDI_OUT}, lwf_kind=label, substeps=1)

    a = whole_lwf_inputs()
    for isolver, solver in enumerate(("explicit", "implicit")):
        options = (3, 7, 6, 0, isolver)
        for lhn in (False, True):
            r = invoke_whole(lib, a, options, lhn=lhn, lwf=True)
            for k in ("qgl", "qhl"):
                require_live(f"whole_lwf_{solver}/{k}", r[k][-8:] != a[k][-8:])
            if lhn:
                require_live(f"whole_lwf_{solver}/qrsflux", r["qrsflux"] > 0.)
            save(out, f"whole_lwf_{solver}" + ("_lhn" if lhn else ""), a, r, options=options, lhn=lhn, lwf=True)
    print(f"RESULT rem-a LWF oracle fixtures: {len(LWF_CASES)} npz", flush=True)

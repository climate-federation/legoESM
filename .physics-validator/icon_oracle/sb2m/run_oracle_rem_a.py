"""Generate rem-a fixtures using the compiled ICON oracle in the current run directory."""
import argparse
import ctypes
from pathlib import Path

import numpy as np

from run_oracle import ICON_C1ES, ICON_C3IES, ICON_C4IES, INOUT_2D, PREC, RHO0, RHO_VEL, Oracle, _D, _I, _P
from legoesm import constants

BANK = Path(__file__).resolve().parent / "banked" / "fixtures"
DT = 30.0
Q_CRIT = 1e-9  # mo_2mom_mcrph_processes.f90:156 [kg/m^3]
TURB_LEN = 300.0  # m, the reference scale noted in ICON accretionSB/AS
WARM_OUT = ("qc", "qnc", "qr", "qnr")
CCN_OUT = ("qv", "qc", "qnc")
ICE_OUT = ("qv", "qi", "qni", "ninact", "nuc_na")
WHOLE_OUT = (*INOUT_2D, *PREC, "qrsflux")
PROC_NAMES = (
    "autoconversionKB", "accretionKB", "autoconversionKK", "accretionKK",
    "autoconversionAS", "accretionAS", "autoconversionSB", "accretionSB",
    "ccn_activation_hdcp2", "ice_nucleation_het_hdcp2", "rain_selfcollectionSB",
)
PROC_ARGS = ("rhocld", "rhocorr", "pres", "tk", "w", "tke", "qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "ninact", "nuc_na")
WHOLE_ARGS = ("dz", "hhl", "rho", "pres", "w", "tke", *WHOLE_OUT)
ONISHI_IN = ("nu", "tke", "dc", "xr")
ONISHI_OUT = ("coeffs", "diss", "au", "ac")
SEDI_IN = ("adz", "rhocorr", "vn", "vq", "q", "n")
SEDI_OUT = ("q", "n", "prec", "prec3d", "cmax", "amount")


def bank_input(name):
    with np.load(BANK / f"{name}.npz") as f:
        return {k[3:]: f[k] for k in f.files if k.startswith("in_")}


def frozen_ice_vapor(t):
    return ICON_C1ES * np.exp(ICON_C3IES * (t - constants.T_freeze) / (t - ICON_C4IES)) / (constants.R_v * t)


def process_inputs(pid):
    bank = bank_input("proc_1_autoconversionSB")
    shape = bank["tk"].shape
    bank.update({k: np.zeros(shape) for k in ("qi", "qni", "ninact")})
    bank["tke"] = np.broadcast_to(np.geomspace(1e-5, 100, shape[1] + 1), bank["w"].shape)
    # Three supplemental profiles per case. Repeat a short set of deliberately
    # selected regime points over levels while preserving all 13 banked columns.
    p = {k: np.array(v[[2, 3, 11]], copy=True) for k, v in bank.items()}
    p["qc"][:] = 4e-4
    p["qr"][:] = 2e-4
    p["qnc"][:] = 1e7
    p["qnr"][:] = 1e3
    p["w"][:] = 0.5
    k = np.arange(shape[1])
    j = k % 10
    if pid <= 8 or pid == 11:
        p["qc"][0] = np.take([0., 1e-9, 1.4e-9, 2e-9, 4e-4, 2e-5, 1e-9, 1e-3, 1e-3, 1e-3], j)
        p["qr"][1] = np.take([0., 1e-9, 1.4e-9, 2e-9, 1e-2, 1e-8, 0.1, 5e-3, 1e-3, 1e-8], j)
        p["qnc"][2] = np.take([0., 1e3, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12], j)
        p["tke"][0] = np.geomspace(5e-5, 1.1e-4, shape[1] + 1)
        p["tke"][1] = np.geomspace(1, 1e3, shape[1] + 1)
        # Near-tie proposals for the transfer caps, using the source's rates.
        qc = p["qc"][1, 0]
        if pid in (1, 3):
            p["qnc"][0, :4] = 1.
            p["qr"][0, :4] = 0.
            p["qnr"][0, :4] = 0.
        if pid == 2:
            p["qr"][1, :3] = np.array([0.995, 1., 1.005]) / (6. * DT)
        elif pid == 4:
            qr_cap = (qc / (67. * DT * 1e3)) ** (1. / float(np.float32(1.15))) / qc
            p["qr"][1, :3] = qr_cap * np.array([0.995, 1., 1.005])
        elif pid == 3:
            nc_cap = (1350. * qc ** (2.47 - 1.) * DT) ** (1. / 1.79) / 1e6
            p["qnc"][1, :3] = nc_cap * np.array([0.995, 1., 1.005])
        if pid in (5, 7):
            p["qr"][1, 8:11] = qc * np.array([98., 99., 100.])
            p["qnc"][1, 11:14] = (1.416e10 * qc**2 * DT * p["rhocld"][1, 11:14]
                                   * np.array([0.995, 1., 1.005]))
        p["qnc"][1, 15:18] = qc / (2.6e-10 * np.array([0.995, 1., 1.005]))
        p["qnc"][1, 18:21] = qc / (4.2e-15 * np.array([0.995, 1., 1.005]))
        p["qnr"][1, 21:24] = p["qr"][1, 21:24] / (2.6e-10 * np.array([0.995, 1., 1.005]))
        p["qnr"][1, 24:27] = p["qr"][1, 24:27] / (6.5e-5 * np.array([0.995, 1., 1.005]))
        if pid in (1, 5):
            # The low-q, dry cells avoid the transfer cap near the upper
            # mean-mass bound. The high-q cells resolve the lower bound.
            p["qc"][2, 15:18] = 1e-7 if pid == 1 else 1e-6
            p["qc"][2, 18:21] = 2e-2
            p["qr"][2, 15:18] = 0.
            p["qr"][2, 18:21] = 4e-3
            p["qnr"][2, 15:21] = 0.
            ties = np.tile([0.995, 1., 1.005], 2)
            p["qnc"][2, 15:21] = p["qc"][2, 15:21] / (ties * np.repeat([2.6e-10, 4.2e-15], 3))
        if pid == 11:
            p["qr"][2, :3] = 5e-3
            p["qnr"][2, :3] = p["qr"][2, :3] / 3e-10
            p["tke"][2, :4] = 1e-4 * np.array([0.995, 1., 1.005, 1.01])
    elif pid == 9:
        p["qc"][0] = np.take([0., 1e-20, 4e-10, 1e-9, 1e-5, 4e-4, 4e-4, 4e-4, 4e-4, 4e-4], j)
        p["w"][1] = np.take([-1., 0., 0.004, 0.02, 1e-300, 1e-10, 0.1, 1., 5., 15.], np.arange(shape[1] + 1) % 10)
        p["pres"][1] = np.take([50000., 50000., 50000., 50000., 40000., 40000., 50000., 90000., 100000., 100000.], j)
        p["qnc"][2] = np.take([0., 1e6, 9.96e6, 1e7, 1.004e7, 2e7, 2e8, 1e9, 1e8, 1e8], j)
        p["qv"][2] = np.take([0., 1e-16, 1e-12, 1e-9, 1e-6, 1e-3, 0.01, 0.01, 0.01, 0.01], j)
        p["pres"][:, 20:24] = 40000.
        p["w"][:, 20:24] = np.array([0.0103, 0.0104, 0.001, 0.008])
        p["qnc"][1, 20:24] = np.array([1e7, 1e7, 9.95e6, 1.005e7])
        p["qnc"][2, 20:24] = 0.
        p["qv"][2, 20:24] = np.array([4.19e-8, 4.22e-8, 4.19e-8, 4.22e-8])
    else:
        # In-cloud, cloud-free, and immersion/deposition transition profiles.
        p["qc"][1] = 0.
        p["qc"][2] = 4e-10
        p["tk"][0] = np.take([179.95, 180.05, 236., 237.18, 240., 261.10, 261.2, 267., 268.16, 245.], j)
        p["tk"][1] = np.take([179.95, 180.05, 219., 220.03, 240., 252.95, 253.1, 260., 270., 245.], j)
        p["tk"][2] = np.take([221., 225., 235., 240., 245., 250., 252., 254., 260., 262.], j)
        vapor_ratio = np.take([1.3, 1.3, 0.99, 1.1, 1.009, 1.4, 1.5, 1.5, 1.4, 1.7], j)
        p["qv"][:] = vapor_ratio * frozen_ice_vapor(p["tk"])
        p["ninact"][2] = np.take([0., 0., 9.96e4, 1e5, 0., 0., 0., 1e3, 1e3, 1e3], j)
        p["tk"][0, 20:26] = np.array([245., 245., 245., 184., 184., 184.])
        p["qv"][0, 20:23] = 1.3 * frozen_ice_vapor(245.)
        p["ninact"][0, 20:23] = (1.5684e5 * np.exp(-0.2466 * (245. - 237.15)**1.2293)
                                       * np.array([0.995, 1., 1.005]))
        p["qv"][0, 23:26] = 1.5684e-7 * np.array([0.995, 1., 1.005])
        p["tk"][0, 26:29] = 240.
        p["qv"][0, 26:29] = 1.4 * frozen_ice_vapor(240.)
        p["ninact"][0, 26:29] = np.array([0.995, 1., 1.005]) * 1e5
    return {k: np.concatenate((bank[k], v)) for k, v in p.items()}


def ccn_sk_fixtures(lib, out):
    """Reuse the banked whole-call geometry and the targeted CCN profiles."""
    whole = whole_inputs()
    profiles = process_inputs(9)
    a = {k: whole[k] for k in ("rho", "hhl")}
    a.update({k: profiles[k] for k in ("w", *CCN_OUT)})
    ncol, nlev = a["rho"].shape
    lib.oracle_rem_a_ccn_sk.argtypes = [_I] * 3 + [_P] * len(a)

    def run(ccn_type):
        fields = {k: np.array(v, order="F", copy=True) for k, v in a.items()}
        lib.oracle_rem_a_ccn_sk(
            ncol, nlev, ccn_type, *(fields[k] for k in ("rho", "hhl", "w", *CCN_OUT)))
        return {k: fields[k] for k in CCN_OUT}

    default = run(7)
    for ccn_type in (6, 8, 9):
        result = run(ccn_type)
        require_live(f"ccn_sk_{ccn_type}/activation", result["qc"] > a["qc"])
        require_live(f"ccn_sk_{ccn_type}/aerosol type", changed(result, default, CCN_OUT))
        save(out, f"proc_ccn_activation_sk_{ccn_type}", a, result, ccn_sk_type=ccn_type)


def whole_inputs():
    warm = bank_input("mcrph_dt30")
    ice = bank_input("mcrph_ice_dt30")
    # Extend banked mixed-phase profiles to the warm bank's level count.
    nlev = warm["tk"].shape[1]
    p = {}
    for k, v in warm.items():
        x = ice[k][[2, 8, 13]]
        if k in ("hhl", "w"):
            p[k] = np.stack([np.interp(np.linspace(0, 1, nlev + 1), np.linspace(0, 1, r.size), r) for r in x])
        else:
            p[k] = np.stack([np.interp(np.linspace(0, 1, nlev), np.linspace(0, 1, r.size), r) for r in x])
    p["dz"] = -np.diff(p["hhl"], axis=-1)
    for row, cloud in enumerate((4e-4, 0., 6e-4)):
        p["tk"][row] = np.linspace(225, 265, nlev)
        p["qc"][row] = cloud
        p["qnc"][row] = 1e7 if cloud else 0.
        p["qv"][row] = 1.4 * frozen_ice_vapor(p["tk"][row]) / p["rho"][row]
        p["w"][row] = 0.3
    out = {k: np.concatenate((v, p[k])) for k, v in warm.items()}
    out["tke"] = np.broadcast_to(np.geomspace(1e-4, 300, nlev + 1), out["w"].shape)
    return out


def mutable(a):
    return {k: np.array(v, dtype=np.float64, order="F", copy=True) for k, v in a.items()}


def invoke_proc(lib, pid, a, season, turbulent, *, mu_dm=False):
    r = mutable(a)
    ncol, nlev = a["tk"].shape
    r["nuc_na"] = np.zeros((ncol, nlev), order="F")
    lib.oracle_rem_a_proc(pid, ncol, nlev, DT, 1, season, turbulent, int(mu_dm), TURB_LEN, *(r[k] for k in PROC_ARGS))
    return r


def invoke_whole(lib, a, options, dt=DT, lhn=False, *, mu_dm=False, lwf=False):
    nc, nk = a["tk"].shape
    r = mutable(a)
    r.update({k: np.zeros(nc, order="F") for k in PREC})
    if "qrsflux" not in r:
        r["qrsflux"] = np.zeros((nc, nk), order="F")
    lib.oracle_set_lhn(int(lhn))
    liquid = tuple(r[k] for k in ("qgl", "qhl")) if lwf else (np.zeros_like(r["qg"]),) * 2
    lib.oracle_rem_a_mcrph(nc, nk, dt, *options, int(mu_dm), TURB_LEN, *(r[k] for k in WHOLE_ARGS),
                           int(lwf), *liquid)
    lib.oracle_set_lhn(0)
    return {k: r[k] for k in WHOLE_OUT + (("qgl", "qhl") if lwf else ())}


def bind_whole(lib):
    lib.oracle_rem_a_mcrph.argtypes = [_I] * 2 + [_D] + [_I] * 6 + [_D] + [_P] * len(WHOLE_ARGS) + [_I, _P, _P]
    lib.oracle_rem_a_mcrph.restype = None
    lib.oracle_set_lhn.argtypes = [_I]
    lib.oracle_set_lhn.restype = None


def changed(a, b, keys):
    return np.logical_or.reduce([a[k].view(np.uint64) != b[k].view(np.uint64) for k in keys])


def require_live(name, cells):
    count = np.count_nonzero(cells)
    if not count:
        raise RuntimeError(f"unreached branch {name}")
    print(f"RESULT reached {name}: {count} cells", flush=True)


def save(out, name, a, r, dt=DT, **metadata):
    for key, value in r.items():
        if not np.isfinite(value).all():
            raise FloatingPointError(f"{name}/{key}: non-finite oracle result")
    np.savez(out / f"{name}.npz", dt=dt, turb_len=TURB_LEN, **metadata,
             **{f"in_{k}": v for k, v in a.items()}, **{f"out_{k}": v for k, v in r.items()})


def sedi_inputs(name, suffix, dt, co):
    bank = bank_input("mcrph_dt30" if suffix == "r" else "mcrph_ice_dt30")
    # Keep 13 natural profiles, adding columns with thin nonuniform layers.
    natural = slice(0, 13)
    rho = bank["rho"][natural]
    q = bank[f"q{suffix}"][natural] * rho
    n = bank[f"qn{suffix}"][natural] * rho
    adz = 1. / bank["dz"][natural]
    rhocorr = (np.maximum(rho, 1e-6) / RHO0) ** -RHO_VEL
    nlev = q.shape[1]
    lev = np.arange(nlev)
    dz = np.broadcast_to(15. + 5. * (lev % 5), (6, nlev)).copy()
    mass = np.broadcast_to(2e-4 * (1. + lev % 7), dz.shape).copy()
    number = mass / np.geomspace(1e-15, 1e-3, nlev)
    mass[0, :6] = [0., 1e-9, 1.05e-9, 1.25e-9, 1.5e-9, 2e-9]
    number[0, :6] = mass[0, :6] / 1e-8
    mass[1, 1:4] = 0.
    number[1, 1:4] = 0.
    # Isolate speed crossings at zero travel, one-layer transport, and
    # departure beyond several faces, including a sharp outgoing cap.
    cfl = np.broadcast_to(np.take([0., 0.4, 0.995, 1., 1.005, 1.01, 1.3, 4.], lev % 8), dz.shape).copy()
    cfl[1, :5] = [4., 0., 0., 0., 0.]
    cfl[2, :3] = [0., 0.995, 1.01]
    cfl[3, :3] = [0.995, 1.005, 1.4]
    cfl[4, :3] = [0.995, 0., 0.995]
    mass[4, :3] = [0.0, 1e-6, 1e-3]
    number[4, :3] = mass[4, :3] / 1e-7
    ties = np.array([0.995, 1., 1.005])
    if name == "rain":
        # Invert the number fall-speed formula to straddle its lower bound.
        mue = (co["rain_nu"] + 1.) / co["rain_b_geo"] - 1.
        shape = ((mue + 3.) * (mue + 2.) * (mue + 1.)) ** (-1. / 3.)
        dp = (((co["rain_coeffs_alfa"] - co["rain_vsedi_min"] * ties)
               / co["rain_coeffs_beta"]) ** (-1. / (mue + 1.)) - 1.) / co["rain_coeffs_gama"]
        x = (dp / (shape * co["rain_a_geo"])) ** (1. / co["rain_b_geo"])
        number[5, :3] = mass[5, :3] / x
        number[5, 3:6] = mass[5, 3:6] / (co["rain_x_min"] * ties)
    elif name == "snow":
        x = ((co["snow_vsedi_max"] * ties / co["snow_coeffs_coeff_alfa_n"]) **
             (1. / co["snow_b_vel"]) / co["snow_coeffs_coeff_lambda"])
        number[5, :3] = mass[5, :3] / x
        dz[5, :5] = 200.  # keep partial transfer so the number flux survives at the source
    elif name == "core":
        # The first upstream donor gets a residual CFL on either side of 1.
        k = np.array([1, 3, 5])
        cfl[5, k - 1] = 0.75  # upstream inflow exceeds the remaining donor mass
        cfl[5, k] = 1. + ties * dz[5, k - 1] / dz[5, k]
    v = -cfl * dz / dt
    natural_v = -np.broadcast_to(np.linspace(0., 8., nlev), q.shape)
    return {key: np.concatenate((a, b)) for key, a, b in zip(
        SEDI_IN, (adz, rhocorr, natural_v, natural_v, q, n),
        (1. / dz, np.broadcast_to(np.linspace(0.8, 1.8, nlev), dz.shape), v * 0.8, v, mass, number))}


def invoke_sedi(lib, sid, a, dt, substep, *, mu_dm=False):
    nc, nk = a["q"].shape
    r = mutable(a)
    r["prec3d"] = np.zeros((nc, nk), order="F")
    r.update({key: np.zeros(nc) for key in ("prec", "cmax", "amount")})
    if "qc" not in r:
        r["qc"] = np.zeros((nc, nk), order="F")
    ntsedi = _I()
    lib.oracle_rem_a_sedi(sid, nc, nk, dt, int(substep), int(mu_dm), ctypes.byref(ntsedi),
                          *(r[k] for k in (*SEDI_IN[:4], "qc", *SEDI_IN[4:], *SEDI_OUT[2:])))
    return {k: r[k] for k in SEDI_OUT}, ntsedi.value


def bank_sedi(lib, out, co):
    for sid, (name, suffix) in enumerate((
        ("rain", "r"), ("ice", "i"), ("snow", "s"), ("graupel", "g"), ("hail", "h"),
        ("core", "r"), ("box_core", "r"),
    ), 1):
        a = sedi_inputs(name, suffix, DT, co)
        r, ntsedi = invoke_sedi(lib, sid, a, DT, False)
        assert ntsedi == 1
        require_live("sedi_" + name + "/transport", changed(r, a, ("q", "n")))
        require_live("sedi_" + name + "/lower boundary", r["prec"] > 0.)
        require_live("sedi_" + name + "/CFL above one", r["cmax"] > 1.)
        if sid >= 6:
            require_live("sedi_" + name + "/zero distance", a["vq"] == 0.)
            require_live("sedi_" + name + "/positive CFL below one",
                         (-a["vq"] * a["adz"] * DT > 0.) & (-a["vq"] * a["adz"] * DT < 1.))
            require_live("sedi_" + name + "/depleted donor", (a["q"] > 0.) & (abs(r["q"]) < 1e-16))
        else:
            require_live("sedi_" + name + "/absent species cells", a["q"] == 0.)
            require_live("sedi_" + name + "/present species cells", a["q"] > 1e-9)
        if sid == 7:
            require_live("sedi_box_core/multi-face from isolated donor", r["prec3d"][14, 1:3] > 0.)
        save(out, "sedi_" + name, a, r, sedi_id=sid, ntsedi=ntsedi)
        if sid in (1, 4, 5):
            sub, ntsedi = invoke_sedi(lib, sid, a, DT, True)
            if ntsedi <= 1:
                raise RuntimeError("CFL fixture did not enter substepping")
            require_live(f"sedi_{name}/ntsedi={ntsedi}", changed(sub, r, ("q", "n")))
            save(out, "sedi_" + name + "_substep", a, sub, sedi_id=sid, ntsedi=ntsedi)


def rain_mu_inputs(co):
    """Add columns with separate donors for both fitted arms and the cloud gate."""
    natural = bank_input("mcrph_dt30")
    targeted = {k: np.repeat(v[[2]], 8, axis=0) for k, v in natural.items()}
    # A thick lower layer keeps the surface flux sensitive to its fall speed.
    targeted["hhl"][:] = targeted["hhl"][0, -1] + 450. * np.arange(targeted["hhl"].shape[1] - 1, -1, -1)
    targeted["dz"][:] = 450.
    targeted["rho"][:] = 1.
    targeted["tk"][:] = 285.
    targeted["pres"][:] = 92000.
    targeted["qv"][:] = 0.004
    targeted["w"][:] = 0.
    for k in ("qnc", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh", "ninact"):
        targeted[k][:] = 0.
    targeted["qc"][:] = Q_CRIT * np.array([0., 0., 0.5, 1., 2., 0., 0., 0.])[:, None]
    targeted["qr"][:] = np.array([2e-4, 2e-4, 2e-4, 2e-4, 2e-4, Q_CRIT, 1.5 * Q_CRIT, 0.])[:, None]
    d_m = co["rain_coeffs_cmu3"] * np.array([0.5, 1.7, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])[:, None]
    mean = (d_m / co["rain_a_geo"]) ** (1. / co["rain_b_geo"])
    targeted["qnr"][:] = targeted["qr"] / mean
    result = {k: np.concatenate((v, targeted[k])) for k, v in natural.items()}
    result["tke"] = np.zeros_like(result["w"])
    return result


def invoke_rain_velocity(lib, a, *, mu_dm, has_cloud):
    r = mutable(a)
    nc, nk = a["qr"].shape
    r.update({k: np.zeros((nc, nk), order="F") for k in ("vn", "vq")})
    lib.oracle_rem_a_rain_velocity(nc, nk, int(mu_dm), int(has_cloud),
                                  *(r[k] for k in ("qr", "qnr", "qc", "rhocorr", "vn", "vq")))
    return {k: r[k] for k in ("vn", "vq")}


def bank_rain_mu(lib, out, co):
    whole = rain_mu_inputs(co)
    rho = whole["rho"]
    a = dict(whole, **{k: whole[k] * rho for k in ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "ninact")},
             rhocorr=(np.maximum(rho, 1e-6) / RHO0) ** -RHO_VEL, rhocld=np.ones_like(rho))
    x = np.clip(a["qr"] / (a["qnr"] + 1e-20), co["rain_x_min"], co["rain_x_max"])
    d_m = co["rain_a_geo"] * x ** co["rain_b_geo"]
    targets = slice(13, None)
    left = d_m <= co["rain_coeffs_cmu3"]
    raining = a["qr"] > Q_CRIT
    cloudy = a["qc"] >= Q_CRIT

    for has_cloud, suffix in ((True, "cloud"), (False, "no_cloud_arg")):
        name = f"proc_sedi_vel_rain_mu_{suffix}"
        r = invoke_rain_velocity(lib, a, mu_dm=True, has_cloud=has_cloud)
        fixed = invoke_rain_velocity(lib, a, mu_dm=False, has_cloud=has_cloud)
        affected = changed(r, fixed, ("vn", "vq"))
        for side, arm in (("left", left), ("right", ~left)):
            require_live(f"{name}/{side}", (affected & arm)[targets])
        np.testing.assert_array_equal(affected & ~raining, False)
        if has_cloud:
            cloud_free = invoke_rain_velocity(lib, a, mu_dm=True, has_cloud=False)
            fixed_arm = changed(r, cloud_free, ("vn", "vq")) & ~affected & raining
            require_live(f"{name}/cloud tie", (fixed_arm & (a["qc"] == Q_CRIT))[targets])
            require_live(f"{name}/cloud above", (fixed_arm & (a["qc"] > Q_CRIT))[targets])
            np.testing.assert_array_equal(affected & cloudy, False)
        require_live(f"{name}/rain tie", ((a["qr"] == Q_CRIT) & (r["vq"] == 0.))[targets])
        v_in = {k: a[k] for k in ("qr", "qnr", "rhocorr", "qc") if has_cloud or k != "qc"}
        save(out, name, v_in, r, pid=13, nuc_typ=6, turbulent=False, mu_dm=True)

    name = "proc_rain_evaporation_mu"
    keys = ("qv", "qr", "qnr")
    r = invoke_proc(lib, 12, a, 6, 0, mu_dm=True)
    fixed = invoke_proc(lib, 12, a, 6, 0)
    evap_changed = (r["qr"] != fixed["qr"]) & (r["qr"] < a["qr"])
    require_live(f"{name}/left", (evap_changed & left)[targets])
    require_live(f"{name}/right", (evap_changed & ~left)[targets])
    np.testing.assert_array_equal(changed(r, a, keys) & cloudy, False)
    save(out, name, {k: a[k] for k in ("rhocorr", "tk", "pres", "qv", "qc", "qr", "qnr")},
         {k: r[k] for k in keys}, pid=12, nuc_typ=6, turbulent=False, mu_dm=True)

    s = dict(adz=1. / whole["dz"], q=a["qr"], n=a["qnr"], qc=a["qc"], rhocorr=a["rhocorr"],
             vn=np.zeros_like(rho), vq=np.zeros_like(rho))
    r, steps = invoke_sedi(lib, 1, s, DT, False, mu_dm=True)
    fixed, _ = invoke_sedi(lib, 1, s, DT, False)
    free, _ = invoke_sedi(lib, 1, dict(s, qc=np.zeros_like(rho)), DT, False, mu_dm=True)
    changed_flux = changed(r, fixed, ("prec",))
    for side, arm in (("left", left), ("right", ~left)):
        require_live(f"sedi_rain_mu/{side}", (changed_flux & arm[:, -1])[targets])
    fixed_arm = changed(r, free, ("prec",)) & ~changed_flux
    require_live("sedi_rain_mu/cloud tie", (fixed_arm & (s["qc"][:, -1] == Q_CRIT))[targets])
    require_live("sedi_rain_mu/cloud above", (fixed_arm & (s["qc"][:, -1] > Q_CRIT))[targets])
    save(out, "sedi_rain_mu", s, r, sedi_id=1, ntsedi=steps, mu_dm=True)

    for solver in (0, 1):
        opts = (3, 7, 6, 0, solver)
        name = f"whole_rain_mu_solver{solver}"
        r = invoke_whole(lib, whole, opts, mu_dm=True)
        fixed = invoke_whole(lib, whole, opts)
        require_live(f"{name}/rain precipitation", changed(r, fixed, ("prec_r",))[targets])
        require_live(f"{name}/vapor", changed(r, fixed, ("qv",))[targets])
        save(out, name, whole, r, options=np.asarray(opts), mu_dm=True)


def run(libpath, out):
    oracle = Oracle(libpath)
    lib = oracle.lib
    lib.oracle_rem_a_proc.argtypes = [_I] * 3 + [_D] + [_I] * 4 + [_D] + [_P] * len(PROC_ARGS)
    bind_whole(lib)
    lib.oracle_rem_a_sedi.argtypes = [_I] * 3 + [_D, _I, _I, ctypes.POINTER(_I)] + [_P] * 11
    lib.oracle_rem_a_rain_velocity.argtypes = [_I] * 4 + [_P] * 6
    lib.oracle_rem_a_onishi.argtypes = [_I] * 2 + [_D] + [_P] * (len(ONISHI_IN) + len(ONISHI_OUT))
    lib.oracle_rem_a_proc.restype = lib.oracle_rem_a_mcrph.restype = lib.oracle_rem_a_onishi.restype = None
    lib.oracle_rem_a_sedi.restype = lib.oracle_rem_a_rain_velocity.restype = None
    out.mkdir(parents=True, exist_ok=True)

    for pid, name in enumerate(PROC_NAMES, 1):
        a = process_inputs(pid)
        options = [(1, 0)]
        if pid in (5, 6):
            options.append((1, 1))
        elif pid in (7, 8, 11):
            options = [(1, 1)]
        elif pid == 10:
            options = [(s, 0) for s in range(1, 6)]
        for season, turbulent in options:
            label = (f"{name}_{season}" if pid == 10 else name) + ("_turb" if turbulent else "")
            r = invoke_proc(lib, pid, a, season, turbulent)
            if pid <= 8 or pid == 11:
                keys = ("qr", "qnr") if pid == 11 else WARM_OUT
                baseline = invoke_proc(lib, pid, a, season, 0) if turbulent else a
                require_live(label, changed(r, baseline, keys))
            elif pid == 9:
                keys = CCN_OUT
                require_live(label, changed(r, a, keys))
            else:
                keys = ICE_OUT
                require_live(label + "/immersion", (a["qc"] > 1e-20) & (r["nuc_na"] > 0))
                require_live(label + "/deposition", (a["qc"] <= 1e-20) & (r["nuc_na"] > 0))
            save(out, "proc_" + label, a, {k: r[k] for k in keys}, pid=pid, nuc_typ=season,
                 turbulent=bool(turbulent))

    core = bank_input("proc_1_autoconversionSB")
    probe = process_inputs(5)
    co = oracle.s2_coefficients()
    # Prepared cloud/rain moments give helper inputs, with targeted TKE and nu
    # spanning both Reynolds/dissipation limiter sides.
    x = np.clip(probe["qc"] / (probe["qnc"] + 1e-20), co["cloud_x_min"], co["cloud_x_max"])
    a = mutable(dict(nu=np.full_like(x, co["cloud_nu"]),
                     tke=0.5 * (probe["tke"][:, :-1] + probe["tke"][:, 1:]),
                     dc=co["cloud_a_geo"] * np.exp(co["cloud_b_geo"] * np.log(x)),
                     xr=np.clip(probe["qr"] / (probe["qnr"] + 1e-20), co["rain_x_min"], co["rain_x_max"])))
    a["nu"][-3:] += np.array([0.25, 0.5, 0.75])[:, None]
    a["tke"][-3, 0] = 0.
    # Isolate the Reynolds minimum and dissipation maximum at both band sides.
    diss_ties = np.array([100. * (2000. / 10000.) ** 6, 3000.])
    for i, target in enumerate(diss_ties, 1):
        a["tke"][-i, :3] = 0.5 * (target * np.array([0.995, 1., 1.005]) * 16.6 * TURB_LEN / 1e4) ** (2. / 3.)
    nc, nk = core["tk"].shape[0] + 3, core["tk"].shape[1]
    r = {k: np.empty((nc, nk), order="F") for k in ONISHI_OUT[1:]}
    r["coeffs"] = np.empty((nc, nk, 4), order="F")
    lib.oracle_rem_a_onishi(nc, nk, TURB_LEN, *(a[k] for k in ONISHI_IN), *(r[k] for k in ONISHI_OUT))
    require_live("init_onishi", (r["coeffs"] != r["coeffs"][0:1]).any(axis=-1))
    require_live("eddy_dissipation_rate/capped", r["diss"] == 3000.)
    require_live("eddy_dissipation_rate/uncapped", (r["diss"] > 0.) & (r["diss"] < 3000.))
    require_live("kturb_onishi_au", r["au"] > 1.)
    require_live("kturb_onishi_ac", r["ac"] > 1.)
    save(out, "onishi", a, r)

    ccn_sk_fixtures(lib, out)

    default = (3, 7, 6, 0, 1)
    warm = bank_input("mcrph_dt30")
    warm["tke"] = np.zeros_like(warm["w"])
    with np.load(BANK / "mcrph_dt30.npz") as f:
        old = {k: f[f"out_{k}"] for k in WHOLE_OUT}
    r = invoke_whole(lib, warm, default)
    for k in WHOLE_OUT:
        np.testing.assert_array_equal(r[k].view(np.uint64), old[k].view(np.uint64), err_msg=k)
    print("RESULT rem-a wrapper default: banked mcrph_dt30 BITWISE", flush=True)

    a = whole_inputs()
    ref = invoke_whole(lib, a, default)
    options = {
        "kb": (1, 7, 6, 0), "kk": (2, 7, 6, 0), "as": (4, 7, 6, 0),
        "sb_turb": (3, 7, 6, 1), "as_turb": (4, 7, 6, 1),
        "kb_turb": (1, 7, 6, 1), "kk_turb": (2, 7, 6, 1),
        "warm_off": (0, 7, 6, 0),
    }
    options.update({f"ccn_{i}": (3, i, 6, 0) for i in range(1, 6)})
    options.update({f"ice_{i}": (3, 7, i, 0) for i in range(1, 6)})
    for name, opts in options.items():
        opts = (*opts, 1)
        r = invoke_whole(lib, a, opts)
        control = invoke_whole(lib, a, (*opts[:3], 0, 1)) if opts[3] else ref
        require_live("whole_" + name, changed(r, control, ("qc", "qnc", "qr", "qni", "qv")))
        if name == "warm_off":
            require_live("whole_warm_off/rain evaporation",
                         (a["tk"][:13] > constants.T_freeze) & (a["qc"][:13] == 0.)
                         & (r["qv"][:13] > a["qv"][:13]))
        save(out, "whole_" + name, a, r, options=np.asarray(opts))
    for phase in ("warm", "ice"):
        for dt in (30., 60.):
            name = f"mcrph{'_ice' if phase == 'ice' else ''}_dt{int(dt)}"
            a = bank_input(name)
            a["tke"] = np.zeros_like(a["w"])
            opts = (*default[:4], 0)
            r = invoke_whole(lib, a, opts, dt)
            control = invoke_whole(lib, a, default, dt)
            require_live(f"whole_explicit_{phase}_{int(dt)}/top microphysics", changed(r, control, ("tk", "qv"))[:, 0])
            for k in (("prec_r",) if phase == "warm" else PREC):
                require_live(f"whole_explicit_{phase}_{int(dt)}/{k}", r[k] > 0.)
            save(out, f"whole_explicit_{phase}_dt{int(dt)}", a, r, dt=dt, options=np.asarray(opts))
            if phase == "ice" and dt == DT:
                with_lhn = invoke_whole(lib, a, opts, dt, lhn=True)
                require_live("whole_explicit_ice/LHN", with_lhn["qrsflux"] > 0.)
                save(out, "whole_explicit_ice_lhn", a, with_lhn, dt=dt, options=np.asarray(opts), lhn=True)
    bank_sedi(lib, out, co)
    bank_rain_mu(lib, out, co)
    print(f"RESULT rem-a oracle fixtures: {len(list(out.glob('*.npz')))} npz", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lwf-only", action="store_true")
    args = parser.parse_args()
    if args.lwf_only:
        from run_oracle_rem_a_lwf import bank_lwf

        bank_lwf(args.lib, args.out)
    else:
        run(args.lib, args.out)

"""JAX port (physics/icon_upatmo_drag_diffusion.py) against the banked output of the compiled ICON routines, hard form.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANK [--mutants] [--measure]

Every call of every case, the port jitted and at its hard limit (ICON_UPATMO_DRAG_HARD_LIMIT), with glibc's exp / log / sin / tan / atan in the port's hooks.  BITWISE = same shape,
dtype and bytes (so -0 is not +0); a NaN must sit where ICON has one, its payload is not compared.  No tolerance.
Case ``chain``: one composed step in which every routine of the port gets what the port, not the bank, computed before it.

What is not compared, counted in the verdict lines:
* calls ICON answers with an error code: an invalid solar activity and an Exner tendency from nothing must raise ValueError; the
  eight calls of ``vdfmol_small_pivot`` with a vanishing pivot are left out (the error return is not ported, votes A15, B8);
* the flag "a clip took effect" and the initial 1 of the long-wave factor, which the port does not have (vote B12).
Columns outside jcs..jce are not given to the port.  Levels a loop of the interface leaves alone hold the caller's -999 in the
bank and 0 in the port.

--mutants  control: change one operation of the port (MUTANTS) and rerun the cases of its routine; every change must be seen.
           Refused unless the unchanged port is bitwise.
--measure  no verdict: distance to ICON of the hard form with XLA's own functions, in float64 and in float32; the smooth default: smooth_gaps.py
Lines starting with RESULT carry the verdict.  Exit status 0 = bitwise (or all mutants seen), 4 = not, 1 = a crash or a
bank with unexpected content."""
import argparse
import importlib.util
import inspect
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from legoesm.atmosphere.physics import icon_upatmo_drag_diffusion as up  # noqa: E402

from legoesm import constants  # noqa: E402

HERE = Path(__file__).resolve().parent
MISMATCH_EXIT = 4
HOOKS = dict(_exp="exp", _log="log", _sin="sin", _tan="tan", _atan="atan")


def load(name, path):
    """The file as module ``name``, which does not go into sys.modules: other schemes have files of the same names."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fx = load("upatmo_drag_fixtures", HERE.parent / "fixtures.py")
glibc_hook = load("aes_muphys_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py").glibc_hook

ACTIVITY = {1: "norm", 2: "low", 3: "high"}                              # isolvar; 4 = transient, refused by iondrag
COUPLING = {1: "isobaric", 2: "isochoric", 3: "entropic"}                # iThermdynCoupling
GASES = fx.GASES
HARD = up.ICON_UPATMO_DRAG_HARD_LIMIT
# port argument <- ICON argument
IONDRAG = dict(u="pum1", v="pvm1", qv="pqm1", gravity="grav", geopotential="pgeom1", cp="pcp", latitude="lat")
VDFMOL = dict(temperature="ptm1", virtual_temperature="ptvm1", u="pum1", v="pvm1", pressure="papm1", pressure_half="paphm1",
              gravity="grav", molar_mass="amu")
FRIC = dict(VDFMOL, cp="cp")
MERGE = dict(diffusion="vdfmol", friction="fric", joule="joule", schumann_runge="srbc", non_lte="nlte", extreme_uv="euv",
             nitric_oxide="no", chemical="chemheat", shortwave="radsw", longwave="radlw", shortwave_efficiency="effrsw",
             longwave_scaling="sclrlw")


def wind(t):
    return dict(pvom=t.dudt, pvol=t.dvdt, ptte=t.dtdt)


def kernel(entry, kw, dtype=np.float64, smooth=HARD):
    """``(f, a)`` of one call: ``f(a)`` = {ICON's name: result of the port} on the columns jcs..jce, ``a`` = its arrays.
    ``smooth``: the fields of the config that say how smooth the port is; ICON's hard form unless given."""
    cols = slice(kw["jcs"] - 1, kw["jce"])

    def arrays(names):
        return {k: jnp.asarray(np.asarray(kw[v])[cols], dtype) for k, v in names.items()}

    def number(name):
        return jnp.asarray(kw[name], dtype)
    first = kw["istart"] if kw.get("has_start", 1) and "istart" in kw else 1
    last = kw["iend"] if kw.get("has_end", 1) and "iend" in kw else None
    levels, cfg = dict(start_level=first, end_level=last), up.IconUpatmoDragConfig(**smooth)
    if entry == "iondrag":
        cfg = cfg._replace(solar_activity=ACTIVITY.get(kw["solvar_type"], f"unknown {kw['solvar_type']}"))
        return lambda a: wind(up.icon_ion_drag(**a, **levels, config=cfg)), dict(arrays(IONDRAG), dt=number("psteplen"))
    if entry == "vdfmol":
        q = np.asarray(kw["pqm1"])[cols]

        def f(a):
            t = up.icon_molecular_diffusion(**a, **levels)
            return dict(wind(t), pqte=jnp.stack(t.tracers, axis=2) if t.tracers else jnp.zeros(q.shape, dtype))
        return f, dict(arrays(VDFMOL), tracers=tuple(jnp.asarray(q[:, :, i], dtype) for i in range(kw["ktracer"])), dt=number("psteplen"))
    if entry == "fric":
        cfg = cfg._replace(heat_from_conduction=bool(kw["has_heatdiff"] and kw["heatdiff"]))
        return lambda a: dict(ptte_fc=up.icon_friction_heating(**a, **levels, config=cfg)), arrays(FRIC)
    if entry == "air":
        tracer = np.asarray(kw["tracer"])[cols]
        a = dict({k: jnp.asarray(tracer[:, :, i], dtype) for i, k in enumerate(("qv", "qc", "qi"))}, **arrays(dict(air_mass="airmass")))
        return lambda a: dict(zip(("mdry", "cpair"), up.icon_dry_air_mass_and_cp(
            **a, kstart_moist=kw["kstart"] if kw["has_kstart"] else None), strict=True)), a
    if entry == "gas":
        def f(a):
            gas = {**{g: a[g] for g in GASES[:5]}, "n2": up.icon_n2_mass_mixing_ratio(*(a[g] for g in GASES[:5]))}
            each = [up.icon_gas_columns(g, gas[g], a["mass"]) for g in GASES]
            return dict(gas=jnp.stack([gas[g] for g in GASES], axis=2),
                        **{k: jnp.stack([e[i] for e in each], axis=2) for i, k in enumerate(("vmr", "col", "cumcol"))})
        given = np.asarray(kw["gas_in"])[cols]                                                            # not the N2 slot
        return f, dict({g: jnp.asarray(given[:, :, i], dtype) for i, g in enumerate(GASES[:5])}, **arrays(dict(mass="mdry")))
    if entry == "setup":
        def f(a):
            z = a["height"]
            return dict(grav=jnp.broadcast_to(up.icon_upatmo_gravity(a["factor"]), z.shape), amd=jnp.full(z.shape, constants.M_air_ecrad, dtype),
                        effrsw=up.icon_shortwave_efficiency(z, chemical_heating=bool(kw["chemheat"]), config=cfg))
        return f, dict(arrays(dict(height="z_mc")), factor=number("gradh"))
    if entry == "merge":
        groups = {f"{g}_levels": (kw[f"start_{k}"], kw[f"end_{k}"]) if kw[f"on_{k}"] else None
                  for g, k in (("drag", "imf"), ("radiation", "rad"))}
        return lambda a: dict(total=up.icon_total_temperature_tendency(**a, **groups)), arrays(MERGE)
    if entry == "exner":
        cfg = cfg._replace(thermodynamic_coupling=COUPLING[kw["icoupling"]])
        names = dict(exner="exner", temperature="temp", qv="qv", **({"dtdt": "temp_tot"} if kw["use_temp"] else {}),
                     **({"dqvdt": "qx_tot"} if kw["use_qx"] else {}))
        return lambda a: dict(total=up.icon_exner_tendency(**a, **levels, config=cfg)), arrays(names)
    if entry == "qv_update":
        return (lambda a: dict(qv=up.icon_vapour_update(**a, **levels, config=cfg)),
                dict(arrays(dict(qv="qv", dqvdt="ddt_qv", air_mass="airmass")), dt=number("dt_loc")))
    raise SystemExit(f"unknown entry {entry}")


def run(entry, kw, dtype=np.float64, smooth=HARD):
    """{ICON's name: result of the port, jitted} of one call on the columns jcs..jce."""
    f, a = kernel(entry, kw, dtype, smooth)
    return {k: np.asarray(v) for k, v in jax.jit(f)(a).items()}


NOT_PORTED = ("ierr", "constrained", "sclrlw")


def expected(entry, kw, out):
    """ICON's results on the columns jcs..jce; an untouched level of the Exner loop, -999 in the bank, is 0."""
    icon = {k: x[kw["jcs"] - 1:kw["jce"]] for k, x in out.items() if k not in NOT_PORTED}
    if entry == "exner":
        level = np.arange(1, kw["klev"] + 1)
        outside = (level < kw["istart"]) | (level > kw["iend"])
        if not (icon["total"][:, outside] == fx.FILL).all():
            raise SystemExit("exner: ICON wrote outside its level range")
        icon["total"] = np.where(outside, 0.0, icon["total"])
    return icon


def refused(call):
    try:
        call()
    except ValueError as e:
        if not str(e).startswith(("IconUpatmoDragConfig", "icon_exner_tendency needs")):
            raise
        return True
    return False


class Bank:
    def __init__(self, path):
        self.path, self.meta = path, json.loads((path / "meta.json").read_text())
        if sorted(self.meta) != sorted(f.stem for f in path.glob("*.npz")):
            raise SystemExit("the .npz files do not match meta.json")

    def calls(self, name):
        """(label, arguments as passed to ICON, outputs) of each call of a case"""
        z, calls = np.load(self.path / f"{name}.npz"), self.meta[name]["calls"]
        kw = {k[3:]: z[k] if z[k].ndim else z[k].item() for k in z.files if k.startswith("in_")}
        for i, (label, over) in enumerate((calls or {"": {}}).items()):
            yield label, {**kw, **over}, {k[4:]: z[k][i] if calls else z[k] for k in z.files if k.startswith("out_")}


def difference(port, icon):
    """None if bitwise, else a description."""
    port, icon = np.ascontiguousarray(port), np.ascontiguousarray(icon)
    if port.shape != icon.shape or port.dtype != icon.dtype:
        return f"{port.shape} {port.dtype} instead of {icon.shape} {icon.dtype}"
    bad = (port.view(np.uint64) != icon.view(np.uint64)) & ~(np.isnan(icon) & np.isnan(port))
    if not bad.any():
        return None
    a, b = np.abs(icon[bad]), np.abs(port[bad])
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(port[bad] - icon[bad]) / a
    return (f"{int(bad.sum())} of {icon.size} values differ, largest relative difference {np.nanmax(rel, initial=0.0):.2e}, ICON's values there "
            f"{np.nanmin(a, initial=np.inf):.2e} to {np.nanmax(a, initial=0.0):.2e}, the port's {np.nanmin(b, initial=np.inf):.2e} to "
            f"{np.nanmax(b, initial=0.0):.2e}")


def port_constants():
    """The numbers of the port in the order and under the names of the bank's constants.npz"""
    k, c = constants, up
    named = dict(argas=k.R_gas_icon, avo=k.N_A_icon, tmelt=k.T_freeze, rd=k.R_d_icon, rv=k.R_v, cpd=k.c_pd, cpv=k.c_pv_icon, cvd=c._C_VD,
                 vtmpc1=k.R_v / k.R_d_icon - 1.0, vtmpc2=c._VTMPC2, rd_o_cpd=k.R_d_icon / k.c_pd, grav=k.g_icon, amd=k.M_air_ecrad,
                 dbl_eps=np.finfo(np.float64).eps, cvdifts=c._IMPLICIT_WEIGHT, zeroz=c._CHEMICAL_HEAT_BASE, onez=c._CHEMICAL_HEAT_TOP,
                 effrswmin=c.IconUpatmoDragConfig().shortwave_efficiency_min, inv_vtmpc1=c._INV_VTMPC1, cvd_o_cpd=c._CV_OVER_CP,
                 eps_update=c._VAPOUR_FLOOR)
    mass = [c._MOLAR_MASS[g] for g in GASES]
    factors = [[m / k.M_air_ecrad, k.M_air_ecrad / m, k.N_A_icon / m] for m in mass]
    return named, np.array(factors), np.array([c._COUPLING[x] for x in COUPLING.values()])


def compare_constants(bank):
    z, meta = np.load(bank.path / "constants.npz"), bank.meta["constants"]
    named, factors, coupling = port_constants()
    if (list(named), meta["gases"], meta["coupling"]) != (meta["c"], list(GASES), list(COUPLING.values())):
        raise SystemExit("the names in the bank's constants are not those of this script")
    pairs = dict(c=(np.array(list(named.values())), z["out_c"]), factors=(factors, z["out_factors"]), coupling=(coupling, z["out_coupling"]))
    return {k: d for k, (a, b) in pairs.items() if (d := difference(a, b))}, len(pairs)


def run_chain(kw, smooth=HARD):
    """run_oracle.py: run_chain with the port: every routine gets the port's results of the routines before it."""
    n, k = kw["t"].shape
    size, r = dict(kbdim=n, klev=k, jcs=1, jce=n), {}

    def step(entry, **more):
        out = run(entry, {**size, **more}, smooth=smooth)
        r.update({f"{entry}_{a}": x for a, x in out.items()})
        return out
    qv, dt = kw["tracer"][:, :, 0], 300.0
    s = step("setup", chemheat=1, gradh=kw["gradh"], z_mc=kw["z"])
    a = step("air", has_kstart=1, kstart=k, tracer=kw["tracer"], airmass=kw["airmass"])
    state = dict(ptm1=kw["t"], ptvm1=kw["tv"], pum1=kw["u"], pvm1=kw["v"], papm1=kw["pf"], paphm1=kw["ph"], grav=s["grav"], amu=s["amd"])
    top = dict(has_start=0, istart=0, has_end=1)
    i = step("iondrag", **top, iend=20, solvar_type=1, psteplen=dt, lat=kw["lat"], pum1=kw["u"], pvm1=kw["v"], pqm1=qv, grav=s["grav"],
             pgeom1=kw["geopot"], pcp=a["cpair"])
    m = step("vdfmol", **top, iend=24, ktracer=1, psteplen=dt, pqm1=qv[:, :, None], **state)
    f = step("fric", **top, iend=18, has_heatdiff=1, heatdiff=0, cp=a["cpair"], **state)
    t = step("merge", on_imf=1, start_imf=1, end_imf=24, on_rad=1, start_rad=1, end_rad=k, vdfmol=m["ptte"], fric=f["ptte_fc"],
             joule=i["ptte"], effrsw=s["effrsw"], **{x[4:]: v for x, v in kw.items() if x.startswith("rad_")})
    qx = np.where(np.arange(k)[None, :] < 24, m["pqte"][:, :, 0], 0.0)
    step("exner", use_temp=1, use_qx=1, icoupling=2, istart=1, iend=k, exner=kw["exner"], temp=kw["t"], qv=qv, temp_tot=t["total"], qx_tot=qx)
    step("qv_update", istart=1, iend=24, dt_loc=dt, ddt_qv=qx, airmass=kw["airmass"], qv=qv)
    return r


COUNTS = "{} arrays compared, {} calls refused, {} calls with ICON's error return left out"


def compare(bank, name, first_only=False):
    """(the three numbers of COUNTS, {call: difference}) of one case; ``first_only``: stop at a difference"""
    entry, count, bad = bank.meta[name]["entry"], np.zeros(3, int), {}
    if name == "constants":
        bad, count[0] = compare_constants(bank)
        return count, bad
    for label, kw, out in bank.calls(name):
        if bad and first_only:
            break
        if name == "chain":
            got, icon = run_chain(kw), {k: x for k, x in out.items() if k != "setup_sclrlw"}
        elif entry == "iondrag" and kw["solvar_type"] not in ACTIVITY or entry == "exner" and not (kw["use_temp"] or kw["use_qx"]):
            count[1] += 1
            if not refused(lambda: run(entry, kw)):  # noqa: B023 (called at once)
                bad[label] = "accepted, ICON does not compute it"
            elif any((x != (fx.FILL if entry == "exner" else 0.0)).any() for k, x in out.items() if k != "ierr"):
                bad[label] = "ICON did compute it"
            continue
        elif name == "vdfmol_small_pivot" and label[:2] in ("t_", "u_"):          # as in run_oracle.py; half of them ask for no code
            if out["ierr"][0] != (1 if kw["has_err"] else fx.NO_ERR):
                raise SystemExit(f"{name} {label}: ICON's error code is {out['ierr'][0]}")
            count[2] += 1
            continue
        else:
            got, icon = run(entry, kw), expected(entry, kw, out)
        if set(got) != set(icon):
            raise SystemExit(f"{name} {label}: results {sorted(got)} against {sorted(icon)}")
        count[0] += len(icon)
        bad.update({f"{label} {k}": d for k, x in icon.items() if (d := difference(got[k], x))})
    return count, bad


# name: (cases that are rerun, function, text, replacement)
_I, _V, _F, _G, _M, _X, _Q = (("iondrag_columns",), ("vdfmol_columns",), ("fric_columns",), ("gas_columns",), ("merge",), ("exner",), ("qv_update",))
_ID, _VD, _FH, _GC = "icon_ion_drag", "icon_molecular_diffusion", "icon_friction_heating", "icon_gas_columns"
_AIR, _EFF, _SUM = "icon_dry_air_mass_and_cp", "icon_shortwave_efficiency", "icon_total_temperature_tendency"
_EX, _QV = "icon_exner_tendency", "icon_vapour_update"
MUTANTS = {
    "ion drag: sign of the drag": (_I, _ID, "-drag * diagonal * u", "drag * diagonal * u"),
    "ion drag: sign of the Hall term": (_I, _ID, "_atan(-2.0 *", "_atan(2.0 *"),
    "ion drag: u and v swapped in the Hall term": (_I, _ID, "hall * (v + w_hall * u)", "hall * (u + w_hall * v)"),
    "ion drag: low and high activity swapped": (_I, _ID, "_ION_DRAG[config.solar_activity]",
                                                "_ION_DRAG[{'low': 'high', 'high': 'low', 'norm': 'norm'}[config.solar_activity]]"),
    "ion drag: implicit weight 1": (_I, _ID, "dt * _IMPLICIT_WEIGHT", "dt * 1.0"),
    "ion drag: humidity factor only once (F3 repaired)": (_I, _ID, "(1.0 + _VTMPC2 * qv) * cp", "cp"),
    "ion drag: Hall term with height for geopotential": (_I, _ID, "geopotential - _HALL_BASE * gravity", "geopotential / gravity - _HALL_BASE"),
    "ion drag: table summed in reverse": (_I, _ID, "in zip(*table, strict=True)", "in reversed(tuple(zip(*table, strict=True)))"),
    "ion drag: product order": (_I, _ID, "-sin2_dip * drag * (1.0 + w_drag) * v", "-sin2_dip * (drag * (1.0 + w_drag)) * v"),
    "ion drag: height as a product with 1 / g": (_I, _ID, "geopotential / gravity, 0.0", "geopotential * (1.0 / gravity), 0.0"),
    "levels: nothing for the range 1 to 0 (F1 repaired)": (("iondrag_options",), "_kernel_levels", "max(first - 1, last)",
                                                           "max(first - 1, last if end_level is None or end_level > 0 else 0)"),
    "levels: last one dropped": (("fric_options",), "_kernel_levels", "max(first - 1, last)", "max(first - 1, last - 1)"),
    "levels: nothing for a range below the lowest layer": (("iondrag_options",), "_kernel_levels", "max(first - 1, last)",
                                                           "max(first - 1, last if start_level <= nlev else 0)"),
    "viscosity: temperature for virtual temperature": (_V, "_viscosity_g_rho", "mean(virtual_temperature)", "mean(temperature)"),
    "viscosity: division by the freezing point": (_V, "_viscosity_g_rho", "1.0 / constants.T_freeze * mean(temperature)",
                                                  "mean(temperature) / constants.T_freeze"),
    "viscosity: product order": (_F, "_viscosity_g_rho", "viscosity * mean(gravity) * density", "viscosity * (mean(gravity) * density)"),
    "diffusion: first row associated as the others": (_V, _VD, "-w[..., :1] * k[..., :1] * r[..., :1]", "-w[..., :1] * kr[..., :1]"),
    # not vdfmol_columns: at its lowest level the diffusion is too weak for the last bit to survive in 1 + ...
    "diffusion: last row associated as the others": (("vdfmol_options",), _VD, "-w[..., -1:] * k[..., -1:] * r[..., -1:]", "-w[..., -1:] * kr[..., -1:]"),
    "diffusion: right-hand side of the first row written as inside": (
        _V, _VD, "(1.0 + f * centre[..., :1]) * x[..., :1] + f * below[..., :1] * x_below[..., :1]",
        "f * ((g + centre[..., :1]) * x[..., :1] + below[..., :1] * x_below[..., :1])"),
    "diffusion: Prandtl number missing in the upper band": (_V, _VD, "inv_pr * (-_IMPLICIT_WEIGHT * below)", "(-_IMPLICIT_WEIGHT * below)"),
    "diffusion: Prandtl number in the wind equation": (_V, _VD, "tendency(u, 1.0)", "tendency(u, _PRANDTL)"),
    "diffusion: Prandtl number in the tracer equation": (_V, _VD, "tendency(x, 1.0)", "tendency(x, _PRANDTL)"),
    "diffusion: v takes u": (_V, _VD, "tendency(v, 1.0)", "tendency(u, 1.0)"),
    "diffusion: every tracer takes the first": (_V, _VD, "jax.tree.map(lambda x: tendency(x, 1.0), tracers)",
                                                "tuple(tendency(tracers[0], 1.0) for _ in tracers)"),
    "diffusion: other explicit weight": (_V, _VD, "1.0 / prandtl, 1.0 - _IMPLICIT_WEIGHT", "1.0 / prandtl, -0.25"),
    "diffusion: two factors of the explicit part swapped": (_V, _VD, "f, g = explicit * inv_pr", "g, f = explicit * inv_pr"),
    "diffusion: two levels are too few": (("vdfmol_klev2",), _VD, "levels.stop - levels.start < 2", "levels.stop - levels.start < 3"),
    "friction: temperature at the lowest level (F4 repaired)": (
        _F, _FH, "jnp.concatenate([difference(temperature)[..., :-1], difference(u)[..., -1:]], axis=-1)", "difference(temperature)"),
    "friction: half the viscosity at the ends": (_F, _FH, "edge * k[..., :1], inside", "inside * k[..., :1], inside"),
    "friction: Prandtl factors of the ends and the inside swapped": (_F, _FH, "in_layers(1.0 / _PRANDTL, 0.5 * (1.0 / _PRANDTL))",
                                                                     "in_layers(0.5 * (1.0 / _PRANDTL), 1.0 / _PRANDTL)"),
    "friction: gradient as a quotient": (_F, _FH, "difference(u) * (1.0 / dp)", "difference(u) / dp"),
    "friction: heat conduction always on": (_F, _FH, "if config.heat_from_conduction", "if True"),
    "friction: v left out": (_F, _FH, "dudp * dudp + dvdp * dvdp", "dudp * dudp"),
    "air: kstart_moist one level later": (("air_columns",), _AIR, "min(kstart_moist, nlev)", "min(kstart_moist + 1, nlev)"),
    "air: kstart_moist below 1 not raised": (("air_columns",), _AIR, "max(1, min(kstart_moist, nlev))", "min(kstart_moist, nlev)"),
    "air: order of the subtraction": (("air_columns",), _AIR, "dry - qc - qi", "dry - (qc + qi)"),
    "gas: order of the N2 subtraction": (_G, "icon_n2_mass_mixing_ratio", "1.0 - o3 - o2 - o - co2 - no", "1.0 - (o3 + o2 + o + co2 + no)"),
    "gas: masses of O2 and O swapped": (_G, _GC, "_MOLAR_MASS[gas]", "_MOLAR_MASS[{'o2': 'o', 'o': 'o2'}.get(gas, gas)]"),
    "gas: amounts summed from below": (_G, _GC, "_running_sum(column)", "_running_sum(column[..., ::-1])[..., ::-1]"),
    "gas: jnp.cumsum": (_G, _GC, "_running_sum(column)", "jnp.cumsum(column, axis=-1)"),
    # planted as a scan: XLA folds a plain x + 0.0 to x under jit, with -0 left as it is
    "gas: sum from 0 instead of the first layer": (
        ("gas_signed_zero",), "_running_sum", "jax.lax.scan(add, x[0], x[1:])\n    return jnp.moveaxis(jnp.concatenate([x[:1], sums]), 0, -1)",
        "jax.lax.scan(add, jnp.zeros_like(x[0]), x)\n    return jnp.moveaxis(sums, 0, -1)"),
    "gas: product order": (_G, _GC, "* mass_mixing_ratio * dry_air_mass", "* (mass_mixing_ratio * dry_air_mass)"),
    "gravity: factor to the first power": (("setup_ramp",), "icon_upatmo_gravity", "(deep_atmosphere_factor * deep_atmosphere_factor)",
                                           "deep_atmosphere_factor"),
    "efficiency: chemical heating always on": (("setup_ramp",), _EFF, "if not chemical_heating", "if False"),
    "efficiency: no lower end of the ramp": (("setup_ramp",), _EFF, "fmax_gf10(0.0,", "(lambda _, b: b)(0.0,"),
    "efficiency: no upper end of the ramp": (("setup_ramp",), _EFF, "fmin_gf10(1.0,", "(lambda _, b: b)(1.0,"),
    "sum: level range of the drag group ignored": (_M, _SUM, "_loop_levels(nlev, *drag_levels)", "slice(0, nlev)"),
    "sum: level range of the radiation group ignored": (_M, _SUM, "_loop_levels(nlev, *radiation_levels)", "slice(0, nlev)"),
    "sum: order of two terms": (_M, _SUM, "+ schumann_runge + non_lte", "+ non_lte + schumann_runge"),
    "sum: cv/cp dropped": (_M, _SUM, "(longwave_scaling - 1.0) * _CV_OVER_CP", "(longwave_scaling - 1.0)"),
    "sum: whole short-wave rate added": (_M, _SUM, "(shortwave_efficiency - 1.0)", "shortwave_efficiency"),
    "exner: coupling factor dropped": (_X, _EX, "(factor * dtdt / temperature + ", "(dtdt / temperature + "),
    "exner: order with temperature only": (_X, _EX, "kappa * exner * factor * dtdt / temperature", "kappa * exner * (factor * dtdt / temperature)"),
    "exner: order with humidity only": (_X, _EX, "kappa * exner * dqvdt / (_INV_VTMPC1 + qv)\n", "kappa * exner * (dqvdt / (_INV_VTMPC1 + qv))\n"),
    "exner: qv missing in the denominator": (_X, _EX, "temperature + dqvdt / (_INV_VTMPC1 + qv)", "temperature + dqvdt / _INV_VTMPC1"),
    "loop: last level dropped": (_X, "_loop_levels", "slice(start_level - 1, end_level)", "slice(start_level - 1, end_level - 1)"),
    "vapour: excess subtracted (F6 repaired)": (_Q, _QV, "new_dm + stable_div", "new_dm - stable_div"),
    "vapour: no clip": (_Q, _QV, "jnp.where(clipped, -m, dm)", "dm"),
    "vapour: clipped part not in the column sum": (_Q, _QV, "total_dm + dm_k - created_k", "total_dm + dm_k"),
    "vapour: sum of the clipped changes": (_Q, _QV, "total_dm + dm_k - created_k", "total_dm + (dm_k - created_k)"),
    "vapour: no floor": (_Q, _QV, "jnp.where(total_m < _VAPOUR_FLOOR, _VAPOUR_FLOOR, total_m)", "total_m"),
    "vapour: clip at equality": (("qv_update_signed_zero",), _QV, "m < -dm", "m <= -dm"),
    "vapour: product order": (_Q, _QV, "dt * dqvdt[..., levels] * mass", "dt * (dqvdt[..., levels] * mass)"),
    "chain: heating without the drag group": (("chain",), _SUM, "if drag_levels is not None", "if False"),
}


def plant(name):
    """Change one function of the port in memory; returns the undo."""
    _, fn, old, new = MUTANTS[name]
    space, keep = vars(up), getattr(up, fn)
    src = inspect.getsource(keep)
    if old not in src or old == new:
        raise SystemExit(f"{name}: the text to change is not in {fn}")
    exec(compile("from __future__ import annotations\n" + src.replace(old, new), f"<mutant {name}>", "exec"), space)
    jax.clear_caches()                                       # else a jitted function that calls fn keeps the unchanged program

    def undo():
        space.update({fn: keep})
        jax.clear_caches()
    return undo


def run_mutants(bank):
    blind = []
    for name, (cases, *_) in MUTANTS.items():
        undo = plant(name)
        try:
            seen = [f"{c} {label}: {d}" for c in cases for label, d in compare(bank, c, first_only=True)[1].items()]
        finally:
            undo()
        print(f"  {name}: " + ("; ".join(seen)[:400] or "NOT SEEN"))
        if not seen:
            blind.append(name)
    print(f"RESULT mutants: {len(MUTANTS) - len(blind)} of {len(MUTANTS)} planted changes are seen -> "
          + ("ALL SEEN" if not blind else f"NOT SEEN {blind}"))
    return MISMATCH_EXIT if blind else 0


def measure(bank):
    """Distance to ICON over all compared calls with defined results, where the port is finite: in the unit of the result, against the
    largest value of the same column, and against the value itself where both are not 0.  Values that are not finite or 0 in the
    port only are counted apart; for the ion drag with the greatest height at which that happens."""
    for dtype in (np.float64, np.float32):
        for name, m in bank.meta.items():
            if name in ("constants", "chain", "vdfmol_small_pivot") or name in fx.NOT_FINITE:
                continue
            stats = {}
            for _, kw, out in bank.calls(name):
                if m["entry"] == "iondrag" and kw["solvar_type"] not in ACTIVITY or m["entry"] == "exner" and not (kw["use_temp"] or kw["use_qx"]):
                    continue
                got = run(m["entry"], kw, dtype)
                for k, icon in expected(m["entry"], kw, out).items():
                    if not icon.size:
                        continue
                    x, size = got[k].astype(np.float64), np.abs(icon)
                    fine = np.isfinite(x)
                    d, both = np.abs(np.where(fine, x, icon) - icon), fine & (x != 0.0) & (icon != 0.0)
                    peak = np.broadcast_to(size.max(axis=1, keepdims=True), icon.shape)
                    s = stats.setdefault(k, np.zeros(8))
                    s[:4] = np.maximum(s[:4], (d.max(), size.max(), (d[peak > 0.0] / peak[peak > 0.0]).max(initial=0.0),
                                               (d[both] / size[both]).max(initial=0.0)))
                    s[4:7] += (fine & (x == 0.0) & (icon != 0.0)).sum(), (~fine).sum(), icon.size
                    if m["entry"] == "iondrag" and not fine.all():
                        s[7] = max(s[7], (kw["pgeom1"] / kw["grav"])[kw["jcs"] - 1:kw["jce"]][~fine].max())
            for k, (d, top, of_max, of_self, lost, bad, n, height) in stats.items():
                print(f"MEASURE as shipped {dtype.__name__} {name} {k}: largest difference {d:.1e} (ICON's largest value {top:.1e}), {of_max:.1e} of the column's "
                      f"largest value, {of_self:.1e} of the value itself; {int(lost)} of {int(n)} values are 0 and ICON's are not, {int(bad)} not finite"
                      + (f", all below {height / 1.0e3:.1f} km" if height else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--measure", action="store_true")
    a = ap.parse_args()
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} numpy {np.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"glibc functions {not a.measure} node {platform.node()}")
    bank = Bank(a.bank)
    if a.measure:
        measure(bank)
        return 0
    vars(up).update({hook: glibc_hook(f, 1) for hook, f in HOOKS.items()})
    total, differences = np.zeros(3, int), 0
    for name in bank.meta:
        count, bad = compare(bank, name)
        for label, d in bad.items():
            print(f"  {name} {label}: {d}")
        total, differences = total + count, differences + len(bad)
        print(f"RESULT {name}: {COUNTS.format(*count)} -> " + ("BITWISE" if not bad else "NOT BITWISE"))
    print(f"RESULT port-vs-oracle: {COUNTS.format(*total)}, {differences} differences -> " + ("ALL BITWISE" if not differences else "NOT BITWISE"))
    if differences:
        return MISMATCH_EXIT
    return run_mutants(bank) if a.mutants else 0


if __name__ == "__main__":
    sys.exit(main())

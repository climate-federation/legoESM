"""Where, and why, the updraught of the IFS convection port ends (#2208).

``levels --out DIR``   the issue's five vertical grids, one synthetic column each,
    level by level: the test parcel of the trigger (CUBASEN) and the real
    updraught (CUASCN), then the same column with one term of the updraught
    scaled by a known factor.
``openifs --out DIR --build DIR [--era5 DIR...]``   OpenIFS itself on the same
    synthetic sounding at every level count, and the port against it.
``extract --out DIR --date YYYY-MM-DD``   the ERA5 model-level columns of one hour.
``columns --out DIR --era5 DIR...``   those ERA5 model-level columns on their own
    137 levels, on nested coarser grids, on CAM L32 and on CAM L32 with every
    layer split; type, cloud top, heating.  One file per grid.
``cost --out DIR --era5 DIR...``   wall time of the scheme on each of these grids.
``report --out DIR``   every grid of the columns part against L137.

Everything runs the full host wrapper (``ifs_faithful_convection``) and changes
nothing in it: spies return what CUBASEN and CUASCN hand to CUMASTRN, and a
scaled term is an argument or a module constant replaced in this process only.
Batch CPU job, ``JAX_ENABLE_X64=1``.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, suppress
import inspect
import json
import math
from pathlib import Path
import random
import subprocess
import timeit
from unittest.mock import patch
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics._ifs_thermo import lego_thermo
from legoesm.atmosphere.physics._shared import cam_fv_heights
from legoesm.atmosphere.physics.convection import _ifs_cuascent as ascent
from legoesm.atmosphere.physics.convection import _ifs_cumastrn as master
from legoesm.atmosphere.physics.convection import _ifs_faithful as host
from legoesm.atmosphere.physics.convection.config import BechtoldConfig
from legoesm.atmosphere.physics.convection.output import ConvectionOutput
from legoesm.core.fv3_mapz import map1_q2
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.grids.vertical import make_cam6_l32_levels
from scripts.data.prep_era5_ic import CDO, ERA5_ROOT
from scripts.plot.plot_ifs_ascent_vs_nlev import _cam_l32_column
from scripts.validate.oracle.bechtold_ifs import make_fixture as oracle
from scripts.validate.shared.ifs_column import _DX, _deep_column, _kwargs

# The switches of OpenIFS as written (the oracle's configuration); the default
# BechtoldConfig is what the deck config/amip/amip_ifs49r1.yaml runs.
OPENIFS = dict(ifs_hard_switches=True, ifs_shallow_nosupply="first_guess",
               ifs_openifs_cloud_top_fixer=True, ifs_enthalpy_correction="off")
# what can end the ascent (OpenIFS 8f6f722 cuascn.F90:698-726)
ENDS = ("kinetic energy", "overshoot limit", "no condensation", "mass flux")


# ---------------------------------------------------------------------------
# the port with its two stages exposed
# ---------------------------------------------------------------------------
def _with_stages(column, scale, base_buoyancy=False, trigger_freezing=1.0):
    """CUMASTRN for one column, returning the trigger's and the updraught's state
    in the (otherwise unused) ``koe_class_weights`` slot.  ``scale`` multiplies
    arguments of CUASCN by name (``entrorg``: organised entrainment of the
    updraught only).  ``base_buoyancy`` starts the updraught with the test parcel's
    buoyancy at the cloud base, where CUASCN counts zero.  ``trigger_freezing``
    multiplies the heat of freezing of the test parcel only."""
    def call(*args, **kwargs):
        seen = {}
        loop = jax.lax.fori_loop

        def keep_loop(lo, hi, body, init):
            out = loop(lo, hi, body, init)
            seen["loop"] = out                  # the outermost loop returns last
            return out

        def trigger(th, *a, **k):
            th = th._replace(RALFDCP=th.RALFDCP * trigger_freezing)
            with patch.object(jax.lax, "fori_loop", keep_loop):
                out = cubasen(th, *a, **k)
            # the search stops writing at the departure level it selects, so its
            # final state is the selected parcel (valid where the trigger is deep)
            st = seen.pop("loop")
            seen["trigger"] = dict(
                {n: out[n] for n in ("kcbot", "kctop", "kdpl", "ldcum")},
                w2=st["zwu2h"], buoy=st["zbuoh"], lu=st["zlu"], tu=st["ztu"])
            return out

        def keep_level(lo, hi, body, init):
            """What cuascn does not return: ZDMFEN (it returns PDMFEN, less the detrainment)
            and whether water condensed, the only case in which it writes ZBUO(JK)."""
            def level(i, st):
                jk = hi + 2 - i
                out = body(i, dict(st, zbuo=st["zbuo"].at[jk].set(jnp.inf)))
                b = out["zbuo"][jk]
                unwritten = jnp.isposinf(b)
                return dict(out, entrained=out["entrained"].at[jk].set(out["zdmfen"]),
                            condensed=out["condensed"].at[jk].set(~unwritten),
                            zbuo=out["zbuo"].at[jk].set(
                                jnp.where(unwritten, st["zbuo"][jk], b)))
            zero, k, th = jnp.zeros_like(init["pmfu"]), init["kcbot"], lego_thermo()
            if base_buoyancy:
                tv = init["ptenh"][k] * (1.0 + th.RETV * init["pqenh"][k])
                init = dict(init, zbuo=init["zbuo"].at[k].set(
                    seen["trigger"]["buoy"][k] * tv / th.RG))
            return loop(lo, hi, level, dict(init, entrained=zero, condensed=zero > 0.0))

        def updraught(*a, **k):
            x = inspect.signature(cuascn).bind(*a, **k).arguments
            x.update({n: x[n] * f for n, f in scale.items()})
            with patch.object(jax.lax, "fori_loop", keep_level):
                out = cuascn(**x)
            seen["ascent"] = dict(
                {n: out[n] for n in ("kcbot", "kctop", "ktype", "ldcum", "pmfu", "zbuo",
                                     "pkineu", "plu", "plrain", "ptu", "pdmfen", "entrained",
                                     "condensed", "ptenh", "pqenh", "pmfude_rate")},
                **{n: x[n] for n in ("paph", "pgeo", "pgeoh", "pten", "pqen", "pqsen")},
                entry_ktype=x["ktype"],
                tvenh=x["ptenh"] * (1.0 + x["th"].RETV * x["pqenh"]))
            return out

        cubasen, cuascn = master.cubasen, master.cuascn
        with patch.object(master, "cubasen", trigger), patch.object(master, "cuascn", updraught):
            out = column(*args, **kwargs)
        return out._replace(koe_class_weights=seen)
    return call


def ifs_geopotential(T, q_v, p_half):
    """Full-level geopotential as IFS forms it (gpgeo.F90: phi(lower half level) +
    alpha*R*Tv, alpha = 1 - p_up/dp*ln(p_lo/p_up)), which is CAM's finite-volume height.
    The wrapper takes the middle of the two half-level values, alpha = ln(p_lo/p_up)/2."""
    return tuple(lego_thermo().RG * z for z in cam_fv_heights(T, p_half, q_v))


def run(col, *, config=None, constant=None, scale=None, geopotential=None, **stages):
    """Host wrapper on a batch of columns.  Returns numpy trees (host output,
    CUMASTRN output, {"trigger", "ascent"}); the stage arrays keep the port's
    1-based padding (index = Fortran level).  ``config``: BechtoldConfig fields;
    ``constant``: module constants of the updraught port; ``scale``: factors on
    arguments of CUASCN; ``geopotential``: replaces the wrapper's function;
    ``stages``: see :func:`_with_stages`."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError("#2208 requires JAX_ENABLE_X64=1")
    cfg = BechtoldConfig(use_ifs_ascent=True, dx_m=_DX, **(config or {}))
    dt = _kwargs(1, 1)["dt"]

    def f(col):
        seen = {}
        cumastrn, column = host.cumastrn, master.cumastrn_column

        def keep(*a, **k):
            seen["o"] = cumastrn(*a, **k)
            return seen["o"]

        with ExitStack() as patches:
            patches.enter_context(patch.object(host, "cumastrn", keep))
            patches.enter_context(patch.object(master, "cumastrn_column",
                                               _with_stages(column, scale or {}, **stages)))
            if geopotential is not None:
                patches.enter_context(patch.object(host, "hydrostatic_geopotential", geopotential))
            for name, value in (constant or {}).items():
                patches.enter_context(patch.object(ascent, name, value))
            out, _ = host.ifs_faithful_convection(**col, dt=dt, config=cfg,
                                                  out_ctor=ConvectionOutput)
        o = seen["o"]
        return out, o._replace(koe_class_weights=None), o.koe_class_weights

    return jax.tree.map(np.asarray, jax.jit(f)(col))


def _host_kwargs(T, q, pf, ph, *, shf, lhf, land, omega=None, dT=None, dq=None):
    T, q, pf, ph = (jnp.asarray(a, jnp.float64) for a in (T, q, pf, ph))
    z = jnp.zeros_like(T)
    a = lambda x: z if x is None else jnp.asarray(x, jnp.float64)
    return dict(T=T, q_v=q, p_full=pf, p_half=ph, u=z, v=z,
                shf_w_m2=jnp.asarray(shf, jnp.float64), lhf_w_m2=jnp.asarray(lhf, jnp.float64),
                land_frac=jnp.asarray(land, jnp.float64), dT_dt_adv=z, dq_dt_adv=z,
                dT_dt_other=a(dT), dq_dt_other=a(dq), omega=a(omega))


def synthetic(name):
    """The issue's deep test sounding on one of its grids ('sigma L30', 'CAM L32')."""
    T, q, pf, ph = (_cam_l32_column() if name == "CAM L32"
                    else _deep_column(nlev=int(name.split("L")[-1])))
    kw = _kwargs(*T.shape)
    return _host_kwargs(T, q, pf, ph, shf=kw["shf_w_m2"], lhf=kw["lhf_w_m2"],
                        land=kw["land_frac"])


# ---------------------------------------------------------------------------
# OpenIFS itself on the same columns
# ---------------------------------------------------------------------------
def openifs(col, build, tag="2208"):
    """CUMASTRN of OpenIFS 8f6f722 (``oracle.x`` of oracle/bechtold_ifs/build.sh, legoESM
    constants) on the arrays the host wrapper hands to the port: {tag: (ncol, ...)}."""
    class Handed(Exception):
        pass

    x = {}

    def keep(*a, **k):
        x.update(inspect.signature(master.cumastrn).bind(*a, **k).arguments)
        raise Handed

    cfg = BechtoldConfig(use_ifs_ascent=True, dx_m=_DX, **OPENIFS)
    with patch.object(host, "cumastrn", keep), suppress(Handed):
        host.ifs_faithful_convection(**col, dt=oracle.DT, config=cfg, out_ctor=ConvectionOutput)
    for ours, theirs in (("plitot", "lit"), ("ptent", "dT_other"), ("ptenq", "dq_other"),
                         ("ptenta", "dT_adv"), ("ptenqa", "dq_adv")):
        x[theirs] = x[ours]
    names = [f"c{i}" for i in range(len(x["T"]))]
    x = {k: np.asarray(x[k]) for k in (*oracle.FULL, *oracle.HALF, "land", "ahfs", "qhfl", "pgaw")}
    dump = oracle.run_oracle(build, tag, dict(x, names=names), True, oracle.ARMS["L"])
    _, res = oracle.parse(dump, stages=("cubasen", "firstguess", "cuascn"))
    dump.unlink()
    out = {k: np.stack([res[n][k] for n in names]) for k in res[names[0]]}
    return {k: v[:, 0] if v.shape[1] == 1 else v for k, v in out.items()}


def port_against_openifs(col, w):
    """How many columns differ in type, base or top, and the largest error of the
    tendencies and fluxes over the largest OpenIFS value."""
    _, o, st = run(col, config=OPENIFS)
    t, cum = st["trigger"], w["LDCUM"] == 1
    differ = lambda ours, theirs, on: int(np.sum(np.where(on, ours, 0) != np.where(on, theirs, 0)))
    out = dict(ncol=len(cum), convecting=int(cum.sum()),
               ldcum=int(np.sum(o.ldcum != cum)), ktype=differ(o.ktype, w["KTYPE"], cum),
               kcbot=differ(o.kcbot, w["KCBOT"], cum), kctop=differ(o.kctop, w["KCTOP"], cum),
               trigger_kctop=differ(t["kctop"], w["cubasen.ICTOP0"], w["cubasen.LDCUM"] == 1))
    for ours, theirs in (("ptent", "PTENT"), ("ptenq", "PTENQ"), ("pmfu", "PMFU"),
                         ("plude", "PLUDE"), ("pmflxr", "PMFLXR")):
        out[theirs] = float(np.max(np.abs(getattr(o, ours) - w[theirs]))
                            / np.max(np.abs(w[theirs])))
    return out


def openifs_summary(col, w, i=0):
    """:func:`summary` of the OpenIFS result."""
    ph = np.asarray(col["p_half"])[i]
    lev = lambda k: float(ph[int(k) - 1]) / 100.0 if k >= 1 else None
    heat = np.sum((w["PTENT"][i] - np.asarray(col["dT_dt_other"])[i]) * np.diff(ph))
    cum = w["LDCUM"][i] == 1
    return dict(trigger_type=int(w["firstguess.KTYPE"][i]), trigger_base=lev(w["cubasen.KCBOT"][i]),
                trigger_top=lev(w["cubasen.ICTOP0"][i]), departure=lev(w["cubasen.IDPL"][i]),
                type=int(w["KTYPE"][i]) if cum else 0,
                base=lev(w["cuascn.KCBOT"][i]) if cum else None,
                top=lev(w["cuascn.KCTOP"][i]) if cum else None,
                heating_w_m2=float(heat) * constants.c_pd / constants.g)


# ---------------------------------------------------------------------------
# one column, level by level
# ---------------------------------------------------------------------------
def level_table(stages, i=0, *, constant=None):
    """Budget of the kinetic energy K = w**2/2 of a column that enters CUASCN as
    deep (cuascn.F90:647-667), from the departure level up to the first level
    without an updraught: K(jk) = K(jk+1)*(1-d)/(1+d) + g*dz*ZFACBUO*B/(1+d),
    d = min(1, (1+Z_CWDRAG)*E/max(RMFCMIN, M)), E the entrainment or, where there is none, the
    first-guess detrainment.  Exact switches only."""
    t, a = ({k: v[i] for k, v in stages[s].items()} for s in ("trigger", "ascent"))
    if a["entry_ktype"] != 1 or not t["ldcum"]:
        raise ValueError("level_table needs a column the trigger calls deep")
    const = lambda n: (constant or {}).get(n, getattr(ascent, n))
    th = lego_thermo()
    rows = []
    for jk in range(int(t["kdpl"]), 2, -1):
        z = lambda k: a["pgeoh"][k] / th.RG
        dz = z(jk) - z(jk + 1)
        row = dict(level=jk, p_hpa=a["paph"][jk] / 100.0, dz_m=dz,
                   trigger_buoy_k=t["buoy"][jk] * a["tvenh"][jk] / th.RG,
                   trigger_w2=t["w2"][jk], trigger_load_g_kg=1e3 * t["lu"][jk],
                   # cubasen.F90:489, the fraction mixed in over this layer
                   trigger_mixed=(ascent.ZMIX_DEEP * ascent.ENTRORG * dz * min(
                       1.0, (a["pqsen"][jk] / a["pqsen"][-1]) ** 3) if jk < t["kdpl"] else 0.0))
        if jk < a["kcbot"]:
            m1, k1 = a["pmfu"][jk + 1], a["pkineu"][jk + 1]
            if not m1 > 0.0:
                break
            en = a["entrained"][jk]
            first_guess = en - a["pdmfen"][jk]      # turbulent detrainment and the flux cap
            d = min(1.0, (1.0 + const("Z_CWDRAG")) * (en if en > 0.0 else first_guess)
                    / max(ascent.RMFCMIN, m1))
            tv = a["ptenh"][jk] * (1.0 + th.RETV * a["pqenh"][jk])
            mean_b = 0.5 * (a["zbuo"][jk] + a["zbuo"][jk + 1])
            work = th.RG * dz * const("ZFACBUO") * mean_b / tv / (1.0 + d)
            kept = k1 * (1.0 - d) / (1.0 + d)
            lapse = ((a["pten"][jk - 1] - a["pten"][jk])
                     / ((a["pgeo"][jk - 1] - a["pgeo"][jk]) / th.RG))
            row.update(
                buoy_k=a["zbuo"][jk],
                load_k=a["ptu"][jk] * (a["plu"][jk + 1] + a["plrain"][jk + 1]),
                # fractions of the mass flux from below; organised detrainment is the excess
                # of the total over the first guess
                entrained=en / m1, detrained=a["pmfude_rate"][jk] / m1,
                detrained_first_guess=first_guess / m1,
                mass_flux_ratio=a["pmfu"][jk] / m1, k_kept=kept, k_buoy=work, k=kept + work,
                k_port=a["pkineu"][jk],
                # the energy test is made only where water condenses
                ends=("" if a["pmfu"][jk] > 0.0 else
                      ENDS[2] if not a["condensed"][jk] else
                      ENDS[0] if kept + work <= 0.0 else
                      ENDS[1] if a["zbuo"][jk] <= ascent.ZBUO_TOP and lapse >= ascent.ZLAPSE_TOP
                      else ENDS[3]))
        rows.append({k: (v if isinstance(v, (int, str)) else float(v)) for k, v in row.items()})
        if row.get("ends"):
            break
    return rows


def end_reasons(stages, trigger_type):
    """Why the updraught ends in every column the trigger calls deep (1 + index in
    ENDS, 0 elsewhere), and the largest error of the rebuilt kinetic energy."""
    code, error = np.zeros(len(trigger_type), int), 0.0
    for i in np.flatnonzero(trigger_type == 1):
        rows = level_table(stages, i)
        code[i] = 1 + ENDS.index(rows[-1]["ends"]) if rows[-1].get("ends") else 0
        error = max([error] + [abs(r["k"] - r["k_port"]) for r in rows if r.get("ends") == ""])
    return code, error


def summary(o, stages, col, i=0):
    """Type, base and top [hPa] at the trigger and after the updraught; column heating."""
    t, a = stages["trigger"], stages["ascent"]
    ph = np.asarray(col["p_half"])[i] / 100.0
    lev = lambda k: float(ph[k - 1]) if k >= 1 else None
    dp = np.diff(np.asarray(col["p_half"])[i])
    heat = float(np.sum((o.ptent[i] - np.asarray(col["dT_dt_other"])[i]) * dp)
                 * constants.c_pd / constants.g)
    cum = bool(o.ldcum[i])
    return dict(trigger_type=int(a["entry_ktype"][i]), trigger_base=lev(int(t["kcbot"][i])),
                trigger_top=lev(int(t["kctop"][i])), departure=lev(int(t["kdpl"][i])),
                type=int(o.ktype[i]) if cum else 0, base=lev(int(a["kcbot"][i])) if cum else None,
                top=lev(int(a["kctop"][i])) if cum else None, heating_w_m2=heat)


SYNTHETIC = ("sigma L30", "sigma L32", "sigma L40", "sigma L60", "CAM L32")
LADDER = range(20, 141)     # level counts of the uniform sigma grid for OpenIFS itself
# one term of the updraught at a time, by a known factor; then the rules of the trigger's
# test parcel, one more in every arm: the full buoyancy work (cubasen.F90:556, the updraught
# a third), next to no mixing (:489 scales it with (qs/qs_surface)**3, the updraught with
# (qs/qs_base)**3), the buoyancy at the base counted, less condensate carried (:536)
BUOYANCY_X3 = {"ZFACBUO": 3.0 * ascent.ZFACBUO}
UNMIXED = {"entrorg": 0.01, "detrpen": 0.01}
LESS_LOAD = {"rprcon": 10.0, "zdnoprc": 0.1}    # two constants of one process
SCALED = {
    "as is": {},
    "entrainment x 0.25": dict(scale={"entrorg": 0.25}),
    "entrainment x 0.5": dict(scale={"entrorg": 0.5}),
    "entrainment x 2": dict(scale={"entrorg": 2.0}),
    "form drag off": dict(constant={"Z_CWDRAG": 0.0}),
    "rain conversion x 10, threshold x 0.1": dict(scale=LESS_LOAD),
    "buoyancy at the base": dict(base_buoyancy=True),
    "buoyancy work x 3": dict(constant=BUOYANCY_X3),
    "... and mixing x 0.01": dict(constant=BUOYANCY_X3, scale=UNMIXED),
    "... and buoyancy at the base": dict(constant=BUOYANCY_X3, scale=UNMIXED, base_buoyancy=True),
    "... and rain conversion x 10, threshold x 0.1": dict(
        constant=BUOYANCY_X3, scale=UNMIXED | LESS_LOAD, base_buoyancy=True),
    # the test parcel counts the heat of freezing twice (:540 and :546)
    "test parcel: heat of freezing x 0.5": dict(trigger_freezing=0.5),
    "test parcel: no heat of freezing": dict(trigger_freezing=0.0),
    "IFS full-level height": dict(geopotential=ifs_geopotential),
}


# the many-column arms: what the deck runs, OpenIFS as written, and OpenIFS with
# one term of the updraught scaled
COLUMN_ARMS = {
    "default": {},
    "openifs": dict(config=OPENIFS),
    "openifs, entrainment x 0.5": dict(config=OPENIFS, scale={"entrorg": 0.5}),
    "openifs, entrainment x 2": dict(config=OPENIFS, scale={"entrorg": 2.0}),
    "openifs, buoyancy work x 3": dict(config=OPENIFS, constant=BUOYANCY_X3),
    "openifs, rain conversion x 10, threshold x 0.1": dict(config=OPENIFS, scale=LESS_LOAD),
    "IFS full-level height": dict(geopotential=ifs_geopotential),
}


def _provenance():
    root = Path(__file__).resolve().parents[2]
    git = lambda *a: subprocess.check_output(["git", *a], cwd=root, text=True).strip()
    return dict(sha=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                jax=jax.__version__)


def main_levels(out_dir, only=None):
    out_dir = Path(out_dir)
    payload = dict(provenance=_provenance(), grids={})
    for name in only or SYNTHETIC:
        col = synthetic(name)
        g = payload["grids"][name] = dict(scaled={}, levels={})
        for label, kw in SCALED.items():
            _, o, st = run(col, config=OPENIFS, **kw)
            g["scaled"][label] = summary(o, st, col)
            if g["scaled"][label]["trigger_type"] == 1:
                g["levels"][label] = level_table(st, constant=kw.get("constant"))
        _, o, st = run(col)
        g["scaled"]["smooth default"] = summary(o, st, col)
        print(name, json.dumps(g["scaled"]), flush=True)
        for r in g["levels"]["as is"]:
            print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                  flush=True)
    (out_dir / "levels.json").write_text(json.dumps(payload, indent=1) + "\n")


# ---------------------------------------------------------------------------
# many columns
# ---------------------------------------------------------------------------
def layer_means(x, src, dst):
    """Mass-weighted means of ``x`` (ncol, n) on the layers between the interfaces
    ``dst`` [Pa]; ``src`` must cover them.  Conserves sum(x*dp) over ``dst``."""
    if np.any(src[:, 0] > dst[:, 0]) or np.any(src[:, -1] < dst[:, -1]):
        raise ValueError("the source column does not cover the target layers")
    total = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x * np.diff(src, axis=1), axis=1)], 1)
    return np.stack([np.diff(np.interp(d, s, t)) / np.diff(d)
                     for d, s, t in zip(dst, src, total)])


def split_layers(x, src, n):
    """``x`` on every layer of ``src`` cut into ``n`` equal-pressure parts: FV3's
    monotone parabolic reconstruction (``map1_q2``, kord 9), which keeps the mean
    of every layer.  Returns (x, interfaces)."""
    ncol, k = x.shape
    w = np.arange(n) / n
    dst = (src[:, :-1, None] * (1.0 - w) + src[:, 1:, None] * w).reshape(ncol, k * n)
    dst = np.concatenate([dst, src[:, -1:]], axis=1)
    pad = lambda a: jnp.concatenate([jnp.zeros((ncol, 1)), jnp.asarray(a)], axis=1)
    out, ok = map1_q2(pad(src), pad(x), pad(dst), pad(np.diff(dst, axis=1)), k, k * n, 0, 9,
                      0.0, return_ok=True)
    if not bool(jnp.all(ok)):
        raise RuntimeError("split_layers: unbracketed interface")
    return np.asarray(out)[:, 1:], dst


def main_extract(folder, date, hour, n=1000):
    """``n`` columns of the hourly ERA5 model-level analysis (DKRZ pool): the grid points
    nearest to points drawn uniformly on the sphere between 60S and 60N (seed = date)."""
    folder = Path(folder)
    draw, edge = random.Random(int(date.replace("-", ""))), math.sin(math.radians(60.0))
    lat = [math.degrees(math.asin(draw.uniform(-edge, edge))) for _ in range(n)]
    lon = [draw.uniform(0.0, 360.0) for _ in range(n)]
    points = folder / "points.txt"
    row = lambda a: "\n".join(f"{v:.4f}" for v in a)
    points.write_text(f"gridtype = unstructured\ngridsize = {n}\nxunits = degrees\n"
                      f"yunits = degrees\nxvals =\n{row(lon)}\nyvals =\n{row(lat)}\n")
    when = f"-seldate,{date}T{hour:02d}:00:00"
    # temperature, pressure velocity and ln(ps) are stored as spectral coefficients
    jobs = {c: [op, when, f"ml/an/1H/{c}/E5ml00_1H_{date}_{c}.grb"] for c, op in (
        ("130", "-sp2gpl"), ("133", "-setgridtype,regular"), ("135", "-sp2gpl"),
        ("152", "-sp2gpl"))}
    jobs.update({c: ["-setgridtype,regular", when, f"sf/fc/1H/{c}/E5sf12_1H_{date}_{c}.grb"]
                 for c in ("146", "147")})
    jobs["172"] = ["-setgridtype,regular", "sf/an/IV/172/E5sf00_IV_INVARIANT_172.grb"]
    for code, (*ops, path) in jobs.items():
        subprocess.run([CDO, "-s", "-f", "nc4", "-b", "F64", f"-remapnn,{points}", *ops,
                        str(ERA5_ROOT / path), str(folder / f"v{code}.nc")], check=True)


def read_era5(folder):
    """The columns :func:`main_extract` wrote (one variable per file)."""
    import xarray as xr
    v = {}
    for f in sorted(Path(folder).glob("v*.nc")):
        with xr.open_dataset(f) as ds:
            name = max(ds.data_vars, key=lambda n: ds[n].size)
            v[f.stem[1:]] = np.asarray(ds[name].values, np.float64).squeeze()
            if "hyai" in ds:
                v["a"], v["b"] = np.asarray(ds["hyai"]), np.asarray(ds["hybi"])
                v["hour"] = ds["time"].values.astype("datetime64[h]")
    ps = np.exp(v["152"])
    ph = v["a"] + v["b"] * ps[:, None]
    ph[:, 0] = 1.0                      # the IFS top is 0 Pa; log(p) needs a positive one
    hour = 3600.0                       # hourly accumulations [J m-2], downward positive
    return dict(T=v["130"].T, q=np.maximum(v["133"].T, 0.0), omega=v["135"].T, ph=ph,
                hour=np.repeat(v["hour"], len(ps)),
                shf=-v["146"] / hour, lhf=-v["147"] / hour, land=(v["172"] > 0.5) * 1.0)


def supply(c, ph, depth_pa=6000.0):
    """The surface heat fluxes as a uniform tendency of the lowest ``depth_pa``: a
    stand-in for the vertical-diffusion tendency IFS hands to CUMASTRN, equal in
    the column integral on every grid."""
    th = lego_thermo()
    top = ph[:, -1:] - depth_pa
    frac = np.clip(ph[:, 1:] - np.maximum(ph[:, :-1], top), 0.0, None) / depth_pa
    per_area = th.RG * frac / np.diff(ph, axis=1)
    return c["shf"][:, None] * per_area / th.RCPD, c["lhf"][:, None] * per_area / th.RLVTT


def grids(c):
    """{name: (T, q, omega, interfaces)}: the ERA5 column (L137), every 2nd, 3rd and
    4th interface of it counted from the surface, and the model top (L69, L46, L35),
    CAM L32, and CAM L32 with every layer split in 2 or 4."""
    ph, k = c["ph"], c["T"].shape[1]
    out = {f"L{k}": (c["T"], c["q"], c["omega"], ph)}
    means = lambda dst: tuple(layer_means(c[n], ph, dst) for n in ("T", "q", "omega")) + (dst,)
    for n in (2, 3, 4):
        idx = np.unique(np.concatenate([[0], np.arange(k, 0, -n)]))
        out[f"L{len(idx) - 1}"] = means(ph[:, idx])
    cam = make_cam6_l32_levels()
    dst = np.asarray(cam.A_half) * cam.p_ref + np.asarray(cam.B_half) * ph[:, -1:]
    out["CAM L32"] = T, q, om, _ = means(dst)
    for n in (2, 4):
        (tn, pn), (qn, _) = split_layers(T, dst, n), split_layers(q, dst, n)
        out[f"CAM L32 x{n}"] = tn, qn, np.repeat(om, n, axis=1), pn
    return out


def on_grid(c, g):
    T, q, omega, ph = g
    dT, dq = supply(c, ph)
    return _host_kwargs(T, q, 0.5 * (ph[:, 1:] + ph[:, :-1]), ph, shf=c["shf"], lhf=c["lhf"],
                        land=c["land"], omega=omega, dT=dT, dq=dq)


def column_statistics(col, host_out, o, stages):
    """One value per column: types, bases and tops [hPa], heating [W m-2], rain [mm/day]."""
    ph = np.asarray(col["p_half"]) / 100.0
    pick = lambda k: np.where(k >= 1, np.take_along_axis(
        ph, np.clip(k - 1, 0, ph.shape[1] - 1)[:, None], 1)[:, 0], np.nan)
    t, a = stages["trigger"], stages["ascent"]
    ktype = np.where(o.ldcum, o.ktype, 0)
    nan = lambda x: np.where(o.ldcum, x, np.nan)
    first = np.where(t["ldcum"], a["entry_ktype"], 0)
    dp = np.diff(np.asarray(col["p_half"]), axis=1)
    return dict(
        type=ktype, trigger_type=first, departure=pick(t["kdpl"]), base=nan(pick(o.kcbot)),
        top=nan(pick(o.kctop)), trigger_base=np.where(first > 0, pick(t["kcbot"]), np.nan),
        trigger_top=np.where(first > 0, pick(t["kctop"]), np.nan),
        # one layer above the updraught's top: the level the trigger would call top
        next_top=nan(pick(np.maximum(o.kctop - 1, 1))),
        heating=np.sum(host_out.dT_dt * dp, axis=1) * constants.c_pd / constants.g,
        rain=(o.pmflxr[:, -1] + o.pmflxs[:, -1]) * 86400.0)     # kg m-2 s-1 -> mm/day


def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def read_folders(folders):
    parts = [read_era5(f) for f in folders]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main_openifs(out_dir, build, folders):
    """OpenIFS itself on the synthetic sounding at every level count, and the port
    (exact switches) against it on the issue's grids and on the ERA5 columns."""
    out_dir = Path(out_dir)
    rows, port, reference = [], {}, {}
    for n in LADDER:
        col = synthetic(f"sigma L{n}")
        rows.append(dict(nlev=n, **openifs_summary(col, openifs(col, build))))
        print(json.dumps(rows[-1]), flush=True)
    cases = {name: synthetic(name) for name in SYNTHETIC}
    if folders:
        c = read_folders(folders)
        for name, g in grids(c).items():
            # every column on the deck's grid, every 8th elsewhere (the dump is text)
            step = 1 if name == "CAM L32" else 8
            cases[f"ERA5 {name}"] = on_grid({k: v[::step] for k, v in c.items()},
                                            [a[::step] for a in g])
    for name, col in cases.items():
        w = openifs(col, build)
        port[name] = port_against_openifs(col, w)
        if name in SYNTHETIC:
            reference[name] = dict(openifs_summary(col, w),
                                   kinetic_energy=w["cuascn.ZKINEU"][0].tolist())
        print(name, json.dumps(port[name]), flush=True)
    (out_dir / "openifs.json").write_text(json.dumps(
        dict(provenance=_provenance(), rows=rows, port=port), indent=1) + "\n")
    # the reference of tests/validate/test_ifs_updraught_top_2208.py
    (out_dir / "bechtold_ifs_2208.json").write_text(json.dumps(
        {name: reference[name] for name in SYNTHETIC}, indent=1) + "\n")


def main_columns(out_dir, folders, only=None):
    out_dir = Path(out_dir)
    c = read_folders(folders)
    for name, g in grids(c).items():
        if only and name not in only:
            continue
        col, res = on_grid(c, g), {}
        for label, kw in COLUMN_ARMS.items():
            host_out, o, stages = run(col, **kw)
            s = column_statistics(col, host_out, o, stages)
            if label == "openifs":
                s["ends"], error = end_reasons(stages, s["trigger_type"])
                print(name, "largest error of the rebuilt K %.1e m2/s2" % error, flush=True)
            res.update({f"{label}|{k}": v for k, v in s.items()})
            print(name, label, "types", np.bincount(s["type"], minlength=4), "at the trigger",
                  np.bincount(s["trigger_type"], minlength=4), "mean heating %.3f W/m2"
                  % s["heating"].mean(), flush=True)
        np.savez_compressed(out_dir / f"columns_{slug(name)}.npz", grid=name,
                            nlev=g[0].shape[1], provenance=json.dumps(_provenance()),
                            hours=np.unique(c["hour"]).astype(str),
                            sample=zlib.crc32(b"".join(c[k].tobytes() for k in sorted(c))), **res)


REFERENCE = "L137"


def read_columns(out_dir):
    """{grid: {arm: {statistic: array}}}, {grid: level count} and the hours of the
    columns part."""
    data, nlev, sample = {}, {}, {}
    for f in sorted(Path(out_dir).glob("columns_*.npz")):
        with np.load(f) as z:
            name = str(z["grid"])
            nlev[name], sample[name] = int(z["nlev"]), int(z["sample"])
            data[name], hours = {}, z["hours"].tolist()
            for key in z.files:
                if "|" in key:
                    arm, stat = key.split("|")
                    data[name].setdefault(arm, {})[stat] = z[key]
    if len(set(sample.values())) != 1:
        raise ValueError(f"the grids were run on different columns: {sample}")
    return data, nlev, hours


def compare_columns(s, ref):
    """What one grid gives for the same columns, next to the reference grid."""
    deep, rdeep = s["type"] == 1, ref["type"] == 1
    trig = s["trigger_type"] == 1
    lost = trig & ~deep
    # deep if the top were counted as the trigger counts it: the first level without
    # an updraught instead of the last level with one
    one_layer = lost & (s["type"] > 0) & (s["base"] - s["next_top"] >= master.RDEPTHS / 100.0)
    # no updraught at all in the end, so no depth to compare
    died = lost & (s["type"] == 0)
    more = lost & ~one_layer & ~died
    both = deep & rdeep
    ends = {} if "ends" not in s else dict(ends=dict(zip(
        ("not named",) + ENDS, np.bincount(s["ends"][trig], minlength=1 + len(ENDS)).tolist())))
    q = lambda x: [float(v) for v in np.percentile(x, (25, 50, 75))] if x.size else None
    return ends | dict(
        types=np.bincount(s["type"], minlength=4).tolist(),
        trigger_types=np.bincount(s["trigger_type"], minlength=4).tolist(),
        trigger_deep_lost=int(lost.sum()), lost_by_one_layer=int(one_layer.sum()),
        lost_by_more=int(more.sum()), lost_no_convection=int(died.sum()),
        deep_in_both=int(both.sum()), reference_deep_not_deep=dict(
            trigger=int(np.sum(rdeep & ~deep & ~trig)), one_layer=int(np.sum(rdeep & one_layer)),
            more_than_one_layer=int(np.sum(rdeep & more)),
            no_convection=int(np.sum(rdeep & died))),
        deep_not_in_reference=int(np.sum(deep & ~rdeep)),
        same_type=float(np.mean(s["type"] == ref["type"])),
        deep_top_hpa=q(s["top"][deep]), top_minus_reference_hpa=q((s["top"] - ref["top"])[both]),
        heating_w_m2=float(s["heating"].mean()), rain_mm_day=float(s["rain"].mean()),
        # share of each final type in the mean heating [W m-2]
        heating_by_type_w_m2=(np.bincount(s["type"], weights=s["heating"], minlength=4)
                              / s["type"].size).tolist(),
        heating_reference_deep_w_m2=float(s["heating"][rdeep].mean()),
        heating_rms_difference_w_m2=float(np.sqrt(np.mean((s["heating"] - ref["heating"]) ** 2))),
        heating_correlation=float(np.corrcoef(s["heating"], ref["heating"])[0, 1]))


def main_cost(out_dir, folders):
    """Wall time of the scheme on every grid: all columns in one compiled call."""
    c, wall = read_folders(folders), {}
    cfg = BechtoldConfig(use_ifs_ascent=True, dx_m=_DX)
    f = jax.jit(lambda col: host.ifs_faithful_convection(
        **col, dt=oracle.DT, config=cfg, out_ctor=ConvectionOutput)[0].dT_dt)
    for name, g in grids(c).items():
        col = on_grid(c, g)
        f(col).block_until_ready()              # compiles
        wall[name] = min(timeit.repeat(lambda: f(col).block_until_ready(), number=1, repeat=5))
        print(name, "%.3f s for %d columns" % (wall[name], len(c["ph"])), flush=True)
    (Path(out_dir) / "cost.json").write_text(json.dumps(
        dict(provenance=_provenance(), seconds=wall), indent=1) + "\n")


def main_report(out_dir):
    data, nlev, hours = read_columns(out_dir)
    ref = data[REFERENCE]
    out = {g: {a: compare_columns(s, ref["openifs" if a.startswith("openifs") else "default"])
               for a, s in arms.items()} for g, arms in data.items()}
    for g, arms in data.items():
        out[g]["IFS full-level height, against this grid's default"] = compare_columns(
            arms["IFS full-level height"], arms["default"])
    for g in sorted(out, key=nlev.get):
        for a, r in out[g].items():
            print(f"{g:12s} {a}", json.dumps(r).replace('"', ""), flush=True)
    (Path(out_dir) / "report.json").write_text(json.dumps(
        dict(hours=hours, nlev=nlev, grids=out), indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=("levels", "openifs", "extract", "columns", "cost",
                                          "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--era5", nargs="+", default=[])
    ap.add_argument("--only", nargs="+", help="grid names of the levels or the columns part")
    ap.add_argument("--build", help="folder with oracle.x (oracle/bechtold_ifs/build.sh)")
    ap.add_argument("--date", help="YYYY-MM-DD of the extract part")
    ap.add_argument("--hour", type=int, default=12, help="UTC hour of the extract part")
    a = ap.parse_args(argv)
    set_policy(PrecisionPolicy.fp64())      # x64 alone leaves the vertical grids in float32
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.part == "levels":
        main_levels(a.out, a.only)
    elif a.part == "extract":
        main_extract(a.out, a.date, a.hour)
    elif a.part == "openifs":
        main_openifs(a.out, a.build, a.era5)
    elif a.part == "cost":
        main_cost(a.out, a.era5)
    elif a.part == "report":
        main_report(a.out)
    else:
        main_columns(a.out, a.era5, a.only)


if __name__ == "__main__":
    main()

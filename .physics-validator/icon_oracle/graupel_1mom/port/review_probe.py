"""Measurements for the codex/GLM review of a28f3704a4 (ICON graupel port).

Each block prints ``RESULT <finding> ...`` lines; no verdicts.

    python review_probe.py FIXTURE_DIR --lib LIBORACLE --input INPUT_NC

* instrumented copy of ``icon_graupel`` (source patched to also return
  intermediates); control: its standard outputs must be bitwise equal to the
  unpatched module's (hard and all-default);
* glm_F1: ice-sink ratio R = (simelt + limited cold ice sinks) / zsimax_cap per
  cell, and pre-clip negatives of qi/qr/qs/qg;
* codex_C1: snow deposition above its cap ``zsvmax - zsvidep`` (rate > 0);
* codex_C2: fractional below-cloud homogeneous-freezing weight; exact
  ``qv + qc == qsat_w`` cells;
* codex_C3: non-finite gradients, real ICON input (x64) and tiny qc + qr
  (float32 1e-25, x64 1e-200);
* codex_C4: zero-scale vapour / cloud-water clips (qv == 0; qc == 0 with zero
  tendency) and their gradient;
* codex_C5: rain-N0 flag mismatch between coefficients and kernel;
* codex_C6: empty horizontal slice in the oracle (ivstart > ivend);
* codex_C7: per field, the VJP at the default vs the same with that field hard,
  on the test's columns (zero difference = the field contributes no derivative).
"""
import argparse
import sys
import json
import types
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import smooth_gaps as sg  # noqa: E402
from compare_port import OUT_KEYS  # noqa: E402

HARD = ig.ICON_GRAUPEL_HARD_LIMIT
DEF = sg.default_widths()

_PATCHES = [
    ("    zero = jnp.zeros_like(tg)\n", "    zero = jnp.zeros_like(tg)\n    _D = {}\n"),
    ("    ssdep_c = w(sw.gt(\"comparison_rel_width\", ssdep_c > 0.0, ssdep_c, ssd_scale), ssdep_c * reduce_dep, ssdep_c)\n",
     "    ssdep_c = w(sw.gt(\"comparison_rel_width\", ssdep_c > 0.0, ssdep_c, ssd_scale), ssdep_c * reduce_dep, ssdep_c)\n"
     "    _D['ss_pre'] = ssdep_c\n"),
    ("    ssdep_c = _snow_dep_cap(sw, ssdep_c, zsvmax, zsvidep)\n",
     "    ssdep_c = _snow_dep_cap(sw, ssdep_c, zsvmax, zsvidep)\n"
     "    _D['ss_capped'] = ssdep_c\n    _D['ss_cap'] = zsvmax - zsvidep\n"),
    ("              zsimax / sw.safe(den, den > 0.0), 0.0)\n",
     "              zsimax / sw.safe(den, den > 0.0), 0.0)\n    _D['zcorr_i'] = _wt(zcorr)\n"),
    ("    out = dict(qr=max0(qrg)",
     "    _D.update(simelt=simelt, zsimax=zsimax, siau=siau, sagg=sagg, sagg2=sagg2, sicri=sicri,\n"
     "              zsvisub=zsvisub, A=zzai * z1orhog * zdtr, qi_pre=(zzai * z1orhog + zqit * zdt) * zimi,\n"
     "              qr_pre=(zzar * z1orhog + zqrt * zdt) * zimr, qs_pre=(zzas * z1orhog + zqst * zdt) * zims,\n"
     "              qg_pre=(zzag * z1orhog + zqgt * zdt) * zimg, l6=_wt(l6),\n"
     "              hom6=_wt(_and(l6, _not(t_gt_thn))), homgate=_wt(_and(llqr, _not(t_gt_thn))),\n"
     "              eqsat=(qvg + qcg) == zqvsw, zqvsi=zqvsi, zqvsw=zqvsw, qvin=qvg, qcin=qcg, tin=tg,\n"
     "              zsvidep=zsvidep, qv_pre=qv_new, qc_pre=qc_new, zqct=zqct, zqvt=zqvt, cold=_wt(cold))\n"
     "    out = dict(qr=max0(qrg)"),
    ("    return new, out\n", "    return new, dict(out, **_D)\n"),
]


def instrumented(extra=()):
    src = Path(ig.__file__).read_text()
    for a, b in list(_PATCHES) + list(extra):
        if src.count(a) != 1:
            raise RuntimeError(f"patch anchor found {src.count(a)} times: {a[:60]!r}")
        src = src.replace(a, b)
    mod = types.ModuleType("icon_graupel_instr")
    mod.__file__ = ig.__file__
    exec(compile(src, ig.__file__ + "[instrumented]", "exec"), mod.__dict__)
    return mod


def columns_out(mod, arrays, init, opts, widths):
    """``icon_graupel``'s column pass (lines c = ...; vmap(_column)) returning every key."""
    st = sg.static_of(init, opts)
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f = ig.IconGraupelFields(**{k: jnp.asarray(arrays[k]) for k in ig.IconGraupelFields._fields})
    sw = mod._Switches(widths)

    @jax.jit
    def go(f, coefs, zdt, qi0, qc0):
        c = {k: jnp.asarray(v, dtype=f.t.dtype) for k, v in coefs.items()}
        c.update(zdt=jnp.asarray(zdt, f.t.dtype), qi0=jnp.asarray(qi0, f.t.dtype), qc0=jnp.asarray(qc0, f.t.dtype))
        c["zdtr"] = 1.0 / c["zdt"]
        c["z_heat_cap_r"] = c["cvdr"] if st["l_cv"] else c["cpdr"]
        o = dict(lvariable_lh=st["ithermo_water"] != 0, lvariable_rain_n0=st["lvariable_rain_n0"],
                 use3dcdnc=st["use3dcdnc"], ldass_lhn=st["ldass_lhn"])
        cs, ks = slice(st["iv_start"], st["iv_end"]), slice(st["k_start"], None)
        col = {k: getattr(f, k)[cs, ks] for k in ("t", "p", "rho", "dz", "qv", "qc", "qi", "qr",
                                                  "qs", "qg", "zninc", "qnc3d", "qrsflux")}
        col["qnc"] = jnp.broadcast_to(f.qnc[cs, None], col["t"].shape)
        return jax.vmap(lambda cl: mod._column(c, o, sw, cl))(col)
    out = go(f, coefs, opts["zdt"], opts["qi0"], opts["qc0"])
    return {k: np.asarray(v) for k, v in out.items()}


def control(mod, fdir):
    """The instrumented column pass must reproduce the module's state outputs bitwise."""
    arrays, init, opts = _case(fdir, "base")
    for tag, wd in (("hard", HARD), ("default", DEF)):
        ref = sg.run(arrays, init, opts, wd)
        out = columns_out(mod, arrays, init, opts, wd)
        ok = all(np.array_equal(out[k], ref[k]) for k in ("t", "qv", "qc", "qi", "qr", "qs", "qg"))
        print(f"RESULT control instrumented-column-pass-vs-module base {tag}: {'BITWISE' if ok else 'DIFFERS'}")


def _case(fdir, name):
    for n, arrays, init, opts in sg.cases(fdir):
        if n == name:
            return {k: v for k, v in arrays.items() if k in ig.IconGraupelFields._fields}, init, opts
    raise KeyError(name)


def ice_and_caps(mod, fdir):
    for name, arrays, init, opts in sg.cases(fdir):
        for tag, wd in (("hard", HARD), ("default", DEF)):
            o = columns_out(mod, arrays, init, opts, wd)
            sinks = o["simelt"] + o["zcorr_i"] * o["zsvisub"] + o["siau"] + o["sagg"] + o["sagg2"] + o["sicri"]
            a = o["A"]
            m = a > 0
            r = np.where(m, sinks / np.where(m, a, 1.0), 0.0)
            band = m & (o["cold"] > 0) & (o["cold"] < 1)
            neg = {q: int((o[f"{q}_pre"] < 0).sum()) for q in ("qi", "qr", "qs", "qg")}
            print(f"RESULT glm_F1 {name} {tag}: max R {r.max():.6e} (cells R>1+1e-12: {int((r > 1 + 1e-12).sum())}; "
                  f"T-band cells {int(band.sum())}, max R there {r[band].max() if band.any() else 0.0:.6e}); "
                  f"pre-clip negatives {neg}")
            pos = o["ss_capped"] > 0
            exc = np.where(pos, o["ss_capped"] - np.maximum(o["ss_cap"], 0.0), 0.0)
            ov = exc > 0
            ss = np.maximum(o["qvin"] - o["zqvsi"], 1e-300)
            dt = opts["zdt"]
            print(f"RESULT codex_C1 {name} {tag}: snow-dep cells above cap {int(ov.sum())} of {int(pos.sum())} "
                  f"depositing; max excess*dt {float((exc * dt).max()):.3e} kg/kg, "
                  f"max excess*dt/(qv-qsat_i) {float(np.where(ov, exc * dt / ss, 0).max()):.3e}")
            frac = (o["hom6"] > 0) & (o["hom6"] < 1)
            print(f"RESULT codex_C2 {name} {tag}: rain at T<zthn {int((o['homgate'] > 0).sum())}, "
                  f"freezing weight fractional {int(frac.sum())}, exactly 1 {int((o['hom6'] >= 1).sum())}, "
                  f"exact qv+qc==qsat_w cells (any) {int(o['eqsat'].sum())}")
            zq = o["qvin"] == 0
            zc = (o["qcin"] == 0) & (o["zqct"] == 0)
            print(f"RESULT codex_C4 {name} {tag}: qv==0 cells {int(zq.sum())}; qc==0 with zero qc tendency "
                  f"{int(zc.sum())} of {zc.size}")


def grad_nan(fdir, input_nc):
    sys.path.insert(0, str(HERE.parent))
    import oracle as orc
    st_keys = ("t", "qv", "qc", "qi", "qr", "qs", "qg")
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    m = meta["icon_input_graupel_2"]
    arrays = {k: v for k, v in orc.driver_arrays(orc.read_driver_input(input_nc)).items()
              if k in ig.IconGraupelFields._fields}
    cases = [("icon_input x64", arrays, m["init"], m["opts"], None)]
    base = _case(fdir, "base")
    sub = {k: v[:8] for k, v in base[0].items()}
    for dt_, tiny in ((np.float64, 1e-200),):
        a = {k: np.asarray(v, dtype=dt_) for k, v in sub.items()}
        a["qc"] = a["qc"].copy()
        a["qr"] = a["qr"].copy()
        a["qc"][:, 3] = tiny
        a["qr"][:, 3] = 0.0
        cases.append((f"base8 qc={tiny:g} qr=0 lev3 {np.dtype(dt_).name}", a, base[1], dict(base[2], ivend=8), 3))
    for label, arr, init, opts, lev in cases:
        coefs = ig.icon_graupel_coefficients(sg.config_of(init))
        st = sg.static_of(init, opts)
        f0 = {k: jnp.asarray(v) for k, v in arr.items()}

        def loss(d):
            f = ig.IconGraupelFields(**dict(f0, **{k: f0[k] + d[k] for k in st_keys}))
            out = ig.icon_graupel(f, coefs, zdt=opts["zdt"], qi0=opts["qi0"], qc0=opts["qc0"], widths=DEF, **st)
            return sum(jnp.sum(getattr(out, k)) for k in st_keys) + jnp.sum(out.prr_gsp + out.prs_gsp)
        d0 = {k: jnp.zeros_like(f0[k]) for k in st_keys}
        fwd = float(jax.jit(loss)(d0))
        g = jax.jit(jax.grad(loss))(d0)
        bad = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in g.items()}
        extra = ""
        if lev is not None:
            extra = f"; dqc_out/dqc_in at lev {lev}: {np.asarray(g['qc'])[:, lev][:3]}"
        print(f"RESULT codex_C3 {label}: forward finite {np.isfinite(fwd)}; non-finite grad cells {bad}{extra}")


_GUARDS = {
    "G1_tau": ("        ok = qcr > 0.0\n", "        ok = (qcr > 0.0) & _on(sb)\n"),
    "G2_qc_limiter": ("        zcorr = jnp.where(den > 0.0, zscmax / jnp.where(den > 0.0, den, 1.0), 1.0)\n",
                      "        _okd = (den > 0.0) & _on(llqc)\n"
                      "        zcorr = jnp.where(_okd, zscmax / jnp.where(_okd, den, 1.0), 1.0)\n"),
}


def localize(fdir, input_nc):
    """Non-finite gradient count on the real ICON input with candidate guards applied."""
    import oracle as orc
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    m = meta["icon_input_graupel_2"]
    arrays = {k: v for k, v in orc.driver_arrays(orc.read_driver_input(input_nc)).items()
              if k in ig.IconGraupelFields._fields}
    st_keys = ("t", "qv", "qc", "qi", "qr", "qs", "qg")
    coefs = ig.icon_graupel_coefficients(sg.config_of(m["init"]))
    st = sg.static_of(m["init"], m["opts"])
    f0 = {k: jnp.asarray(v) for k, v in arrays.items()}
    sub = np.abs(np.asarray(arrays["qc"]))
    print(f"RESULT codex_C3 icon_input qc: cells 0<qc<1e-154 {int(((sub > 0) & (sub < 1e-154)).sum())}, "
          f"subnormal {int(((sub > 0) & (sub < 2.2250738585072014e-308)).sum())}", flush=True)
    for label, keys in (("none", ()), ("G1", ("G1_tau",)), ("G2", ("G2_qc_limiter",)), ("G1+G2", ("G1_tau", "G2_qc_limiter"))):
        mod = instrumented([_GUARDS[k] for k in keys])

        def loss(d):
            f = ig.IconGraupelFields(**dict(f0, **{k: f0[k] + d[k] for k in st_keys}))
            out = mod.icon_graupel(f, coefs, zdt=m["opts"]["zdt"], qi0=0.0, qc0=0.0, widths=DEF, **st)
            return sum(jnp.sum(getattr(out, k)) for k in st_keys) + jnp.sum(out.prr_gsp + out.prs_gsp)
        d0 = {k: jnp.zeros_like(f0[k]) for k in st_keys}
        g = jax.jit(jax.grad(loss))(d0)
        bad = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in g.items()}
        fwd = mod.icon_graupel(ig.IconGraupelFields(**f0), coefs, zdt=m["opts"]["zdt"], qi0=0.0, qc0=0.0,
                               widths=DEF, **st)
        ref = ig.icon_graupel(ig.IconGraupelFields(**f0), coefs, zdt=m["opts"]["zdt"], qi0=0.0, qc0=0.0,
                              widths=DEF, **st)
        same = all(np.array_equal(np.asarray(getattr(fwd, k)), np.asarray(getattr(ref, k)))
                   for k in ig.IconGraupelFields._fields)
        print(f"RESULT codex_C3 localize guards={label}: non-finite grad cells {bad}; forward bitwise vs module {same}",
              flush=True)


def zero_clip_grad(fdir):
    """d qv_out / d qv_in at a cell with qv = 0 (additive perturbation, default widths)."""
    base = _case(fdir, "base")
    a = {k: np.asarray(v[:2]).copy() for k, v in base[0].items()}
    for q in ("qc", "qi", "qr", "qs", "qg"):
        a[q][:, :] = 0.0
    a["qv"][:, 5] = 0.0
    init, opts = base[1], dict(base[2], ivend=2)
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    st = sg.static_of(init, opts)
    f0 = {k: jnp.asarray(v) for k, v in a.items()}

    def qv5(d, q):
        f = ig.IconGraupelFields(**dict(f0, **{q: f0[q] + d}))
        return ig.icon_graupel(f, coefs, zdt=opts["zdt"], qi0=0.0, qc0=0.0, widths=DEF, **st)
    for q in ("qv", "qc"):
        e = jnp.zeros_like(f0[q])
        gq = jax.grad(lambda d: jnp.sum(getattr(qv5(d, q), q)[:, 5]))(e)
        print(f"RESULT codex_C4 gradient d{q}_out/d{q}_in at {q}=0 (no condensate, lev 5): "
              f"{np.asarray(gq)[:, 5]}; forward {np.asarray(getattr(qv5(e, q), q))[:, 5]}")


def flag_mismatch(fdir):
    base = _case(fdir, "base")
    arrays, init, opts = base
    st = sg.static_of(init, opts)
    f = ig.IconGraupelFields(**{k: jnp.asarray(v) for k, v in arrays.items()})
    res = {}
    for cflag, kflag in ((False, False), (False, True), (True, True), (True, False)):
        coefs = ig.icon_graupel_coefficients(ig.IconGraupelConfig(tune_rain_n0_factor=2.0, lvariable_rain_n0=cflag))
        try:
            out = ig.icon_graupel(f, coefs, zdt=opts["zdt"], qi0=0.0, qc0=0.0, widths=HARD,
                                  **dict(st, lvariable_rain_n0=kflag))
            res[(cflag, kflag)] = np.asarray(out.prr_gsp)
            print(f"RESULT codex_C5 coefs lvariable={cflag} kernel lvariable={kflag}: ran, no error")
        except ValueError as e:
            print(f"RESULT codex_C5 coefs lvariable={cflag} kernel lvariable={kflag}: ValueError {e}")
    for mis, ok in (((False, True), (True, True)), ((True, False), (False, False))):
        if mis in res and ok in res:
            d = np.abs(res[mis] - res[ok]).max() / max(np.abs(res[ok]).max(), 1e-300)
            print(f"RESULT codex_C5 mismatch {mis} vs consistent {ok}: max rel diff prr_gsp {d:.3e}")


def empty_slice_oracle(fdir, lib):
    import oracle as orc
    base = _case(fdir, "base")
    arrays, init, opts = base
    o = orc.Oracle(lib)
    o.init(**init)
    for label, over in (("ivstart=ivend+1", dict(ivstart=11, ivend=10)), ("kstart=ke+1", dict(kstart=arrays["t"].shape[1] + 1))):
        before, out = o.graupel({k: v for k, v in arrays.items() if k != "w_half"}, dict(opts, **over))
        same = all(np.array_equal(before[k], out[k], equal_nan=True) for k in out)
        print(f"RESULT codex_C6 oracle {label}: every INOUT array unchanged {same}")


def vjp_vacuity(fdir, ncols=4):
    gaps = json.loads((Path(fdir).parents[4] / "tests" / "atmosphere" / "microphysics" / "unit"
                       / "icon_graupel_smooth_gaps.json").read_text())
    base = _case(fdir, "base")
    arrays, init, opts = base
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    st_keys = ("t", "qv", "qc", "qi", "qr", "qs", "qg")
    for field in sg.FIELDS:
        g = gaps[field]["base"]
        cols = sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:ncols])
        sub = {k: jnp.asarray(v[np.asarray(cols)]) for k, v in arrays.items()}
        st = dict(sg.static_of(init, opts), iv_start=0, iv_end=len(cols))
        ct = jax.random.normal(jax.random.PRNGKey(0), (len(st_keys),) + sub["t"].shape)

        def vjp(widths):
            def f(u):
                s = dict(sub, **{k: sub[k] * (1.0 + u[i]) for i, k in enumerate(st_keys)})
                out = ig.icon_graupel(ig.IconGraupelFields(**s), coefs, zdt=opts["zdt"], qi0=0.0, qc0=0.0,
                                      widths=widths, **st)
                return jnp.stack([getattr(out, k) / (jnp.abs(sub[k]).max() + 1e-300) for k in st_keys])
            u = jnp.zeros_like(ct)
            return np.asarray(jax.jit(lambda u: jax.vjp(f, u)[1](ct)[0])(u))
        a, b = vjp(DEF), vjp(dict(DEF, **{field: 0.0}))
        print(f"RESULT codex_C7 {field} cols {cols}: max|VJP(default) - VJP(field hard)| {np.abs(a - b).max():.3e} "
              f"(max|VJP| {np.abs(a).max():.3e})", flush=True)


# --- round 2: codex review of 38057edc3e (job log /burg/glab/users/pg2328/_codex_review_icon/log2.txt) ---

def _nan_cols(d, cols):
    return {k: int((~np.isfinite(np.asarray(v)[cols])).sum()) for k, v in d.items()}


def r2_flag_jit(fdir):
    """N1: coefficient/kernel rain-N0 mismatch with the coefficients passed as jit arguments."""
    arrays, init, opts = _case(fdir, "base")
    st = sg.static_of(init, opts)
    f = ig.IconGraupelFields(**{k: jnp.asarray(v) for k, v in arrays.items()})
    res = {}
    for cflag, kflag in ((False, False), (True, False), (True, True), (False, True)):
        coefs = ig.icon_graupel_coefficients(ig.IconGraupelConfig(tune_rain_n0_factor=2.0, lvariable_rain_n0=cflag))
        go = jax.jit(lambda f, c: ig.icon_graupel(f, c, zdt=opts["zdt"], qi0=0.0, qc0=0.0, widths=HARD,
                                                   **dict(st, lvariable_rain_n0=kflag)))
        try:
            res[(cflag, kflag)] = np.asarray(go(f, coefs).prr_gsp)
            print(f"RESULT r2_N1 jit coefs lvariable={cflag} kernel lvariable={kflag}: ran, no error")
        except (ValueError, KeyError, TypeError) as e:
            print(f"RESULT r2_N1 jit coefs lvariable={cflag} kernel lvariable={kflag}: {type(e).__name__} {e}")
    for mis, ok in (((True, False), (False, False)), ((False, True), (True, True))):
        if mis in res and ok in res:
            d = np.abs(res[mis] - res[ok]).max() / max(np.abs(res[ok]).max(), 1e-300)
            print(f"RESULT r2_N1 jit mismatch {mis} vs consistent {ok}: max rel diff prr_gsp {d:.3e}")


def r2_ssdep_cap(mod, fdir):
    """N3: snow deposition above zsvmax - zsvidep near ice saturation with ice deposition at its cap."""
    arrays, init, opts = _case(fdir, "base")
    o0 = columns_out(mod, arrays, init, opts, HARD)
    from legoesm import constants
    t0 = constants.T_freeze
    cs = slice(opts["ivstart"] - 1, opts["ivend"])
    t = np.asarray(arrays["t"])[cs]
    m = (t < t0 - 1.0) & (np.asarray(arrays["qi"])[cs] > 1e-6) & (np.asarray(arrays["qs"])[cs] > 1e-6)
    print(f"RESULT r2_N3 probe cells (T<t0-1, qi>1e-6, qs>1e-6): {int(m.sum())}")
    for eps in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2):
        a = {k: np.array(v, copy=True) for k, v in arrays.items()}
        qv = a["qv"][cs]
        qv[m] = o0["zqvsi"][m] * (1.0 + eps)
        a["qv"][cs] = qv
        for tag, wd in (("hard", HARD), ("default", DEF)):
            o = columns_out(mod, a, init, opts, wd)
            pos = m & (o["ss_capped"] > 0)
            exc = np.where(pos, o["ss_capped"] - np.maximum(o["ss_cap"], 0.0), 0.0)
            ov = exc > 0
            sup = np.maximum(o["qvin"] - o["zqvsi"], 1e-300)
            capb = m & (o["ss_pre"] > o["ss_cap"]) & (o["ss_pre"] > 0)
            print(f"RESULT r2_N3 eps={eps:g} {tag}: cap binding {int(capb.sum())}, above cap {int(ov.sum())} of "
                  f"{int(pos.sum())} depositing; max excess*dt/(qv-qsat_i) "
                  f"{float(np.where(ov, exc * opts['zdt'] / sup, 0).max()):.3e}; "
                  f"max (ice+snow dep - zsvmax)*dt/(qv-qsat_i) "
                  f"{float(np.where(m, (o['zsvidep'] + o['ss_capped'] - (o['qvin'] - o['zqvsi']) / opts['zdt']) * opts['zdt'] / sup, -1).max()):.3e}",
                  flush=True)


def r2_qnc_zero(fdir, lib):
    """N4: zero droplet number with cloud water: oracle vs port (hard, default) non-finite outputs."""
    import oracle as orc
    arrays, init, opts = _case(fdir, "base")
    a = {k: np.array(v, copy=True) for k, v in arrays.items()}
    a["qnc"][:30] = 0.0
    cols = np.arange(30)
    o = orc.Oracle(lib)
    o.init(**init)
    _, out = o.graupel(a, opts)
    print(f"RESULT r2_N4 oracle qnc=0 cols 0-29: non-finite {_nan_cols(out, cols)}")
    for tag, wd in (("hard", HARD), ("default", DEF)):
        r = sg.run(a, init, opts, wd)
        print(f"RESULT r2_N4 port {tag} qnc=0 cols 0-29: non-finite {_nan_cols(r, cols)}")
        if tag == "hard":
            same = all(np.array_equal(np.isnan(r[k][cols]), np.isnan(out[k][cols])) for k in out)
            print(f"RESULT r2_N4 port hard vs oracle: NaN masks equal {same}")


def r2_znin_tiny(fdir):
    """N5: tiny positive nuclei number with qi = 0: gradient finiteness (default widths)."""
    st_keys = ("t", "qv", "qc", "qi", "qr", "qs", "qg")
    arrays, init, opts = _case(fdir, "base")
    sub = {k: np.array(v[:8], copy=True) for k, v in arrays.items()}
    opts = dict(opts, ivend=8)
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    st = sg.static_of(init, opts)
    for tiny in (1e-200, 1e-160, 1e-100, 1.0):
        a = {k: np.array(v, copy=True) for k, v in sub.items()}
        a["zninc"][:, 3] = tiny
        a["qi"][:, 3] = 0.0
        f0 = {k: jnp.asarray(v) for k, v in a.items()}
        keys = st_keys + ("zninc",)

        def loss(d):
            f = ig.IconGraupelFields(**dict(f0, **{k: f0[k] + d[k] for k in keys}))
            out = ig.icon_graupel(f, coefs, zdt=opts["zdt"], qi0=0.0, qc0=0.0, widths=DEF, **st)
            return sum(jnp.sum(getattr(out, k)) for k in st_keys) + jnp.sum(out.prr_gsp + out.prs_gsp)
        d0 = {k: jnp.zeros_like(f0[k]) for k in keys}
        fwd = float(jax.jit(loss)(d0))
        g = jax.jit(jax.grad(loss))(d0)
        bad = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in g.items()}
        print(f"RESULT r2_N5 zninc={tiny:g} qi=0 lev3: forward finite {np.isfinite(fwd)}; non-finite grad cells {bad}",
              flush=True)


def r2_empty_k(fdir, lib):
    """N6: kstart = ke + 1 with nonzero incoming surface fluxes: oracle vs port."""
    import oracle as orc
    arrays, init, opts = _case(fdir, "base")
    a = {k: np.array(v, copy=True) for k, v in arrays.items()}
    for i, g in enumerate(("prr_gsp", "prs_gsp", "pri_gsp", "prg_gsp")):
        a[g][:] = 1e-3 * (i + 1)
    a["qrsflux"][:] = 2e-3
    ke = a["t"].shape[1]
    for label, over in (("kstart=ke+1", dict(kstart=ke + 1)), ("ivstart=ivend+1", dict(ivstart=11, ivend=10))):
        oo = dict(opts, **over)
        o = orc.Oracle(lib)
        o.init(**init)
        before, out = o.graupel(a, oo)
        changed = sorted(k for k in out if not np.array_equal(before[k], out[k], equal_nan=True))
        r = sg.run(a, init, oo, HARD)
        diff = sorted(k for k in out if not np.array_equal(r[k], out[k], equal_nan=True))
        print(f"RESULT r2_N6 oracle {label} nonzero fluxes: changed {changed}; "
              f"prr_gsp values after {np.unique(out['prr_gsp']).tolist()}; port arrays differing from oracle {diff}")


def r2_n0_tie(fdir):
    """N7: rain-N0 multiplier at tune_rain_n0_factor = 1 with lvariable_rain_n0 (ICON: exactly 1)."""
    from legoesm.core.smooth import max_rel, min_rel
    x = jnp.asarray([0.0, 1e-6, 0.5, 0.99, 1.0, 2.0])
    print(f"RESULT r2_N7 min_rel(1, max_rel(1, x)) at width 0.01, x={np.asarray(x).tolist()}: "
          f"{np.asarray(min_rel(1.0, max_rel(1.0, x, 0.01), 0.01)).tolist()}")
    arrays, init, opts = _case(fdir, "base")
    r = {}
    for lv in (True, False):
        i2 = dict(init, lvariable_rain_n0=lv, tune_rain_n0_factor=1.0)
        for tag, wd in (("hard", HARD), ("default", DEF)):
            r[(lv, tag)] = sg.run(arrays, i2, opts, wd)
    for tag in ("hard", "default"):
        a, b = r[(True, tag)], r[(False, tag)]
        same = all(np.array_equal(a[k], b[k]) for k in a)
        worst = max((np.abs(a[k] - b[k]).max() / max(np.abs(b[k]).max(), 1e-300), k) for k in a)
        print(f"RESULT r2_N7 {tag}: lvariable True vs False at factor 1: bitwise {same}; worst rel {worst[0]:.3e} ({worst[1]})")


def r2_zero_species_grad(fdir, input_nc):
    """N8: d q_out / d q_in at cells with q_in == 0 (real ICON input, additive), hard vs default."""
    import oracle as orc
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    m = meta["icon_input_graupel_2"]
    arrays = {k: v for k, v in orc.driver_arrays(orc.read_driver_input(input_nc)).items()
              if k in ig.IconGraupelFields._fields}
    coefs = ig.icon_graupel_coefficients(sg.config_of(m["init"]))
    st = sg.static_of(m["init"], m["opts"])
    cs, ks = slice(st["iv_start"], st["iv_end"]), slice(st["k_start"], None)
    f0 = {k: jnp.asarray(v) for k, v in arrays.items()}
    for q in ("qv", "qc", "qi", "qr", "qs", "qg"):
        for tag, wd in (("hard", HARD), ("default", DEF)):
            def tot(d):
                f = ig.IconGraupelFields(**dict(f0, **{q: f0[q] + d}))
                out = ig.icon_graupel(f, coefs, zdt=m["opts"]["zdt"], qi0=0.0, qc0=0.0, widths=wd, **st)
                return jnp.sum(getattr(out, q))
            g = np.asarray(jax.jit(jax.grad(tot))(jnp.zeros_like(f0[q])))[cs, ks]
            z = np.asarray(arrays[q])[cs, ks] == 0.0
            gz = g[z]
            print(f"RESULT r2_N8 {q} {tag}: cells q_in==0 {int(z.sum())}; d(sum {q}_out)/d{q}_in there: "
                  f"==0 {int((gz == 0).sum())}, ==1 {int((gz == 1).sum())}, other {int(((gz != 0) & (gz != 1)).sum())}",
                  flush=True)


def r2_qnc3d_none(fdir):
    """N9: qnc3d=None with use3dcdnc=False."""
    arrays, init, opts = _case(fdir, "base")
    st = sg.static_of(init, opts)
    f = ig.IconGraupelFields(**dict({k: jnp.asarray(v) for k, v in arrays.items()}, qnc3d=None))
    try:
        ig.icon_graupel(f, ig.icon_graupel_coefficients(sg.config_of(init)), zdt=opts["zdt"], qi0=0.0, qc0=0.0,
                        widths=HARD, **st)
        print("RESULT r2_N9 qnc3d=None use3dcdnc=False: ran")
    except Exception as e:  # noqa: BLE001 -- the exception type is the measurement
        print(f"RESULT r2_N9 qnc3d=None use3dcdnc=False: {type(e).__name__}: {e}")

# --- review round 3 of 3bad640c36 (codex CLI FIX + GLM FIX) ---------------------------------

def r3_dtype(fdir):
    """C1: float32 fields with x64 enabled (default widths promote bool gates to float64?)."""
    arrays, init, opts = _case(fdir, "base")
    a32 = {k: (v.astype(np.float32) if np.asarray(v).dtype == np.float64 else v) for k, v in arrays.items()}
    for tag, wd in (("hard", HARD), ("default", DEF)):
        try:
            out = sg.run(a32, init, opts, wd)
            print(f"RESULT r3_C1 float32 fields, x64 on, {tag}: ran; t dtype {out['t'].dtype}")
        except Exception as e:  # noqa: BLE001 -- the exception is the measurement
            print(f"RESULT r3_C1 float32 fields, x64 on, {tag}: {type(e).__name__}: {str(e)[:300]}")


_R3_PATCHES = [
    ("    ssmelt, sconsg = zcorr * ssmelt, zcorr * sconsg\n    ssdep = w(sub, zcorr * ssdep, ssdep)\n",
     "    ssmelt, sconsg = zcorr * ssmelt, zcorr * sconsg\n    ssdep = w(sub, zcorr * ssdep, ssdep)\n"
     "    _D.update(s7_ssmelt=ssmelt, s7_sconsg=sconsg, s7_ssdep=ssdep, s7_zssmax=zssmax, s7_sub=_wt(sub) + zero)\n"),
    # anchors at the fixed code (V21/V22); job 11742145 ran them at 33ba7c8f00 on the pre-fix lines
    ("    sgdep = _cold_warm_dep(l4, t_le_t0, mw, evm, sgdep_c, sgdep_m, sgdep_e)\n",
     "    sgdep = _cold_warm_dep(l4, t_le_t0, mw, evm, sgdep_c, sgdep_m, sgdep_e)\n"
     "    _mw = sw.tgt(tg > (t0 - c['ztcrit'] * zqvsw0diff), tg - (t0 - c['ztcrit'] * zqvsw0diff))\n"
     "    _D.update(c3_ssdep=ssdep, c3_sgdep=sgdep)\n"
     # reference = the Fortran IF chain as exclusive-branch weights (cold, melt&evm, melt&~evm -> 0,
     # evaporation), products of the gate values, not the nested blend production uses (round 4, codex 6)
     "    _wl, _wc, _wm, _we = _wt(l4) + zero, _wt(t_le_t0) + zero, _wt(_mw) + zero, _wt(evm) + zero\n"
     "    _D.update(c3_ssdep_n=_wl * (_wc * ssdep_c + (1.0 - _wc) * (_wm * _we * ssdep_m + (1.0 - _wm) * ssdep_e)),\n"
     "              c3_sgdep_n=_wl * (_wc * sgdep_c + (1.0 - _wc) * (_wm * _we * sgdep_m + (1.0 - _wm) * sgdep_e)),\n"
     "              c3_wsum=_wl * (_wc + (1.0 - _wc) * (_wm * _we + _wm * (1.0 - _we) + (1.0 - _wm))) - _wl)\n"
     "    _D.update(\n"
     "              c3_cold=_wt(cold) + zero, c3_l4=_wt(l4) + zero, c3_zssmax=zssmax, c3_zsgmax=zsgmax)\n"),
    ("    sconsg = w(_and(warm3, _not(t_ge_t0), qc_ge_qc0), c[\"zcsg\"] * qcg * zeln3o4qsk, zero)\n",
     "    sconsg = w(_and(warm3, _not(t_ge_t0), qc_ge_qc0), c[\"zcsg\"] * qcg * zeln3o4qsk, zero)\n"
     "    _D.update(c4_warm3=_wt(warm3) + zero, c4_tge=_wt(t_ge_t0) + zero, c4_sconsg=sconsg,\n"
     # reference: product of the three gate values (Fortran: warm3 .AND. .NOT.(T >= t0) .AND. qc >= qc0)
     "              c4_sconsg_n=(_wt(warm3) + zero) * (1.0 - (_wt(t_ge_t0) + zero)) * (_wt(qc_ge_qc0) + zero)\n"
     "              * (c['zcsg'] * qcg * zeln3o4qsk),\n"
     "              c4_srim=srim, c4_srim2=srim2, c4_sshed=sshed, c4_qc=qcg)\n"),
]


def r3_rates(fdir):
    """C2: snow depletion after the section-7 limiter vs zssmax; C3: warm-branch ssdep/sgdep
    vs the Fortran nesting l4 -> (T <= t0) -> melt -> evm; C4: sconsg/srim where warm3 is
    fractional and T >= t0 (Fortran: exclusive)."""
    mod = instrumented(_R3_PATCHES)
    control(mod, fdir)
    for name, arrays, init, opts in sg.cases(fdir):
        arrays = {k: v for k, v in arrays.items() if k in ig.IconGraupelFields._fields}
        for tag, wd in (("hard", HARD), ("default", DEF)):
            o = columns_out(mod, arrays, init, opts, wd)
            dep = o["s7_ssmelt"] + o["s7_sconsg"] + np.maximum(-o["s7_ssdep"], 0.0)
            zs = o["s7_zssmax"]
            over = dep > zs * (1.0 + 1e-12)
            frac = (o["s7_sub"] > 0.0) & (o["s7_sub"] < 1.0)
            ratio = np.where(zs > 0, dep / np.where(zs > 0, zs, 1.0), 0.0)
            print(f"RESULT r3_C2 {name} {tag}: depletion > zssmax(1+1e-12) cells {int(over.sum())}; "
                  f"max depletion/zssmax {ratio.max():.6e}; fractional sub-weight cells {int(frac.sum())} "
                  f"(ssdep there: >0 {int((o['s7_ssdep'][frac] > 0).sum())}, <=0 {int((o['s7_ssdep'][frac] <= 0).sum())})")
            band = (o["c3_cold"] > 0) & (o["c3_cold"] < o["c3_l4"])
            for s, mx in (("ssdep", "c3_zssmax"), ("sgdep", "c3_zsgmax")):
                d = np.abs(o[f"c3_{s}"] - o[f"c3_{s}_n"])
                rel = np.where(o[mx] > 0, d / np.where(o[mx] > 0, o[mx], 1.0), np.where(d > 0, np.inf, 0.0))
                print(f"RESULT r3_C3 {name} {tag} {s}: cold/warm band cells {int(band.sum())}; "
                      f"cells |current - Fortran-branch-weights|/available > 1e-12: {int((rel > 1e-12).sum())}; "
                      f"max |diff| {d.max():.3e}; max |diff|/available {rel.max():.3e}; "
                      f"max |branch weights sum - l4| {np.abs(o['c3_wsum']).max():.3e}")
            fr3 = (o["c4_warm3"] > 0) & (o["c4_warm3"] < 1) & (o["c4_tge"] > 0)
            d = np.abs(o["c4_sconsg"] - o["c4_sconsg_n"])
            qa = o["c4_qc"] * float(1.0 / opts["zdt"])
            rel = np.where(qa > 0, d / np.where(qa > 0, qa, 1.0), 0.0)
            print(f"RESULT r3_C4 {name} {tag}: cells 0<warm3<1 & tge>0 {int(fr3.sum())}; "
                  f"sconsg vs gate-product form, |diff|/(qc/dt) > 1e-12: {int((rel > 1e-12).sum())}; max |diff| {d.max():.3e}; "
                  f"max |diff|/(qc/dt) {rel.max():.3e}; srim+srim2 nonzero where tge==1: "
                  f"{int(((o['c4_srim'] + o['c4_srim2']) != 0)[o['c4_tge'] == 1].sum())}", flush=True)


def r3_c4_forced(fdir):
    """C4 on a forced cell: base column, levels with T > t0 + 0.2 K get qc = 1.005 zqmin
    (presence weight fractional) and qs = 1e-4 (snow present): sconsg/(qc/dt) there."""
    mod = instrumented(_R3_PATCHES)
    arrays, init, opts = _case(fdir, "base")
    a = {k: np.array(v) for k, v in arrays.items()}
    from legoesm import constants
    hot = a["t"] > constants.T_freeze + 0.2
    a["qc"] = np.where(hot, 1.005e-15, a["qc"])
    a["qs"] = np.where(hot, 1e-4, a["qs"])
    o = columns_out(mod, a, init, opts, DEF)
    fr = (o["c4_warm3"] > 0) & (o["c4_warm3"] < 1) & (o["c4_tge"] == 1)
    qa = o["c4_qc"] * float(1.0 / opts["zdt"])
    r = np.where(fr, o["c4_sconsg"] / np.where(qa > 0, qa, 1.0), 0.0)
    rs = np.where(fr, (o["c4_srim"] + o["c4_srim2"]) / np.where(qa > 0, qa, 1.0), 0.0)
    print(f"RESULT r3_C4_forced: cells fractional warm3 & tge==1 {int(fr.sum())}; sconsg>0 there "
          f"{int((o['c4_sconsg'][fr] > 0).sum())}, max sconsg/(qc/dt) {r.max():.3e}; "
          f"srim+srim2>0 there {int(((o['c4_srim'] + o['c4_srim2'])[fr] > 0).sum())}, max/(qc/dt) {rs.max():.3e}; "
          f"exclusive-form sconsg max {np.abs(o['c4_sconsg_n'][fr]).max() if fr.any() else 0.0:.3e}")


def r3_n0_factor():
    """C5: rain-N0 multiplier for factor just below 1 (ICON: MIN(1, MAX(f, x)) <= 1)."""
    sw = ig._Switches(DEF)
    x = jnp.asarray([0.0, 0.5, 0.99, 0.999, 1.0, 1.001, 1.5, 10.0])
    for f in (0.9, 0.98, 0.99, 0.995, 0.999, 0.9999, 1.0):
        m = np.asarray(ig._rain_n0_multiplier(sw, jnp.asarray(f), x))
        print(f"RESULT r3_C5 factor {f}: max multiplier {m.max():.10f}; cells > 1 {int((m > 1).sum())} of {m.size}")


def r3_ddt_grad(fdir):
    """C7: d(sum ddt_tend_q)/dq_in at q_in == 0 vs d(sum (q_out - q_in)/dt)/dq_in (base, additive)."""
    arrays, init, opts = _case(fdir, "base")
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    st = sg.static_of(init, opts)
    assert st["ldiag_qtend"]
    cs, ks = slice(st["iv_start"], st["iv_end"]), slice(st["k_start"], None)
    f0 = {k: jnp.asarray(v) for k, v in arrays.items()}
    zdtr = 1.0 / opts["zdt"]
    for q in ("qv", "qc", "qi", "qr", "qs"):
        for tag, wd in (("hard", HARD), ("default", DEF)):
            def run(d, f0=f0, q=q, wd=wd):
                return ig.icon_graupel(ig.IconGraupelFields(**dict(f0, **{q: f0[q] + d})), coefs, zdt=opts["zdt"],
                                       qi0=opts["qi0"], qc0=opts["qc0"], widths=wd, **st)
            g1 = np.asarray(jax.jit(jax.grad(lambda d: jnp.sum(getattr(run(d), f"ddt_tend_{q}"))))(jnp.zeros_like(f0[q])))
            g2 = np.asarray(jax.jit(jax.grad(lambda d: jnp.sum((getattr(run(d), q) - (f0[q] + d)) * zdtr)))(
                jnp.zeros_like(f0[q])))
            z = (np.asarray(arrays[q]) == 0.0)[cs, ks]
            a, b = g1[cs, ks][z], g2[cs, ks][z]
            print(f"RESULT r3_C7 {q} {tag}: cells q_in==0 {int(z.sum())}; grad(ddt) != grad((q_out-q_in)/dt) "
                  f"there {int((a != b).sum())}; grad(ddt) == -1/dt there {int((a == -zdtr).sum())}", flush=True)


_ONLY = set()


def r3_fd_diag(fdir):
    """C9 follow-up: the FD check with diagnostics failed for comparison_rel_width (rel 1.19e-3
    vs rtol 1e-3, job 11742394).  Per output array, forward AD vs central FD of the
    test's relative perturbation (x (1 + eps v), v ~ N(0, 1) seed 0) on the test's 4 columns,
    eps 1e-5 .. 1e-9: converging = FD truncation/band crossing, flat = AD defect."""
    gaps = json.loads((HERE.parents[3] / "tests/atmosphere/microphysics/unit/icon_graupel_smooth_gaps.json").read_text())
    arrays, init, opts = _case(fdir, "base")
    keys = ("t", "qv", "qc", "qi", "qr", "qs", "qg", "prr_gsp", "prs_gsp", "pri_gsp", "prg_gsp", "ddt_tend_t",
            "ddt_tend_qv", "ddt_tend_qc", "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs")
    state = keys[:7]
    for field in (sg.FIELDS if "r3_C9all" in _ONLY else ("comparison_rel_width", "presence_width_kg_kg",
                                                         "limiter_rel_width")):
        g = gaps[field]["base"]
        cols = sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:4])
        sub = {k: jnp.asarray(v[np.asarray(cols)]) for k, v in arrays.items()}
        coefs = ig.icon_graupel_coefficients(sg.config_of(init))
        st = dict(sg.static_of(init, opts), iv_start=0, iv_end=len(cols))
        hard = ig.icon_graupel(ig.IconGraupelFields(**sub), coefs, zdt=opts["zdt"], qi0=opts["qi0"], qc0=opts["qc0"],
                               widths=HARD, **st)
        norm = {k: 1.0 / max(float(jnp.abs(getattr(hard, k)).max()), 1e-300) for k in keys}

        def f(u):
            fs = dict(sub, **{k: sub[k] * (1.0 + u[i]) for i, k in enumerate(state)})
            out = ig.icon_graupel(ig.IconGraupelFields(**fs), coefs, zdt=opts["zdt"], qi0=opts["qi0"], qc0=opts["qc0"],
                                  widths=DEF, **st)
            return {k: getattr(out, k) * norm[k] for k in keys}
        fj = jax.jit(f)
        u = jnp.zeros((len(state),) + sub["t"].shape)
        v = jax.random.normal(jax.random.PRNGKey(0), u.shape)
        _, ad = jax.jit(lambda u, v: jax.jvp(f, (u,), (v,)))(u, v)
        for k in keys:
            a = np.asarray(ad[k])
            errs = []
            for eps in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
                fd = (np.asarray(fj(u + eps * v)[k]) - np.asarray(fj(u - eps * v)[k])) / (2 * eps)
                errs.append(np.abs(fd - a).max() / max(np.abs(a).max(), 1e-300))
            i = np.unravel_index(np.argmax(np.abs(np.asarray((fj(u + 1e-7 * v)[k] - fj(u - 1e-7 * v)[k]) / 2e-7) - a)), a.shape)
            print(f"RESULT r3_C9 {field} cols {cols} {k}: max|AD| {np.abs(a).max():.3e}; rel err at eps "
                  f"1e-5..1e-10 " + " ".join(f"{e:.2e}" for e in errs) + f"; argmax(eps 1e-7) {tuple(int(j) for j in i)}",
                  flush=True)


# --- review round 4 of 3bad640c36..26d2430087 (codex CLI FIX + GLM FIX) and the user's
# presence-band decision (2026-12-15: a fixed kg/kg band, ICON at width 0) ----------------------

_PRES_LINE = '        return self.gt("presence_rel_width", hard, q - floor, jnp.maximum(floor, zqmin))\n'
_QC0_LINE = ('    qc_ge_qc0 = sw.gt("presence_rel_width", qcg >= c["qc0"], qcg - c["qc0"], '
             'jnp.maximum(c["qc0"], zqmin))\n')
# candidate presence forms; the width value rides in the presence_rel_width slot of the widths
# dict (probe only): "abs" = ramp over floor .. floor + W for every floor; "absmax" = over
# floor .. floor + max(W, 0.01 floor)
_PRES_FORMS = {
    "abs": '        return self.gt("presence_rel_width", hard, q - floor, 1.0)\n',
    "absmax": ('        return self.gt("presence_rel_width", hard, q - floor, '
               'jnp.maximum(1.0, 0.01 * floor / max(self.w["presence_rel_width"], 1e-300)))\n'),
}
_PRES_CANDS = {"rel0.01": ("rel", 0.01), "abs1e-10": ("abs", 1e-10), "abs1e-9": ("abs", 1e-9),
               "abs1e-8": ("abs", 1e-8), "absmax1e-9": ("absmax", 1e-9)}
_RUNS = {}


def _mod_run(mod, tag, arrays, init, opts, widths, fields=None):
    """Full ``mod.icon_graupel`` (jitted, cached per module tag / static config / widths)."""
    st = sg.static_of(init, opts)
    key = (tag, tuple(sorted(st.items())), tuple(sorted(widths.items())))
    if key not in _RUNS:
        _RUNS[key] = jax.jit(lambda f, c, zdt, qi0, qc0: mod.icon_graupel(
            f, c, zdt=zdt, qi0=qi0, qc0=qc0, widths=dict(widths), **st))
    coefs = ig.icon_graupel_coefficients(sg.config_of(init))
    f = fields or ig.IconGraupelFields(**{k: jnp.asarray(arrays[k]) for k in ig.IconGraupelFields._fields})
    return _RUNS[key](f, coefs, opts["zdt"], opts["qi0"], opts["qc0"])


def r4_presence(fdir, cand):
    """User decision A: per candidate presence band, the one-field (presence only) and
    all-default per-column gaps on every fixture, and on base (300 columns, all-default) the
    gradient of L = sum of the per-array-normalised outputs w.r.t. each species' input."""
    form, wv = _PRES_CANDS[cand]
    extra = [] if form == "rel" else [(_PRES_LINE, _PRES_FORMS[form]),
                                     (_QC0_LINE, '    qc_ge_qc0 = sw.pres(qcg >= c["qc0"], qcg, c["qc0"], zqmin)\n')]
    mod = instrumented(extra)
    one = dict(HARD, presence_rel_width=wv)
    alld = dict(DEF, presence_rel_width=wv)
    pooled = []
    for name, arrays, init, opts in sg.cases(fdir):
        arrays = {k: v for k, v in arrays.items() if k in ig.IconGraupelFields._fields}
        hard = {k: np.asarray(getattr(_mod_run(mod, cand, arrays, init, opts, HARD), k)) for k in OUT_KEYS}
        for t, wd in (("presence_only", one), ("all_default", alld)):
            soft = {k: np.asarray(getattr(_mod_run(mod, cand, arrays, init, opts, wd), k)) for k in OUT_KEYS}
            g = sg.column_gap(soft, hard)
            if t == "all_default":
                pooled.append(g)
            print(f"RESULT r4_A {cand} {name} {t}: columns > 0 {int((g > 0).sum())}, max {g.max():.3e}, "
                  f"median {np.median(g):.3e}", flush=True)
    pooled = np.concatenate(pooled)
    print(f"RESULT r4_A {cand} pooled all_default: max {pooled.max():.3e} median {np.median(pooled):.3e}")
    arrays, init, opts = _case(fdir, "base")
    f0 = {k: jnp.asarray(v) for k, v in arrays.items()}
    hard = _mod_run(mod, cand, arrays, init, opts, HARD)
    keys = ("t", "qv", "qc", "qi", "qr", "qs", "qg", "prr_gsp", "prs_gsp", "pri_gsp", "prg_gsp", "ddt_tend_t",
            "ddt_tend_qv", "ddt_tend_qc", "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs")
    norm = {k: 1.0 / max(float(jnp.abs(getattr(hard, k)).max()), 1e-300) for k in keys}
    sp = ("qv", "qc", "qi", "qr", "qs", "qg")

    def loss(q):
        out = _mod_run(mod, cand, arrays, init, opts, alld, fields=ig.IconGraupelFields(**dict(f0, **q)))
        return sum(jnp.sum(getattr(out, k) * norm[k]) for k in keys)
    g = jax.jit(jax.grad(loss))({k: f0[k] for k in sp})
    for k in sp:
        a, q = np.asarray(g[k]), np.asarray(arrays[k])
        small = (q > 0) & (q < 1e-8)
        print(f"RESULT r4_A {cand} base grad all_default d L/d {k}: finite {bool(np.isfinite(a).all())}; "
              f"max|g| {np.abs(a).max():.3e} kg/kg^-1; p99.9|g| {np.quantile(np.abs(a), 0.999):.3e}; "
              f"max|g q| {np.abs(a * q).max():.3e}; cells |g|>1e12 {int((np.abs(a) > 1e12).sum())}; "
              f"cells 0<q<1e-8 {int(small.sum())} (g!=0 there {int((a[small] != 0).sum())})", flush=True)


def r4_n0():
    """codex 1: derivative of the rain-N0 multiplier across ICON's MIN(1, .) at the default
    limiter width, current form vs two smooth candidates; plus value bounds."""
    sw = ig._Switches(DEF)
    forms = {
        "current": lambda f, x: ig._rain_n0_multiplier(sw, f, x),
        "a_1-min(1-f,1-min(1,x))": lambda f, x: jnp.where(f >= 1.0, 1.0, 1.0 - sw.min(1.0 - f, 1.0 - sw.min(1.0, x))),
        "b_min(1,max(f,min(1,x)))": lambda f, x: jnp.where(f >= 1.0, 1.0, sw.min(1.0, sw.max(f, sw.min(1.0, x)))),
    }
    x = jnp.linspace(0.0, 1.2, 240001)
    dx = float(x[1] - x[0])
    for name, fn in forms.items():
        for f in (0.1, 0.9, 0.99, 0.995, 0.999, 0.9999, 1.0):
            m = np.asarray(fn(f, x))
            d = np.asarray(jax.vmap(jax.grad(lambda xx, f=f, fn=fn: fn(f, xx)))(x))
            icon = np.minimum(1.0, np.maximum(f, np.asarray(x)))
            j = np.abs(np.diff(d))
            i = int(np.argmax(j))
            print(f"RESULT r4_codex1 {name} factor {f}: max m {m.max():.12f}; min(m - f) {(m - f).min():.3e}; "
                  f"max|m - ICON| {np.abs(m - icon).max():.3e}; m(x>=1.05) all 1: {bool((m[np.asarray(x) >= 1.05] == 1.0).all())}; "
                  f"max |d m/dx jump| between grid points (dx {dx:.1e}) {j.max():.3e} at x {float(x[i]):.6f}", flush=True)


_SHED_REVERT_CONV = ('_and(warm3, _not(t_ge_t0), qc_ge_qc0)', '_and(warm3, _not(_and(warm3, t_ge_t0)), qc_ge_qc0)')
_SHED_REVERT_RIM = ('    sshed = w(t_ge_t0, srim + srim2, zero)\n    srim, srim2 = w(t_ge_t0, zero, srim), w(t_ge_t0, zero, srim2)\n',
                    '    shed = _and(warm3, t_ge_t0)\n    sshed = w(shed, srim + srim2, zero)\n'
                    '    srim, srim2 = w(shed, zero, srim), w(shed, zero, srim2)\n')


def r4_shed(fdir):
    """codex 2 + 5: the shedding test's setting (base cols 0-3, qi = 0, qs = 1e-4, qc = 1.005e-15 =
    inside the presence band) at T = max(T, t0 + dT): d(sum qs)/dqc, d(sum qg)/dqc, d(sum qs+qg)/dqc,
    for the current module and with only the snow->graupel gate (conv) or only the riming gates
    (rim) reverted to the pre-V22 form."""
    from legoesm import constants
    arrays, init, opts = _case(fdir, "base")
    base = {k: np.array(v[np.asarray([0, 1, 2, 3])]) for k, v in arrays.items()}
    base["qi"] = np.zeros_like(base["qi"])
    base["qc"] = np.full_like(base["qc"], 1.005e-15)
    base["qs"] = np.full_like(base["qs"], 1e-4)
    init_ = init
    st = dict(sg.static_of(init, opts), iv_start=0, iv_end=4)
    coefs = ig.icon_graupel_coefficients(sg.config_of(init_))
    mods = {"current": ig, "conv_reverted": instrumented([(_SHED_REVERT_CONV[0], _SHED_REVERT_CONV[1])]),
            "rim_reverted": instrumented([_SHED_REVERT_RIM])}
    for dT in (0.0, 0.025, 0.05, 0.075, 0.1 + 1e-6, 0.5):
        a = dict(base, t=np.maximum(base["t"], constants.T_freeze + dT))
        f0 = {k: jnp.asarray(v) for k, v in a.items()}
        for mname, mod in mods.items():
            res = []
            for obj in ("qs", "qg", "qs+qg"):
                def L(d, mod=mod, obj=obj):
                    out = mod.icon_graupel(ig.IconGraupelFields(**dict(f0, qc=f0["qc"] + d)), coefs, zdt=opts["zdt"],
                                           qi0=opts["qi0"], qc0=opts["qc0"], widths=DEF, **st)
                    return jnp.sum(out.qs if obj == "qs" else out.qg if obj == "qg" else out.qs + out.qg)
                g = np.asarray(jax.jit(jax.grad(L))(jnp.zeros_like(f0["qc"])))
                res.append(f"{obj} max|g| {np.abs(g).max():.3e}")
            print(f"RESULT r4_codex2_5 dT {dT} {mname}: " + "; ".join(res), flush=True)


def r4_dtype(fdir):
    """codex 3: mixed float32 / float64 fields (x64 on)."""
    arrays, init, opts = _case(fdir, "base")
    f32 = {k: (v.astype(np.float32) if np.asarray(v).dtype == np.float64 else v) for k, v in arrays.items()}
    for mix, a in (("t f32, rest f64", dict(arrays, t=arrays["t"].astype(np.float32))),
                   ("all f32, dz f64", dict(f32, dz=arrays["dz"])),
                   ("all f32, rho f64", dict(f32, rho=arrays["rho"]))):
        for tag, wd in (("hard", HARD), ("default", DEF)):
            try:
                out = sg.run(a, init, opts, wd)
                print(f"RESULT r4_codex3 {mix} {tag}: ran; t dtype {out['t'].dtype}")
            except Exception as e:  # noqa: BLE001 -- the exception is the measurement
                print(f"RESULT r4_codex3 {mix} {tag}: {type(e).__name__}: {str(e)[:200]}")


_G_PATCHES = [
    ("    zsisum = siau + sagg + sagg2 + sicri + zsvisub\n",
     "    zsisum = siau + sagg + sagg2 + sicri + zsvisub\n    _D.update(g1_zsimax=zsimax, g1_zsisum=zsisum, g1_ci=_wt(ci) + zero)\n"),
    ("    zcorr = w(sw.gt(\"comparison_rel_width\", zsimax > 0.0, zsimax, jnp.abs(zsimax)),\n",
     "    _D['g1_gate'] = _wt(sw.gt(\"comparison_rel_width\", zsimax > 0.0, zsimax, jnp.abs(zsimax))) + zero\n"
     "    zcorr = w(sw.gt(\"comparison_rel_width\", zsimax > 0.0, zsimax, jnp.abs(zsimax)),\n"),
    ("    zn0s = c[\"n0s_fac\"] * m2s * _powi3(m2s / m3s)\n",
     "    zn0s = c[\"n0s_fac\"] * m2s * _powi3(m2s / m3s)\n    _D.update(g7_pre=zn0s, g7_hlp=c[\"zn0s1\"] * _exp(c[\"zn0s2\"] * ztc))\n"),
    ("    zn0s = w(llqs, zn0s, c[\"zn0s0\"])\n",
     "    _D.update(g7_post=zn0s, g7_llqs=_wt(llqs) + zero)\n    zn0s = w(llqs, zn0s, c[\"zn0s0\"])\n"),
]


def r4_glm(fdir):
    """GLM: (G1) cloud-ice limiter gate scaled by zsimax itself: zsimax < 0 cells, cells
    zsimax == 0 with zsisum > 0 (where the gate selects 0), fractional gate cells;
    (G7) chained snow-N0 clamps: smooth chain vs the hard chain on the same pre-clamp N0."""
    mod = instrumented(_G_PATCHES)
    control(mod, fdir)
    c = ig._fixed_constants()
    for name, arrays, init, opts in sg.cases(fdir):
        arrays = {k: v for k, v in arrays.items() if k in ig.IconGraupelFields._fields}
        for tag, wd in (("hard", HARD), ("default", DEF)):
            o = columns_out(mod, arrays, init, opts, wd)
            zs, ss, ci, gate = o["g1_zsimax"], o["g1_zsisum"], o["g1_ci"], o["g1_gate"]
            print(f"RESULT r4_glm1 {name} {tag}: zsimax<0 cells {int((zs < 0).sum())}; zsimax==0 & ci>0 & zsisum>0 "
                  f"{int(((zs == 0) & (ci > 0) & (ss > 0)).sum())}; fractional gate {int(((gate > 0) & (gate < 1)).sum())}")
            pre, hlp, post, l = o["g7_pre"], o["g7_hlp"], o["g7_post"], o["g7_llqs"]
            h = np.maximum(np.minimum(np.minimum(np.maximum(pre, c["n0s_lo_fac"] * hlp), c["n0s_hi_fac"] * hlp),
                                      c["n0s_max"]), c["n0s_min"])
            m = (l > 0) & np.isfinite(pre)
            rel = np.abs(post - h)[m] / h[m] if m.any() else np.zeros(1)
            print(f"RESULT r4_glm7 {name} {tag}: snow cells {int(m.sum())}; zn0s outside [n0s_min, n0s_max] "
                  f"{int(((post[m] < c['n0s_min']) | (post[m] > c['n0s_max'])).sum())}; above max(hard chain) "
                  f"{int((post[m] > h[m] * (1 + 1e-12)).sum())}; max |smooth - hard chain|/hard {rel.max():.3e}", flush=True)


def r4_fp32(fdir):
    """GLM: float32 run vs float64 run on the float32 test's columns (E2E 0, 38, .., 266), per
    state array max |f32 - f64| / max |f64|, hard and default."""
    arrays, init, opts = _case(fdir, "base")
    cols = np.asarray(list(range(0, 300, 38))[:8])
    sub = {k: v[cols] for k, v in arrays.items()}
    s32 = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in sub.items()}
    o = dict(opts, ivstart=1, ivend=len(cols))
    for tag, wd in (("hard", HARD), ("default", DEF)):
        a, b = sg.run(s32, init, o, wd), sg.run(sub, init, o, wd)
        r = {k: float(np.abs(a[k].astype(np.float64) - b[k]).max() / max(np.abs(b[k]).max(), 1e-300))
             for k in ("t", "qv", "qc", "qi", "qr", "qs", "qg", "prr_gsp", "prs_gsp")}
        print(f"RESULT r4_glm_fp32 {tag}: " + " ".join(f"{k} {v:.2e}" for k, v in r.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--only", default="control,ice,grad,zero,flag,empty,vacuity")
    a = ap.parse_args()
    only = set(a.only.replace(":", ",").split(","))  # ":" also: sbatch --export splits on ","
    _ONLY.update(only)
    mod = instrumented()
    if "control" in only:
        control(mod, a.fixture_dir)
    if "ice" in only:
        ice_and_caps(mod, a.fixture_dir)
    if "zero" in only:
        zero_clip_grad(a.fixture_dir)
    if "flag" in only:
        flag_mismatch(a.fixture_dir)
    if "empty" in only:
        empty_slice_oracle(a.fixture_dir, a.lib)
    if "grad" in only:
        grad_nan(a.fixture_dir, a.input)
    if "localize" in only:
        localize(a.fixture_dir, a.input)
    if "vacuity" in only:
        vjp_vacuity(a.fixture_dir)
    if "r2_N1" in only:
        r2_flag_jit(a.fixture_dir)
    if "r2_N3" in only:
        r2_ssdep_cap(mod, a.fixture_dir)
    if "r2_N4" in only:
        r2_qnc_zero(a.fixture_dir, a.lib)
    if "r2_N5" in only:
        r2_znin_tiny(a.fixture_dir)
    if "r2_N6" in only:
        r2_empty_k(a.fixture_dir, a.lib)
    if "r2_N7" in only:
        r2_n0_tie(a.fixture_dir)
    if "r2_N8" in only:
        r2_zero_species_grad(a.fixture_dir, a.input)
    if "r2_N9" in only:
        r2_qnc3d_none(a.fixture_dir)
    if "r3_C1" in only:
        r3_dtype(a.fixture_dir)
    if "r3_rates" in only:
        r3_rates(a.fixture_dir)
    if "r3_C4f" in only:
        r3_c4_forced(a.fixture_dir)
    if "r3_C5" in only:
        r3_n0_factor()
    if "r3_C7" in only:
        r3_ddt_grad(a.fixture_dir)
    if "r3_C9" in only or "r3_C9all" in only:
        r3_fd_diag(a.fixture_dir)
    for o in sorted(only):
        if o.startswith("r4_pres_"):
            r4_presence(a.fixture_dir, o[len("r4_pres_"):])
    if "r4_n0" in only:
        r4_n0()
    if "r4_shed" in only:
        r4_shed(a.fixture_dir)
    if "r4_dtype" in only:
        r4_dtype(a.fixture_dir)
    if "r4_glm" in only:
        r4_glm(a.fixture_dir)
    if "r4_fp32" in only:
        r4_fp32(a.fixture_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

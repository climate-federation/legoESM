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
    ("                sw.min(ssdep_c, zsvmax - zsvidep), ssdep_c)\n",
     "                sw.min(ssdep_c, zsvmax - zsvidep), ssdep_c)\n"
     "    _D['ss_capped'] = ssdep_c\n    _D['ss_cap'] = zsvmax - zsvidep\n"),
    ("              zsimax / sw.safe(den, den > 0.0), 0.0)\n",
     "              zsimax / sw.safe(den, den > 0.0), 0.0)\n    _D['zcorr_i'] = _wt(zcorr)\n"),
    ("    out = dict(qr=_fmax(0.0, qrg)",
     "    _D.update(simelt=simelt, zsimax=zsimax, siau=siau, sagg=sagg, sagg2=sagg2, sicri=sicri,\n"
     "              zsvisub=zsvisub, A=zzai * z1orhog * zdtr, qi_pre=(zzai * z1orhog + zqit * zdt) * zimi,\n"
     "              qr_pre=(zzar * z1orhog + zqrt * zdt) * zimr, qs_pre=(zzas * z1orhog + zqst * zdt) * zims,\n"
     "              qg_pre=(zzag * z1orhog + zqgt * zdt) * zimg, l6=_wt(l6),\n"
     "              hom6=_wt(_and(l6, _not(t_gt_thn))), homgate=_wt(_and(llqr, _not(t_gt_thn))),\n"
     "              eqsat=(qvg + qcg) == zqvsw, zqvsi=zqvsi, zqvsw=zqvsw, qvin=qvg, qcin=qcg, tin=tg,\n"
     "              zsvidep=zsvidep, qv_pre=qv_new, qc_pre=qc_new, zqct=zqct, zqvt=zqvt, cold=_wt(cold))\n"
     "    out = dict(qr=_fmax(0.0, qrg)"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--only", default="control,ice,grad,zero,flag,empty,vacuity")
    a = ap.parse_args()
    only = set(a.only.replace(":", ",").split(","))  # ":" also: sbatch --export splits on ","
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
    return 0


if __name__ == "__main__":
    sys.exit(main())

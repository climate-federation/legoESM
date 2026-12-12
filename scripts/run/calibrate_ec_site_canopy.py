"""Per-site calibration of the EC-site canopy schemes (two-leaf / CLM-ML).

Tunes two scales per site and per scheme -- photosynthetic capacity (Vcmax25)
and the Ball-Berry stomatal slope -- against the tower's energy-balance-closure-
corrected latent and sensible heat and GPP, pooled over short windows
(``--windows``: one start date per window, ``--ndays`` scored days after
``--spinup-days`` unscored ones; user decision 2026-12-10).  Each window is one
forward run of the evaluation harness (``run_ec_site_evaluation.prepare_site`` /
``simulate``); the loss is exactly the reported metric on the pooled scored days:
the sum over LE, H, GPP of (1 - NSE) of co-sampled daily means
(``plot_ec_site_combined._pair/_daily/_nse``).

Modes
-----
``grid``  : evaluate scale points (default the 3x3 grid; ``--points`` for a
            list, e.g. held-out scoring of a calibrated point); any scheme.
            Each (point, window) run is cached under ``<out>.cache/``, so
            ``--only-point`` / ``--only-window`` fill the cache in parallel
            processes and a final call without them scores.
``adam``  : gradient descent through the differentiable two-leaf forward
            (``jax.checkpoint`` per step), Adam on sigmoid-bounded scales;
            aborts if a trained scale carries no gradient.
``fdcheck``: compare the AD gradient with a central finite difference.

Every evaluation / iteration is appended to ``<out>.json`` (resumable: cached
window runs are reused; ``adam`` restores parameters, optimiser state and
iteration from ``<out>.ckpt.pkl``).  Writes results only; never touches
production defaults.

Usage
-----
    python scripts/run/calibrate_ec_site_canopy.py --mode grid --site DE-Hai \
        --canopy clmml --driver-dir <dir> --windows 2010-01-15,2010-07-15,2011-04-15,2011-10-15 \
        --ndays 10 --spinup-days 2 --out <prefix>
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import xarray as xr
import jax
import jax.numpy as jnp
import optax

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "plot"))
import run_ec_site_evaluation as E  # noqa: E402
from run_ec_site import _scale_two_leaf_params, _GC_PER_UMOL_CO2  # noqa: E402
from legoesm.training.inert_params import assert_no_inert  # noqa: E402

# Search box for both scales (voted 2026-12-09: [0.5, 2.0]).
SCALE_LO, SCALE_HI = 0.5, 2.0
GRID = (0.5, 1.0, 2.0)
FLUXES = ("LE", "H", "GPP")
_MIN_COVER = 0.3   # daily-mean coverage floor, = plot_ec_site_combined._daily(mf=0.3)
_MIN_DAYS = 20     # = plot_ec_site_combined._nse sample floor


def _targets(ctx: dict) -> dict:
    """Observed series per flux: closure-corrected LE/H, raw GPP."""
    return {"LE": ctx["le_obs_corr"], "H": ctx["h_obs_corr"],
            "GPP": np.asarray(ctx["obs"].get("gpp_umol"))}


def _valid(ctx: dict) -> np.ndarray:
    """Every step is eligible; the pairing then keeps the steps where the measured
    flux and the model are finite.  Gap-filled DRIVER steps are allowed (user
    decision 2026-12-10, option 2): the driver's strict all-inputs-observed flag
    is reported as the gap-filled share per window, not used as a mask."""
    return np.ones(int(ctx["n"]), dtype=bool)


def pool(ctxs: list) -> dict:
    """Scored steps of every window, concatenated: targets, valid mask, dt."""
    sc = [c["score"] for c in ctxs]
    tg = [_targets(c) for c in ctxs]
    dts = {float(c["d"].dt_s) for c in ctxs}
    if len(dts) != 1:
        raise ValueError(f"windows disagree on the time step: {dts}")
    return dict(dt=dts.pop(),
                valid=np.concatenate([_valid(c)[m] for c, m in zip(ctxs, sc)]),
                obs={k: np.concatenate([np.asarray(t[k]).ravel()[m] for t, m in zip(tg, sc)])
                     for k in FLUXES})


def score_np(model: dict, pl: dict) -> dict:
    """Per-flux daily NSE / RMSE / bias on the pooled scored days, computed by the
    plotter's own helpers (``model``: pooled scored series per flux)."""
    import plot_ec_site_combined as P  # deferred: reads sys.argv at import
    v, obs = pl["valid"], pl["obs"]
    out = {}
    for k in FLUXES:
        m, o = np.asarray(model[k]).ravel(), np.asarray(obs[k]).ravel()
        b = P._pair(m, o, v)
        md, od = P._daily(m, b, pl["dt"]), P._daily(o, b, pl["dt"])
        st = P._nse(md, od)
        g = np.isfinite(md) & np.isfinite(od)
        st["rmse"] = float(np.sqrt(np.mean((md[g] - od[g]) ** 2))) if g.any() else np.nan
        out[k] = {kk: float(vv) for kk, vv in st.items()}
    out["loss"] = float(sum(1.0 - out[k]["nse"] for k in FLUXES))
    return out


def loss_jnp(model: dict, pl: dict):
    """The :func:`score_np` loss as a differentiable jnp expression.

    Same co-sampling as the plotter, recomputed from THIS forward pass (a step
    the model fails on drops out exactly as in the reported metric).  Returns NaN
    when a flux has fewer than ``_MIN_DAYS`` scored days (plotter: NSE = NaN).
    """
    spd = int(round(86400.0 / pl["dt"]))
    v, obs = pl["valid"], pl["obs"]
    total = 0.0
    for k in FLUXES:
        o = np.asarray(obs[k]).ravel()
        nd = len(o) // spd
        o2 = jnp.asarray(o[:nd * spd].reshape(nd, spd))
        m2 = jnp.asarray(model[k]).ravel()[:nd * spd].reshape(nd, spd)
        w = (jnp.asarray(v[:nd * spd].reshape(nd, spd))
             & jnp.isfinite(o2) & jnp.isfinite(m2))
        cnt = w.sum(1)
        day = (cnt / spd >= _MIN_COVER) & (cnt > 0)
        c = jnp.maximum(cnt, 1)
        md = jnp.where(w, m2, 0.0).sum(1) / c             # where: NaN-safe gradient
        od = jnp.where(w, o2, 0.0).sum(1) / c
        nday = day.sum()
        omean = jnp.where(day, od, 0.0).sum() / jnp.maximum(nday, 1)
        num = jnp.where(day, (md - od) ** 2, 0.0).sum()
        den = jnp.where(day, (od - omean) ** 2, 0.0).sum()
        ok = (nday >= _MIN_DAYS) & (den > 0)
        total = total + jnp.where(ok, num / jnp.where(ok, den, 1.0), jnp.nan)
    return total


def _model_dict(out: list, score: np.ndarray) -> dict:
    return {"GPP": out[0][score], "LE": out[1].ravel()[score], "H": out[4].ravel()[score]}


def _append(path: str, rec: dict) -> list:
    recs = json.load(open(path)) if os.path.exists(path) else []
    recs.append(rec)
    json.dump(recs, open(path, "w"), indent=1)
    return recs


def _windows(args) -> list:
    return [w for w in args.windows.split(",") if w]


def prepare(args, vs: float = 1.0, ss: float = 1.0, canopy: str | None = None,
            windows: list | None = None) -> list:
    """One harness context per window."""
    return [E.prepare_site(args.site, args.driver_dir, canopy=canopy or args.canopy,
                           vcmax_scale=vs, slope_scale=ss, start=w, ndays=args.ndays,
                           spinup_days=args.spinup_days,
                           site_tables=not args.no_site_tables)
            for w in (windows or _windows(args))]


def _check_identity(args) -> None:
    """Refuse to resume an output prefix written by a different experiment."""
    ident = dict(mode=args.mode, site=args.site, canopy=args.canopy,
                 driver_dir=os.path.abspath(args.driver_dir), windows=_windows(args),
                 ndays=args.ndays, spinup_days=args.spinup_days,
                 soil_spinup_days=E._SOIL_SPINUP_DAYS,
                 site_tables=not args.no_site_tables, lr=args.lr,
                 lo=SCALE_LO, hi=SCALE_HI)
    p = args.out + ".meta.json"
    if os.path.exists(p):
        old = json.load(open(p))
        if old != ident:
            raise SystemExit(f"{p} belongs to another experiment: {old} != {ident}")
    else:                     # atomic: parallel grid workers may race here
        json.dump(ident, open(p + f".{os.getpid()}", "w"), indent=1)
        os.replace(p + f".{os.getpid()}", p)


def _points(args) -> list:
    if not args.points:
        return [(vs, ss) for vs in GRID for ss in GRID]
    return [tuple(float(x) for x in p.split(",")) for p in args.points.split(";")]


def _cache(args, vs, ss, w) -> str:
    return os.path.join(args.out + ".cache", f"vc{vs!r}_m{ss!r}_{w}.nc")


def _load_cache(path: str) -> dict:
    """Scored series of one cached window run (the evaluation NetCDF)."""
    with xr.open_dataset(path) as ds:
        m = ds.score.values > 0
        out = {"GPP": ds.gpp_mod.values[m], "LE": ds.le_mod.values[m],
               "H": ds.h_mod.values[m]}
        bad = ~(np.isfinite(out["GPP"]) & np.isfinite(out["LE"]) & np.isfinite(out["H"]))
        # failed scored steps: reverted by the guard or non-finite output
        out["n_reverted"] = float(np.sum((np.nan_to_num(ds.reverted.values[m]) > 0) | bad))
        return out


def _best(recs: list, pts: list):
    """Lowest-loss record among the requested points; a point with any failed
    scored step may not win (it could score better by failing on hard steps)."""
    want = {(float(a), float(b)) for a, b in pts}
    ok = [r for r in recs if np.isfinite(r["loss"]) and r["n_reverted"] == 0
          and (r["vcmax_scale"], r["slope_scale"]) in want]
    return min(ok, key=lambda r: r["loss"]) if ok else None


def run_grid(args) -> None:
    """Run every (point, window) not yet cached (restricted by ``--only-*``);
    once all are cached, score each point on the pooled windows."""
    os.makedirs(args.out + ".cache", exist_ok=True)
    pts = _points(args)
    run_pts = ([tuple(float(x) for x in args.only_point.split(","))]
               if args.only_point else pts)
    run_win = [args.only_window] if args.only_window else _windows(args)
    for vs, ss in run_pts:
        for w in run_win:
            c = _cache(args, vs, ss, w)
            if os.path.exists(c):
                continue
            ctx, = prepare(args, vs, ss, windows=[w])
            out = E.simulate(ctx)
            tmp = f"{c}.{os.getpid()}.tmp"
            E.write_output(ctx, out, tmp)                 # full run kept for the figure
            os.replace(tmp, c)
            print(f"ran {args.site} {args.canopy} vc={vs} m={ss} window={w} "
                  f"reverted={int(np.nansum(out[7]))}", flush=True)
    if args.only_point or args.only_window:
        return
    ctxs = prepare(args)                          # observations / masks only
    pl = pool(ctxs)
    path = args.out + ".json"
    for vs, ss in pts:
        zs = [_load_cache(_cache(args, vs, ss, w)) for w in _windows(args)]
        model = {k: np.concatenate([z[k] for z in zs]) for k in FLUXES}
        sc = score_np(model, pl)
        rec = dict(site=args.site, canopy=args.canopy, vcmax_scale=vs, slope_scale=ss,
                   windows=_windows(args), n_reverted=int(sum(z["n_reverted"] for z in zs)),
                   **sc)
        _append(path, rec)
        print(f"grid {args.site} {args.canopy} vc={vs} m={ss} loss={sc['loss']:.4f} "
              + " ".join(f"{k}:NSE={sc[k]['nse']:.3f}/RMSE={sc[k]['rmse']:.2f}"
                         for k in FLUXES), flush=True)
    best = _best(json.load(open(path)), pts)
    if best is None:
        raise SystemExit(f"{args.site} {args.canopy}: no point is scoreable "
                         "without failed scored steps")
    json.dump(best, open(args.out + ".best.json", "w"), indent=1)
    print(f"BEST {args.site} {args.canopy}: vc={best['vcmax_scale']} "
          f"m={best['slope_scale']} loss={best['loss']:.4f}")


# ---------------------------------------------------------------- two-leaf AD
def _to_scale(theta):
    return SCALE_LO + (SCALE_HI - SCALE_LO) * jax.nn.sigmoid(theta)


def _to_theta(scale: float) -> float:
    u = (scale - SCALE_LO) / (SCALE_HI - SCALE_LO)
    return float(np.log(u / (1.0 - u)))


def make_ad_loss(ctxs: list):
    """(loss(params), forward(params), p0, pool) for the two-leaf scheme over the
    windows; params is a dict of unconstrained ``vcmax``/``slope`` leaves
    (scale = sigmoid-bounded)."""
    if any(c["is_clmml"] for c in ctxs):
        raise ValueError("AD calibration is two-leaf only (CLM-ML rollout is eager)")
    pl = pool(ctxs)

    def one(ctx, sv, ss):
        f, cp, doy = ctx["xs"]
        step = jax.checkpoint(ctx["step"])        # remat per step: bounded memory
        cps = _scale_two_leaf_params(ctx["d"]._replace(canopy_params=cp),
                                     sv, sv, ss, ss).canopy_params
        _s, out = jax.lax.scan(step, ctx["state0"], (f, cps, doy))
        m = np.asarray(ctx["score"])
        return (out[0].ravel()[m] / _GC_PER_UMOL_CO2, out[1].ravel()[m], out[4].ravel()[m])

    def forward(params):
        sv, ss = _to_scale(params["vcmax"]), _to_scale(params["slope"])
        parts = [one(c, sv, ss) for c in ctxs]
        return {k: jnp.concatenate([p[i] for p in parts])
                for i, k in enumerate(("GPP", "LE", "H"))}

    fwd = jax.jit(forward)
    p0 = {"vcmax": jnp.asarray(_to_theta(1.0)), "slope": jnp.asarray(_to_theta(1.0))}

    def loss(params):
        return loss_jnp(forward(params), pl)
    return loss, fwd, p0, pl


def run_adam(args) -> None:
    loss, fwd, p0, _pl = make_ad_loss(prepare(args, canopy="two_leaf"))
    vg = jax.jit(jax.value_and_grad(loss))
    tx = optax.adam(args.lr)
    ck = args.out + ".ckpt.pkl"
    if os.path.exists(ck):
        st = pickle.load(open(ck, "rb"))
        p, opt, it0, best = st["params"], st["opt"], st["it"], st["best"]
        print(f"resumed at iteration {it0}", flush=True)
    else:
        p, opt, it0, best = p0, tx.init(p0), 0, None
    for it in range(it0, args.iters):
        val, g = vg(p)
        if it == 0:
            assert_no_inert(g)                    # every trained scale must be live
        sv, ss = float(_to_scale(p["vcmax"])), float(_to_scale(p["slope"]))
        rec = dict(site=args.site, canopy="two_leaf", it=it, loss=float(val),
                   vcmax_scale=sv, slope_scale=ss,
                   grad={k: float(v) for k, v in g.items()})
        if not np.isfinite(rec["loss"]) or not all(np.isfinite(list(rec["grad"].values()))):
            raise FloatingPointError(f"non-finite loss/grad at iteration {it}: {rec}")
        if best is None or rec["loss"] < best["loss"]:
            best = rec
        _append(args.out + ".json", rec)
        print(f"adam {args.site} it={it} loss={rec['loss']:.4f} vc={sv:.3f} m={ss:.3f} "
              f"g={rec['grad']}", flush=True)
        upd, opt = tx.update(g, opt, p)
        p = optax.apply_updates(p, upd)
        pickle.dump(dict(params=p, opt=opt, it=it + 1, best=best), open(ck, "wb"))
    json.dump(best, open(args.out + ".best.json", "w"), indent=1)
    print(f"BEST {args.site} two_leaf: vc={best['vcmax_scale']:.4f} "
          f"m={best['slope_scale']:.4f} loss={best['loss']:.4f} (it {best['it']})")


def run_fdcheck(args) -> None:
    loss, fwd, p0, pl = make_ad_loss(prepare(args, canopy="two_leaf"))
    # instrument check: jnp loss == plotter-helper loss at the default point
    ref = score_np({k: np.asarray(v) for k, v in fwd(p0).items()}, pl)["loss"]
    lj = float(jax.jit(loss)(p0))
    print(f"loss jnp={lj:.12f} plotter={ref:.12f} diff={lj - ref:.3e}", flush=True)
    g = jax.jit(jax.grad(loss))(p0)
    lf = jax.jit(loss)
    ok = abs(lj - ref) < 1e-9
    for k in ("vcmax", "slope"):
        h = args.fd_rel * abs(float(p0[k]))
        pp = {**p0, k: p0[k] + h}
        pm = {**p0, k: p0[k] - h}
        fd = (float(lf(pp)) - float(lf(pm))) / (2 * h)
        r = float(g[k]) / fd if fd != 0 else np.inf
        ok &= abs(r - 1.0) < args.fd_tol
        print(f"FD {k}: AD={float(g[k]):.6e} FD={fd:.6e} ratio={r:.5f}", flush=True)
    print("FDCHECK", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, choices=("grid", "adam", "fdcheck"))
    ap.add_argument("--site", required=True)
    ap.add_argument("--canopy", default="two_leaf", choices=E.CANOPY_SCHEMES)
    ap.add_argument("--driver-dir", required=True)
    ap.add_argument("--windows", required=True,
                    help="comma-separated first scored day of each window (YYYY-MM-DD)")
    ap.add_argument("--ndays", type=int, required=True, help="scored days per window")
    ap.add_argument("--spinup-days", type=int, required=True,
                    help="unscored days before each window")
    ap.add_argument("--no-site-tables", action="store_true",
                    help="CLM-ML keeps its stock clumping / leaf optics")
    ap.add_argument("--points", default="",
                    help="grid: 'vc,m;vc,m' scale points (default: the 3x3 grid)")
    ap.add_argument("--only-point", default="", help="grid: run only this 'vc,m'")
    ap.add_argument("--only-window", default="", help="grid: run only this window")
    ap.add_argument("--out", default="results/ec_canopy_cal/run")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--fd-rel", type=float, default=1e-3)
    ap.add_argument("--fd-tol", type=float, default=0.02)
    args = ap.parse_args(argv)
    if args.mode in ("adam", "fdcheck") and args.canopy != "two_leaf":
        raise SystemExit(f"--mode {args.mode} is two-leaf only (CLM-ML is not "
                         "differentiable over a time-varying-LAI rollout); use grid")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.mode != "fdcheck":
        _check_identity(args)
    sys.argv = [sys.argv[0], "/dev/null", "/dev/null"]   # plotter module reads argv
    {"grid": run_grid, "adam": run_adam, "fdcheck": run_fdcheck}[args.mode](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

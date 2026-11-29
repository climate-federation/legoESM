"""Calibration of the JAX offline model against maps, with a prior and a Laplace posterior.

    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/calibrate_real.py \
        --init /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/jaxglobal_cesm2_1deg_v5_restart.npz

Windows of --days days are started in --seasons seasons from the spun-up state. Each is compared,
cell by cell, with satellite chlorophyll of that month (MARBL_CHL_FILE) and with WOA nitrate,
phosphate, silicate and oxygen (0-100 m). The cost is the area-weighted Huber misfit plus a Gaussian
prior around the CESM2 parameter values (in log space). L-BFGS-B minimises it with reverse-mode
gradients; the Laplace step then gives the posterior covariance from forward-mode Jacobians.
With --twin the "observations" come from the model itself with hidden parameters.

Writes /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/calibration_<res>deg_<name>.json
(readable by run_global_jax.py --params) and a .jsonl log of every evaluation.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from jax_offline import build  # noqa: E402

# the ten ecosystem parameters whose 29-day gradients were verified to 1 % (the two silica
# parameters are left out: tiny sensitivities and a hard cap that breaks differentiability)
PARAMS = {
    "PCref_per_day:sp": (1 / 3, 3), "PCref_per_day:diat": (1 / 3, 3),
    "z_umax_0_per_day:sp": (1 / 3, 3), "z_umax_0_per_day:diat": (1 / 3, 3),
    "kFe:sp": (1 / 4, 4), "kFe:diat": (1 / 4, 4),
    "agg_rate_min:sp": (1 / 4, 4), "parm_POC_diss": (1 / 3, 3),
    "z_mort2_0_per_day": (1 / 3, 3), "Q_10": (0.7, 1.5),
}


def chl_month_maps(g, path):
    """(12, ny, nx) monthly climatology of satellite chlorophyll [mg m-3] on the model grid (NaN = no data)."""
    import numpy as np
    import xarray as xr
    ds = xr.open_dataset(path)
    v = [n for n in ds.data_vars if ds[n].ndim >= 3][0]
    clim = ds[v].groupby("time.month").mean("time", skipna=True)
    latn = "lat" if "lat" in ds[v].dims else "latitude"
    lonn = "lon" if "lon" in ds[v].dims else "longitude"
    lon = np.asarray(ds[lonn].values, float)
    tgt_lon = g.lon_c if lon.min() < 0 else np.mod(g.lon_c, 360.0)
    out = clim.sel({latn: xr.DataArray(g.lat_c, dims="y"), lonn: xr.DataArray(tgt_lon, dims="x")}, method="nearest")
    a = np.asarray(out.transpose("month", "y", "x").values, float)
    ds.close()
    return np.where(np.isfinite(a) & (a > 0) & (a < 100.0), a, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--nz", type=int, default=None)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--bgc-substeps", type=int, default=2)
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--seasons", type=int, default=4)
    ap.add_argument("--init", default="auto")
    ap.add_argument("--name", default="")
    ap.add_argument("--maxiter", type=int, default=25)
    ap.add_argument("--prior-sd", type=float, default=0.25, help="prior sd as a fraction of each log range (0 = no prior)")
    ap.add_argument("--huber", type=float, default=3.0)
    ap.add_argument("--twin", action="store_true")
    ap.add_argument("--twin-spread", type=float, default=0.2)
    ap.add_argument("--no-laplace", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--tracer-chunk", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    build.setup_paths()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.optimize import minimize
    from legoesm.ocean.biogeochemistry.marbl.config import MarblConfig
    from jax_offline import cost as K
    from jax_offline import model as M

    os.makedirs(build.OUT, exist_ok=True)
    w = build.World(res=a.res, nz=a.nz, synthetic=a.synthetic)
    cfg0 = MarblConfig()
    spec = K.Spec(cfg0, PARAMS)
    npar = len(spec.keys)
    clim = w.climatology()
    st = w.settings(clim, a.dt, nbgc=a.bgc_substeps, batch=a.batch, n_iter=a.n_iter, positive="patankar",
                    tracer_chunk=a.tracer_chunk)
    n = int(round(a.days / a.dt))
    inner = max(1, int(round(n ** 0.5)))
    n = (n // inner) * inner
    run_rev = M.make_runner_nested(w.static, st, inner)                # reverse mode, checkpointed
    run_fwd = M.make_runner(w.static, st, checkpoint=False)            # forward runs and forward-mode Jacobians
    xco2 = float(w.m1.atm_pco2(1995))
    fields = ("logchl", "NO3", "PO4", "SiO3", "O2") + (("NPP", "POC_100") if a.twin else ())
    predict, keys, wt0 = K.make_predict_grid(w, fields=fields)
    name = a.name or ("twin" if a.twin else "obs")
    stem = os.path.join(build.OUT, f"calibration_{a.res:g}deg_{name}")

    # ---- start states in the seasons ------------------------------------------------------
    t_all = time.time()
    C = jnp.asarray(w.initial(a.init)[0])
    steps_year = int(round(365.0 / a.dt))
    month = 0                                        # a restart written mid-year starts the windows from that month
    if os.path.exists(a.init):
        z = np.load(a.init)
        month = int(z["month"]) if "month" in z.files else 0
    off = build.month_edges(steps_year)[month] * a.dt
    if month:
        print(f"restart is {month} months into a year: windows start from day {off:.0f}")
    starts = [int(round(s * steps_year / a.seasons)) for s in range(a.seasons)]
    fwd = jax.jit(run_fwd, static_argnums=(5,))
    C0s, t0s = [np.asarray(C)], [off]
    for s in range(1, a.seasons):
        C, _ = fwd(C, cfg0, clim, xco2, off + starts[s - 1] * a.dt, starts[s] - starts[s - 1])
        C0s.append(np.asarray(C)); t0s.append(off + starts[s] * a.dt)
    print(f"{a.seasons} windows of {n} steps = {n * a.dt:.0f} days, starting on days {[round(t) for t in t0s]}; "
          f"{npar} parameters; {len(keys)} maps per window  [{time.time() - t_all:.0f} s]", flush=True)

    def model(u, C0, t0):
        Cend, acc = run_rev(C0, spec.cfg(cfg0, u), clim, xco2, t0, n)
        return predict(Cend, acc)

    def model_fwd(u, C0, t0):
        Cend, acc = run_fwd(C0, spec.cfg(cfg0, u), clim, xco2, t0, n)
        return predict(Cend, acc)

    # ---- observations -----------------------------------------------------------------------
    u_start = np.clip(spec.u0, 0.0, 1.0)
    obs = []
    if a.twin:
        rng = np.random.default_rng(a.seed)
        u_true = np.clip(u_start + a.twin_spread * rng.uniform(-1, 1, npar), 0.02, 0.98)
        mf = jax.jit(model_fwd)
        for C0, t0 in zip(C0s, t0s):
            y = np.asarray(mf(jnp.asarray(u_true), jnp.asarray(C0), t0))
            obs.append((y, K.grid_sigma(y, keys), wt0.copy()))
        print("twin experiment: observations generated by the model with hidden parameters")
    else:
        ywoa, swoa, okwoa = K.observations_grid(w, [k for k in keys if k != "logchl"])
        chl_path = os.environ.get("MARBL_CHL_FILE", "")
        chl = chl_month_maps(w.g, chl_path) if (chl_path and not a.synthetic) else None
        if chl is None:
            print("WARNING: no satellite chlorophyll (MARBL_CHL_FILE not set); fitting nutrients and oxygen only")
        for t0 in t0s:
            y = np.zeros((len(keys),) + w.area.shape); sg = np.ones_like(y); ok = np.zeros(y.shape, bool)
            y[1:], sg[1:], ok[1:] = ywoa, swoa, okwoa
            if chl is not None:
                mon = int(((t0 + 0.5 * n * a.dt) % 365.0) // (365.0 / 12.0)) % 12
                c = chl[mon]
                ok[0] = np.isfinite(c) & (w.area > 0)
                y[0] = np.where(ok[0], np.log10(np.where(ok[0], c, 1.0) + 0.01), 0.0)
                sg[0] = K.GRID_SIGMA["logchl"][1]
            wt = wt0 * ok
            wt = wt / np.maximum(wt.sum(axis=(1, 2), keepdims=True), 1e-30)
            obs.append((y, sg, wt))
        print("observations: " + ", ".join(f"{k} {int(obs[0][2][i].astype(bool).sum())} cells" for i, k in enumerate(keys)))

    scale = 100.0                                   # cost = 100 x area-mean Huber loss, summed over maps and windows

    def Js(u, C0, t0, y, sg, wt):
        ym = model(u, C0, t0)
        return scale * jnp.sum(wt * K.huber((ym - y) / sg, a.huber)), ym

    vg = jax.jit(jax.value_and_grad(Js, has_aux=True))
    log = open(stem + ".jsonl", "a")
    best = dict(J=np.inf)
    t0_fit = time.time()

    def fun(u):
        j, gr, parts, yms = 0.0, np.zeros(npar), [], []
        for C0, t0, (y, sg, wt) in zip(C0s, t0s, obs):
            (js, ym), g = vg(jnp.asarray(u), jnp.asarray(C0), t0, jnp.asarray(y), jnp.asarray(sg), jnp.asarray(wt))
            j += float(js); gr += np.asarray(g, float); parts.append(float(js)); yms.append(np.asarray(ym))
        prior = 0.5 * float(np.sum(((u - u_start) / a.prior_sd) ** 2)) if a.prior_sd > 0 else 0.0
        if a.prior_sd > 0:
            gr = gr + (u - u_start) / a.prior_sd ** 2
        if not np.isfinite(j) or not np.all(np.isfinite(gr)):
            return 1e8, np.zeros_like(u)
        rec = dict(n=fun.n, J=j + prior, misfit=j, prior=prior, per_window=parts, gnorm=float(np.linalg.norm(gr)),
                   u=list(map(float, u)), theta=spec.as_dict(u), hours=(time.time() - t0_fit) / 3600.0)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if j + prior < best["J"]:
            best.update(J=j + prior, misfit=j, u=np.array(u), yms=yms)
        if fun.n == 0:
            best["yms0"], best["J0"] = yms, j
        print(f"  eval {fun.n:3d}  J {j + prior:10.4f}  misfit {j:10.4f}  prior {prior:7.3f}  |grad| {rec['gnorm']:9.3e}  "
              f"[{rec['hours']:.2f} h]", flush=True)
        fun.n += 1
        return j + prior, gr

    fun.n = 0
    res = minimize(fun, u_start, jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * npar,
                   options=dict(maxiter=a.maxiter, maxfun=2 * a.maxiter + 5, ftol=1e-8, gtol=1e-6))
    u = best["u"]
    print(f"\n{res.message}; {fun.n} evaluations, {(time.time() - t0_fit) / 3600.0:.2f} h")
    print(f"misfit: {best['J0']:.3f} at the CESM2 values -> {best['misfit']:.3f} fitted")
    print(f"{'map':<10s}{'rms misfit / sigma at CESM2 values':>36s}{'fitted':>10s}")
    for i, k in enumerate(keys):
        r0 = np.sqrt(np.mean([(wt[i] * ((y0[i] - y[i]) / sg[i]) ** 2).sum() for y0, (y, sg, wt) in zip(best["yms0"], obs)]))
        r1 = np.sqrt(np.mean([(wt[i] * ((y1[i] - y[i]) / sg[i]) ** 2).sum() for y1, (y, sg, wt) in zip(best["yms"], obs)]))
        print(f"{k:<10s}{r0:>36.3f}{r1:>10.3f}")

    # ---- Laplace: Gauss-Newton Hessian from forward-mode Jacobians -------------------------
    sd = corr = None
    if not a.no_laplace:
        t_l = time.time()
        jvp = jax.jit(lambda u_, v_, C0, t0: jax.jvp(lambda x: model_fwd(x, C0, t0), (u_,), (v_,)))
        H = np.zeros((npar, npar))
        for C0, t0, (y, sg, wt) in zip(C0s, t0s, obs):
            cols = []
            for j in range(npar):
                ym, dy = jvp(jnp.asarray(u), jnp.asarray(np.eye(npar)[j]), jnp.asarray(C0), t0)
                cols.append(np.asarray(dy))
            r = (np.asarray(ym) - y) / sg
            wgt = scale * wt * (np.abs(r) <= a.huber) / sg ** 2
            Jm = np.stack([c.ravel() for c in cols], axis=1)
            H += Jm.T @ (wgt.ravel()[:, None] * Jm)
        if a.prior_sd > 0:
            H += np.eye(npar) / a.prior_sd ** 2
        cov = np.linalg.pinv(H)
        sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
        corr = cov / np.maximum(np.outer(sd, sd), 1e-30)
        print(f"\nLaplace posterior ({npar * a.seasons} forward-mode Jacobian columns, {(time.time() - t_l) / 60.0:.0f} min)")
    v0, v1 = spec.as_dict(u_start), spec.as_dict(u)
    vt = spec.as_dict(u_true) if a.twin else None
    lr = np.log(spec.hi / spec.lo)
    hdr = f"{'parameter':<24s}{'CESM2':>10s}{'fitted':>11s}{'change':>9s}"
    hdr += f"{'+/- factor':>12s}{'sd/prior':>10s}" if sd is not None else ""
    hdr += f"{'truth':>11s}{'error':>8s}" if a.twin else ""
    print(hdr)
    for j, k in enumerate(spec.keys):
        line = f"{k:<24s}{v0[k]:>10.4g}{v1[k]:>11.4g}{(v1[k] / v0[k] - 1) * 100:>8.0f}%"
        if sd is not None:
            line += f"{np.exp(sd[j] * lr[j]):>12.3f}{(sd[j] / a.prior_sd if a.prior_sd > 0 else float('nan')):>10.2f}"
        if a.twin:
            line += f"{vt[k]:>11.4g}{(v1[k] / vt[k] - 1) * 100:>7.1f}%"
        print(line + ("   AT BOUND" if min(u[j], 1 - u[j]) < 1e-3 else ""))
    if corr is not None:
        pairs = sorted(((abs(corr[i, j]), i, j) for i in range(npar) for j in range(i)), reverse=True)[:6]
        print("strongest posterior correlations: " + "; ".join(f"{spec.keys[i]} ~ {spec.keys[j]} {corr[i, j]:+.2f}" for _, i, j in pairs))
        print("(the posterior widths depend on the weight given to the data, 100 x the area-mean loss per map; "
              "read them as relative, not absolute, uncertainties)")
    json.dump(dict(theta=v1, default=v0, J=best["J"], misfit=best["misfit"], misfit_default=best["J0"], res=a.res,
                   days=n * a.dt, seasons=a.seasons, maps=keys, prior_sd=a.prior_sd, twin=a.twin,
                   truth=vt, u=u.tolist(), sd_u=None if sd is None else sd.tolist(),
                   corr=None if corr is None else corr.tolist(), params=spec.keys,
                   source="calibrate_real.py: L-BFGS-B with reverse-mode gradients, Laplace posterior"),
              open(stem + ".json", "w"), indent=1)
    print(f"wrote {stem}.json")


if __name__ == "__main__":
    main()

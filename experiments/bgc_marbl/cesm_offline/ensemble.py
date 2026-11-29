"""Ensemble calibration on multi-year runs: no gradients, a statistical emulator in their place.

Why: a fit on 30-day windows lowers its own misfit but makes the 20-year state worse, because a
short window sees how fast the model leaves its starting state and not where it ends up. Here every
member is a 20-year run, and the data choose the parameters through an emulator of the long-term state.

    python ensemble.py design  --name ens1 --n 40          # write the parameter sets (no model needed)
    python ensemble.py collect --name ens1                  # read the members' output, score against observations
    python ensemble.py fit     --name ens1                  # emulator, best parameters, uncertainty
    python ensemble.py design  --name ens2 --n 20 --from ens1   # second wave around the first result

Files are in <output>/ens/<name>/ ; the fitted parameters go to <output>/calibration_1deg_<name>.json,
which run_global_jax.py --params reads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("JAX_OFFLINE_OUT", os.path.join(HERE, "output"))

# CESM2 defaults of the ten parameters (MarblConfig) and the factor each may move by in one wave
REF = {
    "PCref_per_day:sp": 5.0, "PCref_per_day:diat": 5.0,
    "z_umax_0_per_day:sp": 3.3, "z_umax_0_per_day:diat": 3.15,
    "kFe:sp": 3.0e-5, "kFe:diat": 7.0e-5,
    "agg_rate_min:sp": 0.01, "parm_POC_diss": 100.0,
    "z_mort2_0_per_day": 0.4, "Q_10": 1.7,
}
FACTOR = {k: 2.0 for k in REF}
FACTOR["Q_10"] = 1.25
KEYS = list(REF)
PRIOR_SD = 0.5          # prior standard deviation in x, where x = -1 ... +1 spans 1/factor ... factor


def edir(name):
    return os.path.join(OUT, "ens", name)


def to_theta(x, centre, factor):
    return {k: float(centre[k] * factor[k] ** x[i]) for i, k in enumerate(KEYS)}


# ----------------------------------------------------------------------------- design

def latin_hypercube(n, d, rng):
    X = np.empty((n, d))
    for j in range(d):
        X[:, j] = -1.0 + 2.0 * (rng.permutation(n) + rng.random(n)) / n
    return X


def cmd_design(a):
    rng = np.random.default_rng(a.seed)
    centre, factor = dict(REF), dict(FACTOR)
    if a.source:                                   # second wave: centred on the first fit, half the range
        fit = json.load(open(os.path.join(OUT, f"calibration_1deg_{a.source}.json")))
        centre = {k: float(fit["theta"][k]) for k in KEYS}
        factor = {k: float(FACTOR[k] ** a.shrink) for k in KEYS}
    X = np.vstack([np.zeros((1, len(KEYS))), latin_hypercube(a.n, len(KEYS), rng)])
    d = edir(a.name)
    os.makedirs(d, exist_ok=True)
    for i, x in enumerate(X):
        json.dump({"theta": to_theta(x, centre, factor), "x": x.tolist()}, open(os.path.join(d, f"m{i:02d}.json"), "w"), indent=1)
    json.dump({"keys": KEYS, "centre": centre, "factor": factor, "ref": REF, "X": X.tolist(), "seed": a.seed,
               "source": a.source or ""}, open(os.path.join(d, "design.json"), "w"), indent=1)
    print(f"{len(X)} parameter sets in {d} (m00 = centre, m01-m{a.n:02d} = Latin hypercube)")
    print(f"{'parameter':<24s}{'centre':>12s}{'lowest':>12s}{'highest':>12s}")
    for j, k in enumerate(KEYS):
        v = np.array([centre[k] * factor[k] ** x for x in X[:, j]])
        print(f"{k:<24s}{centre[k]:>12.4g}{v.min():>12.4g}{v.max():>12.4g}")


# ----------------------------------------------------------------------------- collect

# interior targets: volume-weighted means of oxygen and nitrate by latitude band and depth layer.
# The atlas on the model grid is valid to 2000 m, and deeper water does not respond within a member.
LAYERS = ((100.0, 200.0), (200.0, 500.0), (500.0, 1000.0), (1000.0, 2000.0))
INTERIOR = {"O2": (0.10, 5.0), "NO3": (0.15, 0.3)}          # tolerance: fraction of the value, floor
BANDS = (("Southern Ocean  (<50S)", (-80, -50)), ("S subtrop gyre  (40-15S)", (-40, -15)), ("equatorial      (5S-5N)", (-5, 5)),
         ("N subtrop gyre  (15-40N)", (15, 40)), ("subpolar N      (>45N)", (45, 70)))


def interior_means(F, zc, dz, wet3, area, lat):
    """{(layer, band): volume-weighted mean of the 3-D field F}; cells that are land or NaN carry no weight."""
    out = {}
    good = wet3 & np.isfinite(F)
    Fz = np.where(good, F, 0.0)
    for lo, hi in LAYERS:
        k = (zc > lo) & (zc <= hi)
        H = (dz[k][:, None, None] * good[k]).sum(0) * area                      # volume of the layer in each column
        S = (Fz[k] * dz[k][:, None, None]).sum(0) * area
        for b, (la, lb) in BANDS:
            rows = (lat >= la) & (lat <= lb)
            if H[rows].sum() > 0:
                out[(f"{lo:.0f}-{hi:.0f} m", b)] = float(S[rows].sum() / H[rows].sum())
    return out


def cmd_collect(a):
    sys.path.insert(0, os.path.dirname(HERE))
    from jax_offline import build
    build.setup_paths(verbose=False)
    import jax.numpy as jnp
    from jax_offline import cost as K
    d = edir(a.name)
    des = json.load(open(os.path.join(d, "design.json")))
    X = np.array(des["X"])
    w = build.World(res=1.0, nz=None, verbose=False)
    predict, keys, _ = K.make_predict(w)
    names = list(w.names)
    years = list(range(a.y0, a.y1 + 1))
    Y, glob, ok = np.full((len(X), len(keys)), np.nan), np.full((len(X), 3), np.nan), np.zeros(len(X), bool)
    g, wet3 = w.g, np.asarray(w.masks["wet3"], bool)
    geo = (np.asarray(g.zc, float), np.asarray(g.dz, float), wet3, np.asarray(w.area, float), np.asarray(g.lat_c, float))
    obs_i = {t: interior_means(np.asarray(w.woa[t], float), *geo) for t in INTERIOR if t in w.woa}
    keys_i = [f"{t} {lay}::{b}" for t in obs_i for (lay, b) in obs_i[t]]
    y_i = np.array([obs_i[t][lb] for t in obs_i for lb in obs_i[t]])
    sig_i = np.array([max(INTERIOR[t][0] * abs(obs_i[t][lb]), INTERIOR[t][1]) for t in obs_i for lb in obs_i[t]])
    Yi = np.full((len(X), len(keys_i)), np.nan)
    gm = lambda f: float((f * w.area).sum() / w.area.sum())                                  # noqa: E731
    for i in range(len(X)):
        files = [os.path.join(OUT, f"jaxglobal_cesm2_1deg_{a.name}_m{i:02d}_{y}.npz") for y in years]
        if not all(os.path.exists(f) for f in files):
            print(f"  m{i:02d}: output incomplete, left out"); continue
        acc_y, acc_g, acc_i = [], [], []
        for f in files:
            z = np.load(f)
            C = np.zeros(w.Ctar.shape)
            for t in K.FIT_TRACERS:
                C[names.index(t)] = z[f"{t}_3d"]
            acc_y.append(np.asarray(predict(jnp.asarray(C), {"chl_surf": jnp.asarray(z["chl_surf"].mean(axis=0))})))
            tot = lambda k: float((np.asarray(z[k], float).mean(axis=0) * w.area).sum() * 12e-18 * 365.0)   # noqa: E731
            acc_g.append([tot("NPP"), tot("POC_100"), gm(np.asarray(z["chl_surf"], float).mean(axis=0))])
            mi = {t: interior_means(np.asarray(z[f"{t}_3d"], float), *geo) for t in obs_i}
            acc_i.append([mi[t][lb] for t in obs_i for lb in obs_i[t]])
        Y[i], glob[i], Yi[i] = np.mean(acc_y, 0), np.mean(acc_g, 0), np.mean(acc_i, 0)
        ok[i] = bool(np.isfinite(Y[i]).all() and np.isfinite(Yi[i]).all())
        print(f"  m{i:02d}: NPP {glob[i, 0]:.1f} PgC/yr, export {glob[i, 1]:.2f}, chl {glob[i, 2]:.3f}", flush=True)
    y, sig = K.observations(w, keys, verbose=False)
    r = (Y - y) / sig
    J = np.where(np.abs(r) <= 3, 0.5 * r ** 2, 3 * (np.abs(r) - 1.5)).sum(1)
    ri = (Yi - y_i) / sig_i
    Ji = np.where(np.abs(ri) <= 3, 0.5 * ri ** 2, 3 * (np.abs(ri) - 1.5)).sum(1)
    np.savez(os.path.join(d, "results.npz"), X=X, Y=Y, ok=ok, keys=np.array(keys), obs=np.asarray(y), sigma=np.asarray(sig),
             glob=glob, J=J, Y_int=Yi, keys_int=np.array(keys_i), obs_int=y_i, sigma_int=sig_i, J_int=Ji)
    print(f"interior targets: {len(keys_i)} (oxygen and nitrate, {len(LAYERS)} layers to 2000 m); "
          f"their cost at the centre m00: {Ji[0]:.1f}")
    print(f"{int(ok.sum())} of {len(X)} members complete; cost J of the centre m00: {J[0]:.1f}; "
          f"lowest in the ensemble: {np.nanmin(np.where(ok, J, np.nan)):.1f} (m{int(np.nanargmin(np.where(ok, J, np.nan))):02d})")


# ----------------------------------------------------------------------------- emulator

class GP:
    """Gaussian process with a linear and a squared-exponential (one length per parameter) kernel."""

    def __init__(self, X, y):
        from scipy.optimize import minimize
        self.X, self.mu, self.sd = X, float(y.mean()), float(y.std()) or 1.0
        self.y = (y - self.mu) / self.sd
        d = X.shape[1]
        p0 = np.concatenate([[np.log(0.5), np.log(0.7)], np.full(d, np.log(2.0)), [np.log(0.1)]])
        bounds = [(-5, 2), (-5, 2)] + [(np.log(0.4), np.log(20.0))] * d + [(np.log(0.02), np.log(1.0))]
        res = minimize(self._nll, p0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=200))
        self.p = res.x
        K = self._K(X, X, self.p) + np.exp(2 * self.p[-1]) * np.eye(len(X))
        self.Ki = np.linalg.inv(K)
        self.alpha = self.Ki @ self.y

    @staticmethod
    def _K(A, B, p):
        d = A.shape[1]
        lin, amp, ell = np.exp(2 * p[0]), np.exp(2 * p[1]), np.exp(p[2:2 + d])
        D = ((A[:, None, :] - B[None, :, :]) / ell) ** 2
        return lin * A @ B.T + amp * np.exp(-0.5 * D.sum(-1))

    def _nll(self, p):
        K = self._K(self.X, self.X, p) + np.exp(2 * p[-1]) * np.eye(len(self.X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L.T, np.linalg.solve(L, self.y))
        return 0.5 * float(self.y @ a) + float(np.log(np.diag(L)).sum())

    def predict(self, Xs):
        Ks = self._K(Xs, self.X, self.p)
        m = Ks @ self.alpha
        v = np.diag(self._K(Xs, Xs, self.p)) - np.einsum("ij,jk,ik->i", Ks, self.Ki, Ks) + np.exp(2 * self.p[-1])
        return self.mu + self.sd * m, self.sd ** 2 * np.maximum(v, 1e-12)

    def loo(self):
        """leave-one-out predictions (closed form)"""
        return self.mu + self.sd * (self.y - self.alpha / np.diag(self.Ki))


def huber(r, c=3.0):
    a = np.abs(r)
    return np.where(a <= c, 0.5 * r ** 2, c * (a - 0.5 * c))


def cmd_fit(a):
    from scipy.optimize import minimize
    d = edir(a.name)
    des = json.load(open(os.path.join(d, "design.json")))
    z = np.load(os.path.join(d, "results.npz"))
    ok = z["ok"]
    X, Y, obs, sig, keys = z["X"][ok], z["Y"][ok], z["obs"], z["sigma"], [str(k) for k in z["keys"]]
    if a.targets == "all" and "Y_int" in z.files:
        Y, obs, sig = np.hstack([Y, z["Y_int"][ok]]), np.concatenate([obs, z["obs_int"]]), np.concatenate([sig, z["sigma_int"]])
        keys = keys + [str(k) for k in z["keys_int"]]
    print(f"targets: {'surface and interior' if a.targets == 'all' else 'surface only'}")
    n, npar = X.shape
    print(f"ensemble {a.name}: {n} members, {npar} parameters, {len(keys)} observed quantities")
    gps = [GP(X, Y[:, i]) for i in range(len(keys))]
    loo = np.stack([g.loo() for g in gps], 1)
    r2 = 1.0 - ((loo - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    err = np.sqrt(((loo - Y) ** 2).mean(0)) / sig
    print("emulator check, leaving each member out in turn (R2 near 1 and an error well below 1 sigma are wanted):")
    for i, k in enumerate(keys):
        print(f"  {k.replace('::', '  '):<36s} R2 {r2[i]:5.2f}   rms error {err[i]:5.2f} sigma   spread in ensemble {Y[:, i].std() / sig[i]:5.2f} sigma")
    usable = r2 > a.min_r2
    print(f"{int(usable.sum())} of {len(keys)} quantities are emulated well enough (R2 > {a.min_r2}) and enter the fit")

    def cost(x, parts=False):
        mv = [g.predict(x[None]) for g in gps]
        m, v = np.array([q[0][0] for q in mv]), np.array([q[1][0] for q in mv])
        r = (m - obs) / np.sqrt(sig ** 2 + v)                       # emulator uncertainty widens the tolerance
        j = huber(r) * usable
        prior = 0.5 * float(np.sum((x / PRIOR_SD) ** 2))
        return (j, m, prior) if parts else float(j.sum()) + prior

    rng = np.random.default_rng(0)
    starts = [np.zeros(npar)] + [X[i] for i in np.argsort([cost(x) for x in X])[:5]] + list(rng.uniform(-1, 1, (10, npar)))
    best = min((minimize(cost, s, method="L-BFGS-B", bounds=[(-1.0, 1.0)] * npar) for s in starts), key=lambda r: r.fun)
    xb = best.x
    # posterior by random-walk Metropolis on the emulator
    x, f, chain, step = xb.copy(), cost(xb), [], 0.08
    for it in range(a.mcmc):
        xn = x + step * rng.standard_normal(npar)
        if np.all(np.abs(xn) <= 1.0):
            fn = cost(xn)
            if np.log(rng.random()) < f - fn:
                x, f = xn, fn
        if it >= a.mcmc // 5:
            chain.append(x.copy())
    chain = np.array(chain)
    sd, corr = chain.std(0), np.corrcoef(chain.T)
    centre, factor = des["centre"], des["factor"]
    theta = to_theta(xb, centre, factor)
    j0, m0, _ = cost(np.zeros(npar), parts=True)
    jb, mb, pb = cost(xb, parts=True)
    print(f"\nemulated cost over the fitted quantities: {j0.sum():.1f} at the centre -> {jb.sum():.1f} at the best parameters (prior term {pb:.2f})")
    print(f"{'parameter':<24s}{'CESM2':>11s}{'fitted':>11s}{'change':>9s}{'+/- factor':>12s}{'sd/prior':>10s}")
    for j, k in enumerate(KEYS):
        flag = "   AT EDGE OF RANGE" if abs(xb[j]) > 0.98 else ""
        print(f"{k:<24s}{REF[k]:>11.4g}{theta[k]:>11.4g}{100 * (theta[k] / REF[k] - 1):>+8.0f}%{factor[k] ** sd[j]:>12.3f}{sd[j] / PRIOR_SD:>10.2f}{flag}")
    pairs = sorted(((abs(corr[i, j]), i, j) for i in range(npar) for j in range(i)), reverse=True)[:5]
    print("strongest posterior correlations: " + "; ".join(f"{KEYS[i]} ~ {KEYS[j]} {corr[i, j]:+.2f}" for _, i, j in pairs))
    print(f"\n{'quantity, band':<36s}{'observed':>10s}{'centre':>10s}{'fitted':>10s}{'sigma':>8s}")
    for i, k in enumerate(keys):
        print(f"{k.replace('::', '  '):<36s}{obs[i]:>10.3f}{m0[i]:>10.3f}{mb[i]:>10.3f}{sig[i]:>8.3f}{'' if usable[i] else '   (not fitted)'}")
    out = os.path.join(OUT, f"calibration_1deg_{a.name}{'' if a.targets == 'all' else '_surface'}.json")
    json.dump(dict(theta=theta, x=xb.tolist(), sd_x=sd.tolist(), corr=corr.tolist(), params=KEYS, centre=centre, factor=factor,
                   J_centre=float(j0.sum()), J_fitted=float(jb.sum()), r2=r2.tolist(), usable=usable.tolist(), members=int(n),
                   targets=a.targets, keys=keys, fitted=mb.tolist(), observed=obs.tolist(),
                   source="ensemble.py: Gaussian-process emulator of 20-year runs, Metropolis posterior"), open(out, "w"), indent=1)
    print(f"\nwrote {out}")
    print("the emulated cost is a prediction: confirm it with a model run at the fitted parameters before using them")


def cmd_confirm(a):
    """A model run at the fitted parameters, scored exactly as the members were, next to the emulator's prediction."""
    sys.path.insert(0, os.path.dirname(HERE))
    from jax_offline import build
    build.setup_paths(verbose=False)
    import jax.numpy as jnp
    from jax_offline import cost as K
    d = edir(a.name)
    fpath = a.fit or os.path.join(OUT, f"calibration_1deg_{a.name}.json")
    fit = json.load(open(fpath))
    z0 = np.load(os.path.join(d, "results.npz"))
    keys_s, keys_i = [str(k) for k in z0["keys"]], [str(k) for k in z0["keys_int"]]
    obs = np.concatenate([z0["obs"], z0["obs_int"]])
    sig = np.concatenate([z0["sigma"], z0["sigma_int"]])
    ctrl = np.concatenate([z0["Y"][0], z0["Y_int"][0]])                       # member m00, the CESM2 defaults
    keys = keys_s + keys_i
    pred = np.full(len(keys), np.nan)                                         # emulator at the fitted parameters
    used = np.zeros(len(keys), bool)
    if "fitted" in fit:                                                       # an emulator fit carries its own prediction
        for k, v, u in zip(fit["keys"], fit["fitted"], fit.get("usable", [True] * len(fit["keys"]))):
            pred[keys.index(k)], used[keys.index(k)] = v, bool(u)

    w = build.World(res=1.0, nz=None, verbose=False)
    predict, kk, _ = K.make_predict(w)
    assert list(kk) == keys_s, "the surface quantities differ from those of the ensemble"
    names = list(w.names)
    g = w.g
    geo = (np.asarray(g.zc, float), np.asarray(g.dz, float), np.asarray(w.masks["wet3"], bool), np.asarray(w.area, float),
           np.asarray(g.lat_c, float))
    tr_i = [t for t in INTERIOR if t in w.woa]
    order = [(t, lb) for t in tr_i for lb in interior_means(np.asarray(w.woa[t], float), *geo)]
    assert [f"{t} {lay}::{b}" for t, (lay, b) in order] == keys_i, "the interior quantities differ from those of the ensemble"
    years = list(range(a.y0, a.y1 + 1))
    files = [os.path.join(OUT, f"jaxglobal_cesm2_1deg_{a.tag}_{y}.npz") for y in years]
    miss = [f for f in files if not os.path.exists(f)]
    if miss:
        raise SystemExit(f"{len(miss)} of {len(files)} yearly files of run '{a.tag}' are missing, first: {miss[0]}")
    acc_s, acc_i, acc_g = [], [], []
    for f in files:
        z = np.load(f)
        C = np.zeros(w.Ctar.shape)
        for t in K.FIT_TRACERS:
            C[names.index(t)] = z[f"{t}_3d"]
        acc_s.append(np.asarray(predict(jnp.asarray(C), {"chl_surf": jnp.asarray(z["chl_surf"].mean(axis=0))})))
        mi = {t: interior_means(np.asarray(z[f"{t}_3d"], float), *geo) for t in tr_i}
        acc_i.append([mi[t][lb] for t, lb in order])
        tot = lambda k: float((np.asarray(z[k], float).mean(axis=0) * w.area).sum() * 12e-18 * 365.0)   # noqa: E731
        acc_g.append([tot("NPP"), tot("POC_100"), float((np.asarray(z["chl_surf"], float).mean(axis=0) * w.area).sum() / w.area.sum())])
    run = np.concatenate([np.mean(acc_s, 0), np.mean(acc_i, 0)])
    glob = np.mean(acc_g, 0)

    def J(v, sel):
        r = (v[sel] - obs[sel]) / sig[sel]
        return float(np.where(np.abs(r) <= 3, 0.5 * r ** 2, 3 * (np.abs(r) - 1.5)).sum())

    ns = len(keys_s)
    have_pred = bool(np.isfinite(pred).any())
    surf, inte = np.arange(len(keys)) < ns, np.arange(len(keys)) >= ns
    print(f"confirmation of {fpath}\nwith the model run '{a.tag}', mean of {years[0]}-{years[-1]} "
          f"(NPP {glob[0]:.1f} PgC/yr, export {glob[1]:.2f}, chl {glob[2]:.3f})")
    print(f"\n{'quantity, band':<36s}{'observed':>10s}{'control':>10s}{'emulator':>10s}{'model run':>11s}{'sigma':>8s}{'(run-obs)/s':>13s}")
    for i, k in enumerate(keys):
        e = f"{pred[i]:>10.3f}" if np.isfinite(pred[i]) else f"{'-':>10s}"
        note = "" if used[i] or not have_pred else ("   (not fitted)" if np.isfinite(pred[i]) else "   (not a target of this fit)")
        print(f"{k.replace('::', '  '):<36s}{obs[i]:>10.3f}{ctrl[i]:>10.3f}{e}{run[i]:>11.3f}{sig[i]:>8.3f}{(run[i] - obs[i]) / sig[i]:>+13.2f}{note}")
    have = np.isfinite(pred)
    print(f"\n{'cost (same tolerances as the ensemble)':<44s}{'control':>10s}{'emulator':>10s}{'model run':>11s}")
    for label, sel in (("surface quantities", surf), ("interior oxygen and nitrate", inte), ("all", surf | inte)):
        e = f"{J(pred, sel):>10.1f}" if have[sel].all() else f"{'-':>10s}"
        print(f"{label:<44s}{J(ctrl, sel):>10.1f}{e}{J(run, sel):>11.1f}")
    if have.any():
        dev = (run[have] - pred[have]) / sig[have]
        worst = np.argsort(-np.abs(dev))[:5]
        kh = [k for k, h in zip(keys, have) if h]
        print(f"emulator against model run: rms difference {np.sqrt(np.mean(dev ** 2)):.2f} sigma; largest: "
              + ", ".join(f"{kh[i].replace('::', ' ')} {dev[i]:+.1f}" for i in worst))
    better = J(run, surf | inte) < J(ctrl, surf | inte)
    print("the fitted parameters " + ("lower" if better else "DO NOT lower") + " the cost of the model itself")
    out = os.path.join(OUT, f"confirm_1deg_{a.tag}.json")
    json.dump(dict(fit=fpath, tag=a.tag, years=[years[0], years[-1]], keys=keys, observed=obs.tolist(), sigma=sig.tolist(),
                   control=ctrl.tolist(), emulator=[None if not np.isfinite(v) else float(v) for v in pred], model=run.tolist(),
                   J_control=[J(ctrl, surf), J(ctrl, inte)], J_model=[J(run, surf), J(run, inte)],
                   npp=float(glob[0]), export=float(glob[1]), chl=float(glob[2])), open(out, "w"), indent=1)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("design"); p.add_argument("--name", default="ens1"); p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--from", dest="source", default="")
    p.add_argument("--shrink", type=float, default=0.5, help="second wave: range as a power of the first (0.5 = square root)")
    p = sub.add_parser("collect"); p.add_argument("--name", default="ens1")
    p.add_argument("--y0", type=int, default=2003); p.add_argument("--y1", type=int, default=2014)
    p = sub.add_parser("fit"); p.add_argument("--name", default="ens1"); p.add_argument("--min-r2", type=float, default=0.5)
    p.add_argument("--mcmc", type=int, default=20000)
    p.add_argument("--targets", default="all", choices=("all", "surface"),
                   help="all: surface quantities and interior oxygen and nitrate; surface: the 25 surface quantities only")
    p = sub.add_parser("confirm"); p.add_argument("--name", default="ens1")
    p.add_argument("--tag", required=True, help="tag of the model run made with the fitted parameters")
    p.add_argument("--fit", default="", help="json written by 'fit' (default: the fit to all targets)")
    p.add_argument("--y0", type=int, default=1997); p.add_argument("--y1", type=int, default=2014)
    a = ap.parse_args()
    dict(design=cmd_design, collect=cmd_collect, fit=cmd_fit, confirm=cmd_confirm)[a.cmd](a)


if __name__ == "__main__":
    main()

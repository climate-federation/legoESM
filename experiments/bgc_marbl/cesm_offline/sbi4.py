"""Simulation-based inference with the coarse (4 degree) model: the simulations.

Many short runs of the model, each with its own parameters, are advanced together on one GPU (a batch of
members is one array with a leading member axis). Every run starts from the end of the 4 degree control
spin-up, runs `--years` years on the climatological circulation and is summarised by the same quantities
the 1 degree ensemble was scored on: surface chlorophyll, nutrients and oxygen in five latitude bands,
and oxygen and nitrate in four layers, each averaged over the last `--score` years.

    sbi4.py design  --name sbi1 --n 1024 --factor 1.5       parameter sets drawn from the prior
    sbi4.py prepare                                           build the model once on a login node (creates the caches)
    sbi4.py bench   --sizes 8,16,32,64                        speed of the batched model, to choose the batch size
    sbi4.py run     --name sbi1 --block 0 --bsize 32          one batch of members (one GPU job)
    sbi4.py collect --name sbi1                               all finished batches in one file for the training
    sbi4.py sens    --name sbi1                               which parameters move which quantities

Files are in /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/sbi/<name>/.
The posterior estimator is trained from sims.npz by a separate script, in its own Python environment.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("JAX_OFFLINE_OUT", os.path.join(HERE, "output"))
sys.path.insert(0, os.path.dirname(HERE))

# the ten parameters of the 1 degree ensemble, at their CESM2 values
REF = {
    "PCref_per_day:sp": 5.0, "PCref_per_day:diat": 5.0,
    "z_umax_0_per_day:sp": 3.3, "z_umax_0_per_day:diat": 3.15,
    "kFe:sp": 3.0e-5, "kFe:diat": 7.0e-5,
    "agg_rate_min:sp": 0.01, "parm_POC_diss": 100.0,
    "z_mort2_0_per_day": 0.4, "Q_10": 1.7,
}
KEYS = list(REF)


def sdir(name):
    return os.path.join(OUT, "sbi", name)


# ------------------------------------------------------------------------------------------------------------- design
def cmd_design(a):
    """Prior: each parameter log-uniform between its CESM2 value divided and multiplied by its factor."""
    from scipy.stats import qmc
    factor = {k: a.factor for k in KEYS}
    factor["Q_10"] = a.factor_q10
    X = -1.0 + 2.0 * qmc.Sobol(len(KEYS), scramble=True, seed=a.seed).random(a.n)     # x in [-1, 1]
    X[0] = 0.0                                                                       # member 0: the CESM2 values
    TH = np.array([[REF[k] * factor[k] ** x[i] for i, k in enumerate(KEYS)] for x in X])
    d = sdir(a.name)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "design.npz"), X=X, theta=TH, keys=np.array(KEYS), ref=np.array([REF[k] for k in KEYS]),
             factor=np.array([factor[k] for k in KEYS]), seed=a.seed)
    print(f"{a.n} parameter sets in {os.path.join(d, 'design.npz')} (member 0 = CESM2 values)")
    print(f"{'parameter':<24s}{'CESM2':>12s}{'lowest':>12s}{'highest':>12s}")
    for j, k in enumerate(KEYS):
        print(f"{k:<24s}{REF[k]:>12.4g}{REF[k] / factor[k]:>12.4g}{REF[k] * factor[k]:>12.4g}")


# -------------------------------------------------------------------------------------------------------------- model
class Sim:
    """The coarse model, its control state, the batched runner and the summary of a state."""

    def __init__(self, a, verbose=True):
        from jax_offline import build
        build.setup_paths(verbose=False)
        import jax
        import jax.numpy as jnp
        from legoesm.ocean.biogeochemistry.marbl.config import MarblConfig
        from jax_offline import model as M, cost as K, ensemble as E
        self.jax, self.jnp, self.M, self.E = jax, jnp, M, E
        w = build.World(res=a.res, nz=a.nz, synthetic=a.synthetic, year0=a.y0, year1=2014, verbose=verbose)
        w.tag = (a.ctl + "_") if a.ctl else ""
        self.w = w
        clim = w.climatology()
        st = w.settings(clim, a.dt, nbgc=a.bgc_substeps, batch=a.batch, n_iter=50, positive="clip")
        run = M.make_runner(w.static, st, checkpoint=False)
        cfg = MarblConfig()
        xco2 = float(w.m1.atm_pco2(a.y0))
        self.nsteps = a.steps_per_year or int(round(365.0 / a.dt))
        self.dt = a.dt

        def make(n):
            def one(C, th):
                return run(C, M.with_params(cfg, {k: th[i] for i, k in enumerate(KEYS)}), clim, xco2, 0.0, n)
            return jax.jit(jax.vmap(one))

        self.make = make
        predict, self.skeys, _ = K.make_predict(w)
        self.vpredict = jax.jit(jax.vmap(lambda C, chl: predict(C, {"chl_surf": chl})))
        g = w.g
        self.geo = (np.asarray(g.zc, float), np.asarray(g.dz, float), np.asarray(w.masks["wet3"], bool), np.asarray(w.area, float),
                    np.asarray(g.lat_c, float))
        self.tr_i = [t for t in E.INTERIOR if t in w.woa]
        obs_i = {t: E.interior_means(np.asarray(w.woa[t], float), *self.geo) for t in self.tr_i}
        self.order = [(t, lb) for t in self.tr_i for lb in obs_i[t]]
        self.ikeys = [f"{t} {lay}::{b}" for t, (lay, b) in self.order]
        y_s, sig_s = K.observations(w, self.skeys, verbose=False)
        y_i = np.array([obs_i[t][lb] for t, lb in self.order])
        sig_i = np.array([max(E.INTERIOR[t][0] * abs(obs_i[t][lb]), E.INTERIOR[t][1]) for t, lb in self.order])
        self.keys = list(self.skeys) + self.ikeys
        self.obs, self.sigma = np.concatenate([np.asarray(y_s, float), y_i]), np.concatenate([np.asarray(sig_s, float), sig_i])
        self.ix = {n: i for i, n in enumerate(w.names)}

    def control_state(self, path=""):
        p = path or self.w.restart_path()
        if not os.path.exists(p):
            if self.w.synthetic:
                return np.asarray(self.w.Ctar, float)
            raise SystemExit(f"the control state {p} is missing: run the 4 degree spin-up first")
        z = np.load(p)
        C = np.asarray(z["C"], float)
        if C.shape != self.w.Ctar.shape:
            raise SystemExit(f"{p}: state {C.shape} does not fit the grid {self.w.Ctar.shape}")
        print(f"control state from {p} ({int(z['spinup_done']) if 'spinup_done' in z.files else '?'} spin-up years)")
        return C

    def summarise(self, C, acc):
        """(members, quantities) summary and (members, 3) global numbers of the batched state C and annual means acc."""
        s = np.asarray(self.vpredict(C, acc["chl_surf"]))
        Cn = np.asarray(C)
        inner = np.empty((Cn.shape[0], len(self.order)))
        for m in range(Cn.shape[0]):
            mi = {t: self.E.interior_means(Cn[m, self.ix[t]], *self.geo) for t in self.tr_i}
            inner[m] = [mi[t].get(lb, np.nan) for t, lb in self.order]
        area = self.geo[3]
        tot = lambda f: (np.asarray(f, float) * area).sum((1, 2)) * 12e-18 * 365.0                    # noqa: E731  PgC per year
        glob = np.stack([tot(acc["NPP"]), tot(acc["POC_100"]), (np.asarray(acc["chl_surf"], float) * area).sum((1, 2)) / area.sum()], 1)
        return np.concatenate([s, inner], 1), glob


def cmd_prepare(a):
    """Build the coarse model once (on a login node): this creates every cache the GPU jobs need."""
    S = Sim(a)
    w = S.w
    print(f"\nthe {a.res:g} degree model is set up: {len(S.keys)} summary quantities, {len(KEYS)} parameters")
    print(f"control restart expected at {w.restart_path()} ({'present' if os.path.exists(w.restart_path()) else 'not yet there'})")
    print(f"{'quantity, band':<40s}{'observed':>10s}{'tolerance':>11s}")
    for k, o, sg in zip(S.keys, S.obs, S.sigma):
        print(f"{k.replace('::', '  '):<40s}{o:>10.3f}{sg:>11.3f}")


def cmd_bench(a):
    S = Sim(a)
    jnp = S.jnp
    C0 = S.control_state(a.init)
    n = a.bench_steps
    print(f"\nspeed of the batched model: {n} steps of {a.dt} d per call, grid {C0.shape[1:]}")
    print(f"{'members':>8s}{'compile (s)':>13s}{'run (s)':>10s}{'ms per step':>13s}{'member-years per GPU-hour':>28s}")
    best = (0, 0.0)
    for B in [int(s) for s in a.sizes.split(",")]:
        try:
            f = S.make(n)
            C = jnp.asarray(np.repeat(C0[None], B, 0))
            th = jnp.asarray(np.repeat(np.array([REF[k] for k in KEYS])[None], B, 0))
            t0 = time.time(); C1, _ = f(C, th); C1.block_until_ready(); tc = time.time() - t0
            t0 = time.time(); C1, _ = f(C1, th); C1.block_until_ready(); tr = time.time() - t0
            rate = B * (n * a.dt / 365.0) / (tr / 3600.0)
            print(f"{B:>8d}{tc - tr:>13.0f}{tr:>10.1f}{tr / n * 1e3:>13.0f}{rate:>28.0f}", flush=True)
            if rate > best[1]:
                best = (B, rate)
            del C, C1
        except Exception as e:                                              # noqa: BLE001  (out of memory ends the scan)
            print(f"{B:>8d}   failed: {type(e).__name__}: {str(e)[:100]}")
            break
    if best[0]:
        per = a.years / best[1]
        print(f"\nfastest: {best[0]} members per job, {best[1]:.0f} member-years per GPU-hour")
        print(f"one member of {a.years} years: {per:.3f} GPU-hours; 1,000 members: {1000 * per:.0f} GPU-hours; 2,000 members: {2000 * per:.0f} GPU-hours")


def cmd_run(a):
    d = sdir(a.name)
    des = np.load(os.path.join(d, "design.npz"))
    assert [str(k) for k in des["keys"]] == KEYS
    N = len(des["X"])
    lo, hi = a.block * a.bsize, min(N, (a.block + 1) * a.bsize)
    if lo >= N:
        raise SystemExit(f"block {a.block} is beyond the {N} members of the design")
    out = os.path.join(d, f"block_{a.block:04d}.npz")
    rst = os.path.join(d, f"block_{a.block:04d}_restart.npz")
    if os.path.exists(out):
        print(f"{out} exists, nothing to do"); return
    t_all = time.time()
    S = Sim(a)
    jnp = S.jnp
    B = a.bsize
    pad = B - (hi - lo)                                                     # a short last block is filled with the CESM2 values
    th = np.vstack([des["theta"][lo:hi], np.repeat(des["ref"][None], pad, 0)]) if pad else np.asarray(des["theta"][lo:hi])
    if os.path.exists(rst):
        z = np.load(rst)
        C, y0, sums, gsum = jnp.asarray(z["C"]), int(z["year"]), np.asarray(z["sums"]), np.asarray(z["gsum"])
        print(f"block {a.block}: continuing after year {y0}")
    else:
        C0 = S.control_state(a.init)
        C, y0 = jnp.asarray(np.repeat(C0[None], B, 0)), 0
        sums, gsum = np.zeros((B, len(S.keys))), np.zeros((B, 3))
    f = S.make(S.nsteps)
    thj = jnp.asarray(th)
    print(f"block {a.block}: members {lo}-{hi - 1}, {a.years} years each, summary over the last {a.score}", flush=True)
    for y in range(y0, a.years):
        t0 = time.time()
        C, acc = f(C, thj)
        C.block_until_ready()
        if y >= a.years - a.score:
            s, gl = S.summarise(C, acc)
            sums += s / a.score; gsum += gl / a.score
        good = np.asarray(jnp.all(jnp.isfinite(C), axis=(1, 2, 3, 4)))
        dtw = time.time() - t0
        chl = (np.asarray(acc["chl_surf"], float) * S.geo[3]).sum((1, 2)) / S.geo[3].sum()
        print(f"  year {y + 1:>3d}: {dtw:6.0f} s ({dtw / B / 3600.0:.4f} GPU-hours per member-year), {int(good.sum())}/{B} members finite, "
              f"chlorophyll {np.nanmin(chl):.3f}-{np.nanmax(chl):.3f} mg m-3, member 0: {chl[0]:.3f}", flush=True)
        last = y + 1 == a.years
        if not last and ((y + 1) % a.save_every == 0 or (a.time_budget > 0 and (time.time() - t_all) / 3600.0 > a.time_budget)):
            np.savez(rst, C=np.asarray(C), year=y + 1, sums=sums, gsum=gsum)
            if a.time_budget > 0 and (time.time() - t_all) / 3600.0 > a.time_budget:
                print("time budget reached; resubmit to continue", flush=True); return
    ok = np.asarray(jnp.all(jnp.isfinite(C), axis=(1, 2, 3, 4))) & np.isfinite(sums).all(1)
    n = hi - lo
    np.savez(out, member=np.arange(lo, hi), X=des["X"][lo:hi], theta=des["theta"][lo:hi], S=sums[:n], glob=gsum[:n], ok=ok[:n],
             keys=np.array(S.keys), obs=S.obs, sigma=S.sigma, par=np.array(KEYS), years=a.years, score=a.score)
    if os.path.exists(rst):
        os.remove(rst)
    print(f"wrote {out}: {int(ok[:n].sum())} of {n} members usable; NPP {np.nanmin(gsum[:n, 0]):.0f}-{np.nanmax(gsum[:n, 0]):.0f} PgC/yr")


def cmd_collect(a):
    d = sdir(a.name)
    files = sorted(glob.glob(os.path.join(d, "block_[0-9][0-9][0-9][0-9].npz")))
    if not files:
        raise SystemExit(f"no finished blocks in {d}")
    Z = [np.load(f) for f in files]
    cat = lambda k: np.concatenate([z[k] for z in Z])                        # noqa: E731
    X, TH, S, G, ok, mem = cat("X"), cat("theta"), cat("S"), cat("glob"), cat("ok"), cat("member")
    keys, obs, sig = [str(k) for k in Z[0]["keys"]], Z[0]["obs"], Z[0]["sigma"]
    np.savez(os.path.join(d, "sims.npz"), member=mem, X=X, theta=TH, S=S, glob=G, ok=ok, keys=np.array(keys), obs=obs, sigma=sig,
             par=Z[0]["par"], years=Z[0]["years"], score=Z[0]["score"])
    des = np.load(os.path.join(d, "design.npz"))
    print(f"{len(files)} blocks, {len(X)} of {len(des['X'])} members, {int(ok.sum())} usable -> {os.path.join(d, 'sims.npz')}")
    print(f"NPP of the members: {np.nanpercentile(G[ok, 0], 5):.0f}-{np.nanpercentile(G[ok, 0], 95):.0f} PgC/yr (5th-95th percentile); "
          f"member 0 (CESM2 values): {G[mem == 0, 0][0]:.1f}" if (mem == 0).any() else "")
    print("\nwhere the observations lie among the simulations (a quantity outside the simulated range cannot be fitted):")
    print(f"{'quantity, band':<40s}{'observed':>10s}{'sim 1%':>10s}{'sim 50%':>10s}{'sim 99%':>10s}{'percentile':>12s}")
    out = 0
    for j, k in enumerate(keys):
        s = S[ok, j]
        p1, p50, p99 = np.percentile(s, [1, 50, 99])
        pct = 100.0 * (s < obs[j]).mean()
        flag = "   OUTSIDE" if obs[j] < p1 or obs[j] > p99 else ""
        out += bool(flag)
        print(f"{k.replace('::', '  '):<40s}{obs[j]:>10.3f}{p1:>10.3f}{p50:>10.3f}{p99:>10.3f}{pct:>11.0f}%{flag}")
    print(f"\n{out} of {len(keys)} observed quantities lie outside the central 98% of the simulations")


def cmd_sens(a):
    """Which parameters move which quantities, and whether the interior oxygen deficit is within reach of the parameters."""
    d = sdir(a.name)
    files = sorted(glob.glob(os.path.join(d, "block_[0-9][0-9][0-9][0-9].npz")))
    if not files:
        raise SystemExit(f"no finished blocks in {d}")
    Z = [np.load(f) for f in files]
    cat = lambda k: np.concatenate([z[k] for z in Z])                        # noqa: E731
    X, S, ok, mem = cat("X"), cat("S"), cat("ok").astype(bool), cat("member")
    keys, obs = [str(k) for k in Z[0]["keys"]], np.asarray(Z[0]["obs"], float)
    des = np.load(os.path.join(d, "design.npz"))
    fac = dict(zip([str(k) for k in des["keys"]], des["factor"]))
    X, S = X[ok], S[ok]
    ctl = S[mem[ok] == 0][0] if (mem[ok] == 0).any() else np.median(S, axis=0)
    grp = [k.split("::")[0].strip() for k in keys]
    band = [k.split("::")[1].strip() if "::" in k else "" for k in keys]
    print(f"{len(files)} blocks, {len(X)} usable members; x = -1 ... +1 is the prior range of each parameter (CESM2 value at 0)")

    def rank(v):
        r = np.empty(len(v)); r[np.argsort(v)] = np.arange(len(v)); return r

    RX = np.stack([rank(X[:, i]) for i in range(X.shape[1])], 1)
    RX = (RX - RX.mean(0)) / RX.std(0)
    rho = np.zeros((len(KEYS), len(keys)))
    for j in range(len(keys)):
        r = rank(S[:, j]); r = (r - r.mean()) / max(r.std(), 1e-30)
        rho[:, j] = RX.T @ r / len(r)
    show = [g for g in ["chl", "NO3", "O2 100-200 m", "O2 200-500 m", "O2 500-1000 m", "NO3 200-500 m"] if g in grp]
    print("\nrank correlation of each parameter with each group of quantities (mean over the latitude bands, |r| < 0.10 left blank):")
    print(f"{'parameter':<24s}" + "".join(f"{g:>15s}" for g in show))
    for i, k in enumerate(KEYS):
        row = ""
        for g in show:
            v = np.mean([rho[i, j] for j in range(len(keys)) if grp[j] == g])
            row += f"{v:>+15.2f}" if abs(v) >= 0.10 else f"{'':>15s}"
        print(f"{k:<24s}{row}")

    A = np.column_stack([np.ones(len(X)), X])
    for g in ["O2 200-500 m", "O2 500-1000 m"]:
        jj = [j for j in range(len(keys)) if grp[j] == g]
        if not jj:
            continue
        y = S[:, jj].mean(1)
        gap = float(np.mean(obs[jj] - ctl[jj]))
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1.0 - np.var(y - A @ coef) / max(np.var(y), 1e-30)
        b = coef[1:]
        order = np.argsort(-np.abs(b))
        print(f"\n{g}, mean of the {len(jj)} bands: observed minus control = {gap:+.1f} mmol/m3; the members span "
              f"{np.percentile(y, 1) - ctl[jj].mean():+.1f} to {np.percentile(y, 99) - ctl[jj].mean():+.1f} around the control")
        print(f"  linear fit in the parameters explains {100 * r2:.0f}% of the spread; change from the CESM2 value to the edge of the prior:")
        for i in order[:5]:
            need = gap / b[i] if abs(b[i]) > 1e-12 else np.inf
            f = fac[KEYS[i]] ** abs(need) if np.isfinite(need) and abs(need) < 50 else np.inf
            how = (f"CESM2 value {'x' if need > 0 else '/'} {f:.1f}" if np.isfinite(f) and f < 1e3 else "not possible")
            print(f"    {KEYS[i]:<24s}{b[i]:>+8.1f} mmol/m3 per unit x   (to close the gap with this parameter alone: {how})")
        print(f"  all ten parameters at their most favourable edge together: {np.abs(b).sum():+.1f} mmol/m3, "
              f"which is {100 * np.abs(b).sum() / max(abs(gap), 1e-30):.0f}% of the gap")
    jj = [j for j in range(len(keys)) if grp[j] in ("O2 200-500 m", "O2 500-1000 m")]
    if jj:
        y = S[:, jj].mean(1)
        top = y >= np.percentile(y, 95)
        print("\nthe 5% of members with the highest oxygen at 200-1000 m: median position of each parameter in its prior range "
              "(-1 lowest, +1 highest; values near the ends mean the range is the limit):")
        print("  " + "   ".join(f"{k} {np.median(X[top, i]):+.2f}" for i, k in enumerate(KEYS)))
        jc = [j for j in range(len(keys)) if grp[j] == "chl"]
        if jc:
            print(f"  chlorophyll of these members, mean of the bands: {S[top][:, jc].mean():.2f} mg/m3 "
                  f"(observed {obs[jc].mean():.2f}, control {ctl[jc].mean():.2f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p):
        p.add_argument("--res", type=float, default=4.0); p.add_argument("--nz", type=int, default=None)
        p.add_argument("--dt", type=float, default=0.4); p.add_argument("--bgc-substeps", type=int, default=4)
        p.add_argument("--batch", type=int, default=8192); p.add_argument("--y0", type=int, default=1997)
        p.add_argument("--ctl", default="sbi4ctl", help="tag of the control spin-up whose restart the members start from")
        p.add_argument("--init", default="", help="other file with the starting state")
        p.add_argument("--years", type=int, default=20); p.add_argument("--score", type=int, default=5)
        p.add_argument("--synthetic", action="store_true", help="idealised ocean without input files (test)")
        p.add_argument("--steps-per-year", type=int, default=0, help="test only: shorten the year")

    p = sub.add_parser("design"); p.add_argument("--name", default="sbi1"); p.add_argument("--n", type=int, default=1024)
    p.add_argument("--factor", type=float, default=1.5); p.add_argument("--factor-q10", type=float, default=1.15)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("prepare"); model_args(p)
    p = sub.add_parser("bench"); model_args(p); p.add_argument("--sizes", default="8,16,32,64")
    p.add_argument("--bench-steps", type=int, default=38)
    p = sub.add_parser("run"); model_args(p); p.add_argument("--name", default="sbi1"); p.add_argument("--block", type=int, required=True)
    p.add_argument("--bsize", type=int, default=32); p.add_argument("--time-budget", type=float, default=0.0)
    p.add_argument("--save-every", type=int, default=5)
    p = sub.add_parser("collect"); p.add_argument("--name", default="sbi1")
    p = sub.add_parser("sens"); p.add_argument("--name", default="sbi1")
    a = ap.parse_args()
    dict(design=cmd_design, prepare=cmd_prepare, bench=cmd_bench, run=cmd_run, collect=cmd_collect, sens=cmd_sens)[a.cmd](a)


if __name__ == "__main__":
    main()

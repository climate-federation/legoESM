"""Spin up and run the JAX offline global model on CESM2 circulation.

    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_global_jax.py \
        --res 1 --spinup 10 --y0 1995 --y1 2014 --dt 0.2 --bgc-substeps 2

Spin-up: repeated years on the climatology of the first five forcing years
(the same one the NumPy model uses), restart written after every month, so a
job that hits the wall-clock limit is simply resubmitted.
Transient: one file per year, same variables and layout as the NumPy model's
/work/bb1596/b384036/b384036/CESM_1dcolumn/output/global_cesm2_<res>deg_<year>.npz,
written to /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from jax_offline import build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--nz", type=int, default=None)
    ap.add_argument("--dt", type=float, default=0.2, help="step [d]: 0.2 at 1 deg, 0.4 at 2 and 4 deg")
    ap.add_argument("--bgc-substeps", type=int, default=2, help="keep dt*24/substeps <= 2.4 h")
    ap.add_argument("--spinup", type=int, default=10, help="total spin-up years wanted")
    ap.add_argument("--y0", type=int, default=1995)
    ap.add_argument("--y1", type=int, default=2014)
    ap.add_argument("--init", default="auto", help="auto | obs | numpy | path to an npz with C")
    ap.add_argument("--params", default="", help="json file {name: value} of MarblConfig entries to change")
    ap.add_argument("--spinup-only", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="idealised ocean, no input files (test)")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--n-iter", type=int, default=50)
    ap.add_argument("--positive", default="patankar", choices=("clip", "patankar"))
    ap.add_argument("--tag", default="", help="name of an experiment; its restart and output files carry it")
    ap.add_argument("--transmissivity", type=float, default=0.62, help="atmospheric transmissivity for shortwave")
    ap.add_argument("--fe-sed", type=float, default=2.0e-3, help="sediment Fe into the bottom cell [umol m-2 d-1]")
    ap.add_argument("--dust-scale", type=float, default=1.0, help="factor on the soluble Fe deposition")
    ap.add_argument("--time-budget", type=float, default=0.0, help="stop cleanly after this many hours")
    a = ap.parse_args()

    build.setup_paths()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from legoesm.ocean.biogeochemistry.marbl.config import MarblConfig
    from jax_offline import model as M

    os.makedirs(build.OUT, exist_ok=True)
    t_all = time.time()
    w = build.World(res=a.res, nz=a.nz, synthetic=a.synthetic, year0=a.y0, year1=a.y1)
    w.tag = (a.tag + "_") if a.tag else ""
    if a.dust_scale != 1.0:
        w.dust = w.dust * a.dust_scale
        if "iron" in w.extra:
            w.extra["iron"] = w.extra["iron"] * a.dust_scale
    cfg = MarblConfig()
    theta = {}
    if a.params:
        theta = json.load(open(a.params))
        theta = theta.get("theta", theta)
        cfg = M.with_params(cfg, theta)
        print(f"parameters changed from CESM2 defaults: {theta}")
    clim = w.climatology()
    st = w.settings(clim, a.dt, nbgc=a.bgc_substeps, batch=a.batch, n_iter=a.n_iter, positive=a.positive,
                    transmissivity=a.transmissivity, fe_sed=a.fe_sed)
    run = jax.jit(M.make_runner(w.static, st, checkpoint=False), static_argnums=(5,))
    nsteps = int(round(365.0 / a.dt))
    edges = build.month_edges(nsteps)
    C0, info = w.initial(a.init)
    print(f"experiment '{a.tag or 'main'}': sub-step {a.dt * 24 / a.bgc_substeps:.1f} h, positivity {a.positive}, "
          f"transmissivity {a.transmissivity}, sediment Fe {a.fe_sed} umol m-2 d-1, dust x{a.dust_scale}; "
          f"N inventory at start {w.n_inventory(C0):.5f}e15 mol")
    C = jnp.asarray(C0)

    part = w.restart_path("partial_")

    def save(C, spin, year, month, months):
        """Restart after every month; the months of an unfinished year go to a side file."""
        np.savez(w.restart_path(), C=np.asarray(C), spinup_done=spin, year=year, month=month, theta=json.dumps(theta))
        if months and month < 12:
            np.savez(part, **{k: np.stack([m[k] for m in months]) for k in months[0]})
        elif os.path.exists(part):
            os.remove(part)

    def one_year(C, forcing, xco2, label, m0, spin, year):
        months, t0, nrun = [], time.time(), 0
        if m0 > 0 and os.path.exists(part):
            z = np.load(part)
            months = [{k: z[k][i] for k in z.files} for i in range(min(m0, len(z[z.files[0]])))]
        for m in range(m0, 12):
            n = edges[m + 1] - edges[m]
            tm = time.time()
            C, acc = run(C, cfg, forcing, xco2, edges[m] * a.dt, n)
            months.append({k: np.asarray(v) for k, v in acc.items()})
            nrun += n
            if not bool(jnp.all(jnp.isfinite(C))):
                raise FloatingPointError(f"non-finite state in {label}, month {m + 1}")
            if m < 11:
                save(C, spin, year, m + 1, months)
            if m == m0 or m == m0 + 1:
                print(f"    {label} month {m + 1}: {time.time() - tm:.0f} s for {n} steps "
                      f"({(time.time() - tm) / n * 1e3:.0f} ms/step{', includes compilation' if m == m0 else ''})", flush=True)
            if out_of_time() and m < 11:
                print(f"time budget reached in {label} after month {m + 1}; resubmit to continue", flush=True)
                return C, None, None
        ann = {k: np.mean([mm[k] for mm in months], axis=0) for k in months[0]}
        s = w.summary(np.asarray(C), ann)
        dtw = (time.time() - t0) / max(nrun, 1) * nsteps
        print(f"  {label}: chl {s['chl_surf']:.3f} mg/m3  NO3 {s['no3_surf']:.2f}  Fe {s['fe_surf']:.3f} nM  "
              f"O2(200m) {s['o2_200']:.1f}  NPP {s['npp_PgC']:.1f}  export {s['export_PgC']:.2f}  "
              f"CO2 {s['fco2_PgC']:+.2f} PgC/yr  pCO2 {s['pco2']:.0f}  N {s['n_inv']:.5f}e15 mol  "
              f"[{dtw / 3600.0:.2f} h per model year = {dtw / nsteps * 1e3:.0f} ms/step]", flush=True)
        return C, months, s

    def out_of_time():
        return a.time_budget > 0 and (time.time() - t_all) / 3600.0 > a.time_budget

    m0 = info.get("month", 0)
    for k in range(info["spinup_done"], a.spinup):
        C, months, s = one_year(C, clim, float(w.m1.atm_pco2(a.y0)), f"spin-up year {k + 1}/{a.spinup}", m0, k, 0)
        if months is None:
            return
        m0 = 0
        save(C, k + 1, 0, 0, None)
        if out_of_time():
            print("time budget reached; resubmit to continue"); return
    if a.spinup_only:
        return
    for y in range(max(a.y0, info["year"] + 1), a.y1 + 1):
        C, months, s = one_year(C, w.year(y), float(w.m1.atm_pco2(y + 0.5)), f"{y}", m0, a.spinup, y - 1)
        if months is None:
            return
        m0 = 0
        d = {k: np.stack([m[k] for m in months]).astype(np.float32) for k in months[0]}
        g, ix, Cn = w.g, w.mg.IDX, np.asarray(C)
        chl = sum(Cn[ix[n]] for n in ("spChl", "diatChl", "diazChl"))
        d.update(lat=g.lat_c, lon=g.lon_c, zc=g.zc, zw=g.zw, wet=w.masks["col"], kbot=w.masks["kbot"], year=y,
                 chl_3d=chl.astype(np.float32),
                 **{f"{n}_3d": Cn[ix[n]].astype(np.float32) for n in ("NO3", "O2", "Fe", "PO4", "SiO3", "DIC", "ALK")})
        path = os.path.join(build.OUT, f"jaxglobal_cesm2_{a.res:g}deg_{w.tag}{y}.npz")
        np.savez_compressed(path, **d)
        save(C, a.spinup, y, 0, None)
        print(f"  wrote {path}", flush=True)
        if out_of_time():
            print("time budget reached; resubmit to continue"); return
    print(f"done in {(time.time() - t_all) / 3600.0:.2f} h")


if __name__ == "__main__":
    main()

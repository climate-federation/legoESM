"""Full-depth 10-day window statistics and daily per-level RMS errors, through the trainer's own setup (its ensemble probe is replaced; nothing in the run folder changes)."""
import importlib.util, json, os, sys, time
import numpy as np, jax, jax.numpy as jnp
REPO = os.environ["REPO"]
spec = importlib.util.spec_from_file_location("owb", f"{REPO}/scripts/run/train_ocean_wb_physics.py"); M = importlib.util.module_from_spec(spec); sys.modules["owb"] = M; spec.loader.exec_module(M)


def probe(a, O, params, base_cfg, state0, run_day, wet3, um, vm, base, place, lat_rad, lon_rad, z_full, lat_c):
    date, n = np.datetime64(os.environ["OWB_ENS_DATE"]), 10
    x = M.build_stat_sample(O, a.store, date, 0, n, wet3, um, vm, base, place)
    frc = M.forcing_arrays(a, date, n, lat_rad, lon_rad)
    one = jax.jit(lambda c, p, f: run_day(c, p.to_latlon_config(base_cfg), f))
    noise = np.random.default_rng(0).standard_normal(wet3.shape) * 1e-3 * wet3
    c = O.set_state_fields(state0, dict(x["ic"], T=x["ic"]["T"] + jnp.asarray(noise)))
    s1 = {k: 0.0 for k in O.FIELDS}; s2 = dict(s1); rms = np.zeros((n, 4, 75)); bias = np.zeros((n, 75)); reta = np.zeros(n); w = x["w"]; t0 = time.time()
    for k in range(n):
        c = one(c, params, jax.tree.map(lambda v: v[k], frc))
        q = {f: np.asarray(v) for f, v in O.stats_fields(O.state_fields(c), jnp.asarray(w["eta"])).items()}
        assert all(np.isfinite(v).all() for v in q.values()), k
        s1 = {f: s1[f] + q[f] for f in O.FIELDS}; s2 = {f: s2[f] + q[f] ** 2 for f in O.FIELDS}
        o, _ = O.day_to_fields(O.load_day(a.store, date + np.timedelta64(k + 1, "D")), wet3, um, vm)
        o["eta"] = np.asarray(O.stats_fields({"eta": o["eta"]}, w["eta"])["eta"])
        for i, f in enumerate(("T", "S", "u", "v")):
            sw = np.maximum(w[f].sum((0, 1)), 1e-30); e = q[f] - o[f]; rms[k, i] = np.sqrt((w[f] * e ** 2).sum((0, 1)) / sw)
            if f == "T": bias[k] = (w[f] * e).sum((0, 1)) / sw
        reta[k] = np.sqrt((w["eta"] * (q["eta"] - o["eta"]) ** 2).sum() / w["eta"].sum())
    mean, var = O.window_stats(s1, s2, n); z = lambda p, d: {f"{p}_{f}": np.asarray(d[f], np.float32) for f in O.FIELDS}
    if os.environ.get("TARGET"): np.savez(a.out / "target.npz", z_full=z_full, lat=lat_c, **z("mean", x["tmean"]), **z("var", x["tvar"]), **{f"w_{f}": np.asarray(w[f], np.float64) for f in O.FIELDS})
    np.savez(a.out / "stat.npz", params=json.dumps({k: float(v) for k, v in params.as_dict().items()}), rms=rms, bias=bias, reta=reta, **z("mean", mean), **z("var", var))
    print(f"PROBE_DONE {time.time() - t0:.0f} s, surface T rms day 6 {rms[5, 0, 0]:.4f}", flush=True)


M.ens_probe = probe
M.main(sys.argv[1:])

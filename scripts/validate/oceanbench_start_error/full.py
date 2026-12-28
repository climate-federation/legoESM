"""One setup (friction, smoothed start) on 32 training and the 32 held-out starts: score as it is and with a correction learned from the training starts (rules F1, F2 in README.txt)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay", P + "/trivial"]
from decay import inside
from trivial import YEARS, smooth as smooth3
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as PE

FLUX = PE._flux_form_vertical_momentum_advection
def advective(u, w, h, face_active=None): return FLUX(u, w, h, face_active=face_active) - u * FLUX(jnp.ones_like(u), w, h, face_active=face_active)          # -w du/dz with the same upwind faces and masks
SETUP = json.loads(Path(P + "/setup_final.json").read_text() if Path(P + "/setup_final.json").exists() else os.environ["SETUP"])                # {"static": {...}, "values": {...}, "smooth": true, "upwind_advective": true, "no_polar_filter": true}
COUNT, STEPS = int(os.environ.get("COUNT", 32)), int(os.environ.get("STEPS", 48))          # short mode, only to see that everything runs


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day")); r = inside(run_day); day_forcing, step = r["day_forcing"], r["step"]; b = inside(build_stat); a = b["a"]; days, std = a.days, protocol["normalizers"]
    ref = dict({k: float(v) for k, v in params.as_dict().items()}, B_h_barotropic=float(base_cfg.lateral_viscosity.B_h_barotropic)); wet3, um, vm = (np.asarray(b[k]) for k in ("wet3", "um", "vm")); fields = lambda raw: O.day_to_fields(raw, wet3, um, vm)[0]; t0 = time.time(); F32 = lambda t: {k: np.asarray(t[k], np.float32) for k in O.FIELDS}
    model = inside(step)["model"]; polar = model._apply_polar_filter
    def walk(cfg, new=False):
        def one(ct, v, f): PE._flux_form_vertical_momentum_advection = advective if new and SETUP.get("upwind_advective") else FLUX; model._apply_polar_filter = (lambda s_, dt_: s_) if new and SETUP.get("no_polar_filter") else polar; c = step(ct[0], cfg.replace_flat(**v), *day_forcing(ct[0], f)); return c, jnp.maximum(ct[1], jnp.maximum(abs(c.u.data).max(), abs(c.v.data).max()))
        return jax.jit(lambda c, v, f: jax.lax.fori_loop(0, STEPS, lambda i, ct: one(ct, v, f), (c, jnp.float64(0.))))
    vol = np.asarray(b["base"]["T"]) * (wet3 > 0); area = np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[:, None] * (wet3[..., 0] > 0); eu, ev = (um[:, :360] > 0).astype(float), (vm[1:-1] > 0).astype(float)

    def soften(y, m):                                  # adjust.py: weights 1/6, 2/3, 1/6 both ways as an exchange through open edges
        y = np.asarray(y, np.float64); e1, e2 = (eu, ev) if y.ndim == 3 else (eu[..., 0], ev[..., 0]); inv = np.divide(1., m, out=np.zeros_like(m), where=m > 0); g = e1 * np.minimum(m, np.roll(m, 1, 1)) * (y - np.roll(y, 1, 1)) / 6; y = y + (np.roll(g, -1, 1) - g) * inv
        g = e2 * np.minimum(m[1:], m[:-1]) * (y[1:] - y[:-1]) / 6; z = np.zeros_like(g[:1]); return y + (np.concatenate([g, z]) - np.concatenate([z, g])) * inv

    def forecast(go, val, x, soft):
        ic = dict(x["ic"]); ic |= {k: jnp.asarray(soften(ic[k], m)) for k, m in (("T", vol), ("S", vol), ("eta", area))} if soft else {}; c, f, res, top = O.set_state_fields(state0, ic), day_inputs(x), [], []
        for k in range(days): c, t = go(c, val, jax.tree.map(lambda q: q[k], f)); res.append(F32(O.state_fields(c))); top.append(float(t))
        return {k: np.stack([z[k] for z in res]) for k in O.FIELDS}, top
    num = lambda extra: {k: jnp.float64(v) for k, v in (ref | extra).items()}; mae = lambda p, o, w: [{k: float(v) for k, v in O.field_mae({k: p[k][n] for k in O.FIELDS}, {k: o[k][n] for k in O.FIELDS}, {k: w[k][n] for k in O.FIELDS}).items()} for n in range(days)]; six = lambda m: float(np.mean([np.mean([e[k] / std[k] for k in O.FIELDS]) for e in m]))
    assert not set(SETUP["static"]) & set(ref), "a traced parameter must be given under values"; assert all(v > 0 for v in SETUP["values"].values())
    present = walk(base_cfg); m, _ = forecast(present, num({}), samples[0], False); known = [q for q in json.load(open(f"{P}/model_oldparams/mae.json"))["rows"] if q["date"] == str(dates[0])][0]["mae"]; got = mae(m, samples[0]["tgt"], samples[0]["w"]); c = max(abs(g[k] / o[k] - 1) for g, o in zip(got, known) for k in O.FIELDS); print(f"CONTROL present setup against the scorer, largest difference over days and variables {100 * c:.4f} %", "PASS" if c < 1e-3 else "FAIL", flush=True); assert c < 1e-3 or STEPS != 48
    go, val = walk(base_cfg.replace_flat(**SETUP["static"]), True), num(SETUP["values"]); train = [q for q in T.sample_dates(1993, 2017, days, 32, 0)][:COUNT]; assert max(train) < min(dates)

    def predictors(q, x):                              # model-free: usual field - start, smoothed start - start, last day's change
        md = "-02-28" if str(q)[5:] == "02-29" else str(q)[4:]; y = [z for z in YEARS if str(z) != str(q)[:4]]
        with ThreadPoolExecutor(9) as ex: u = sum(ex.map(lambda z: np.asarray(O.load_day(a.store, np.datetime64(f"{z}{md}")), np.float64), y)) / len(y)
        u, s, y0 = fields(u), fields(O.load_day(a.store, q)), fields(O.load_day(a.store, q - np.timedelta64(1, "D"))); return {k: np.stack([np.asarray(u[k]) - s[k], smooth3(np.asarray(x["ic"][k]), x["w"][k][0]) - np.asarray(x["ic"][k]), np.asarray(s[k]) - y0[k]]).astype(np.float32) for k in O.FIELDS}
    flat = lambda z, w: z - (w * z).sum((-2, -1), keepdims=True) / w.sum((-2, -1), keepdims=True)          # sea level without its mean

    def collect(q, x):                                 # changes since the start: true, predicted; model-free predictors; weights
        m, top = forecast(go, val, x, SETUP["smooth"]); w = {k: np.asarray(x["w"][k], np.float32) for k in O.FIELDS}; s = {k: np.asarray(x["ic"][k], np.float32) for k in O.FIELDS}; g = predictors(q, x); e = lambda k, z: flat(z, w[k][:1] if z.shape[0] == 3 else w[k]) if k == "eta" else z
        return dict(true={k: e(k, np.asarray(x["tgt"][k], np.float32) - s[k]) for k in s}, model={k: e(k, m[k] - s[k]) for k in s}, free={k: e(k, g[k]) for k in s}, w=w, top=top), m
    H = []
    for q in train:
        x = T.build_sample(O, a.store, q, days, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]; x["std"] = samples[0]["std"]; x["frc"] = T.forcing_arrays(a, q, days, b["lat_rad"], b["lon_rad"]); H.append(collect(q, x)[0]); print("TRAIN", q, "top", np.round(H[-1]["top"], 2).tolist(), round(time.time() - t0), "s", flush=True)
    drift = lambda rows, k: sum((h["model"][k] - h["true"][k]) * (h["w"][k] > 0) for h in rows) / np.maximum(sum((h["w"][k] > 0).astype(np.float32) for h in rows), 1); D, A = {}, {}
    ways = {"no drift, model only": [0], "model only": [1], "model and simple predictors": [1, 2, 3, 4], "simple predictors only": [2, 3, 4]}          # predictors: model change, the same minus the drift, usual field, smoothed start, last day's change
    for k in O.FIELDS:
        D[k] = drift(H, k); half = [drift(H[1::2], k), drift(H[::2], k)]; N, R = np.zeros((days, 5, 5)), np.zeros((days, 5))                             # each half is fitted with the drift of the other
        for i, h in enumerate(H):
            for n in range(days):
                ok = h["w"][k][n] > 0; w = h["w"][k][n][ok].astype(float); Z = np.stack([h["model"][k][n][ok], (h["model"][k][n] - half[i % 2][n])[ok]] + [h["free"][k][j][ok] for j in range(3)]).astype(float); N[n] += (Z * w) @ Z.T; R[n] += (Z * w) @ h["true"][k][n][ok].astype(float)
        for name, use in ways.items():
            A[name, k] = np.zeros((days, 5))
            for n in range(days): A[name, k][n, use] = np.linalg.solve(N[n][np.ix_(use, use)], R[n][use])
        print("SHARES", k, {name: np.round(A[name, k][[0, 2, 5]], 3).tolist() for name in ways}, round(time.time() - t0), "s", flush=True)
    rows = []
    for q, x in list(zip(dates, samples))[:COUNT]:
        h, m = collect(q, x); s = {k: np.asarray(x["ic"][k], np.float32) for k in O.FIELDS}; o, w = ({k: np.asarray(x[z][k], np.float32) for k in s} for z in ("tgt", "w")); F = {"nothing changes": {k: np.broadcast_to(s[k], o[k].shape) for k in s}, "as it is": m}
        for name in ways: F[name] = {k: s[k] + np.stack([sum(A[name, k][n, i] * z for i, z in enumerate([h["model"][k][n], h["model"][k][n] - D[k][n], *h["free"][k]])) for n in range(days)]).astype(np.float32) for k in s}
        if Path(f"{P}/model_oldparams_s8/fields_{q}.npz").exists(): np.savez_compressed(Path(out) / f"fields_{q}.npz", **{f"{t}{n}_{k}": z[k][n - 1] for t, z in (("model", m), ("oras", o)) for n in (1, 3, 6) for k in s}, **{f"start_{k}": s[k] for k in s}, **{f"w_{k}": w[k][0] for k in s})          # polar.py reads them
        rows.append(dict(date=str(q), top=h["top"], mae={g: mae(z, o, w) for g, z in F.items()})); print("HELD OUT", q, {g: round(six(z), 5) for g, z in rows[-1]["mae"].items()}, "top", round(max(h["top"]), 2), round(time.time() - t0), "s", flush=True)
        (Path(out) / "full.json").write_text(json.dumps(dict(setup=SETUP, spread=std, train=[str(z) for z in train], train_top=[z["top"] for z in H], shares={f"{n}|{k}": v.tolist() for (n, k), v in A.items()}, rows=rows)))
    old = {z["date"]: z["mae"] for z in json.load(open(f"{P}/drift_oldparams/drift.json"))["rows"]}; share0 = json.load(open(f"{P}/drift_oldparams/drift.json"))["real_share"]; D0 = np.load(f"{P}/drift_oldparams/drift.npz")
    new_dates = [q for q in T.sample_dates(2018, 2022, days, 64, 1) if all(abs((q - z) / np.timedelta64(1, "D")) > 7 for z in dates) and q < np.datetime64("2022-12-20")][:min(16, COUNT)]; fresh = []                                       # never looked at before
    for q in new_dates:
        x = T.build_sample(O, a.store, q, days, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]; x["std"] = samples[0]["std"]; x["frc"] = T.forcing_arrays(a, q, days, b["lat_rad"], b["lon_rad"]); s = {k: np.asarray(x["ic"][k], np.float32) for k in O.FIELDS}; w = {k: np.asarray(x["w"][k], np.float32) for k in s}; o = x["tgt"]; F = {"nothing changes": {k: np.broadcast_to(s[k], o[k].shape) for k in s}}
        for name, g, v, soft in (("present setup", present, num({}), False), ("new setup, start not smoothed", go, val, False), ("new setup", go, val, SETUP["smooth"])):
            m, top = forecast(g, v, x, soft); F[name] = m
            if "not smoothed" in name: continue
            ch = {k: flat(m[k] - s[k], w[k]) if k == "eta" else m[k] - s[k] for k in s}
            F[name + ", corrected"] = {k: s[k] + np.stack([(share0[k][n] if name[0] == "p" else A["model only", k][n, 1]) * (ch[k][n] - (D0[f"{k}{n + 1}"] if name[0] == "p" else D[k][n])) for n in range(days)]).astype(np.float32) for k in s}
        fresh.append(dict(date=str(q), top=top, mae={g: mae(z, o, w) for g, z in F.items()})); print("FRESH", q, {g: round(six(z), 5) for g, z in fresh[-1]["mae"].items()}, "top", round(max(top), 2), round(time.time() - t0), "s", flush=True)
    data = json.loads((Path(out) / "full.json").read_text()); (Path(out) / "full.json").write_text(json.dumps(data | dict(fresh=fresh))); print("16 FRESH DATES, 6-day error:", {g: round(float(np.mean([six(z["mae"][g]) for z in fresh])), 5) for g in fresh[0]["mae"]}, "| dates on which the new setup is better: as it is", sum(six(z["mae"]["new setup"]) < six(z["mae"]["present setup"]) for z in fresh), "corrected", sum(six(z["mae"]["new setup, corrected"]) < six(z["mae"]["present setup, corrected"]) for z in fresh), "of", len(fresh))
    S = {g: np.array([six(z["mae"][g]) for z in rows]) for g in rows[0]["mae"]}; raw0, cor0 = (np.array([six(old[z["date"]][g]) for z in rows]) for g in ("model", "nothing changes + real share of the predicted change")); print("6-day error:", {g: round(v.mean(), 5) for g, v in S.items()}, "| present setup: as it is", round(raw0.mean(), 5), "corrected", round(cor0.mean(), 5))
    by = lambda g, k: np.mean([[e[k] for e in z["mae"][g]] for z in rows]); print("by variable against nothing changes:", {g: {k: round(by(g, k) / by("nothing changes", k), 3) for k in O.FIELDS} for g in list(S)[1:]})
    e, n = 1 - S["as it is"].mean() / raw0.mean(), int((S["as it is"] < raw0).sum()); print("RULE F1 the new setup is better:", "YES" if e >= .10 and n >= 28 else "NO", f"({100 * e:.1f} % lower, {n} of {len(rows)} dates)"); n = int((S["model only"] < cor0).sum()); print("RULE F2 the corrected new setup is better, same kind of correction:", "YES" if S["model only"].mean() < cor0.mean() and n >= 24 else "NO", f"({S['model only'].mean():.5f} against {cor0.mean():.5f}, {n} of {len(rows)} dates; with the simple predictors {S['model and simple predictors'].mean():.5f})"); print("FULL_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

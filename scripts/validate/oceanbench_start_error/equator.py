"""Does the 4-fold lateral friction at the equator still have a reason, and what does it cost? Is a fourth-order friction better? (rules E1-E4 in README.txt)"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
from decay import inside
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

NEMO = dict(A_h_eq_boost=.05, A_h_eq_sigma_deg=7.); STARTS = ("1999-09-27", "2005-10-06", "2008-11-26", "2014-03-27", "2010-01-01"); LONG = 30
ARMS = {"as trained": ({}, {}), "no extra friction": (dict(A_h_eq_boost=1.), {}), "NEMO's shape": (NEMO, {}), "NEMO's shape, less depth-mean friction": (NEMO, dict(B_h_barotropic=1e13)),
        "fourth-order 1e14": (dict(A_h_eq_boost=1.), dict(A_h=2e3, B_h=1e14)), "fourth-order 3e13": (dict(A_h_eq_boost=1.), dict(A_h=2e3, B_h=3e13)), "fourth-order 1e14, no separate depth-mean friction": (dict(A_h_eq_boost=1.), dict(A_h=2e3, B_h=1e14, B_h_barotropic=1e12))}


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day")); r = inside(run_day); day_forcing, step = r["day_forcing"], r["step"]
    b = inside(build_stat); a = b["a"]; std = protocol["normalizers"]; lv = base_cfg.lateral_viscosity; ref = dict({k: float(v) for k, v in params.as_dict().items()}, B_h_barotropic=float(lv.B_h_barotropic)); assert (lv.A_h_eq_boost, lv.A_h_eq_sigma_deg, ref["B_h_barotropic"]) == (4., 5., 1e14)
    print("PARAMETERS", ref, "| A_h_floor", float(lv.A_h_floor), "scaled with latitude:", lv.A_h_lat_scaling, lv.A_h_cos_power, flush=True); la = {"u": jnp.linspace(-89.5, 89.5, 180)[:, None, None], "v": jnp.linspace(-90, 90, 181)[:, None, None]}
    def walk(cfg):                                     # a day of 48 steps; also the largest velocity component over all steps (NaN stays NaN)
        def one(ct, v, f): c = step(ct[0], cfg.replace_flat(**v), *day_forcing(ct[0], f)); return c, jnp.maximum(ct[1], jnp.maximum(abs(c.u.data).max(), abs(c.v.data).max()))
        return jax.jit(lambda c, v, f: jax.lax.fori_loop(0, 48, lambda i, ct: one(ct, v, f), (c, jnp.float64(0.))))
    day = {n: walk(base_cfg.replace_flat(**s)) for n, (s, _) in ARMS.items()}
    values = lambda n: {k: jnp.float64(v) for k, v in (ref | ARMS[n][1]).items()}

    @jax.jit
    def judge(s, t, w):                                # the scorer's errors; currents within 10 deg of the equator and outside
        near = {c: w[c] * (abs(la[c]) <= 10) for c in "uv"}; far = {c: w[c] - near[c] for c in "uv"}; l1 = lambda q: sum((q[c] * abs(s[c] - t[c])).sum() / q[c].sum() / std[c] for c in "uv") / 2
        o = (w["u"][:, :-1] > 0) & (jnp.concatenate([w["u"][:, 1:-1], w["u"][:, :1]], 1) > 0) & (w["v"][:-1] > 0) & (w["v"][1:] > 0); wc = w["T"] * o; mid = {"u": lambda q: (q[:, :-1] + q[:, 1:]) / 2, "v": lambda q: (q[:-1] + q[1:]) / 2}
        return O.field_mae(s, t, w), l1(near), l1(far), sum((wc * abs(mid[c](s[c] - t[c]))).sum() / wc.sum() / std[c] for c in "uv") / 2          # last: at the centres of cells with four open edges
    rows, long = [], []

    def score(n, x, date, kind):
        c, f = O.set_state_fields(state0, x["ic"]), day_inputs(x)
        for k in range(6):
            c, top = day[n](c, values(n), jax.tree.map(lambda q: q[k], f)); m, near, far, cen = judge(O.state_fields(c), *({q: x[z][q][k] for q in O.FIELDS} for z in ("tgt", "w")))
            rows.append(dict(kind=kind, arm=n, date=str(date), day=k + 1, mae={q: float(v) for q, v in m.items()}, near=float(near), far=float(far), centres=float(cen), top=float(top)))
        e = [sum(r_["mae"][q] / std[q] for q in std) / 5 for r_ in rows[-6:]]; print(kind, date, n, "6-day error", round(float(np.mean(e)), 5), "currents near / away from the equator, day 1", round(rows[-6]["near"], 4), round(rows[-6]["far"], 4), "top speed", round(rows[-1]["top"], 2), round(time.time() - t0), "s", flush=True)
    t0 = time.time(); save = lambda: (Path(out) / "equator.json").write_text(json.dumps(dict(spread=std, parameters=ref, rows=rows, long=long)))
    for j in (0, 8): score("as trained", samples[j], dates[j], "held out")
    save(); train = [q for q in T.sample_dates(1993, 2017, 6, 16, 0)]; assert max(train) < min(dates)
    for q in train:
        x = T.build_sample(O, a.store, q, 6, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]; x["std"] = samples[0]["std"]; x["frc"] = T.forcing_arrays(a, q, 6, b["lat_rad"], b["lon_rad"])
        for k in range(6): m, near, far, cen = judge({z: x["ic"][z] for z in O.FIELDS}, *({y: x[z][y][k] for y in O.FIELDS} for z in ("tgt", "w"))); rows.append(dict(kind="train", arm="nothing changes", date=str(q), day=k + 1, mae={y: float(v) for y, v in m.items()}, near=float(near), far=float(far), centres=float(cen)))
        for n in ARMS: score(n, x, q, "train")
        save()
    for q in STARTS:
        q = np.datetime64(q); ic = T.build_sample(O, a.store, q, 1, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]["ic"]; f = T.forcing_arrays(a, q, LONG, b["lat_rad"], b["lon_rad"])
        for n in ARMS:
            c, top = O.set_state_fields(state0, ic), []
            for k in range(LONG):
                c, t = day[n](c, values(n), jax.tree.map(lambda z: z[k], f)); s = O.state_fields(c); top.append(float(t))
                if not all(bool(jnp.isfinite(s[z]).all()) for z in O.FIELDS): top[-1] = float("nan"); break
            long.append(dict(arm=n, date=str(q), top=top)); print("30 DAYS", q, n, len(top), "days, top speed", np.round(top[::5] + top[-1:], 2).tolist(), round(time.time() - t0), "s", flush=True)
        save()
    print("EQUATOR_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

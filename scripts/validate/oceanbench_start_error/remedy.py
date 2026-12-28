"""What stops the runaway at weak friction? One change at a time, on the two dates that run away and two calm ones; budget of the fast spot (rules in README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
from decay import inside
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O
from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as PE

WALLS, LONG = os.environ["WALLS"], tuple(os.environ.get("LONG", "1999-09-27,2005-10-06,2008-11-26,2014-03-27,2010-01-01").split(",")); assert WALLS in ("present", "basins")
if WALLS == "basins":                                  # close every face that joins basins which ORAS5's own mask keeps apart at that depth (basins.py)
    old, bw = O.close_false_openings, np.load(P + "/basin_walls.npz")

    def closed(*q): fu, fv, c = old(*q); gu, gv = np.minimum(fu, bw["face_nlev_u"]), np.minimum(fv, bw["face_nlev_v"]); print("BASIN WALLS: faces cut", int((gu < fu).sum()), "u", int((gv < fv).sum()), "v", flush=True); return gu, gv, c
    O.close_false_openings = closed
NEMO = dict(A_h_eq_boost=.05, A_h_eq_sigma_deg=7.); WEAK = dict(A_h=2e3, B_h=1e14, B_h_barotropic=1e12); NO = dict(A_h_eq_boost=1.); HW, C2, ZAD = dict(ke_gradient_scheme="hollingsworth"), dict(ke_gradient_scheme="c2"), dict(vertical_momentum_scheme="nemo_advective")
# name: (settings, values, upwind advective vertical form)
ALL = {"as trained": ({}, {}, False), "as trained, matching vertical form": ({}, {}, True), "as trained, matching form + mean of squares": (C2, {}, True), "no extra friction": (NO, {}, False), "no extra friction, matching vertical form": (NO, {}, True), "no extra friction, matching form + mean of squares": (NO | C2, {}, True),
       "weak friction": (NO, WEAK, False), "weak, matching vertical form": (NO, WEAK, True), "weak, matching form, centred": (NO | ZAD, WEAK, False), "weak, matching form + mean of squares": (NO | C2, WEAK, True), "weak, matching form + corrected energy gradient": (NO | HW, WEAK, True), "weak, mean of squares": (NO | C2, WEAK, False),
       "weak, production forms": (NO | ZAD | HW, WEAK, False), "NEMO's friction shape, production forms": (NEMO | ZAD | HW, dict(B_h_barotropic=1e12), False), "NEMO's friction shape, matching form + corrected energy gradient": (NEMO | HW, dict(B_h_barotropic=1e12), True), "no extra friction, matching form + corrected energy gradient": (NO | HW, {}, True),
       "as trained, no polar filter": ({}, {}, False), "NEMO's friction shape, weakest 5e3": (NEMO | HW, dict(A_h=5e3, B_h=1e9, C_smag_lap=.05, B_h_barotropic=1e12), True), "NEMO's friction shape, weakest 1e4": (NEMO | HW, dict(A_h=1e4, B_h=1e9, C_smag_lap=.05, B_h_barotropic=1e12), True), "weak, matching form + corrected energy gradient, no polar filter": (NO | HW, WEAK, True), "NEMO's friction shape, all weakest 5e3": (NEMO | HW, dict(A_h=5e3, B_h=1e9, C_smag_lap=.05, K_h=200., A_v=1e-5, K_v=1e-6, bottom_drag_r=1e-4, bottom_drag_bg_velocity=.01, B_h_barotropic=1e12), True)}
ARMS = {k: ALL[k] for k in ((os.environ.get("ARMS") or Path(P + "/remedy_arms.txt").read_text()) + os.environ.get("MORE_ARMS", (Path(P) / "more_arms.txt").read_text() if (Path(P) / "more_arms.txt").exists() else "")).replace("|", "\n").split("\n") if k.strip()}; SHORT, DAYS = int(os.environ.get("SHORT", 4)), int(os.environ.get("DAYS", 30))
FLUX = PE._flux_form_vertical_momentum_advection
def advective(u, w, h, face_active=None): return FLUX(u, w, h, face_active=face_active) - u * FLUX(jnp.ones_like(u), w, h, face_active=face_active)          # -w du/dz with the same upwind faces and masks
SPOT = (("u", 90, 131), ("v", 90, 130))                # 0.5N 130.5E and the equator at 130E


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day")); r = inside(run_day); day_forcing, step = r["day_forcing"], r["step"]; b = inside(build_stat); a = b["a"]; std = protocol["normalizers"]; model = inside(step)["model"] if "model" in inside(step) else None
    ref = dict({k: float(v) for k, v in params.as_dict().items()}, B_h_barotropic=float(base_cfg.lateral_viscosity.B_h_barotropic)); six = lambda m: float(np.mean([np.mean([e[k] / std[k] for k in O.FIELDS]) for e in m])); rows, long, t0 = [], [], time.time(); print("PARAMETERS", ref, "| base energy gradient", base_cfg.flat_get("ke_gradient_scheme"), "| model found", model is not None, flush=True)
    def walk(cfg):                                     # a day; also the largest velocity component over all steps, and where
        def one(ct, v, f): c = step(ct[0], cfg.replace_flat(**v), *day_forcing(ct[0], f)); return c, jnp.maximum(ct[1], jnp.maximum(abs(c.u.data).max(), abs(c.v.data).max()))
        return jax.jit(lambda c, v, f: jax.lax.fori_loop(0, 48, lambda i, ct: one(ct, v, f), (c, jnp.float64(0.))))
    judge = jax.jit(O.field_mae); cfgs = {n: base_cfg.replace_flat(**q[0]) for n, q in ARMS.items()}; day = {n: walk(c) for n, c in cfgs.items()}; num = lambda n: {k: jnp.float64(v) for k, v in (ref | ARMS[n][1]).items()}

    polar = model._apply_polar_filter
    def form(n): PE._flux_form_vertical_momentum_advection = advective if ARMS[n][2] else FLUX; model._apply_polar_filter = (lambda s_, dt_: s_) if "no polar filter" in n else polar          # both looked up while an arm is traced (its first call)

    def depth_means(n, q):                             # the part of each term that the depth-mean current sees (the implicit stage of the OMIP cards drops it for vertical advection), eastward momentum, m/s per day
        h = np.asarray(model.z_coord.h_partial) * np.asarray(b["wet3"]); hu = np.minimum(np.roll(h, 1, 1), h); hu = np.concatenate([hu, hu[:, :1]], 1); H = np.maximum(hu.sum(-1), 1.); wet = hu.sum(-1) > 0; w = np.cos(np.deg2rad(np.arange(180) - 89.5))[:, None] * wet
        for k in ("vertadv_u", "vortcor_u", "Ah_lap_u", "phys_u", "surface_stress_u", "botdrag_u", "total_u"):
            if getattr(q, k, None) is None: continue
            m = 86400 * (np.asarray(getattr(q, k).data) * hu).sum(-1) / H; band = lambda lo, hi: float(np.sqrt((w * m**2)[lo:hi].sum() / w[lo:hi].sum())); at = np.unravel_index(np.abs(m).argmax(), m.shape)
            print("DEPTH MEAN", n, k, "rms global", f"{band(0, 180):.3e}", "10S-10N", f"{band(80, 100):.3e}", "10-60N", f"{band(100, 150):.3e}", "60-35S", f"{band(30, 55):.3e}", "largest", f"{m[at]:.3f} at {tuple(map(int, at))}, 99.9 % below {np.quantile(np.abs(m[wet]), .999):.3e}", flush=True)

    def budget(n, c, f):                               # the model's own split of the momentum equation at the fast spot, m/s per day
        if model is None: return None
        _, q = jax.jit(lambda c_, v: model.tendencies_with_diagnostics(c_, day_forcing(c_, f)[1], dt=1800., config=cfgs[n].replace_flat(**v)))(c, num(n))
        try: depth_means(n, q)
        except Exception as e: print("DEPTH MEAN failed", repr(e)[:300], flush=True)
        return {f"{u}{j},{i}": {k: [round(86400 * float(np.asarray(getattr(q, k).data)[j, i, l]), 3) for l in (0, 5, 10, 15)] for k in q._fields if k.endswith("_" + u) and getattr(q, k) is not None and float(abs(np.asarray(getattr(q, k).data)[j, i]).max()) > 0} for u, j, i in SPOT}
    train = [q for q in T.sample_dates(1993, 2017, 6, 16, 0)]; use = [train[0], train[4], train[1], train[8]][:SHORT]; assert max(use) < min(dates); print("DATES", [str(q) for q in use], flush=True); samples.clear() if isinstance(samples, list) else None          # not used here; frees about 80 GB for the partners
    for q in use:
        x = T.build_sample(O, a.store, q, 6, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]; f = T.forcing_arrays(a, q, 6, b["lat_rad"], b["lon_rad"]); still = [{k: float(v) for k, v in judge({z: x["ic"][z] for z in O.FIELDS}, *({y: x[z][y][k_] for y in O.FIELDS} for z in ("tgt", "w"))).items()} for k_ in range(6)]; rows.append(dict(arm="nothing changes", date=str(q), mae=still))
        for n in ARMS:
            form(n); c, mae, top, where = O.set_state_fields(state0, x["ic"]), [], [], []
            for k in range(6):
                c, t = day[n](c, num(n), jax.tree.map(lambda z: z[k], f)); s = O.state_fields(c); mae.append({y: float(v) for y, v in judge(s, *({y: x[z][y][k] for y in O.FIELDS} for z in ("tgt", "w"))).items()}); top.append(float(t)); g = {y: np.nan_to_num(np.abs(np.asarray(s[y])), nan=1e9) for y in "uv"}; y = max(g, key=lambda e: g[e].max()); where.append([y, *map(int, np.unravel_index(g[y].argmax(), g[y].shape))])
            r_ = dict(arm=n, date=str(q), mae=mae, top=top, where=where, spot=[float(np.asarray(s["u"])[90, 131, 0]), float(np.asarray(s["v"])[90, 130, 0])])
            if q == use[0]: r_["budget"] = budget(n, c, jax.tree.map(lambda z: z[5], f)); print("BUDGET", n, json.dumps(r_["budget"]), flush=True)
            rows.append(r_); print(q, n, "6-day error", round(six(mae), 5), "top", np.round(top, 2).tolist(), "at", where[-1], "| u at 0.5N 130.5E, v at 0N 130E", np.round(r_["spot"], 2).tolist(), round(time.time() - t0), "s", flush=True)
        (Path(out) / "remedy.json").write_text(json.dumps(dict(spread=std, walls=WALLS, rows=rows, long=long)))
    for q in LONG:
        q = np.datetime64(q); ic = T.build_sample(O, a.store, q, 1, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]["ic"]; f = T.forcing_arrays(a, q, DAYS, b["lat_rad"], b["lon_rad"])
        for n in ARMS:
            form(n); c, top = O.set_state_fields(state0, ic), []
            for k in range(DAYS):
                c, t = day[n](c, num(n), jax.tree.map(lambda z: z[k], f)); top.append(float(t))
                if not np.isfinite(top[-1]) or top[-1] > 100: break
            s = O.state_fields(c); g = {y: np.nan_to_num(np.abs(np.asarray(s[y])), nan=1e9) for y in "uv"}; y = max(g, key=lambda e: g[e].max()); at = [y, *map(int, np.unravel_index(g[y].argmax(), g[y].shape))]; long.append(dict(arm=n, date=str(q), top=top, at=at)); print(DAYS, "DAYS", q, n, len(top), "days, top speed", np.round(top[::5] + top[-1:], 2).tolist(), "at", at, round(time.time() - t0), "s", flush=True)
        (Path(out) / "remedy.json").write_text(json.dumps(dict(spread=std, walls=WALLS, rows=rows, long=long)))
    print("REMEDY_DONE", flush=True)


if __name__ == "__main__":
    import subprocess
    mate = subprocess.Popen(["bash", P + "/partners.sh"]) if os.environ.get("JAX_PLATFORMS") == "cuda" else None          # the held-out score and the one-year runs share this job's card
    T.energy_evaluate = evaluate
    try: T.main(sys.argv[1:])
    finally:
        if mate: mate.wait()

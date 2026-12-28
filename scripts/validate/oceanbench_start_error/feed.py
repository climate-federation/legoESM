"""What feeds the runaway at 0.5N 130.5E? Restart from the saved state of hour 144, one change at a time for 12 h, and the model's own momentum budget (README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
from decay import inside
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O
from legoesm.ocean import vertical as V
from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as PE

FLUX = PE._flux_form_vertical_momentum_advection       # -d/dz(w u), upwind
def advective(u, w, h, face_active=None): return FLUX(u, w, h, face_active=face_active) - u * FLUX(jnp.ones_like(u), w, h, face_active=face_active)          # -w du/dz with the same upwind faces and masks


def column():                                          # known answer: a uniform current on diverging water must not change
    h, d = jnp.full((1, 5), 2.), 5e-6; w = jnp.r_[0., d * 2. * jnp.arange(4, 0, -1), 0.][None]; w = w.at[0, 1:5].set(d * 2. * jnp.arange(4, 0, -1)); u = jnp.ones((1, 5)); a, b = FLUX(u, w, h), advective(u, w, h); print("COLUMN uniform 1 m/s, upwelling: divergence +2e-5 1/s in the top layer, -5e-6 below; change in m/s2, flux form", np.asarray(a)[0], "| advective, upwind", np.asarray(b)[0]); assert abs(np.asarray(b)).max() < 1e-20 and np.allclose(np.asarray(a)[0, 1:4], -d), "column check"

NO, WEAK = dict(A_h_eq_boost=1.), dict(A_h=2e3, B_h=1e14)
ZAD, HW, C2 = dict(vertical_momentum_scheme="nemo_advective"), dict(ke_gradient_scheme="hollingsworth"), dict(ke_gradient_scheme="c2")
ARMS = {"as it is": (NO, WEAK), "matching vertical form": (NO | ZAD, WEAK), "corrected energy gradient": (NO | HW, WEAK), "mean of squares": (NO | C2, WEAK), "matching form, upwind": (NO | dict(vertical_momentum_scheme="upwind_perturbation"), WEAK), "matching, upwind + corrected": (NO | HW, WEAK), "both: vertical + corrected": (NO | ZAD | HW, WEAK), "both: vertical + mean of squares": (NO | ZAD | C2, WEAK), "flow-dependent friction": (NO, WEAK | dict(C_smag_lap=.25)), "friction 26,000": (NO, {}), "friction 26,000, 4 x at the equator": ({}, {})}


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    column(); d = inside(deterministic); base_cfg, state0, run_day = (d[k] for k in ("base_cfg", "state0", "run_day")); r = inside(run_day); day_forcing, step = r["day_forcing"], r["step"]; b = inside(build_stat); a = b["a"]; model = inside(step)["model"]
    ref = dict({k: float(v) for k, v in params.as_dict().items()}, B_h_barotropic=float(base_cfg.lateral_viscosity.B_h_barotropic)); z = np.load(f"{P}/hot/hot_fourth-order.npz"); c0 = O.set_state_fields(state0, {k: jnp.asarray(z[k], jnp.float64) for k in O.FIELDS}); f = jax.tree.map(lambda q: q[6], T.forcing_arrays(a, np.datetime64("1993-05-31"), 7, b["lat_rad"], b["lon_rad"]))
    val = lambda ch: {k: jnp.float64(v) for k, v in (ref | ch).items()}; at = lambda s: {"u 0.5N 129.5E": float(s["u"][90, 130, 0]), "u 0.5N 130.5E": float(s["u"][90, 131, 0]), "v 0N 130E": float(s["v"][90, 130, 0]), "u at 13 m": float(s["u"][90, 131, 8])}; res = {}
    look = lambda st: jax.jit(lambda c, v: model.tendencies_with_diagnostics(c, surface_forcing=day_forcing(c, f)[1], dt=1800., config=base_cfg.replace_flat(**(NO | st)).replace_flat(**v))[1])(c0, val(WEAK))
    for (name, st), (u, j, i) in ((n, p) for n in (("as it is", {}), ("matching vertical form", ZAD), ("corrected energy gradient", HW), ("mean of squares", C2)) for p in (("u", 90, 131), ("u", 90, 130), ("v", 90, 130))):
        q = look(st); print("BUDGET", name, u, j, i, "speed", [round(float(z[u][j, i, l]), 2) for l in (0, 4, 8, 12)], "m/s; terms in m/s per day at levels 0 4 8 12")
        for k in q._fields:
            y = getattr(q, k)
            if k.endswith("_" + u) and y is not None and float(abs(y.data[j, i]).max()) > 0: res[f"{name} | {u}{j},{i} {k}"] = [round(86400 * float(y.data[j, i, l]), 3) for l in (0, 4, 8, 12)]; print("   ", k, res[f"{name} | {u}{j},{i} {k}"], flush=True)
    dy = np.deg2rad(1.) * 6.371e6; dx = dy * np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[:, None, None]; cv = np.cos(np.deg2rad(np.linspace(-90, 90, 181)))[:, None, None]; cc = np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[:, None, None]; div = (z["u"][:, 1:] - z["u"][:, :-1]) / dx + (z["v"][1:] * cv[1:] - z["v"][:-1] * cv[:-1]) / (cc * dy)  # const-ok: diagnostic script, spherical grid
    print("EXTRA TERM of the present form, u x divergence, at 0.5N 130.5E, m/s per day at levels 0 4 8 12:", [round(86400 * float(z["u"][90, 131, l] * (div[90, 130, l] + div[90, 131, l]) / 2), 2) for l in (0, 4, 8, 12)], "| divergence there as a growth rate per day", [round(86400 * float((div[90, 130, l] + div[90, 131, l]) / 2), 2) for l in (0, 4, 8, 12)], flush=True)
    rows = {"start": at({k: z[k] for k in "uv"})}; print("START", rows["start"], flush=True)
    for n, (st, ch) in ARMS.items():
        PE._flux_form_vertical_momentum_advection = advective if n.startswith("matching") and "upwind" in n else FLUX          # looked up when the arm is traced
        t0, cfg = time.time(), base_cfg.replace_flat(**st); go = jax.jit(lambda c, v: jax.lax.fori_loop(0, 24, lambda i, c_: step(c_, cfg.replace_flat(**v), *day_forcing(c_, f)), c)); s = O.state_fields(go(c0, val(ch))); rows[n] = at({k: np.asarray(s[k]) for k in "uv"}) | dict(top=max(float(abs(s[k]).max()) for k in "uv"))
        print("AFTER 12 h", n, {k: round(v, 2) for k, v in rows[n].items()}, "factor", round(rows[n]["u 0.5N 130.5E"] / rows["start"]["u 0.5N 130.5E"], 3), round(time.time() - t0), "s", flush=True); (Path(out) / "feed.json").write_text(json.dumps(dict(budget=res, rows=rows)))
    g = {n: rows[n]["u 0.5N 130.5E"] / rows["start"]["u 0.5N 130.5E"] for n in ARMS}; grows = g["as it is"] > 1.1; print("RULE fed by the vertical form:", "YES" if grows and min(g["matching vertical form"], g["matching form, upwind"]) < 1 else "NO", "| fed by the form of the energy gradient:", "YES" if grows and min(g["corrected energy gradient"], g["mean of squares"]) < 1 else "NO", {n: round(v, 3) for n, v in g.items()}); print("FEED_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

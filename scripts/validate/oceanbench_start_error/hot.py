"""Where do currents run away with weak friction? The fastest cells every 12 h, first six days from 1993-05-31 (README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
from decay import inside
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

ARMS = {"fourth-order 1e14": (dict(A_h_eq_boost=1.), dict(A_h=2e3, B_h=1e14)), "NEMO's shape": (dict(A_h_eq_boost=.05, A_h_eq_sigma_deg=7.), {})}


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day")); r = inside(run_day); day_forcing, step = r["day_forcing"], r["step"]; b = inside(build_stat); a = b["a"]
    ref = dict({k: float(v) for k, v in params.as_dict().items()}, B_h_barotropic=float(base_cfg.lateral_viscosity.B_h_barotropic)); q = np.datetime64("1993-05-31"); wet = np.asarray(b["wet3"]) > 0; um, vm = np.asarray(b["um"]) > 0, np.asarray(b["vm"]) > 0
    x = T.build_sample(O, a.store, q, 6, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]; f = T.forcing_arrays(a, q, 6, b["lat_rad"], b["lon_rad"]); lat, latf = np.linspace(-89.5, 89.5, 180), np.linspace(-90, 90, 181); dz = np.loadtxt(Path(out) / "dz.txt"); zb = np.cumsum(dz)
    vol = np.asarray(b["base"]["T"]); h = vol / np.maximum(np.cos(np.deg2rad(lat))[:, None, None], 1e-9); nb = wet.sum(-1); ice = np.asarray(f["ice"][0]); rows = []
    for arm, (st, ch) in ARMS.items():
        cfg = base_cfg.replace_flat(**st); v = {k: jnp.float64(z) for k, z in (ref | ch).items()}; go = jax.jit(lambda c, v, f_, n: jax.lax.fori_loop(0, n, lambda i, c_: step(c_, cfg.replace_flat(**v), *day_forcing(c_, f_)), c)); c, t0 = O.set_state_fields(state0, x["ic"]), time.time()
        for n in range(1, 13):
            c = go(c, v, jax.tree.map(lambda z: z[(n - 1) // 2], f), 24); s = {k: np.asarray(z) for k, z in O.state_fields(c).items()}; print(arm, "hour", 12 * n, "largest u, v (m/s)", round(float(np.nanmax(np.abs(s["u"]))), 2), round(float(np.nanmax(np.abs(s["v"]))), 2), "finite", bool(np.isfinite(s["u"]).all()), round(time.time() - t0), "s", flush=True)
            for name in "uv":
                y = np.abs(np.nan_to_num(s[name], nan=1e9)); col = y.max(-1); done = np.zeros(col.shape, bool)
                for _ in range(4):                     # the four fastest places at least 5 cells apart
                    j, i = np.unravel_index(np.argmax(np.where(done, -1, col)), col.shape); k = int(y[j, i].argmax()); done[max(j - 5, 0):j + 6, max(i - 5, 0):i + 6] = True; jc, ic_ = min(j, 179), min(i, 359); m = (um if name == "u" else vm)[j, i]
                    near = wet[max(jc - 1, 0):jc + 2][:, [(ic_ + g) % 360 for g in (-1, 0, 1)]][..., 0]; rows.append(dict(arm=arm, hour=12 * n, comp=name, speed=round(float(y[j, i, k]), 2), lat=float(lat[j] if name == "u" else latf[j]), lon=int(i), level=k, depth=round(float(zb[k])), levels_open=int(m.sum()), layer=round(float(h[jc, ic_, k]), 1), bottom=bool(k == m.sum() - 1), land_near=int((~near).sum()), ice=round(float(ice[jc, ic_]), 2), start=round(float(np.asarray(x["ic"][name])[j, i, k]), 3)))
                    if n in (1, 2, 4, 6, 8, 10, 12): print("   ", {g: z for g, z in rows[-1].items() if g not in ("arm", "hour")}, flush=True)
            (Path(out) / "hot.json").write_text(json.dumps(rows))
            if not np.isfinite(s["u"]).all() or np.abs(s["u"]).max() > 50: break
        np.savez(Path(out) / f"hot_{arm.split()[0].replace(chr(39), '')}.npz", **{k: np.asarray(z, np.float32) for k, z in s.items()})
    print("HOT_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

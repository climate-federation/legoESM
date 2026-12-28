"""Water at rest over the model's sea floor, hourly states of the first day, and the scored run over ORAS5's own sea floor (rules in README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
import decay as D                                      # the version that ran: inside(), energy(), the friction switches
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

FLOOR = os.environ["FLOOR"]; assert FLOOR in ("etopo", "oras5"), FLOOR
FREE = D.NO_BT | D.NO_LAT
if FLOOR == "oras5":                                   # ORAS5's own depth in the model's wet cells, after the smoothing and before the depth cap; land stays as it is
    import run_omip as RO
    own, cap0 = np.load(P + "/oras5_floor_1deg.npy"), RO.apply_depth_cap

    def swap(H, mask, cap, H_min):
        wet = np.asarray(mask) > .5; use = wet & (own >= H_min); print("OWN FLOOR in", int(use.sum()), "of", int(wet.sum()), "wet cells", flush=True)
        return cap0(np.where(use, own, np.asarray(H, np.float64)), mask, cap, H_min)
    RO.apply_depth_cap = swap


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = D.inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day"))
    r = D.inside(run_day); day_forcing, step = r["day_forcing"], r["step"]; b = D.inside(build_stat); place, store = b["place"], b["a"].store
    lv = base_cfg.lateral_viscosity; ref = dict({k: float(v) for k, v in params.as_dict().items()}, A_h_floor=float(lv.A_h_floor), B_h_barotropic=float(lv.B_h_barotropic))
    std = protocol["normalizers"]; assert ref["B_h_barotropic"] == 1e14
    used = base_cfg.flat_get("pgf_scheme"); other = "adcroft" if used != "adcroft" else "smc03"; adcroft = base_cfg.replace_flat(pgf_scheme=other); print("PRESSURE SCHEME used", used, "| other", other, flush=True)
    walk = lambda force, cfg: jax.jit(lambda c, v, f, n: jax.lax.fori_loop(0, n, lambda i, c_: step(c_, cfg.replace_flat(**v), *(day_forcing(c_, f) if force else (None, None))), c))
    go = {"forced": walk(True, base_cfg), "unforced": walk(False, base_cfg), "adcroft": walk(False, adcroft)}; rows = []
    np_ = lambda s: {k: np.asarray(q) for k, q in O.state_fields(s).items()}; cur = lambda m: .5 * (m["u"] / std["u"] + m["v"] / std["v"])

    def run(name, ic, x, way, ch, snaps, date="none", save=False, score=True):
        c, done, t0, keep = O.set_state_fields(state0, ic), 0, time.time(), {}; v = {k: jnp.float64(q) for k, q in (ref | ch).items()}; f = day_inputs(x)
        w = {k: x["w"][k][0] for k in O.FIELDS}; e_ = D.energy(np_(O.set_state_fields(state0, x["ic"])), x["w"])[0]           # energies relative to ORAS5's start
        zero = {k: np.zeros(np.shape(q)) for k, q in np_(c).items()}; s0 = np_(c); acc = zero
        for n in snaps:
            day = (n - 1) // 48; c = go[way](c, v, jax.tree.map(lambda a: a[day], f), n - done); done = n; s = np_(c); e, im = D.energy(s, x["w"])
            size = {k: float(q) for k, q in O.field_mae(s, zero, w).items()}; moved = {k: float(q) for k, q in O.field_mae(s, s0, w).items()}
            row = dict(floor=FLOOR, run=name, date=date, step=n, energy=(e / e_).tolist(), imbalance=im, size=size, size_units=cur(size), moved=moved, moved_units=cur(moved), top=float(max(np.abs(s["u"]).max(), np.abs(s["v"]).max())))
            if score and n % 48 == 0:
                t, wd = ({k: x[q][k][day] for k in O.FIELDS} for q in ("tgt", "w")); row["mae"] = {k: float(q) for k, q in O.field_mae(s, t, wd).items()}; row["still"] = {k: float(q) for k, q in O.field_mae(np_(O.set_state_fields(state0, x["ic"])), t, wd).items()}
                row["excess_units"] = cur(row["mae"]) - cur(row["still"])
            rows.append(row); print(row, round(time.time() - t0), "s", flush=True)
            if save: keep |= {f"{k}{n}": np.asarray(s[k], np.float32) for k in ("u", "v", "eta")}
        if save: np.savez(Path(out) / f"{name.replace(' ', '_').replace(',', '')}_{date}.npz", **keep)
        (Path(out) / "floor.json").write_text(json.dumps(dict(floor=FLOOR, parameters=ref, spread=std, rows=rows)))

    x = samples[0]; nil = {k: jnp.zeros_like(x["ic"][k]) for k in ("u", "v", "eta")}; wet = np.asarray(x["ic"]["S"]) != 0
    print("WET surface cells", int(wet[..., 0].sum()), "| scored volume", {k: float(np.asarray(x["w"][k][0]).sum()) for k in O.FIELDS}, flush=True)
    a = np.array(O.load_day(store, dates[0]), np.float64); q = a[:75]; ok = np.isfinite(q); cw = np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[None, :, None]
    prof = (cw * np.where(ok, q, 0)).sum((1, 2)) / np.maximum((cw * ok).sum((1, 2)), 1e-9); prof = np.minimum.accumulate(np.where(ok.any((1, 2)), prof, np.inf)); a[:75] = np.where(ok, prof[:, None, None], np.nan); a[75:150] = np.where(np.isfinite(a[75:150]), 34.7, np.nan)
    T_, S_ = place(a); print("mean temperature profile, every 5th level:", np.round(prof[::5], 3).tolist(), flush=True)
    rest = dict(nil, T=jnp.asarray(T_), S=jnp.asarray(S_)); one = dict(nil, T=jnp.asarray(np.where(wet, 4., 0.)), S=jnp.asarray(np.where(wet, 34.7, 0.))); first = (2, 8, 24, 48)
    run("water at rest", rest, x, "unforced", FREE, first, save=True, score=False)
    if FLOOR == "etopo":
        run("one kind of water at rest", one, x, "unforced", FREE, (48,), score=False)
        run("water at rest, friction as scored", rest, x, "unforced", {}, first, score=False)
        run("water at rest, other pressure scheme", rest, x, "adcroft", FREE, first, score=False)
    hours = (1, 2, 4, 8, 16, 24, 32, 48)
    for j in D.DATES:
        x = samples[j]; day = str(dates[j]); long = hours + ((96, 144) if FLOOR == "oras5" else ()); keep = j == 0
        run("as scored", x["ic"], x, "forced", {}, long, day, keep)
        run("no lateral friction at all", x["ic"], x, "forced", FREE, long, day, keep)
        if FLOOR == "etopo" and keep: run("density and sea level only", dict(x["ic"], u=nil["u"], v=nil["v"]), x, "unforced", FREE, hours, day, keep)
    print("FLOOR_DONE", FLOOR, flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

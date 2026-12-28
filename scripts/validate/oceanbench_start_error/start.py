"""H4d, H5: the scored forecast from sharpened currents and from currents that the model itself balances with ORAS5's density, for one date (README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
import decay as D
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

J, FREE = int(os.environ["J"]), D.NO_BT | D.NO_LAT
A = {"u": lambda x: np.concatenate([.5 * (x[:, -1:] + x[:, :1]), .5 * (x[:, :-1] + x[:, 1:]), .5 * (x[:, -1:] + x[:, :1])], 1), "v": lambda x: np.concatenate([x[:1], .5 * (x[:-1] + x[1:]), x[-1:]], 0)}      # cell means to edges, as day_to_fields
C = {"u": lambda x: .5 * (x[:, :-1] + x[:, 1:]), "v": lambda x: .5 * (x[:-1] + x[1:])}                                                                                                                                              # edges to cell means


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = D.inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day"))
    r = D.inside(run_day); day_forcing, step = r["day_forcing"], r["step"]; b = D.inside(build_stat); wet3, um, vm, base, store = b["wet3"], np.asarray(b["um"]) > 0, np.asarray(b["vm"]) > 0, b["base"], b["a"].store
    lv = base_cfg.lateral_viscosity; ref = dict({k: float(v) for k, v in params.as_dict().items()}, A_h_floor=float(lv.A_h_floor), B_h_barotropic=float(lv.B_h_barotropic)); std = protocol["normalizers"]
    def one(cs, v, f):
        c, a = cs; c = step(c, base_cfg.replace_flat(**v), *day_forcing(c, f)); q = O.state_fields(c); return c, {k: a[k] + q[k] for k in "uv"}
    go = jax.jit(lambda c, a, v, f, n: jax.lax.fori_loop(0, n, lambda i, cs: one(cs, v, f), (c, a))); x, date, rows = samples[J], dates[J], []
    mask = {"u": um, "v": vm}; open4 = um[:, :-1] & um[:, 1:] & vm[:-1] & vm[1:]; vol = np.asarray(base["T"]) * open4; host = lambda s: {k: np.asarray(q) for k, q in O.state_fields(s).items()}

    def cells(day):                                    # ORAS5's cell means of u and v with day_to_fields' own filling of the model's wet cells
        a = np.asarray(O.load_day(store, day), np.float64); q = {}
        for c, k in (("u", 150), ("v", 225)):
            lev = []
            for l in range(75):
                ok = np.isfinite(a[k + l]); lev.append(O._fill(a[k + l], ok, np.asarray(wet3)[..., l] > 0) if ok.any() else np.where(np.asarray(wet3)[..., l] > 0, lev[-1], 0.))
            q[c] = np.stack(lev, -1)
        return q
    V = [cells(date + np.timedelta64(k, "D")) for k in range(4)]; cur = lambda e: .5 * sum(float((vol * np.abs(e[c])).sum() / vol.sum()) / std[c] for c in "uv")
    old = {c: np.asarray(x["ic"][c]) for c in "uv"}; sharp = {c: A[c](V[0][c]) * mask[c] for c in "uv"}; print("CONTROL edges rebuilt from the cell means, largest difference (m/s):", max(float(np.abs(sharp[c] - old[c]).max()) for c in "uv"), flush=True)
    for _ in range(3):
        for c in "uv": sharp[c] = sharp[c] + A[c](np.where(open4, V[0][c] - C[c](sharp[c]), 0.)) * mask[c]
    ns = {}; exec(compile(open(f"{P}/split.py").read().split("mean = lambda x, w")[0], "split_head", "exec"), ns); w0 = {c: np.asarray(x["w"][c][0]) for c in "uv"}
    F = ns["Flow"](w0["u"], w0["v"]); free = dict(zip("uv", F.project(sharp["u"], sharp["v"]))); val = lambda ch: {k: jnp.float64(q) for k, q in (ref | ch).items()}; f = day_inputs(x); zero = {c: jnp.zeros_like(x["ic"][c]) for c in "uv"}
    thick = {c: np.asarray(base[c]) * mask[c] for c in "uv"}; thick["u"][:, -1] = thick["u"][:, 0]                                                              # layer thickness x area of the model's open edges
    dm = lambda q, c: np.divide((thick[c] * q).sum(-1), thick[c].sum(-1), out=np.zeros(q.shape[:2]), where=thick[c].sum(-1) > 0)[..., None] * mask[c]
    # currents the model builds from ORAS5's density, sea level and the wind, no lateral friction: mean of hours 12 to 36
    c = O.set_state_fields(state0, dict(x["ic"], **zero)); g0 = lambda k: jax.tree.map(lambda a: a[k], f); c, _ = go(c, zero, val(FREE), g0(0), 24); c, a1 = go(c, zero, val(FREE), g0(0), 24); c, a2 = go(c, a1, val(FREE), g0(1), 24); own = {c_: np.asarray(a2[c_]) / 48 for c_ in "uv"}
    la = {"u": np.linspace(-89.5, 89.5, 180)[:, None, None], "v": np.linspace(-90, 90, 181)[:, None, None]}; far = {c_: np.clip((np.abs(la[c_]) - 8) / 4, 0, 1) for c_ in "uv"}           # 0 up to 8 deg, 1 from 12 deg: no balance to use at the equator
    bal = {c_: (dm(free[c_], c_) + far[c_] * (own[c_] - dm(own[c_], c_)) + (1 - far[c_]) * (sharp[c_] - dm(sharp[c_], c_))) * mask[c_] for c_ in "uv"}
    np.savez(Path(out) / "starts.npz", **{f"{n}_{c_}": np.asarray(q[c_], np.float32) for n, q in (("old", old), ("sharp", sharp), ("free", free), ("own", own), ("balanced", bal)) for c_ in "uv"}, **{f"cells_{c_}": V[0][c_].astype(np.float32) for c_ in "uv"})
    starts = {"start as scored": old, "sharpened start": sharp, "balanced start": bal}
    for arm, (s_, ch) in {"start as scored": ("start as scored", {}), "sharpened start": ("sharpened start", {}), "balanced start": ("balanced start", {}), "start as scored, no lateral friction": ("start as scored", FREE), "balanced start, no lateral friction": ("balanced start", FREE)}.items():
        c, done, t0 = O.set_state_fields(state0, dict(x["ic"], **{k: jnp.asarray(q) for k, q in starts[s_].items()})), 0, time.time(); v = val(ch); s0 = host(c); e0, i0 = D.energy(s0, x["w"]); wj = {k: x["w"][k][0] for k in O.FIELDS}; acc = zero
        print(arm, "imbalance of the start (m/day)", round(i0[0], 1), "| energy of the start against ORAS5's edges", np.round(D.energy(s0, x["w"])[0] / D.energy({k: np.asarray(x["ic"][k]) for k in O.FIELDS}, x["w"])[0], 3).tolist()[:2], "| start error at the centres (units)", round(cur({q: C[q](s0[q]) - V[0][q] for q in "uv"}), 4), flush=True)
        for n in (1, 2, 4, 8, 16, 24, 48, 72, 96, 144):
            k = (n - 1) // 48; c, acc = go(c, acc, v, jax.tree.map(lambda a: a[k], f), n - done); done = n; s = host(c)
            if n == 24: acc = zero
            if n == 72: np.savez(Path(out) / f"mean_12_36h_{arm.replace(' ', '_').replace(',', '')}.npz", **{q: np.asarray(acc[q], np.float32) / 48 for q in "uv"})
            e, im = D.energy(s, x["w"]); mv = {q: float(z) for q, z in O.field_mae(s, s0, wj).items()}
            row = dict(date=str(date), arm=arm, step=n, energy=(e / e0).tolist(), imbalance=im, moved=mv, moved_units=.5 * (mv["u"] / std["u"] + mv["v"] / std["v"]), moved_centres=cur({q: C[q](s[q]) - C[q](s0[q]) for q in "uv"}), top=float(max(np.abs(s["u"]).max(), np.abs(s["v"]).max())))
            if n % 48 == 0:
                g = lambda q: {z: float(y) for z, y in O.field_mae(q, {z: x["tgt"][z][k] for z in O.FIELDS}, {z: x["w"][z][k] for z in O.FIELDS}).items()}; row |= dict(mae=g(s), still=g({z: np.asarray(x["ic"][z]) for z in O.FIELDS}), centres=cur({q: C[q](s[q]) - V[k + 1][q] for q in "uv"}), centres_still=cur({q: V[0][q] - V[k + 1][q] for q in "uv"}))
            rows.append(row); print(row, round(time.time() - t0), "s", flush=True)
        (Path(out) / "start.json").write_text(json.dumps(dict(date=str(date), spread=std, parameters=ref, rows=rows)))
    print("START_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

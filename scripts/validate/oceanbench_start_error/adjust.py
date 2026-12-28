"""H9, H10: ORAS5's density and sea level adjusted (least squares) or smoothed until they balance ORAS5's currents in the model; forecasts from these starts (README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
import decay as D
import train_ocean_wb_physics as T
from legoesm import constants
from legoesm.training import oras5_ocean as O
from legoesm.ocean.dynamics.barotropic_common import coriolis_at_faces
from legoesm.ocean.dynamics.latlon_cgrid_operators import gradient_x_cgrid, gradient_y_cgrid, interp_u_to_vface_4pt
from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import latlon_cgrid_ocean_baroclinic_tendencies

J, FREE = int(os.environ["J"]), D.NO_BT | D.NO_LAT; ROUNDS, MINUTES, SIG_U = (150, 75), 25., 5e-3          # conjugate-gradient steps per round, time limit of the solve, m/s


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = D.inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day")); r = D.inside(run_day); day_forcing, step = r["day_forcing"], r["step"]; model = D.inside(step)["model"]
    b = D.inside(build_stat); um, vm, wet = (jnp.asarray(np.asarray(b[k]) > 0, jnp.float64) for k in ("um", "vm", "wet3")); base = b["base"]; std = protocol["normalizers"]; lv = base_cfg.lateral_viscosity; x, date = samples[J], dates[J]; ic = x["ic"]
    ref = dict({k: float(v) for k, v in params.as_dict().items()}, A_h_floor=float(lv.A_h_floor), B_h_barotropic=float(lv.B_h_barotropic)); val = lambda ch: {k: jnp.float64(q) for k, q in (ref | ch).items()}
    grid, cfg = model.grid, base_cfg.replace_flat(**{k: float(v) for k, v in (ref | FREE).items()}); fu, fv = (q[..., None] for q in coriolis_at_faces(grid, jnp.float64)); zc = np.cumsum(np.loadtxt(Path(out) / "dz.txt")) - np.loadtxt(Path(out) / "dz.txt") / 2

    def push(T_, S_, eta, u, v, advect=False):         # pressure force + sea-level slope (+ advection), m/s2
        st = O.set_state_fields(state0, dict(T=T_, S=S_, eta=eta, u=u, v=v)); g = latlon_cgrid_ocean_baroclinic_tendencies(st, grid, model.z_coord, cfg, dt=1800., diagnose_momentum=True, momentum_only=True, vertex_mask=model._vertex_mask)[1]
        a, c = g.KE_PGF_u.data - constants.g * gradient_x_cgrid(eta, grid)[..., None], g.KE_PGF_v.data - constants.g * gradient_y_cgrid(eta, grid)[..., None]
        if advect: a, c = a + g.vortcor_u.data + g.vertadv_u.data + g.Dterm_u.data, c + g.vortcor_v.data + g.vertadv_v.data + g.Dterm_v.data
        return a * um, c * vm

    def turn(u, v):                                    # Coriolis force on the currents, the model's four-point average
        w_ = jnp.roll(v, 1, 1); q = .25 * (v[:-1] + v[1:] + w_[:-1] + w_[1:]); return fu * jnp.concatenate([q, q[:, :1]], 1) * um, -fv * interp_u_to_vface_4pt(u, grid) * vm
    z0u, z0v = jnp.zeros_like(ic["u"]), jnp.zeros_like(ic["v"]); f8 = 2 * constants.Omega * np.sin(np.deg2rad(8.)); la = {"u": np.linspace(-89.5, 89.5, 180), "v": np.linspace(-90, 90, 181)}
    wt = {c: jnp.asarray(np.asarray(base[c]) / np.asarray(base[c])[np.asarray(base[c]) > 0].mean() * np.clip((np.abs(la[c])[:, None, None] - 8) / 4, 0, 1) * np.clip((zc - 80) / 40, 0, 1)) for c in "uv"}
    unit = (jnp.sqrt(fu ** 2 + f8 ** 2), jnp.sqrt(fv ** 2 + f8 ** 2)); C2 = (wt["u"] / (unit[0] * SIG_U) ** 2, wt["v"] / (unit[1] * SIG_U) ** 2)          # misfit counted as the current it stands for
    sT = jnp.asarray(.1 * np.exp(-zc / 1000) + .01) * wet; sig = (sT, sT / 10, .01 * wet[..., 0]); dot = lambda a, c: sum(jnp.vdot(p, q) for p, q in zip(a, c)); lin = lambda t: push(*t, z0u, z0v)
    @jax.jit
    def hess(p, z): q = jax.jvp(lin, (z,), (tuple(s * y for s, y in zip(sig, p)),))[1]; h = jax.vjp(lin, z)[1](tuple(c * y for c, y in zip(C2, q)))[0]; return tuple(y + s * k for y, s, k in zip(p, sig, h))
    @jax.jit
    def rest(z): a, c = push(*z, ic["u"], ic["v"], True); t = turn(ic["u"], ic["v"]); return a + t[0], c + t[1]
    grad = jax.jit(lambda z, m, p: tuple(-y - s * k for y, s, k in zip(p, sig, jax.vjp(lin, z)[1](tuple(c * y for c, y in zip(C2, m)))[0])))
    thick = {c: np.asarray(base[c]) * np.asarray(q) for c, q in (("u", um), ("v", vm))}; thick["u"][:, -1] = thick["u"][:, 0]                              # area x thickness of the open edges; the seam edge counts on both sides
    depth_mean = lambda q, c: (thick[c] * np.asarray(q)).sum(-1, keepdims=True) / np.maximum(thick[c].sum(-1, keepdims=True), 1e-30)
    cost = lambda m, p: float(sum((c * y ** 2).sum() for c, y in zip(C2, m)) + dot(p, p)) / 2

    def size(m):                                       # misfit as a current, cm/s rms: all, depth-mean part, depth-varying part
        o = []
        for c, q, n in zip("uv", m, unit): q = np.asarray(q / n) * 100; w_ = np.asarray(wt[c]); k = (w_ * q).sum(-1, keepdims=True) / np.maximum(w_.sum(-1, keepdims=True), 1e-30); o.append([(w_ * y ** 2).sum() / w_.sum() for y in (q, 0 * q + k, q - k)])
        return np.sqrt(np.mean(o, 0)).round(3).tolist()
    # control 1: the push against the model's own first step from rest (depth-varying part, below 100 m)
    z = (ic["T"], ic["S"], ic["eta"]); one = jax.jit(lambda c, v: step(c, base_cfg.replace_flat(**v), None, None)); s1 = O.state_fields(one(O.set_state_fields(state0, dict(ic, u=z0u, v=z0v)), val(FREE))); a0 = jax.jit(lin)(z)
    part = lambda y, c: np.asarray(y) - depth_mean(y, c) * np.asarray({"u": um, "v": vm}[c]); half = {c: jnp.asarray(part(s1[c], c)) / 2 for c in "uv"}; rot = turn(half["u"], half["v"])     # the step is centred: x1 = dt a + dt L(x1 / 2) from rest
    for c, q, t in zip("uv", a0, rot): m1, m2 = part(s1[c] / 1800. - t, c), part(q, c); w_ = np.asarray(base[c]) * (zc > 100); print("CONTROL 1", c, "push against the first step, difference / size", round(float(np.sqrt((w_ * (m1 - m2) ** 2).sum() / (w_ * m1 ** 2).sum())), 4), flush=True)
    vol = jnp.asarray(np.asarray(base["T"])) * wet; area = jnp.asarray(np.asarray(base["T"]).max(-1) > 0) * jnp.asarray(np.cos(np.deg2rad(la["u"]))[:, None]) * wet[..., 0]

    def smooth(y, m):                                  # weights 1/6, 2/3, 1/6 in both directions as an exchange through open edges: the sum of m y stays the same
        eu, ev = (um[:, :360], vm[1:-1]) if y.ndim == 3 else (um[:, :360, 0], vm[1:-1, :, 0])
        inv = jnp.where(m > 0, 1 / jnp.where(m > 0, m, 1.), 0.); f_ = eu * jnp.minimum(m, jnp.roll(m, 1, 1)) * (y - jnp.roll(y, 1, 1)) / 6; y = y + (jnp.roll(f_, -1, 1) - f_) * inv
        f_ = ev * jnp.minimum(m[1:], m[:-1]) * (y[1:] - y[:-1]) / 6; z_ = jnp.zeros_like(f_[:1]); return y + (jnp.concatenate([f_, z_]) - jnp.concatenate([z_, f_])) * inv
    soft = dict(ic, T=smooth(ic["T"], vol), S=smooth(ic["S"], vol), eta=smooth(ic["eta"], area)); print("SMOOTHED heat, salt, volume, relative change:", [f"{float((m * soft[k]).sum() / (m * ic[k]).sum() - 1):.1e}" for k, m in (("T", vol), ("S", vol), ("eta", area))], flush=True)
    go = jax.jit(lambda c, v, f, n: jax.lax.fori_loop(0, n, lambda i, c_: step(c_, base_cfg.replace_flat(**v), *day_forcing(c_, f)), c)); f, rows, log = day_inputs(x), [], []; save = lambda: (Path(out) / "adjust.json").write_text(json.dumps(dict(date=str(date), spread=std, parameters=ref, misfit=log, rows=rows)))
    mae = lambda s, k: {q: float(y) for q, y in O.field_mae(s, {q: x["tgt"][q][k] for q in O.FIELDS}, {q: x["w"][q][k] for q in O.FIELDS}).items()}

    def forecast(arm, new, ch, last=144):
        c, done, t0 = O.set_state_fields(state0, new), 0, time.time(); away = lambda s, r_: {q: float(y) for q, y in O.field_mae({k: s[k] for k in O.FIELDS}, {k: r_[k] for k in O.FIELDS}, {k: x["w"][k][0] for k in O.FIELDS}).items()}; print(arm, "START moved, in the score's fields:", away(new, ic), flush=True)
        for n in (8, 24, 48, 96, 144):
            if n > last: break
            k = (n - 1) // 48; c = go(c, val(ch), jax.tree.map(lambda a: a[k], f), n - done); done = n; s = O.state_fields(c); row = dict(date=str(date), arm=arm, step=n, moved=away(s, new), top=float(jnp.maximum(abs(s["u"]).max(), abs(s["v"]).max())))
            if n % 48 == 0: row |= dict(mae=mae(s, k), still=mae({q: ic[q] for q in O.FIELDS}, k)); np.savez(Path(out) / f"{arm.replace(' ', '_').replace(',', '')}_{n}.npz", u=np.asarray(s["u"], np.float32), v=np.asarray(s["v"], np.float32))
            rows.append(row); print(row, round(time.time() - t0), "s", flush=True)
        save()
    for arm, ch in (("smoothed density, no lateral friction", FREE), ("smoothed density", {})): forecast(arm, soft, ch)
    p, t0 = tuple(jnp.zeros_like(y) for y in z), time.time(); m = rest(z); log.append(dict(step=0, misfit=size(m))); print("MISFIT before, as a current cm/s [all, depth-mean, depth-varying]", log[-1]["misfit"], "| with smoothed density", size(rest(tuple(soft[k] for k in ("T", "S", "eta")))), "cost", f"{cost(m, p):.4e}", flush=True); z1 = z
    for n_out, N in enumerate(ROUNDS):
        g = grad(z1, m, p); e = tuple(jnp.zeros_like(y) for y in g); q, s = g, g; rr = r0 = dot(g, g)                     # solve hess(e) = -gradient around the present state
        for k in range(N):
            h = hess(q, z1); al = rr / dot(q, h); e, s = (tuple(y + f_ * u_ for y, u_ in zip(a, b_)) for a, b_, f_ in ((e, q, al), (s, h, -al))); r1 = dot(s, s); q = tuple(y + r1 / rr * u_ for y, u_ in zip(s, q)); rr = r1
            if k % 25 == 24: print("  round", n_out, "step", k + 1, "residual / first", f"{float(jnp.sqrt(rr / r0)):.3e}", round(time.time() - t0), "s", flush=True)
            if time.time() - t0 > 60 * MINUTES * (.7 if n_out == 0 else 1.): break
        p = tuple(y + u_ for y, u_ in zip(p, e)); z1 = tuple(y + s_ * u_ for y, s_, u_ in zip(z, sig, p)); m = rest(z1); log.append(dict(step=k + 1, misfit=size(m))); print("MISFIT after round", n_out, log[-1]["misfit"], "cost", f"{cost(m, p):.4e}", round(time.time() - t0), "s", flush=True)
    change = [np.asarray(y - q) for y, q in zip(z1, z)]; wT = np.asarray(base["T"]); band = lambda q, a, c: float(np.sqrt((wT * (zc > a) * (zc <= c) * q ** 2).sum() / (wT * (zc > a) * (zc <= c)).sum()))
    print("CHANGE rms by depth 0-100, 100-1000, below 1000 m: temperature (K)", [round(band(change[0], a, c), 4) for a, c in ((0, 100), (100, 1000), (1000, 9999))], "salinity (g/kg)", [round(band(change[1], a, c), 5) for a, c in ((0, 100), (100, 1000), (1000, 9999))], "sea level (cm)", round(float(100 * np.sqrt((wT[..., 0] * change[2] ** 2).sum() / wT[..., 0].sum())), 2), "| largest", [round(float(np.abs(q).max()), 3) for q in change], flush=True)
    np.savez(Path(out) / "adjusted.npz", **{k: np.asarray(q, np.float32) for k, q in zip(("dT", "dS", "deta"), change)}); save(); new = dict(ic, T=z1[0], S=z1[1], eta=z1[2])
    for arm, ch in (("adjusted density, no lateral friction", FREE), ("adjusted density", {})): forecast(arm, new, ch)
    print("ADJUST_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

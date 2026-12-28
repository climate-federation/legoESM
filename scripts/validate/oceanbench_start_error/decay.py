"""What takes the energy out of the currents in the first three days: one friction, or the forcing, switched off at a time (rule in README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, os.environ["REPO"] + "/scripts/run")
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

SNAP, DATES, TOP = (1, 2, 4, 8, 16, 24, 32, 48, 72, 96, 120, 144, 168), (0, 8), 10   # half-hour steps; TOP: levels of the surface layer (about 14 m)
NO_BT, NO_LAT = dict(B_h_barotropic=0.), dict(A_h=1., A_h_floor=1., B_h=1., C_smag_lap=1e-6)   # 1 m2/s: a traced 0 would divide by zero
ARMS = {"as scored": {}, "no lateral friction at all": NO_BT | NO_LAT, "no depth-mean friction": NO_BT, "no other lateral friction": NO_LAT,
        "as scored, from the balanced state": "day 1 of no lateral friction at all", "no lateral friction, centred free surface": NO_BT | NO_LAT, "wind and heat interpolated in time": {}, "no wind, heat, water": None, "no bottom drag": dict(bottom_drag_r=1e-9)}


def inside(fn):
    """The variables a nested function of the trainer holds, by name."""
    fn = getattr(fn, "__wrapped__", fn); return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))


def box(a, r=2):
    """Sum over (2r+1)^2 cells, periodic in longitude."""
    a = np.pad(np.pad(a, ((r, r), (0, 0))), ((0, 0), (r, r)), mode="wrap"); s = 2 * r + 1
    c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0))); return c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s]


NAMES = ("all currents", "depth-mean flow", "smoothed over 3 cells", "rest (3)", "smoothed over 5 cells", "rest (5)", "sea level")   # smoothed + rest do not add up to the whole


def energy(f, w):
    """Energies in one unit (sum of area x thickness x velocity^2; sea level: area x g x height^2), see NAMES, and [rms, median] of the
    sea-level change (m a day) that the depth-integrated flow would force: its imbalance."""
    from legoesm import constants
    out = np.zeros(7); lat = np.deg2rad(np.linspace(-89.5, 89.5, 180))[:, None]; T_ = {}
    for c in ("u", "v"):
        wk = np.asarray(w[c][0]); q = np.where(wk > 0, np.asarray(f[c]), 0.); H = wk.sum(-1); T_[c] = (wk * q).sum(-1)
        m = np.divide(T_[c], H, out=np.zeros_like(H), where=H > 0); e = [(wk * q ** 2).sum(), (H * m ** 2).sum()]
        H, m = H[:, :360], m[:, :360]                  # u repeats its first column
        for r in (1, 2):
            hb = box(H, r); big = np.divide(box(H * m, r), hb, out=np.zeros_like(H), where=hb > 0); e += [(H * big ** 2).sum(), (H * (m - big) ** 2).sum()]
        out[:6] += e
    we = np.asarray(w["eta"][0]); eta = np.asarray(f["eta"]); out[6] = (we * constants.g * (eta - (we * eta).sum() / we.sum()) ** 2).sum()
    U = T_["u"] / np.cos(lat); U[:, -1] = U[:, 0]; d = constants.R_earth * np.cos(lat) * np.deg2rad(1.)       # weights carry cos(lat) of their own row; the seam face is counted once
    div = 86400 * ((U[:, 1:] - U[:, :-1]) + (T_["v"][1:] - T_["v"][:-1])) / d
    ok = (T_["u"][:, :-1] != 0) & (U[:, 1:] != 0) & (T_["v"][1:] != 0) & (T_["v"][:-1] != 0) & (we > 0)                      # cells open on all four sides
    return out, [float(np.sqrt((we * div ** 2)[ok].sum() / we[ok].sum())), float(np.median(np.abs(div[ok])))]


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    d = inside(deterministic); base_cfg, state0, day_inputs, run_day = (d[k] for k in ("base_cfg", "state0", "day_inputs", "run_day"))
    r = inside(run_day); day_forcing, step = r["day_forcing"], r["step"]
    lv = base_cfg.lateral_viscosity; ref = dict({k: float(v) for k, v in params.as_dict().items()}, A_h_floor=float(lv.A_h_floor), B_h_barotropic=float(lv.B_h_barotropic))
    print("PARAMETERS", ref, flush=True); assert ref["B_h_barotropic"] == 1e14
    centred = base_cfg.replace_flat(barotropic_implicit_theta_eta=.5, barotropic_implicit_theta_pgf=.5); assert (lv := base_cfg.barotropic).barotropic_implicit_theta_eta == lv.barotropic_implicit_theta_pgf == .55
    def walk(force, cfg=base_cfg, tint=False):
        """n steps from step n0 of the day with the forcing of days f[0], f[1]; also adds every state to the running sum."""
        def one(i, cs, v, f, n0):
            c, a = cs; r_ = (n0 + i + .5) / 48 if tint else 0.; now = jax.tree.map(lambda q: q[0] + (q[1] - q[0]) * r_ if tint else q[0], f)
            c = step(c, cfg.replace_flat(**v), *(day_forcing(c, now) if force else (None, None))); return c, jax.tree.map(jnp.add, a, O.state_fields(c))
        return jax.jit(lambda c, a, v, f, n0, n: jax.lax.fori_loop(0, n, lambda i, cs: one(i, cs, v, f, n0), (c, a)))
    go = {True: walk(True), False: walk(False), "centred": walk(True, centred), "tint": walk(True, tint=True)}; rows = []
    score = lambda s, x, day: {"mae": {k: float(q) for k, q in O.field_mae(s, {k: x["tgt"][k][day] for k in O.FIELDS}, {k: x["w"][k][day] for k in O.FIELDS}).items()},
                               "top": {k: float((x["w"][k][day][..., :TOP] * np.abs(np.asarray(s[k])[..., :TOP] - x["tgt"][k][day][..., :TOP])).sum() / x["w"][k][day][..., :TOP].sum()) for k in ("T", "u", "v")}}
    for j in DATES:
        x = samples[j]; f = day_inputs(x); start = O.set_state_fields(state0, x["ic"]); kept = None
        for arm, ch in ARMS.items():
            again = isinstance(ch, str); c, done, t0 = kept if again else start, 0, time.time(); v = {k: jnp.float64(q) for k, q in (ref | ({} if again else ch or {})).items()}
            e0, d0 = energy({k: np.asarray(q) for k, q in O.state_fields(c).items()}, x["w"]); rows.append(dict(date=str(dates[j]), arm=arm, step=0, energy=e0.tolist(), imbalance=d0)); print(rows[-1], flush=True)
            zero = jax.tree.map(jnp.zeros_like, O.state_fields(c)); acc = zero; way = "centred" if "centred" in arm else "tint" if "interpolated" in arm else ch is not None
            for n in SNAP:
                if (again or "centred" in arm) and n > 72: break
                day = (n - 1) // 48 + again; c, acc = go[way](c, acc, v, jax.tree.map(lambda a: a[day:day + 2], f), done - 48 * ((n - 1) // 48), n - done); done = n
                s = {k: np.asarray(q) for k, q in O.state_fields(c).items()}; e, d_ = energy(s, x["w"]); row = dict(date=str(dates[j]), arm=arm, step=n, energy=(e / e0).tolist(), imbalance=d_, speed=float(max(np.abs(s["u"]).max(), np.abs(s["v"]).max())))
                if n % 48 == 0: row |= score(s, x, day)
                if n % 48 == 24:                       # 12 h before / after a target time: read the mean of the last 24 h, start the next one
                    if n > 24: m = {k: np.asarray(q) / 48 for k, q in acc.items()}; row["day_mean"] = score(m, x, (n - 24) // 48 - 1 + again) | {"energy": (energy(m, x["w"])[0] / e0).tolist()}
                    acc = zero
                if arm == "no lateral friction at all" and n == 48: kept = c
                rows.append(row); print(row, round(time.time() - t0), "s", flush=True)
            (Path(out) / "decay.json").write_text(json.dumps(dict(parameters=ref, spread=protocol["normalizers"], rows=rows)))
    print("DECAY_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

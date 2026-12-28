"""Is the model's loss a repeatable drift after the start? Mean drift from training years, applied to the held-out dates (rule in README.txt)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
from decay import inside
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

N = int(os.environ.get("N_TRAIN", 32))


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    b = inside(build_stat); a = b["a"]; days, std = a.days, protocol["normalizers"]; T.state_finiteness = O.state_fields       # the scorer then returns each day's fields
    host = lambda t: {k: np.asarray(t[k], np.float64) for k in O.FIELDS}; t0 = time.time()

    def level(f, w):                                   # sea level without its weighted mean, as the score sees it
        f = dict(f); s = tuple(range(-2, 0)); f["eta"] = f["eta"] - (w["eta"] * f["eta"]).sum(s, keepdims=True) / w["eta"].sum(s, keepdims=True); return f
    train = [d for d in T.sample_dates(1993, 2017, days, N, 0)]; assert max(train) < min(dates), (max(train), min(dates))
    S = [{k: [0.] * 5 for k in O.FIELDS} for _ in range(2)]; W = {k: 0. for k in O.FIELDS}                                  # even and odd dates: sums of true change, predicted change, their product, predicted change squared, dates with data
    for j, d in enumerate(train):
        x = T.build_sample(O, a.store, d, days, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]; x["std"] = samples[0]["std"]; x["frc"] = T.forcing_arrays(a, d, days, b["lat_rad"], b["lon_rad"])
        loss, f = deterministic(params, x); w = host(x["w"]); m, o, s = level(host(f), w), level(host(x["tgt"]), w), level(host({k: np.asarray(v)[None] for k, v in x["ic"].items()}), {k: v[:1] for k, v in w.items()})
        for k in O.FIELDS:
            ok = w[k] > 0; W[k] = np.maximum(W[k], w[k]); t, c = np.where(ok, o[k] - s[k], 0.), np.where(ok, m[k] - s[k], 0.)
            for q, v in enumerate((t, c, t * c, c * c, ok)): S[j % 2][k][q] = S[j % 2][k][q] + v
        print("TRAIN", d, np.round(np.asarray(loss), 4).tolist(), round(time.time() - t0), "s", flush=True)
    D, G, A, A_same, half = {}, {}, {}, {}, {}; per = lambda st, n: st / np.maximum(n, 1)
    for k in O.FIELDS:
        w, ax = W[k], tuple(range(1, W[k].ndim)); tot = [S[0][k][q] + S[1][k][q] for q in range(5)]; D[k] = per(tot[1] - tot[0], tot[4]); G[k] = per(tot[0], tot[4])      # drift; mean observed change
        h = [per(S[i][k][1] - S[i][k][0], S[i][k][4]) for i in (0, 1)]                                                         # drift of either half of the training dates
        num = lambda z, d_: (w * (z[2] - d_ * z[0])).sum(ax); den = lambda z, d_: (w * (z[3] - 2 * d_ * z[1] + z[4] * d_ ** 2)).sum(ax)
        A[k] = ((num(S[0][k], h[1]) + num(S[1][k], h[0])) / (den(S[0][k], h[1]) + den(S[1][k], h[0]))).tolist(); A_same[k] = (num(tot, D[k]) / den(tot, D[k])).tolist()       # used: each half with the drift of the other; for comparison: same dates for both
        z = [q - (w * q).sum(ax, keepdims=True) / w.sum(ax, keepdims=True) for q in h]; half[k] = ((w * z[0] * z[1]).sum(ax) / np.sqrt((w * z[0] ** 2).sum(ax) * (w * z[1] ** 2).sum(ax))).tolist()
    print("SHARE OF THE PREDICTED CHANGE THAT IS REAL, days 1-6:", {k: np.round(v, 3).tolist() for k, v in A.items()}, "| drift and share from the same dates:", {k: np.round(v, 3).tolist() for k, v in A_same.items()}); print("DRIFT, two halves of the training dates, correlation:", {k: np.round(v, 2).tolist() for k, v in half.items()}, flush=True)
    np.savez(Path(out) / "drift.npz", **{f"{k}{i + 1}": D[k][i].astype(np.float32) for k in O.FIELDS for i in range(days)}); rows = []
    for d, x in zip(dates, samples):
        loss, f = deterministic(params, x); w = host(x["w"]); m, o, s = level(host(f), w), host(x["tgt"]), level(host({k: np.asarray(v)[None] for k, v in x["ic"].items()}), {k: v[:1] for k, v in host(x["w"]).items()})
        F = {"nothing changes": {k: np.broadcast_to(s[k], o[k].shape) for k in O.FIELDS}, "model": m, "model minus drift": {k: m[k] - D[k] for k in O.FIELDS}, "nothing changes + mean observed change": {k: s[k] + G[k] for k in O.FIELDS},
             "nothing changes + real share of the predicted change": {k: s[k] + np.reshape(A[k], (-1,) + (1,) * (o[k].ndim - 1)) * (m[k] - D[k] - s[k]) for k in O.FIELDS}}
        rows.append(dict(date=str(d), mae={q: [{k: float(v) for k, v in O.field_mae({k: g[k][i] for k in O.FIELDS}, {k: o[k][i] for k in O.FIELDS}, {k: w[k][i] for k in O.FIELDS}).items()} for i in range(days)] for q, g in F.items()}))
        print("HELD OUT", d, {q: round(float(np.mean([np.mean([e[k] / std[k] for k in O.FIELDS]) for e in v])), 5) for q, v in rows[-1]["mae"].items()}, round(time.time() - t0), "s", flush=True)
        (Path(out) / "drift.json").write_text(json.dumps(dict(train=[str(q) for q in train], spread=std, real_share=A, real_share_same_dates=A_same, halves=half, rows=rows)))
    print("DRIFT_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

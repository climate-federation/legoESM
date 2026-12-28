"""Can damping alone match the corrected forecast? Start moved towards its usual field or its smoothed self, or continued with the last day's change, weights from training years (README.txt)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", P + "/decay"]
from decay import inside
import train_ocean_wb_physics as T
from legoesm.training import oras5_ocean as O

YEARS = range(1993, 2018, 3)


def box(a, r=1):                                       # sum over (2r+1)^2 cells, periodic in longitude; trailing axes kept
    a = np.concatenate([a[:, -r:], a, a[:, :r]], 1); a = np.pad(a, ((r + 1, r), (1, 0)) + ((0, 0),) * (a.ndim - 2)).cumsum(0).cumsum(1); n = 2 * r + 1; return a[n:, n:] - a[:-n, n:] - a[n:, :-n] + a[:-n, :-n]


def smooth(x, w):
    c = min(x.shape[1], 360); x_, w_ = x[:, :c], w[:, :c]; q = box(w_); y = np.where(w_ > 0, np.divide(box(w_ * x_), q, out=np.zeros(q.shape), where=q > 0), x_); return np.concatenate([y, y[:, :1]], 1) if x.shape[1] == 361 else y


def evaluate(params, samples, dates, deterministic, statistical, build_stat, scales, protocol, out, before=None):
    b = inside(build_stat); a = b["a"]; days, std = a.days, protocol["normalizers"]; t0 = time.time(); host = lambda t: {k: np.asarray(t[k], np.float64) for k in O.FIELDS}; wet3, um, vm = (np.asarray(b[k]) for k in ("wet3", "um", "vm")); fields = lambda raw: O.day_to_fields(raw, wet3, um, vm)[0]
    train = [d for d in T.sample_dates(1993, 2017, days, 32, 0)]; assert max(train) < min(dates)

    def usual(d):                                      # mean of the calendar day over the training years, the start's own year left out, minus the start day, in the layout of the fields
        md = "-02-28" if str(d)[5:] == "02-29" else str(d)[4:]; y = [q for q in YEARS if str(q) != str(d)[:4]]
        with ThreadPoolExecutor(9) as ex: m = sum(ex.map(lambda q: np.asarray(O.load_day(a.store, np.datetime64(f"{q}{md}")), np.float64), y)) / len(y)
        f, s = fields(m), fields(O.load_day(a.store, d)); return {k: np.asarray(f[k]) - np.asarray(s[k]) for k in O.FIELDS}

    def pair(d, x):
        w, o, s = host(x["w"]), host(x["tgt"]), {k: np.asarray(v, np.float64) for k, v in x["ic"].items()}; u = usual(d); y1, y0 = (fields(O.load_day(a.store, d - np.timedelta64(n, "D"))) for n in (0, 1)); return w, o, s, {k: (u[k], smooth(s[k], w[k][0]) - s[k], np.asarray(y1[k]) - np.asarray(y0[k])) for k in O.FIELDS}
    N = {k: np.zeros((days, 3, 3)) for k in O.FIELDS}; R = {k: np.zeros((days, 3)) for k in O.FIELDS}
    for d in train:
        x = T.build_sample(O, a.store, d, days, b["wet3"], b["um"], b["vm"], b["base"], b["place"])[0]; w, o, s, q = pair(d, x)
        for k in O.FIELDS:
            for n in range(days):
                ww = w[k][n]; t = np.where(ww > 0, o[k][n] - s[k], 0.); t = t - (ww * t).sum() / ww.sum() if k == "eta" else t; z = [y - (ww * y).sum() / ww.sum() if k == "eta" else y for y in q[k]]
                for i in range(3): R[k][n, i] += (ww * z[i] * t).sum(); N[k][n, i] += [(ww * z[i] * z[j]).sum() for j in range(3)]
        print("TRAIN", d, round(time.time() - t0), "s", flush=True)
    c1 = {k: R[k][:, 0] / N[k][:, 0, 0] for k in O.FIELDS}; c2 = {k: R[k][:, 1] / N[k][:, 1, 1] for k in O.FIELDS}; c4 = {k: R[k][:, 2] / N[k][:, 2, 2] for k in O.FIELDS}; c3 = {k: np.stack([np.linalg.solve(N[k][n], R[k][n]) for n in range(days)]) for k in O.FIELDS}
    print("WEIGHTS towards the usual field", {k: np.round(v, 3).tolist() for k, v in c1.items()}, "| towards the smoothed start", {k: np.round(v, 3).tolist() for k, v in c2.items()}, "| last day's change continued", {k: np.round(v, 3).tolist() for k, v in c4.items()}, "| all three", {k: np.round(v, 3).tolist() for k, v in c3.items()}, flush=True); rows = []
    for d, x in zip(dates, samples):
        w, o, s, q = pair(d, x); F = {"nothing changes": lambda k, n: s[k], "towards the usual field": lambda k, n: s[k] + c1[k][n] * q[k][0], "towards the smoothed start": lambda k, n: s[k] + c2[k][n] * q[k][1], "last day's change continued": lambda k, n: s[k] + c4[k][n] * q[k][2], "all three": lambda k, n: s[k] + sum(c3[k][n, i] * q[k][i] for i in range(3))}
        rows.append(dict(date=str(d), mae={g: [{k: float(v) for k, v in O.field_mae({k: h(k, n) for k in O.FIELDS}, {k: o[k][n] for k in O.FIELDS}, {k: w[k][n] for k in O.FIELDS}).items()} for n in range(days)] for g, h in F.items()}))
        print("HELD OUT", d, {g: round(float(np.mean([np.mean([e[k] / std[k] for k in O.FIELDS]) for e in v])), 5) for g, v in rows[-1]["mae"].items()}, round(time.time() - t0), "s", flush=True)
    (Path(out) / "trivial.json").write_text(json.dumps(dict(spread=std, rows=rows, usual={k: v.tolist() for k, v in c1.items()}, smoothed={k: v.tolist() for k, v in c2.items()})))
    D = {r["date"]: r["mae"] for r in json.load(open(f"{P}/drift_oldparams/drift.json"))["rows"]}; one = lambda m: float(np.mean([np.mean([e[k] / std[k] for k in O.FIELDS]) for e in m])); best = "nothing changes + real share of the predicted change"; cor = np.array([one(D[r["date"]][best]) for r in rows]); S = {g: np.array([one(r["mae"][g]) for r in rows]) for g in rows[0]["mae"]}; z = S["nothing changes"]
    c = abs(z.mean() / .0917 - 1); print("CONTROL nothing changes", round(z.mean(), 5), "against 0.0917:", f"{100 * c:.3f} %", "PASS" if c < 1e-3 else "FAIL"); print("6-day error:", {g: round(v.mean(), 5) for g, v in S.items()} | {"corrected forecast": round(cor.mean(), 5)})
    by = lambda m, k: np.mean([[e[k] / std[k] for e in r] for r in m]); print("by variable against nothing changes:", {g: {k: round(by([r["mae"][g] for r in rows], k) / by([r["mae"]["nothing changes"] for r in rows], k), 3) for k in O.FIELDS} for g in list(S)[1:]} | {"corrected forecast": {k: round(by([D[r["date"]][best] for r in rows], k) / by([r["mae"]["nothing changes"] for r in rows], k), 3) for k in O.FIELDS}})
    g = min(list(S)[1:], key=lambda q: S[q].mean()); e, n = (z.mean() - S[g].mean()) / (z.mean() - cor.mean()), int((S[g] > cor).sum()); print("RULE the corrected forecast is more than damping:", "YES" if e < .5 and n >= 24 else "NOT SHOWN", f"(best reference: {g}, reaches {100 * e:.0f} % of its gain, worse on {n} of {len(cor)} dates)"); print("TRIVIAL_DONE", flush=True)


if __name__ == "__main__":
    T.energy_evaluate = evaluate
    T.main(sys.argv[1:])

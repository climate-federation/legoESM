"""Where the first day's current error sits and whether the start currents fit the model's depths (rule in README.txt). Saved fields only, no model."""
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; J = lambda p: json.load(open(f"{P}/{p}"))
R, g = 6.371e6, np.deg2rad  # const-ok: offline probe, the value that ran
M = J("model_oldparams_s8/mae.json"); std = M["protocol"]["normalizers"]; ref = {r["date"]: r["mae"] for r in M["rows"]}; still = {r["date"]: r["mae"] for r in J("persist/mae.json")["rows"]}
dec = {r["date"]: r["imbalance"][0] for r in J("decay/decay.json")["rows"] if r["step"] == 0 and r["arm"] == "as scored"}
lat = np.linspace(-89.5, 89.5, 180); latf = np.linspace(-90, 90, 181); cu, cv = np.cos(g(lat))[:, None], np.maximum(np.cos(g(latf)), 1e-12)[:, None]
dz = np.loadtxt(f"{P}/decay/dz.txt"); zb = np.cumsum(dz); zc = zb - dz / 2


class Flow:
    """Depth-integrated flow on the scored faces; everything else is a wall."""
    def __init__(s, wu, wv):
        s.wu = wu[:, :360].astype(float); s.wv = wv.astype(float); s.Hu, s.Hv = s.wu.sum(-1) / cu, s.wv.sum(-1) / cv; s.Hv[[0, -1]] = 0
        s.dy, s.dxu, s.dxv = R * g(1.), R * cu * g(1.), R * cv * g(1.); n = np.arange(180 * 360).reshape(180, 360); s.n = n; w = np.roll(n, 1, 1)
        ku, kv = s.Hu * s.dy / s.dxu, (s.Hv * s.dxv / s.dy)[1:-1]; a, b, k = np.r_[n.ravel(), n[1:].ravel()], np.r_[w.ravel(), n[:-1].ravel()], np.r_[ku.ravel(), kv.ravel()]
        on = k > 0; a, b, k = a[on], b[on], k[on]; L = coo_matrix((np.r_[k, k, -k, -k], (np.r_[a, b, a, b], np.r_[a, b, b, a])), (n.size,) * 2).tocsc()
        body = connected_components(L, directed=False)[1]; pin = np.unique(body, return_index=True)[1]; s.lu = splu(L + coo_matrix((np.full(pin.size, 1e6), (pin, pin)), L.shape).tocsc())   # one cell per basin pinned
    def div(s, u, v):
        U, V = (s.wu * u[:, :360]).sum(-1) / cu * s.dy, (s.wv * v).sum(-1) / cv * s.dxv; V[[0, -1]] = 0
        return np.roll(U, -1, 1) - U + V[1:] - V[:-1]                              # m3/s out of each cell
    def project(s, u, v):
        p = s.lu.solve(-s.div(u, v).ravel()).reshape(180, 360); du = np.where(s.Hu > 0, -(p - np.roll(p, 1, 1)) / s.dxu, 0.); dv = np.zeros((181, 360)); dv[1:-1] = -(p[1:] - p[:-1]) / s.dy; dv[s.Hv == 0] = 0
        # du = -grad p, so div(H du) = L p; L p = -div(U) leaves no net flow out of any cell
        U = u.copy(); U[:, :360] += du[..., None] * (s.wu > 0); U[:, 360] = U[:, 0]; return U, v + dv[..., None] * (s.wv > 0)
    def imbalance(s, u, v):
        op = (s.Hu > 0) & (np.roll(s.Hu, -1, 1) > 0) & (s.Hv[1:] > 0) & (s.Hv[:-1] > 0); a = np.broadcast_to(cu, op.shape); d = 86400 * s.div(u, v) / (s.dxu * s.dy); return np.sqrt((a * d ** 2)[op].sum() / a[op].sum())


mean = lambda x, w: np.divide((w * x).sum(-1), w.sum(-1), out=np.zeros(x.shape[:2]), where=w.sum(-1) > 0)[..., None]
out = {}
for d in ("2018-01-05", "2019-05-17", "2020-12-29", "2022-01-02"):
    z = np.load(f"{P}/model_oldparams_s8/fields_{d}.npz"); G = lambda k: z[k].astype(np.float64); w = {c: G(f"w_{c}") for c in "uv"}; s = {c: np.where(w[c] > 0, G(f"start_{c}"), 0.) for c in "uv"}
    F = Flow(w["u"], w["v"]); s2 = dict(zip("uv", F.project(s["u"], s["v"]))); q = out[d] = {"imbalance": [F.imbalance(s["u"], s["v"]), F.imbalance(s2["u"], s2["v"])]}
    err = lambda a, b: {c: float((w[c] * np.abs(a[c] - b[c])).sum() / w[c].sum()) for c in "uv"}; cur = lambda e: .5 * sum(e[c] / std[c] for c in "uv")
    size = {c: [float(np.sqrt((w[c] * x[c] ** 2).sum() / w[c].sum())) for x in (s, {"u": s["u"] - s2["u"], "v": s["v"] - s2["v"]})] for c in "uv"}; q["rms start, divergent part (cm/s)"] = {c: [100 * x for x in v] for c, v in size.items()}
    for n in (1, 3, 6):
        m, o = ({c: np.where(w[c] > 0, G(f"{t}{n}_{c}"), 0.) for c in "uv"} for t in ("model", "oras")); o2 = dict(zip("uv", F.project(o["u"], o["v"])))
        mm, sm = ({c: mean(x[c], w[c]) * (w[c] > 0) for c in "uv"} for x in (m, s)); a = {"model": err(m, o), "nothing changes": err(s, o), "nothing changes, no divergent part": err(s2, o),
             "model with the start's depth-mean flow": err({c: m[c] - mm[c] + sm[c] for c in "uv"}, o), "model with the start's depth-varying flow": err({c: mm[c] + s[c] - sm[c] for c in "uv"}, o),
             "both without divergent part: model": err(m, o2), "both without divergent part: nothing changes": err(s2, o2)}
        q[n] = {k: cur(v) for k, v in a.items()}; q[n]["check"] = max(abs(a[k][c] / r[d][n - 1][c] - 1) for k, r in (("model", ref), ("nothing changes", still)) for c in "uv")
        l2 = lambda e: [float((w[c] * e[c] ** 2).sum() / w[c].sum() / std[c] ** 2) for c in "uv"]; dm = lambda e: {c: mean(e[c], w[c]) * (w[c] > 0) for c in "uv"}; em, ep = ({c: x[c] - o[c] for c in "uv"} for x in (m, s))
        q[n]["squared error: model, its depth-mean part; nothing changes, its depth-mean part"] = [np.mean(l2(em)), np.mean(l2(dm(em))), np.mean(l2(ep)), np.mean(l2(dm(ep)))]
        ex = {c: w[c] * (np.abs(em[c]) - np.abs(ep[c])) / w[c].sum() / std[c] / 2 for c in "uv"}; tot = sum(ex[c].sum() for c in "uv"); vol = {c: w[c] / w[c].sum() / 2 for c in "uv"}
        L = {"u": lat[:, None, None], "v": latf[:, None, None]}; nl = {c: (w[c] > 0).sum(-1)[..., None] for c in "uv"}; k_ = np.arange(75)
        wall = {}
        for c in "uv":
            wet = w[c] > 0; nb = np.roll(wet, 1, 1) & np.roll(wet, -1, 1); up = np.ones_like(wet); up[1:] &= wet[:-1]; up[:-1] &= wet[1:]; wall[c] = wet & ~(nb & up)          # a neighbouring face of the same kind is closed at this level: next to a slope or coast
        S = {"0-5 deg": lambda c: abs(L[c]) <= 5, "5-20 deg": lambda c: (abs(L[c]) > 5) & (abs(L[c]) <= 20), "20-45 deg": lambda c: (abs(L[c]) > 20) & (abs(L[c]) <= 45), "45-65 deg": lambda c: (abs(L[c]) > 45) & (abs(L[c]) <= 65), "65-90 deg": lambda c: abs(L[c]) > 65,
             "0-100 m": lambda c: zc <= 100, "100-1000 m": lambda c: (zc > 100) & (zc <= 1000), "1000-3000 m": lambda c: (zc > 1000) & (zc <= 3000), "below 3000 m": lambda c: zc > 3000,
             "next to a slope or coast": lambda c: wall[c], "lowest 2 levels": lambda c: k_ >= nl[c] - 2}
        q[n]["share of the gap / of the volume"] = {k: [float(sum((ex[c] * f(c)).sum() for c in "uv") / tot), float(sum((vol[c] * f(c)).sum() for c in "uv"))] for k, f in S.items()}
    c1 = max(q[n]["check"] for n in (1, 3, 6)); print(f"{d} CONTROL errors against mae.json {100 * c1:.3f} %", "PASS" if c1 < 1e-3 else "FAIL", f"| imbalance start {q['imbalance'][0]:.2f} m/day (decay.json {dec.get(d, float('nan')):.2f}), corrected {q['imbalance'][1]:.1e}", "PASS" if q["imbalance"][1] < .01 and abs(q["imbalance"][0] / dec.get(d, q["imbalance"][0]) - 1) < .02 else "FAIL")
    print("  rms of the start currents and of their divergent part (cm/s):", {c: np.round(v, 2).tolist() for c, v in q["rms start, divergent part (cm/s)"].items()})
    for n in (1, 3, 6):
        e = q[n]; gap = e["model"] - e["nothing changes"]; print(f"  day {n}: model {e['model']:.4f}, nothing changes {e['nothing changes']:.4f} | no divergent part adds {100 * (e['nothing changes, no divergent part'] - e['nothing changes']) / gap:.0f} % of the gap | start's depth-mean flow closes {100 * (e['model'] - e['model with the start' + chr(39) + 's depth-mean flow']) / gap:.0f} %, start's depth-varying flow {100 * (e['model'] - e['model with the start' + chr(39) + 's depth-varying flow']) / gap:.0f} %",
              f"| both without divergent part: model {e['both without divergent part: model']:.4f}, nothing changes {e['both without divergent part: nothing changes']:.4f}"); print("     squared error: model, its depth-mean part; nothing changes, its depth-mean part", np.round(e["squared error: model, its depth-mean part; nothing changes, its depth-mean part"], 4).tolist())
        print("     share of the gap / of the volume:", {k: f"{100 * v[0]:.0f}/{100 * v[1]:.0f}" for k, v in e["share of the gap / of the volume"].items()}, flush=True)
E = lambda d, n, k: out[d][n][k]; A = [(E(d, 1, "nothing changes, no divergent part") - E(d, 1, "nothing changes")) / (E(d, 1, "model") - E(d, 1, "nothing changes")) for d in out]
print("RULE H1 the start currents' misfit to the model's depths is the main cause on day 1:", "YES" if min(A) >= .5 else "REFUTED" if max(A) < .25 else "PARTLY", [f"{100 * x:.0f} %" for x in A])
a = [E(d, 1, "model with the start's depth-varying flow") - E(d, 1, "model with the start's depth-mean flow") for d in out]; print("RULE H2 the larger part on day 1:", "the depth-varying flow" if max(a) < 0 else "the depth-mean flow" if min(a) > 0 else "UNDECIDED")
json.dump(out, open(f"{P}/split.json", "w")); print("SPLIT_DONE")

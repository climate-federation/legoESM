"""H6: is the depth-mean flow torn off its start by the sea floor? Saved states of the first day, 2018-01-05 (README.txt)."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; ns = {}; exec(compile(open(f"{P}/split.py").read().split("mean = lambda x, w")[0], "split_head", "exec"), ns); std = ns["std"]; g = np.deg2rad
w = np.load(f"{P}/model_oldparams_s8/fields_2018-01-05.npz"); W = {c: w[f"w_{c}"].astype(float) for c in "uv"}; F = ns["Flow"](W["u"], W["v"]); Hu, Hv = F.Hu, F.Hv
lat, latf = np.linspace(-89.5, 89.5, 180), np.linspace(-90, 90, 181); cu, cv = np.cos(g(lat))[:, None], np.maximum(np.cos(g(latf)), 1e-12)[:, None]; dy, dxu, dxv = F.dy, F.dxu, F.dxv; om = 7.292e-5; f, ff = 2 * om * np.sin(g(lat))[:, None], 2 * om * np.sin(g(latf))[:, None]  # const-ok: offline probe, the value that ran
dm = lambda q: (np.divide((W["u"] * q["u"]).sum(-1), W["u"].sum(-1), out=np.zeros((180, 361)), where=W["u"].sum(-1) > 0)[:, :360], np.divide((W["v"] * q["v"]).sum(-1), W["v"].sum(-1), out=np.zeros((181, 360)), where=W["v"].sum(-1) > 0))
def spin(u, v):                                        # at the inner corners (row j between cells j-1 and j, west edge of column i)
    return ((v - np.roll(v, 1, 1)) / np.maximum(dxv, 1.))[1:-1] - (u[1:] * cu[1:] - u[:-1] * cu[:-1]) / dy / cv[1:-1]
ok = ((Hv > 0) & (np.roll(Hv, 1, 1) > 0))[1:-1] & (Hu[1:] > 0) & (Hu[:-1] > 0) & (abs(latf[1:-1])[:, None] > 10) & (abs(latf[1:-1])[:, None] < 65); A = np.broadcast_to(cv[1:-1], ok.shape)
wc = lambda a, b: float((A * a * b)[ok].sum()); corr = lambda a, b: wc(a, b) / np.sqrt(wc(a, a) * wc(b, b)); rms = lambda a: float(np.sqrt(wc(a, a) / A[ok].sum()))
start = {c: np.where(W[c] > 0, w[f"start_{c}"], 0.).astype(float) for c in "uv"}; free = dict(zip("uv", F.project(start["u"], start["v"]))); u0, v0 = dm(free); us, vs = dm(start)
divfu = (f * (np.roll(u0, -1, 1) - u0) * dy + ff[1:] * v0[1:] * dxv[1:] - ff[:-1] * v0[:-1] * dxv[:-1]) / (dxu * dy); X = -.25 * (divfu[1:] + divfu[:-1] + np.roll(divfu[1:], 1, 1) + np.roll(divfu[:-1], 1, 1)) * 86400                   # 1/s per day from crossing f / depth
Z = {}
for name, fn in (("no lateral friction", "no_lateral_friction_at_all"), ("as scored", "as_scored"), ("density and sea level only", "density_and_sea_level_only")):
    z = np.load(f"{P}/floor_etopo/{fn}_2018-01-05.npz"); Z[name] = {n: dm({c: z[f"{c}{n}"].astype(float) for c in "uv"}) for n in (1, 2, 4, 8, 16, 24, 32, 48)}
rate = lambda q, a, b: (spin(*q[b]) - spin(*q[a])) * 48 / (b - a); Tt, Dn = rate(Z["no lateral friction"], 4, 16), rate(Z["density and sea level only"], 4, 16); s0 = spin(u0, v0)
print(f"spin of the start's depth-mean flow {rms(s0):.2e} 1/s | change per day, hours 2-8: whole {rms(Tt):.2e}, density part {rms(Dn):.2e}, crossing part {rms(X):.2e}, their sum {rms(Dn + X):.2e} | correlation whole with sum {corr(Tt, Dn + X):.2f}, density with minus crossing {corr(Dn, -X):.2f}")
o = w; tgt = {c: np.where(W[c] > 0, w[f"oras1_{c}"], 0.).astype(float) for c in "uv"}; ut, vt = dm(tgt); vol = {"u": Hu * cu, "v": Hv * cv}; E = lambda a, b: {"u": vol["u"] * a ** 2 / std["u"] ** 2, "v": vol["v"] * b ** 2 / std["v"] ** 2}; tot = sum(x.sum() for x in vol.values())
print("depth-mean flow, squared (score's units, volume mean): start", round(sum(x.sum() for x in E(us, vs).values()) / tot, 4), "| ORAS5's own change in a day", round(sum(x.sum() for x in E(ut - us, vt - vs).values()) / tot, 4))
for n_, q in Z.items():
    if "density" in n_: continue
    r = [];
    for k, (a, b) in q.items(): p = sum((vol[c] * x * y).sum() / std[c] ** 2 for c, x, y in (("u", a, us), ("v", b, vs))) / sum(x.sum() for x in E(us, vs).values()); r.append((k / 2, round(p, 2), round(sum(x.sum() for x in E(a - p * us, b - p * vs).values()) / sum(x.sum() for x in E(us, vs).values()), 2)))
    print(f"{n_}: hour, share of the start flow left, other flow (energy, start = 1):", r)
Hc = np.zeros((180, 360)); h = w["w_T"].astype(float).sum(-1) / cu; Hc = h; steep = {"u": np.abs(h - np.roll(h, 1, 1)) / np.maximum(np.maximum(h, np.roll(h, 1, 1)), 1.), "v": np.concatenate([np.zeros((1, 360)), np.abs(h[1:] - h[:-1]) / np.maximum(np.maximum(h[1:], h[:-1]), 1.), np.zeros((1, 360))])}
box = lambda a, m: sum(np.roll(a * m, s, 1) for s in (-1, 0, 1)) / np.maximum(sum(np.roll(m * 1., s, 1) for s in (-1, 0, 1)), 1)
la = {"u": np.broadcast_to(abs(lat)[:, None], (180, 360)), "v": np.broadcast_to(abs(latf)[:, None], (181, 360))}; res = {}
for n_ in ("no lateral friction", "as scored"):
    a, b = Z[n_][48]; ch, en = E(a - us, b - vs), E(us, vs); own = E(ut - us, vt - vs); use = {c: (vol[c] > 0) & (la[c] > 10) & (la[c] < 65) for c in "uv"}; st = np.concatenate([box(steep[c], vol[c] > 0)[use[c]] for c in "uv"]); vv = np.concatenate([vol[c][use[c]] for c in "uv"]); od = np.argsort(st); cum = np.cumsum(vv[od]) / vv.sum(); q = np.empty(st.size, int); q[od] = np.minimum((cum * 4).astype(int), 3)
    C, N, G = (np.concatenate([x[c][use[c]] for c in "uv"]) for x in (ch, en, own)); res[n_] = [[float(C[q == i].sum() / N[q == i].sum()), float(G[q == i].sum() / N[q == i].sum()), float(N[q == i].sum() / N.sum()), float(C[q == i].sum() / C.sum()), float(np.average(st[q == i], weights=vv[q == i]))] for i in range(4)]
    print(f"{n_}: by steepness of the floor (quarters of the volume, flattest first): change of the depth-mean flow after a day / its energy", [round(x[0], 2) for x in res[n_]], "ORAS5's own", [round(x[1], 2) for x in res[n_]], "| share of the energy", [round(x[2], 2) for x in res[n_]], "of the change", [round(x[3], 2) for x in res[n_]], "| mean step between neighbours", [f"{100 * x[4]:.0f} %" for x in res[n_]])
a_, b_, c_ = corr(Tt, Dn + X), rms(Dn + X) / rms(X), res["no lateral friction"][3][0] / res["no lateral friction"][0][0]
print("RULE H6 the sea floor tears the depth-mean flow off its start:", "SUPPORTED" if a_ >= .8 and b_ >= .5 and c_ >= 3 else "REFUTED" if c_ < 1.5 else "OPEN", f"(a) {a_:.2f} (b) {b_:.2f} (c) {c_:.1f}")
json.dump(dict(rates=dict(whole=rms(Tt), density=rms(Dn), crossing=rms(X), sum=rms(Dn + X)), a=a_, b=b_, c=c_, steep=res), open(f"{P}/torque.json", "w"))
fig, ax = plt.subplots(1, 2, figsize=(14, 5), layout="constrained"); ax[0].bar(range(5), np.array([rms(s0), rms(X), rms(Dn), rms(Dn + X), rms(Tt)]) * 1e6, color=["#7F7F7F", "#0072B2", "#E69F00", "#CC79A7", "#D55E00"]); ax[0].set_xticks(range(5), ["spin of the\nstart flow", "change a day:\ncrossing the\ndepth contours", "change a day:\npush of the\ndensity", "sum of\nthe two", "model without\nfriction"]); ax[0].set_ylabel("1e-6 per second (rms, 10-65 deg)"); ax[0].set_title("What turns the depth-mean flow, 2018-01-05"); ax[0].grid(alpha=.3, axis="y")
for i, (n_, c) in enumerate((("no lateral friction", "#D55E00"), ("as scored", "#009E73"))): ax[1].bar(np.arange(4) + .3 * (i - .5), [x[0] for x in res[n_]], .28, color=c, label=f"model, {n_}")
ax[1].plot(range(4), [x[1] for x in res["as scored"]], "k_", ms=40, mew=2, label="ORAS5 itself"); ax[1].set_xticks(range(4), [f"{s}\n(step {100 * x[4]:.0f} %)" for s, x in zip(("flattest quarter", "second", "third", "steepest quarter"), res["as scored"])]); ax[1].set_ylabel("squared change after a day / energy of the start flow"); ax[1].set_title("Depth-mean flow, by steepness of the sea floor"); ax[1].legend(frameon=False); ax[1].grid(alpha=.3, axis="y"); fig.savefig(f"{P}/torque.png", dpi=110); print("TORQUE_DONE")

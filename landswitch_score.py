"""score.py: counts and errors of all finished arms -> tables on the screen and out/score.json."""
import glob, json, os, sys  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); R = {"cells": {}, "towers": {}}  # noqa: E702
ORDER = ["old_A", "old_O", "old_Oc", "old_N", "old_Nc", "old_P", "A", "B", "Bc", "Bw", "S", "C", "Cc", "Ks", "K", "Kc", "Pc"]


def flips(d, x):
    """Half-hourly changes that turn round: two changes in a row of opposite sign, both larger than x."""
    return int(((d[1:] * d[:-1] < 0) & (np.minimum(np.abs(d[1:]), np.abs(d[:-1])) > x)).sum())


for w in ("jan", "jul"):
    print(f"\n== {w}: 1000 land cells, 10 days"); print(f"{'arm':6s} parts  top>10K top>5K skin>5K rejected fallback held | flips of the top layer > 0.1 0.2 0.3 0.5 1 2 3 4 K | flips of the skin > 1 2 4 K | H LE Rn G W/m2 T2m snow | water rest")  # noqa: E702
    for a in ORDER:
        fs = sorted(glob.glob(f"{D}/out/cells/{a}.{w}.p*.npz"))
        if not fs: continue  # noqa: E701
        z = [np.load(f) for f in fs]; g = lambda k: np.concatenate([x[k] for x in z], 1)  # noqa: E731,E702
        d, sk = g("top").astype(float) - g("top0"), g("skin").astype(float); ds = np.diff(sk, axis=0)  # noqa: E702
        r = dict(cells=d.shape[1], parts=len(fs), top10=int((abs(d) > 10).sum()), top5=int((abs(d) > 5).sum()), skin5=int((abs(ds) > 5).sum()), rejected=int(g("rejected").sum()), fallback=int(g("fallback").sum()), held=int(g("held").sum()),
                 **{f"flip{x}": flips(d, x) for x in (.1, .2, .3, .5, 1, 2, 3, 4)}, **{f"sflip{x}": flips(ds, x) for x in (1, 2, 4)}, H=float(g("h").mean()), LE=float(g("le").mean()), Rn=float(g("rn").mean()), T2m=float(np.nanmean(g("T_2m"))), swe=float(g("swe").mean()), water=float(max(x["water_rest"] for x in z)))
        if "open_column" in z[0].files: r |= dict(open_column=float(abs(g("open_column")).max()), open_surface=float(abs(g("open_surface")).max()))  # noqa: E701
        lat = np.degrees(np.concatenate([x["lat"] for x in z])); sn = g("swe").mean(0) > 5; nh = (lat > 45) & sn; r |= dict(snowy=int(sn.sum()), north=int(nh.sum()), **{f"north_{k}": float(g(v).mean(0)[nh].mean()) if nh.any() else None for k, v in (("skin", "skin"), ("top", "top"), ("H", "h"), ("LE", "le"), ("swe", "swe"))})  # noqa: E702
        if "T_end" in z[0].files:  # soil at 0.2 m under the snow of the north: at the start and after 40 days
            wz = np.array([np.interp(.2, z[0]["z"], e) for e in np.eye(z[0]["z"].size)]); c = np.concatenate([x["T0"] for x in z]) @ wz, np.concatenate([x["T_end"] for x in z]) @ wz; r |= dict(north_T20_start=float(c[0][nh].mean()) if nh.any() else None, north_T20=float(c[1][nh].mean()) if nh.any() else None)  # noqa: E702
        R["cells"][f"{a}.{w}"] = r
        print(f"{a:6s} {r['parts']:3d} {r['cells']:5d} {r['top10']:5d} {r['top5']:6d} {r['skin5']:6d} {r['rejected']:6d} {r['fallback']:7d} {r['held']:4d} | " + " ".join(f"{r[f'flip{x}']:6d}" for x in (.1, .2, .3, .5, 1, 2, 3, 4)) + " | " + " ".join(f"{r[f'sflip{x}']:6d}" for x in (1, 2, 4))
              + f" | {r['H']:.2f} {r['LE']:.2f} {r['Rn']:.2f} {r['Rn'] - r['H'] - r['LE']:.2f} {r['T2m']:.2f} {r['swe']:.2f} | {r['water']:.0e} " + (f"heat {r['open_column']:.0e} J/m2 a step, surface {r['open_surface']:.0e} W/m2" if "open_column" in r else "") + (f" | snow north of 45 N ({r['north']} cells): skin {r['north_skin']:.2f} top soil {r['north_top']:.2f} H {r['north_H']:.1f} LE {r['north_LE']:.1f} snow {r['north_swe']:.1f} soil at 0.2 m {r.get('north_T20_start', np.nan):.2f} -> {r.get('north_T20', np.nan):.2f}" if r["north"] else ""))

FOREST = ["FI-Hyy", "DE-Tha", "DE-Hai", "BE-Vie", "CH-Dav", "RU-Fyo", "DK-Sor", "CZ-BK1", "NL-Loo", "BE-Bra"]
day = lambda x, need=48: np.where(np.isfinite(x.reshape(365, 48)).sum(1) >= need, np.nanmean(x.reshape(365, 48), 1), np.nan)  # noqa: E731
OBS = {"G": "G_F_MDS", "T5": "TS_F_MDS_1", "H": "H_F_MDS", "LE": "LE_F_MDS", "Rn": "NETRAD"}
for a in ORDER:
    fs = [np.load(f) for f in sorted(glob.glob(f"{D}/out/towers/{a}.p*.npz"))]
    if not fs: continue  # noqa: E701
    m = {k: fs[0][k] if k in ("z", "dz", "q_geo") else np.concatenate([f[k] for f in fs], 0 if k == "sites" else 1) for k in fs[0].files}; sites = [str(s) for s in m["sites"]]; zc = m["z"]; dz = m["dz"]; T = m["T"].astype(float); heat = m["heat"]  # noqa: E702
    w = np.array([np.interp(.05, zc, e) for e in np.eye(zc.size)]); k9 = int(np.argmin(abs(np.cumsum(dz) - .09))) + 1; below = heat[:, :, k9:].sum(2)  # noqa: E702
    sim = {"G": m["rn"] - m["h"] - m["le"], "G9": np.concatenate([np.full((1, len(sites)), np.nan), np.diff(below, axis=0) / 1800.]) - float(m["q_geo"]), "T5": T @ w - 273.15, "H": m["h"], "LE": m["le"], "Rn": m["rn"]}
    d, sk = m["top"].astype(float) - m["top0"], m["skin"].astype(float); R["towers"][a] = {}  # noqa: E702
    for j, s in enumerate(sites):
        z = np.load(f"{D}/towers_in/{s}.npz"); ok = z["TIMESTAMP_START"] // 10**8 == 2005; q = {}  # noqa: E702
        for v, x in sim.items():
            c = OBS["G" if v == "G9" else v]
            if c not in z.files: continue  # noqa: E701
            e = day(x[:, j].astype(float), 47) - day(z[c][ok].astype(float), 40); n = int(np.isfinite(e).sum())  # noqa: E702
            if n >= 100: q[v] = dict(rmse=float(np.sqrt(np.nanmean(e**2))), mae=float(np.nanmean(abs(e))), bias=float(np.nanmean(e)), days=n)  # noqa: E701
        q |= dict(top5=int((abs(d[:, j]) > 5).sum()), flip4=flips(d[:, j], 4), flip2=flips(d[:, j], 2), sflip4=flips(np.diff(sk[:, j]), 4), fallback=int(m["fallback"][:, j].sum()), rejected=int(m["rejected"][:, j].sum()), held=int(m["held"][:, j].sum()), snow=float(m["swe"][:, j].max()), snowdays=int((day(m["swe"][:, j].astype(float)) > 5).sum()))
        R["towers"][a][s] = q
if R["towers"]:
    print("\n== towers 2005, daily means"); arms = list(R["towers"]); sites = [s for s in R["towers"][arms[0]] if all(s in R["towers"][a] for a in arms)]  # noqa: E702
    for v in ("G", "G9", "T5", "H", "LE", "Rn"):
        for k in ("rmse", "mae", "bias"):
            print(f"\n{v} {k}: " + " ".join(f"{s:>7s}" for s in sites) + "  | forests median, mean | open mean")
            for a in arms:
                x = {s: R["towers"][a][s].get(v, {}).get(k, np.nan) for s in sites}; f = [x[s] for s in sites if s in FOREST]; o = [x[s] for s in sites if s not in FOREST]  # noqa: E702
                print(f"{a:8s}" + " ".join(f"{x[s]:7.2f}" for s in sites) + f"  | {np.nanmedian(f):6.2f} {np.nanmean(f):6.2f} | {np.nanmean(o):6.2f}")
    for k in ("top5", "flip4", "flip2", "sflip4", "fallback", "rejected", "held", "snow", "snowdays"):
        print(f"\n{k}: " + " ".join(f"{s:>7s}" for s in sites) + "  | sum")
        for a in arms: x = [R["towers"][a][s][k] for s in sites]; print(f"{a:8s}" + " ".join(f"{y:7.0f}" for y in x) + f"  | {sum(x):.0f}")  # noqa: E701,E702
json.dump(R, open(f"{D}/out/score.json", "w"), indent=1)

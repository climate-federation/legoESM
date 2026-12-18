"""Audit 'nothing beats Dyer' on the unstable side (v7 cache, round2 metric). Prints numbers only."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round2 as r2

B = "/work/bb1596/b309178/diffESM/most_revisit"
assert ("MOST_NPZ" in os.environ) == ("MOST_BENCH" in os.environ), "set both MOST_NPZ and MOST_BENCH or neither"
NPZ = os.environ.get("MOST_NPZ", f"{B}/coscientist/oddoffset/samples_v7.npz")
BENCH = os.environ.get("MOST_BENCH", f"{B}/out/standard_benchmark_v7.json")
print("INPUT", NPZ, BENCH, flush=True)
data = r2.load(NPZ)
bench = json.load(open(BENCH))
MIN = 30
EXP = {"m": -0.25, "h": -0.5}
dyer = lambda k, x: (1 + 16 * x) ** EXP[k]
rng = np.random.default_rng(0)
ci = lambda v: np.percentile([np.median(rng.choice(v, len(v))) for _ in range(r2.N_BOOT)], [2.5, 97.5]).round(4).tolist()
BINS = [(0, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, np.inf)]


def unstable(k, s, par):
    z, ph = data[s][k][par]
    sel = z < 0
    return -z[sel], ph[sel]


def sites(k):
    return [s for s in data if (data[s][k][0][0] < 0).sum() >= MIN]  # benchmark cohort: even-day count only


def fit_curve(k, phi_of=None, edges=np.logspace(-7, 2, 91), par=1):
    """Odd-day weighted mean of log phi per log(-zeta) bin, site weight 1/n_site (= round2's 1/sqrt(n) on residuals)."""
    num, den = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for s in [s for s in data if (data[s][k][par][0] < 0).sum() >= MIN]:
        x, ph = unstable(k, s, par)
        if phi_of is not None:
            ph = phi_of(s, x, ph)
        ok = ph > 0
        x, ph = x[ok], ph[ok]
        i = np.digitize(x, edges) - 1
        good = (i >= 0) & (i < len(den))
        np.add.at(num, i[good], np.log(ph[good]) / ok.sum())
        np.add.at(den, i[good], 1.0 / ok.sum())
    c = np.sqrt(edges[:-1] * edges[1:])
    keep = den > 0
    lc, lv = np.log(c[keep]), num[keep] / den[keep]
    return lambda x: np.exp(np.interp(np.log(np.maximum(x, 1e-12)), lc, lv))


def per_site(k, model, phi_of=None, weight_bins=False):
    """Even-day per-site log-RMSE of model minus Dyer; returns dict site->delta."""
    out = {}
    for s in sites(k):
        x, ph = unstable(k, s, 0)
        if phi_of is not None:
            ph = phi_of(s, x, ph)
        if not weight_bins:
            out[s] = r2.log_rmse(ph, model(x)) - r2.log_rmse(ph, dyer(k, x))
        else:
            def eb(pred):
                ms = []
                for lo, hi in BINS:
                    b = (x >= lo) & (x < hi)
                    o, p = ph[b], pred[b]
                    same = o * p > 0
                    if same.sum() >= 5:
                        ms.append(np.mean(np.log(o[same] / p[same]) ** 2))
                return np.sqrt(np.mean(ms))
            out[s] = eb(model(x)) - eb(dyer(k, x))
    return out


def summary(d):
    v = np.array(list(d.values()))
    return {"median": round(float(np.median(v)), 4), "mean": round(float(np.mean(v)), 4), "ci95": ci(v), "sites_better": int((v < -1e-9).sum()), "n": len(v)}


# Dyer reproduction: our dyer score vs benchmark json
def main():
    for k in "mh":
        present = {s for s, v in bench["sites"].items() if "dyer1974" in v.get("offset_corrected", {}).get(f"{k}_unstable", {})}
        assert present == set(sites(k)), f"{k}: cache cohort {sorted(set(sites(k)))} != benchmark panel cohort {sorted(present)}"
        saved = {s: bench["sites"][s]["offset_corrected"][f"{k}_unstable"]["dyer1974"]["gradient"].get("log_rmse") for s in present}
        assert all(x is not None and np.isfinite(x) for x in saved.values()), f"{k}: nonfinite saved Dyer score"
        exp = present
        diffs = np.array([r2.log_rmse(unstable(k, s, 0)[1], dyer(k, unstable(k, s, 0)[0])) - saved[s] for s in sorted(exp)])
        assert np.isfinite(diffs).all(), f"{k}: nonfinite Dyer reproduction"
        worst = float(np.max(np.abs(diffs)))
        assert np.isfinite(worst) and worst < 1e-9, f"dyer reproduction failed for {k}: {worst}"
        print(f"CHECK {k} dyer reproduce worst abs diff {worst:.1e}; zeta range", 
              min(unstable(k, s, 0)[0].max() for s in sites(k)), max(unstable(k, s, 0)[0].max() for s in sites(k)),
              "frac -zeta>5", round(float(np.mean(np.concatenate([unstable(k, s, 0)[0] for s in sites(k)]) > 5)), 4))

    U5 = lambda x: (1 + 13.764489399216778 * x) ** -0.4370676819926659
    print("== 1 CEILING (global binned curve, odd fit, even score)")
    for k in "mh":
        ceil = fit_curve(k)
        print(k, "ceiling vs dyer", summary(per_site(k, ceil)))
        # in-sample (fit and score on the same even days) = absolute ceiling of any global zeta function
        print(k, "in-sample ceiling (fit on scored even days) vs dyer", summary(per_site(k, fit_curve(k, par=0))))
    print("h U5 vs dyer", summary(per_site("h", U5)))

    print("== 1b PER-SITE ceiling (each site its own binned curve, odd fit)")
    for k in "mh":
        d = {}
        for s in sites(k):
            x, ph = unstable(k, s, 1)
            ok = ph > 0
            edges = np.logspace(-3, 1.3, 16)
            i = np.digitize(x[ok], edges) - 1
            lv = np.array([np.mean(np.log(ph[ok][i == j])) if (i == j).sum() >= 5 else np.nan for j in range(len(edges) - 1)])
            c = np.log(np.sqrt(edges[:-1] * edges[1:]))
            if not np.isfinite(lv).any():
                continue  # site has too few odd-day rows to fit its own curve
            f = lambda xx, c=c[np.isfinite(lv)], v=lv[np.isfinite(lv)]: np.exp(np.interp(np.log(np.maximum(xx, 1e-12)), c, v))
            xe, pe = unstable(k, s, 0)
            d[s] = r2.log_rmse(pe, f(xe)) - r2.log_rmse(pe, dyer(k, xe))
        print(k, "per-site curve vs dyer", summary(d))

    print("== 2 INSTRUMENT (plant -1/3 law: phi_syn = phi_obs*(1+16x)^(1/2-1/3) for h, ^(1/4-1/6) for m)")
    for k, a in (("h", 0.5 - 1 / 3), ("m", 0.25 - 1 / 6)):
        plant = lambda s, x, ph, a=a: ph * (1 + 16 * x) ** a
        truth = lambda x, k=k, a=a: dyer(k, x) * (1 + 16 * x) ** a
        exp = {s: r2.log_rmse(unstable(k, s, 0)[1], dyer(k, unstable(k, s, 0)[0])) - r2.log_rmse(plant(s, *unstable(k, s, 0)), dyer(k, unstable(k, s, 0)[0])) for s in sites(k)}
        print(k, "expected gain of planted law (= -(syn dyer - orig dyer))", summary(exp))
        print(k, "pipeline: planted law vs dyer", summary(per_site(k, truth, plant)))
        print(k, "pipeline: ceiling on planted data vs dyer", summary(per_site(k, fit_curve(k, plant), plant)))
        spec = {"stable": "1 + 5*z", "unstable": f"c*(1 + g*x)**({EXP[k]}*q)", "params": {"c": [1.0, 0.5, 3.0], "g": [16.0, 1.0, 200.0], "q": [1.0, 0.2, 3.0]}}
        syn = {s: {kk: dict(vv) for kk, vv in data[s].items()} for s in data}
        for s in data:
            for par in (0, 1):
                z, ph = data[s][k][par]
                syn[s][k][par] = (z, np.where(z < 0, ph * (1 + 16 * np.maximum(-z, 0)) ** a, ph))
        p, diag = r2.fit(spec, k, syn, MIN, restrict="unstable")
        sc = r2.score(spec, p, k, syn, MIN)[f"{k}_unstable"]
        dd = {s: sc[s] - r2.log_rmse(plant(s, *unstable(k, s, 0)), dyer(k, unstable(k, s, 0)[0])) for s in sites(k) if s in sc}
        print(k, "RECOVERY fitted/expected median gain", round(float(np.median(list(dd.values())) / np.median(list(exp.values()))), 3))
        print(k, "pipeline: fitted c,g,q on planted", dict(zip("cgq", np.round(p, 3))), diag.get("at_bound"), summary(dd))

    print("== 3 DILUTION")
    for k in "mh":
        allx = np.concatenate([unstable(k, s, 0)[0][unstable(k, s, 0)[1] > 0] for s in sites(k)])
        print(k, "sample fraction per -zeta bin", [round(float(np.mean((allx >= lo) & (allx < hi))), 3) for lo, hi in BINS])
        ceil = fit_curve(k)
        models = [("ceiling", ceil)] + ([("U5", U5)] if k == "h" else [])
        for name, mdl in models:
            row = []
            for lo, hi in BINS:
                d = {}
                for s in sites(k):
                    x, ph = unstable(k, s, 0)
                    b = (x >= lo) & (x < hi)
                    if b.sum() >= MIN:
                        d[s] = r2.log_rmse(ph[b], mdl(x[b])) - r2.log_rmse(ph[b], dyer(k, x[b]))
                row.append((f"{lo}-{hi}",) + tuple(summary(d).values()) if d else (f"{lo}-{hi}", None))
            print(k, name, "per-bin median gain vs dyer:", row)
            print(k, name, "equal-bin-weight gain vs dyer", summary(per_site(k, mdl, weight_bins=True)))
        # per-site Dyer bias: median log(obs/dyer) per site
        print(k, "per-site median log(obs/dyer) (even, -zeta>0.1):",
              {s: round(float(np.median(np.log(ph[(ph > 0) & (x > 0.1)] / dyer(k, x[(ph > 0) & (x > 0.1)])))), 3)
               for s in sites(k) for x, ph in [unstable(k, s, 0)]})

    print("== 4 FITTING (round 3 refit with wide bounds)")
    wide = [("U5w", "(1 + g*x)**(-p)", {"g": [16.0, 0.1, 1e4], "p": [0.45, 0.01, 2.0]}),
            ("U3vw", "c*(1 + g*x)**(-1.0/3.0)", {"c": [1.0, 0.1, 10.0], "g": [16.0, 0.1, 1e7]}),("U2w", "c*(1 + g*x)**-0.5", {"c": [1.2, 0.1, 10.0], "g": [16.0, 0.1, 1000.0]}),
            ("U3w", "c*(1 + g*x)**(-1.0/3.0)", {"c": [1.0, 0.1, 10.0], "g": [16.0, 0.1, 1000.0]}),
            ("U4w", "c*(1 + g*x)**(-p)", {"c": [1.0, 0.1, 10.0], "g": [16.0, 0.1, 1000.0], "p": [0.45, 0.01, 2.0]})]
    for name, un, par in wide:
        spec = {"stable": "1 + 5*z", "unstable": un, "params": par}
        p, diag = r2.fit(spec, "h", data, MIN, restrict="unstable")
        rk = r2.rank(r2.score(spec, p, "h", data, MIN), bench)["h_unstable"]
        print(name, dict(zip(par, np.round(p, 4))), diag.get("at_bound"), round(rk["med_vs_dyer"], 4), [round(v, 4) for v in rk["ci95_vs_dyer"]])

    print("== 5 STANDARD SCHEMES vs dyer, unstable panels, v7")
    for panel in ("m_unstable", "h_unstable"):
        for name in bench["standard"]:
            d = {}
            for s, v in bench["sites"].items():
                sc = v["offset_corrected"].get(panel, {})
                a, b = sc.get(name, {}).get("gradient", {}).get("log_rmse", np.nan), sc.get("dyer1974", {}).get("gradient", {}).get("log_rmse", np.nan)
                if np.isfinite(a) and np.isfinite(b):
                    d[s] = a - b
            print(panel, name, summary(d) if d else None)


if __name__ == "__main__":
    main()

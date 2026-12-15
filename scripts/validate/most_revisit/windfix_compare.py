"""Uncorrected (v7) vs wind-offset-corrected (windfix) scores, per panel. Prints numbers only."""
import json, os
import numpy as np

B = "/work/bb1596/b309178/diffESM/most_revisit"
W = f"{B}/coscientist/round5/windfix"
ARMS = {"v7": (f"{B}/coscientist/oddoffset/samples_v7.npz", f"{B}/out/standard_benchmark_v7.json",
               f"{B}/coscientist/round4/res_cand_r4.json", f"{B}/coscientist/round5/groups_v1.json"),
        "windfix": (f"{W}/samples_windfix.npz", f"{W}/standard_benchmark_windfix.json", f"{W}/res_cand_r4.json", f"{W}/groups/groups_v1.json")}
A = f"{B}/coscientist/round6_audit"
if os.environ.get("MOST_AUDIT"):  # round 6: add the all-site audit arm
    ARMS["audit"] = (f"{A}/samples_audit.npz", f"{A}/standard_benchmark_audit.json", f"{A}/res_cand_r4.json", f"{A}/groups/groups_v1.json")
PANELS = ("m_unstable", "m_stable", "h_unstable", "h_stable")
SITES = tuple(x for x in os.environ.get("MOST_SITES", "icos_fr_tou,ascos").split(",") if x)  # empty string = no sites


def phi(name, kind, zeta, J3):
    x, z = -np.minimum(zeta, 0), np.maximum(zeta, 0)
    pr = J3["pr0"] if (kind == "h" and name == "J3") else 1.0
    un = pr * (1 + 16 * x) ** (-0.25 if kind == "m" else -0.5)
    st = (1 + 5 * z) if name == "dyer" else pr + J3["a_inf"] * z + (J3["a0"] - J3["a_inf"]) * z / (1 + z / J3["zc"])
    return np.where(zeta < 0, un, st)


def lrmse(o, p):
    return float(np.sqrt(np.mean(np.log(o / p) ** 2)))


def med_rank(bench, panel):
    """Median rank in the pool of 12 standard schemes + J3_global, complete-case sites (n reported), 1 = best."""
    names = bench["standard"] + ["J3_global"]
    ranks = {n: [] for n in names}
    for s, v in bench["sites"].items():
        sc = v.get("offset_corrected", {}).get(panel, {})
        vals = {n: sc.get(n, {}).get("gradient", {}).get("log_rmse", np.nan) for n in names}
        if not all(np.isfinite(x) for x in vals.values()):
            continue
        for n in names:
            ranks[n].append(1 + sum(vals[o] < vals[n] for o in names if o != n))
    out = {n: float(np.median(r)) for n, r in ranks.items() if r}
    out["n_sites"] = len(next(iter(ranks.values())))
    return out


def main():
    J3V5 = json.load(open(f"{B}/out/standard_benchmark_v5.json"))["global_fit"]["J3"]
    out = {}
    for arm, (npz, bpath, r4, g5) in ARMS.items():
        d, bench = np.load(npz), json.load(open(bpath))
        J3 = bench["global_fit"]["J3"]
        o = {"J3_params": {k: J3[k] for k in ("a0", "a_inf", "zc", "pr0")}, "sites": {}, "rank": {}, "round4_best": {}, "round5": {}}
        for s in SITES:  # momentum, even days, all rows and |zeta| >= 0.1
            for side, sel in (("unstable", lambda z: z < 0), ("stable", lambda z: z > 0)):
                k = f"{s}|m|0|"
                if k + "zeta" not in d.files:
                    continue
                z, p = d[k + "zeta"], d[k + "phi"]
                for lab, extra in (("all", np.ones_like(z, bool)), ("abs_zeta_ge_0.1", np.abs(z) >= 0.1)):
                    m = sel(z) & extra & (p > 0)
                    if m.sum() >= 30:
                        o["sites"][f"{s}|m_{side}|{lab}"] = {"n": int(m.sum()), "dyer": round(lrmse(p[m], phi("dyer", "m", z[m], J3)), 4),
                                                           "J3": round(lrmse(p[m], phi("J3", "m", z[m], J3)), 4),
                                                           "J3v5": round(lrmse(p[m], phi("J3", "m", z[m], J3V5)), 4)}
                    else:
                        o["sites"][f"{s}|m_{side}|{lab}"] = {"n": int(m.sum()), "below_min": True}
            z, p = d[f"{s}|m|0|zeta"], d[f"{s}|m|0|phi"]
            nz = np.abs(z) < 0.05
            o["sites"][f"{s}|neutral_phi_m_median_CONSISTENCY_CHECK_NOT_EVIDENCE"] = {
                "median_positive": round(float(np.median(p[nz & (p > 0)])), 3) if (nz & (p > 0)).any() else None,
                "n_positive": int((nz & (p > 0)).sum()), "n_nonpositive": int((nz & (p <= 0)).sum())}
        for panel in PANELS:
            o["rank"][panel] = {n: r for n, r in med_rank(bench, panel).items() if n in ("dyer1974", "J3_global", "businger1971", "hogstrom1988", "n_sites")}
        res = json.load(open(r4))
        for panel in PANELS:  # round-4 pool: screen-passing candidates of this kind fitted for this side; best = lowest median rank
            kind, side = panel.split("_")
            best = None
            for n, v in res.items():
                r = v.get("rank", {}).get(panel)
                if r and v["kind"] == kind and v["spec"].get("restrict") == side and v.get("screen", {}).get("pass"):
                    if best is None or (r["median_rank"], r["med_vs_dyer"]) < (best[1]["median_rank"], best[1]["med_vs_dyer"]):
                        best = (n, r)
            if best:
                r = best[1]
                win = r["ci95_vs_dyer"][1] < 0 and (side == "unstable" or r["ci95_vs_J3g"][1] < 0)  # round-4 V6
                o["round4_best"][panel] = {"name": best[0], "median_rank": r["median_rank"], "med_vs_dyer": round(r["med_vs_dyer"], 4),
                                           "ci95_vs_dyer": [round(x, 4) for x in r["ci95_vs_dyer"]], "med_vs_J3g": round(r["med_vs_J3g"], 4),
                                           "ci95_vs_J3g": [round(x, 4) for x in r["ci95_vs_J3g"]], "winner": bool(win)}
        g = json.load(open(g5))
        for panel in PANELS:
            for n, v in g.get(panel, {}).items():
                if isinstance(v, dict) and "PASS_rule_B4" in v:
                    o["round5"][f"{panel}|{n}"] = (v.get("effect_1sd_median"), v["PASS_rule_B4"])
        out[arm] = o
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "round5"} for k, v in out.items()}, indent=1))
    for arm in [a for a in ARMS if a != "v7"]:
        changed = {k: (out["v7"]["round5"].get(k), out[arm]["round5"].get(k)) for k in out["v7"]["round5"]
                   if out["v7"]["round5"].get(k) != out[arm]["round5"].get(k)}
        print(f"ROUND5 changes (effect, PASS) v7 -> {arm}:", json.dumps(changed))
    # vote C2: per corrected site, the same rows in every arm (phi > 0 in all arms; zeta comes from fluxes, so it must agree)
    npz = {arm: np.load(v[0]) for arm, v in ARMS.items()}
    common = {}
    for s in SITES:
        k = f"{s}|m|0|"
        if any(k + "zeta" not in d.files for d in npz.values()):
            continue
        # rows joined on (pair id, sample time), not position: a correction may move a reading across the wind limit
        key = {arm: d[k + "pair"].astype(np.int64) * 10**10 + d[k + "time"].astype(np.int64) for arm, d in npz.items()}
        assert all(len(np.unique(v)) == len(v) for v in key.values()), s
        shared = key["v7"]
        for v in key.values():
            shared = np.intersect1d(shared, v)
        rows = {arm: np.searchsorted(np.sort(key[arm]), shared) for arm in npz}
        order = {arm: np.argsort(key[arm]) for arm in npz}
        take = {arm: order[arm][rows[arm]] for arm in npz}
        z = npz["v7"][k + "zeta"][take["v7"]]
        for arm, d in npz.items():
            assert np.allclose(d[k + "zeta"][take[arm]], z, equal_nan=True), (s, arm)
        ph = {arm: d[k + "phi"][take[arm]] for arm, d in npz.items()}
        keep = np.all([p_ > 0 for p_ in ph.values()], axis=0)
        for side, sel in (("unstable", z < 0), ("stable", z > 0)):
            for lab, extra in (("all", np.ones_like(z, bool)), ("abs_zeta_ge_0.1", np.abs(z) >= 0.1)):
                m = keep & sel & extra
                name = f"{s}|m_{side}|common_rows|{lab}"
                if m.sum() < 30:
                    common[name] = {"n": int(m.sum()), "below_min": True}
                    continue
                common[name] = {"n": int(m.sum()), "n_rows_per_arm": {a: int(len(key[a])) for a in npz}, **{
                    f"{arm}_{n}": round(lrmse(ph[arm][m], phi(n, "m", z[m], out[arm]["J3_params"])), 4) for arm in ARMS for n in ("dyer", "J3")},
                    **{f"{arm}_J3v5": round(lrmse(ph[arm][m], phi("J3", "m", z[m], J3V5)), 4) for arm in ARMS}}
    print("COMMON ROWS", json.dumps(common, indent=1))
    for arm in out:
        out[arm]["common_rows"] = common
    json.dump(out, open(f"{A}/compare.json" if "audit" in ARMS else f"{W}/compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()

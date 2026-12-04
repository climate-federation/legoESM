"""Leave-one-site-out J3 refit (candidate_formulations.fit, odd days) on the uncorrected and wind-corrected tables.
Prints per-site estimates, jackknife SE, range and the sites with the largest shifts. No verdicts."""
import glob, json, os, sys
import numpy as np

MR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MR)
import candidate_formulations as cf  # noqa: E402
import flux_gradient_sites as fs  # noqa: E402
import standard_formulations as sf  # noqa: E402

B = "/work/bb1596/b309178/diffESM/most_revisit"
TABLES = {"uncorrected": f"{B}/data/flux_profile", "windfix": f"{B}/data/flux_profile_windfix"}
NAMES = ("a0", "a_inf", "zc", "pr0")
MIN_USTAR, MIN_COUNT, MAX_ZG = 0.10, 30, 50.0  # benchmark v7 args


def odd_samples(tables):
    out = {}
    for p in sorted(glob.glob(f"{tables}/*.nc")):
        name = os.path.basename(p)[:-3]
        if name in fs.EXCLUDED:
            continue
        out[name] = cf.samples_for_fit(sf.site_pairs(fs.open_site(p), MIN_USTAR, True, MAX_ZG, day_parity=1)[0])
    return out


def params(p):
    if p is None:
        return None
    at = p["diagnostics"]["momentum"]["at_bound"] + p["diagnostics"]["heat"]["at_bound"]
    return {**{k: p[k] for k in NAMES}, "at_bound": bool(any(at))}


def main():
    np.seterr(all="ignore")
    res = {}
    for arm, t in TABLES.items():
        odd = odd_samples(t)
        full = params(cf.fit("J3", list(odd.values()), MIN_COUNT))
        loso = {s: params(cf.fit("J3", [v for k, v in odd.items() if k != s], MIN_COUNT)) for s in odd}
        ok = {s: v for s, v in loso.items() if v is not None and not v["at_bound"]}  # vote L2
        n = len(ok)
        summ = {}
        for k in NAMES:
            x = np.array([v[k] for v in ok.values()])
            jk = float(np.sqrt((n - 1) / n * np.sum((x - x.mean()) ** 2)))
            shifts = sorted(((s, v[k] - full[k]) for s, v in ok.items()), key=lambda q: -abs(q[1]))[:3]
            summ[k] = {"all_sites": full[k], "jackknife_se": jk, "min": float(x.min()), "max": float(x.max()),
                       "top3_shift": [[s, round(d, 4)] for s, d in shifts]}
        res[arm] = {"full": full, "loso": loso, "excluded_failed_or_bound": sorted(set(loso) - set(ok)), "summary": summ}
        print("ARM", arm, json.dumps(summ), "excluded", res[arm]["excluded_failed_or_bound"], flush=True)
    json.dump(res, open(f"{B}/coscientist/round5/windfix/loso_j3.json", "w"), indent=1)
    print("WROTE loso_j3.json")


if __name__ == "__main__":
    main()

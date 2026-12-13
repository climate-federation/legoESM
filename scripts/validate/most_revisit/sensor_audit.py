"""Round 6: sensor audit of every benchmark site without MOST (votes N, A1-A7). Extends round5/windfix.

Wind: round-5 method per site (windfix.estimate) on the levels of the scored adjacent pairs (A1), lowest such level as
reference (A3), corrected where the 95% day-block CI excludes 0 (A2); gain-like errors reported only (A5); sites with
fewer than two levels or too few neutral rows reported unauditable and left as they are (A6).
Temperature: the pipeline already subtracts each pair's odd-day neutral median difference; reported here with a
day-block bootstrap CI, no further correction (A4).
Writes data/flux_profile_audit (corrected copies, others symlinked) and offsets_audit.json.
"""
import json, os, shutil, sys
import numpy as np
import xarray as xr

B = "/work/bb1596/b309178/diffESM/most_revisit"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import windfix as wf  # noqa: E402
import standard_formulations as sf  # noqa: E402  (path added by windfix)

fs = wf.fs
SRC, DST, OUT = wf.SRC, f"{B}/data/flux_profile_audit", f"{B}/coscientist/round6_audit"
EXTRA_SRC = f"{B}/data/flux_profile_f"  # CASES-99, AHATS: audited and reported, not rescored (v7 cohort kept)
SITES = sorted(json.load(open(f"{B}/out/standard_benchmark_v7.json"))["sites"])
EXTRA = ("cases99", "ahats2008")
MIN_USTAR, MAX_ZG = 0.10, 50.0  # the benchmark's cache settings (round5/windfix/run.sbatch)


def scored_pairs(src, site):
    ds = fs.open_site(f"{src}/{site}.nc")
    out, flux = sf.site_pairs(ds, MIN_USTAR, offset_correct=False, max_zg=MAX_ZG)
    return ds, out, flux


def even(ds):
    return np.floor(ds.time.values.astype(float) / sf.SECONDS_PER_DAY) % 2 == 0


def temperature_offsets(ds, out, flux):
    """Per scored heat pair: the pipeline's odd-day neutral offset (fs.neutral_offset) and a day-block bootstrap CI."""
    day = np.floor(ds.time.values.astype(float) / sf.SECONDS_PER_DAY)
    odd = day % 2 == 1
    rng = np.random.default_rng(0)
    res = {}
    for p in out["h"]:
        diff = np.where(odd, p["diff"], np.nan)
        off = fs.neutral_offset(diff, flux["h"], flux["ustar"])
        sel = (np.abs(flux["h"]) < fs.OFFSET_MAX_ABS_H) & (flux["ustar"] > fs.OFFSET_MIN_USTAR) & np.isfinite(diff)
        days = np.unique(day[sel])
        idx = {k: np.where(sel & (day == k))[0] for k in days}
        bs = []
        for _ in range(wf.N_BOOT if np.isfinite(off) and len(days) >= wf.MIN_DAYS else 0):
            pick = np.concatenate([idx[k] for k in rng.choice(days, len(days))])
            bs.append(np.median(p["diff"][pick]))
        res[p["key"]] = {"offset_K": round(off, 4) if np.isfinite(off) else None, "n_rows": int(sel.sum()), "n_days": int(len(days)),
                         "ci95": np.percentile(bs, [2.5, 97.5]).round(4).tolist() if bs else None}
    return res


def wind_audit(src, site, ds, out):
    """A1: levels of momentum pairs that contribute scored (even-day) rows."""
    ev = even(ds)
    levels = sorted({i for p in out["m"] if (p["keep"] & ev).any() for i in p["levels"]})
    if len(levels) < 2:
        return {"unauditable": "fewer than two scored wind levels", "levels": levels}
    pairs = [(a, b) for a in range(len(levels)) for b in range(a + 1, len(levels))]
    _, r = wf.estimate(site, pairs, 0, src=src, levels=levels)
    r["table_levels"] = levels
    if r.get("unestimable"):
        return r
    lo, hi = r["ci95_full"]  # A2 decided at full precision; NaN (no CI) never corrects
    cand = {k: r["delta_full"][k] for k in range(1, len(levels)) if lo[k] > 0 or hi[k] < 0}
    _, wn, _, _ = wf.neutral_winds(site, src)
    wn = wn[:, levels]
    raw = xr.open_dataset(f"{src}/{site}.nc", decode_times=False).wind.values.astype(float)  # full column, as the writer sees it
    r["rejected"], r["correct"], r["signature_gate"] = {}, {}, {}
    for k, d in cand.items():
        if np.nanmin(raw[:, levels[k]]) + d < 0:  # vote C1: a negative true speed refutes the constant offset
            r["rejected"][levels[k]] = f"offset {d:+.3f} would make {int((raw[:, levels[k]] + d < 0).sum())} rows negative"
            continue
        ok = np.isfinite(wn[:, 0]) & np.isfinite(wn[:, k]) & (wn[:, 0] > 0)
        q = np.quantile(wn[ok, 0], [0.25, 0.75]) if ok.sum() >= wf.MIN_ROWS else (np.nan, np.nan)
        lo_b, hi_b = ok & (wn[:, 0] <= q[0]), ok & (wn[:, 0] >= q[1])
        trend = (np.median(wn[hi_b, k] / wn[hi_b, 0]) - np.median(wn[lo_b, k] / wn[lo_b, 0])
                 if q[1] > q[0] and lo_b.sum() >= 5 and hi_b.sum() >= 5 else np.nan)
        r["signature_gate"][levels[k]] = {"trend": float(trend), "n_low_bin": int(lo_b.sum()), "n_high_bin": int(hi_b.sum()),
                                          "u_ref_quartiles": [float(x) for x in q]}  # the numbers the C3 decision used
        if not np.isfinite(trend) or np.sign(trend) != np.sign(d):  # vote C3: ratio U_k/U_ref = c - delta_k/U_ref must move with the sign of delta
            r["rejected"][levels[k]] = f"1/U signature disagrees (ratio top-minus-bottom quartile {trend:+.4f}, offset {d:+.3f})"
            continue
        r["correct"][levels[k]] = d
    return r


def verify(res):
    """Post-write: same site files as the source; corrected columns = source + delta, every other value identical."""
    assert sorted(os.listdir(DST)) == sorted(f for f in os.listdir(SRC) if f.endswith(".nc")), "site manifest differs"
    assert {f[:-3] for f in os.listdir(DST)} - set(fs.EXCLUDED) == set(SITES), "scored cohort differs from v7"
    for f in os.listdir(DST):
        site = f[:-3]
        fix = res.get(site, {}).get("wind", {}).get("correct") or {}
        a = xr.open_dataset(f"{SRC}/{f}", decode_times=False)
        b = xr.open_dataset(f"{DST}/{f}", decode_times=False)
        exp = a.wind.values.copy()
        for i, d in fix.items():
            exp[:, i] = exp[:, i] + d
        assert np.array_equal(b.wind.values, exp, equal_nan=True), site
        b2 = b.drop_vars("wind")
        b2.attrs = {k: v for k, v in b2.attrs.items() if k != "sensor_audit"}
        assert a.drop_vars("wind").identical(b2), site  # coords, dims, other variables and attributes unchanged
    print("CHECK written tables verified", flush=True)


def check():
    wf.check()
    old = json.load(open(f"{B}/coscientist/round5/windfix/offsets.json"))["icos_fr_tou"]
    ds, out, _ = scored_pairs(SRC, "icos_fr_tou")
    new = wind_audit(SRC, "icos_fr_tou", ds, out)
    # point estimate exact; CI within 0.01 m/s (bootstrap blocks now drop days without paired readings)
    assert new["delta_m_s"] == old["delta_m_s"] and np.allclose(new["ci95"], old["ci95"], atol=0.01), (new, old["ci95"])
    print("CHECK reproduces round-5 Toulouse offset", new["delta_m_s"], flush=True)


def main():
    check()
    res = {}
    for src, sites in ((SRC, SITES), (EXTRA_SRC, EXTRA)):
        for s in sites:
            ds, out, flux = scored_pairs(src, s)
            res[s] = {"wind": wind_audit(src, s, ds, out), "temperature": temperature_offsets(ds, out, flux), "rescored": src == SRC}
            print("SITE", s, json.dumps({k: res[s]["wind"].get(k) for k in ("levels_m", "delta_m_s", "ci95", "n_neutral_rows", "correct", "unauditable", "unestimable")}),
                  "| T offsets", json.dumps(res[s]["temperature"]), flush=True)
    shutil.rmtree(DST, ignore_errors=True)  # fresh: no stale site can survive a rerun
    os.makedirs(DST)
    for f in sorted(os.listdir(SRC)):
        if not f.endswith(".nc"):
            continue
        site, dst = f[:-3], f"{DST}/{f}"
        fix = res.get(site, {}).get("wind", {}).get("correct")
        if fix:
            ds = xr.open_dataset(f"{SRC}/{f}", decode_times=False).load()  # keep the stored time encoding
            w = ds.wind.values.copy()
            for i, d in fix.items():
                w[:, i] = np.where(np.isfinite(w[:, i]), w[:, i] + d, w[:, i])
            ds["wind"].values = w
            ds.attrs["sensor_audit"] = "; ".join(f"level {i} + {d:.4f} m/s" for i, d in fix.items()) + ", neutral sensor regression, round6_audit"
            ds.to_netcdf(dst)
        else:
            os.symlink(f"{SRC}/{f}", dst)
    verify(res)
    print("APPLIED", json.dumps({s: v["wind"]["correct"] for s, v in res.items() if v["wind"].get("correct") and v["rescored"]}), flush=True)
    print("NOT APPLIED (extra sites, not rescored)", json.dumps({s: res[s]["wind"].get("correct") for s in EXTRA}), flush=True)
    json.dump(res, open(f"{OUT}/offsets_audit.json", "w"), indent=1, default=str)
    print("WROTE", DST, flush=True)


if __name__ == "__main__":
    main()

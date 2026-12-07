"""Wind-sensor offsets at icos_fr_tou (10 m) and ascos (4.04/5.21 m pair), estimated without MOST, and corrected tables.

Model (votes W, X): odd UTC days only (X3), near-neutral rows only (|H| < 10 W/m2, u* > 0.3 m/s at the lowest flux level, the repo's offset
selection; no profile enters the selection). For sensors j, k: U_k = c U_j + b with c FREE (no log law, kappa or z0):
a constant offset delta (U_obs = U_true - delta) gives b = c delta_j - delta_k, a pure gain error gives b = 0.
Orthogonal (total least squares) pair fits (X2), forward/reverse OLS reported as bracket; day-block bootstrap CI.
Offsets are relative to the reference (lower) sensor. A site with too few rows is reported unestimable (X1). Writes data/flux_profile_windfix/ (corrected copies of the two tables, others symlinked).
"""
import json, os, sys
import numpy as np
import xarray as xr

MR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MR)
import flux_gradient_sites as fs  # noqa: E402

B = "/work/bb1596/b309178/diffESM/most_revisit"
SRC, DST = f"{B}/data/flux_profile", f"{B}/data/flux_profile_windfix"
OUT = f"{B}/coscientist/round5/windfix"
N_BOOT = 2000
MIN_ROWS = 20
MIN_DAYS = 10  # vote B1: fewer informative days -> no CI, no correction
MIN_VALID_BOOT = 0.95  # vote B2: fraction of bootstrap draws that must solve


def neutral_winds(site, src=SRC, heights=False):
    """Odd-day near-neutral (flux-selected) winds; heights=True also returns the per-row sensor heights."""
    ds = fs.open_site(f"{src}/{site}.nc")
    low = fs.lowest_flux_level(ds)
    f = {k: ds[k].values[:, low].astype(float) for k in ("ustar", "h", "le", "t_flux")}
    good = fs.clean_flux(f, 0.10)
    day = (ds.time.values.astype("datetime64[s]").astype(np.int64) // 86400)
    m = good & (np.abs(f["h"]) < fs.OFFSET_MAX_ABS_H) & (f["ustar"] > fs.OFFSET_MIN_USTAR) & (day % 2 == 1)
    w = np.where(ds.wind.values <= fs.MAX_WIND, ds.wind.values, np.nan).astype(float)
    z = np.nanmedian(ds.z_u.values, axis=0)
    return (ds, w[m], z, day[m], ds.z_u.values[m].astype(float)) if heights else (ds, w[m], z, day[m])


def pair_fit(x, y, how="tls"):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_ROWS:
        return None
    x, y = x[ok], y[ok]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    if how == "ols":
        c, b = np.polyfit(x, y, 1)
    elif how == "ols_reverse":  # x on y, inverted
        c2, b2 = np.polyfit(y, x, 1)
        c, b = 1 / c2, -b2 / c2
    else:
        cov = np.cov(x, y)
        w, v = np.linalg.eigh(cov)
        c = v[1, 1] / v[0, 1]
        b = y.mean() - c * x.mean()
    if not (np.isfinite(c) and np.isfinite(b)) or c <= 0:  # a nonpositive slope is no sensor relation
        return None
    return float(c), float(b), int(ok.sum())


def solve(w, pairs, ref, how="tls"):
    """delta per level (ref level fixed at 0) from b_jk = c_jk delta_j - delta_k, least squares over pairs."""
    n = w.shape[1]
    rows, rhs, edges = [], [], []
    for j, k in pairs:
        r = pair_fit(w[:, j], w[:, k], how)
        if r is None:
            continue
        edges.append((j, k))
        c, b, _ = r
        a = np.zeros(n)
        a[j], a[k] = c, -1.0
        rows.append(a)
        rhs.append(b)
    keep = [i for i in range(n) if i != ref]
    if not rows:
        return None
    seen, todo = {ref}, [ref]  # every level must connect to the reference through usable pair fits
    while todo:
        a = todo.pop()
        for j, k in edges:
            for u, v in ((j, k), (k, j)):
                if u == a and v not in seen:
                    seen.add(v)
                    todo.append(v)
    if len(seen) < n:
        return None
    A = np.array(rows)
    if np.linalg.matrix_rank(A[:, keep]) < len(keep):
        return None  # some level not connected by any usable pair
    sol = np.linalg.lstsq(A[:, keep], np.array(rhs), rcond=None)[0]
    d = np.zeros(n)
    d[keep] = sol
    return d


def estimate(site, pairs, ref, src=SRC, levels=None):
    """levels: table level indices to fit (pairs and ref index into this subset); None = all levels."""
    ds, w, z, day = neutral_winds(site, src)
    if levels is not None:
        w, z = w[:, levels], z[levels]
    col = list(range(w.shape[1])) if levels is None else list(levels)
    lab = lambda i: f"c{col[i]}@{z[i]:.2f}"  # table column id + height: two sensors may share a height
    d0 = solve(w, pairs, ref)
    if d0 is None:
        return ds, {"levels_m": z.round(2).tolist(), "unestimable": True,
                    "rows_per_level": np.isfinite(w).sum(0).tolist(), "n_rows": int(len(w)), "n_days": int(len(np.unique(day)))}
    rng = np.random.default_rng(0)
    both = lambda j, k: np.isfinite(w[:, j]) & np.isfinite(w[:, k])
    usable = np.zeros(len(w), bool)
    level_days = []
    for j, k in pairs:
        usable |= both(j, k)
    for i in range(w.shape[1]):  # support = days of a usable direct fit between level i and the reference
        usable_direct = i != ref and pair_fit(w[:, min(ref, i)], w[:, max(ref, i)]) is not None
        level_days.append(len(np.unique(day[both(ref, i)])) if usable_direct else 0)
    days = np.unique(day[usable])  # bootstrap blocks: days with usable paired readings only
    idx = {k: np.where(usable & (day == k))[0] for k in days}
    bs = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[k] for k in rng.choice(days, len(days))])
        x = solve(w[pick], pairs, ref)
        if x is not None:
            bs.append(x)
    bs = np.array(bs)
    ok_ci = len(days) >= MIN_DAYS and len(bs) >= MIN_VALID_BOOT * N_BOOT
    ci = np.percentile(bs, [2.5, 97.5], axis=0) if ok_ci else np.full((2, len(d0)), np.nan)
    se = bs.std(axis=0) if ok_ci else np.full(len(d0), np.nan)
    thin = [i for i in range(len(d0)) if i != ref and level_days[i] < MIN_DAYS]
    ci[:, thin], se[thin] = np.nan, np.nan  # a level needs its own day support
    # 1/U signature: binned ratio U_k/U_ref against U_ref (constant offset -> ratio falls toward low wind)
    sig = {}
    for j, k in pairs:
        ok = np.isfinite(w[:, j]) & np.isfinite(w[:, k])
        if ok.sum() >= MIN_ROWS:
            q = np.quantile(w[ok, j], [0, 0.25, 0.5, 0.75, 1])
            b_ = np.digitize(w[ok, j], q[1:-1])
            sig[f"{lab(k)}/{lab(j)}"] = [[round(float(np.median(w[ok, j][b_ == i])), 2), round(float(np.median((w[ok, k] / w[ok, j])[b_ == i])), 4)]
                                             for i in range(4)]
    bracket = {h: (solve(w, pairs, ref, h).round(4).tolist() if solve(w, pairs, ref, h) is not None else None) for h in ("ols", "ols_reverse")}
    return ds, {"levels_m": z.round(2).tolist(), "valid_boot": len(bs), "bracket": bracket, "n_neutral_rows": int(np.isfinite(w).any(1).sum()), "ref_level": int(ref),
                "n_days": int(len(days)), "level_days": level_days, "ci_available": bool(ok_ci), "delta_full": d0.tolist(), "ci95_full": ci.tolist(),
                "delta_m_s": d0.round(4).tolist(), "ci95": ci.round(4).tolist(), "se": se.round(4).tolist(),
                "pair_fits": {f"{lab(k)}~{lab(j)}": [round(x, 4) if isinstance(x, float) else x for x in (pair_fit(w[:, j], w[:, k]) or ())] for j, k in pairs},
                "ratio_by_wind_quartile": sig}


def check():
    """Synthetic: upper sensor reads 0.3 m/s low, small noise on both; TLS recovers delta, pure gain gives ~0."""
    r = np.random.default_rng(3)
    u = r.uniform(2, 10, 4000)
    w = np.column_stack([u + r.normal(0, 0.05, u.size), 1.1 * u - 0.3 + r.normal(0, 0.05, u.size)])
    d = solve(w, [(0, 1)], 0)
    assert abs(d[1] - 0.3) < 0.03, d
    w[:, 1] = 1.1 * u + r.normal(0, 0.05, u.size)
    assert abs(solve(w, [(0, 1)], 0)[1]) < 0.03
    w4 = np.column_stack([u, 1.1 * u - 0.3, 1.2 * u, 1.3 * u + 0.2]) + r.normal(0, 0.05, (u.size, 4))
    assert solve(w4, [(1, 2), (2, 3), (1, 3)], 0) is None, "levels not linked to the reference must not be solved"
    assert solve(w4, [(0, 1), (1, 2), (2, 3)], 0) is not None
    assert pair_fit(u, 12 - u) is None, "negative slope must not make an edge"
    print("CHECK offset estimator ok", flush=True)


def main():
    check()
    res = {}
    ds_t, res["icos_fr_tou"] = estimate("icos_fr_tou", [(0, 1)], ref=0)
    ds_a, res["ascos"] = estimate("ascos", [(j, k) for j in range(6) for k in range(j + 1, 6)], ref=0)
    print(json.dumps(res, indent=1), flush=True)
    # apply (votes W2/W3): tou 10 m level; ascos the one sensor of the 4.04/5.21 pair with larger |delta|/SE
    apply = {}
    t = res["icos_fr_tou"]
    assert abs(t["levels_m"][1] - 10.0) < 0.5, t["levels_m"]
    if not t.get("unestimable") and (t["ci95"][0][1] > 0 or t["ci95"][1][1] < 0):
        apply["icos_fr_tou"] = (1, t["delta_m_s"][1])
    a = res["ascos"]
    assert abs(a["levels_m"][1] - 4.04) < 0.1 and abs(a["levels_m"][2] - 5.21) < 0.1, a["levels_m"]
    if not a.get("unestimable"):
        k = max((1, 2), key=lambda i: abs(a["delta_m_s"][i]) / max(a["se"][i], 1e-12))
        if a["ci95"][0][k] > 0 or a["ci95"][1][k] < 0:
            apply["ascos"] = (k, a["delta_m_s"][k])
    res["applied"] = {s: {"level_index": i, "level_m": res[s]["levels_m"][i], "delta_added_m_s": d} for s, (i, d) in apply.items()}
    print("APPLIED", res["applied"], flush=True)
    os.makedirs(DST, exist_ok=True)
    for f in sorted(os.listdir(SRC)):
        if not f.endswith(".nc"):
            continue
        site, dst = f[:-3], f"{DST}/{f}"
        if os.path.lexists(dst):
            os.remove(dst)
        if site in apply:
            i, d = apply[site]
            ds = xr.open_dataset(f"{SRC}/{f}", decode_times=False).load()  # keep the stored time encoding
            w = ds.wind.values.copy()
            col = w[:, i]
            w[:, i] = np.where(np.isfinite(col), col + d, col)
            ds["wind"].values = w
            ds.attrs["windfix"] = f"level {i} ({res[site]['levels_m'][i]} m) + {d:.4f} m/s, neutral sensor regression, round5/windfix"
            ds.to_netcdf(dst)
        else:
            os.symlink(f"{SRC}/{f}", dst)
    json.dump(res, open(f"{OUT}/offsets.json", "w"), indent=1)
    print("WROTE", DST, flush=True)


if __name__ == "__main__":
    main()

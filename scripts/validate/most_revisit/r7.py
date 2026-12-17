"""Round 7: new estimators and mechanisms for the between-tower residual (votes E, F, G in votes.md). Prints numbers only.

P1 finite-span estimator: predict phi as its ln z mean over [z1, z2] (round2.span_nodes) instead of phi(z_g/L).
P2 effective displacement: one shift delta of every height per tower, fitted on odd-day near-neutral rows (flux-selected,
   |H| < 10 W/m2, u* > 0.3 m/s) from log ratios of simultaneous wind differences of different pairs (u* cancels), each
   ratio at the heights recorded at its timestamp, then applied to every momentum and heat pair of that tower.
P4 independent flux inputs at towers with a second flux level: zeta from the second level only, or phi normalised by the
   second level's scale and zeta from it; rows restricted to the second level's own domain (both arms and baseline).
P5 neutral scale (momentum only; the heat cache has no |zeta| < 0.1 rows): (a) odd-day anchor
   a = median(phi_obs/phi_dyer, |zeta| < window) per tower; (b) log a predicted leave-one-physical-tower-out from one
   covariate that does not use the target's phi, against the leave-one-out intercept on the same towers.
P7 height-limited eddies: phi = phi_ref / (1 + z_g/lambda), lambda global (portable) or per tower (diagnostic).
Every variant is scored on even days against the same rows as its baseline; gain = variant - baseline per tower,
averaged over the two Cardington eras (one physical tower, round5 groups.by_phys), median over physical towers,
95% CI by resampling physical towers (round2.N_BOOT, seed 0). Towers without a fitted variant are excluded from that
variant's gain and counted. Spread = SD over towers of the per-tower median log(phi_obs/phi_pred) on even days.
"""
import json
import os
import sys

import numpy as np
import xarray as xr

MR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MR)
import round2 as r2  # noqa: E402
import flux_gradient_sites as fs  # noqa: E402
import load_towers_b as lb  # noqa: E402
import standard_formulations as sf  # noqa: E402
from groups import by_phys, phys  # noqa: E402  (round5)

B = "/work/bb1596/b309178/diffESM/most_revisit"
NPZ = os.environ.get("MOST_NPZ", f"{B}/coscientist/round5/windfix/samples_windfix.npz")
BENCH = os.environ.get("MOST_BENCH", f"{B}/coscientist/round5/windfix/standard_benchmark_windfix.json")
TABLES = os.environ.get("MOST_TABLES", f"{B}/data/flux_profile_windfix")
MIN = 30
ANCHOR_WINDOWS = (0.1, 0.05)  # vote F2: 0.1 primary, 0.05 sensitivity
DELTA_GRID = 400
MIN_ROWS, MIN_DAYS = 20, 10  # as round5/windfix (votes B1)
NEUTRAL_ZETA = 0.05
MANIFEST = json.load(open(NPZ + ".json"))
MAX_ZG, MIN_USTAR = float(MANIFEST["max_zg"]), float(MANIFEST["min_ustar"])  # the cache's own settings
FIELDS = ("zeta", "phi", "z1", "z2", "inv_l", "time", "pair", "ustar", "h", "diff", "rho", "scale")
EMPTY = (np.empty(0), np.empty(0))


def load_full(npz):
    d = np.load(npz)
    out = {}
    for s in sorted({k.split("|")[0] for k in d.files}):
        for k in "mh":
            for par in (0, 1):
                key = f"{s}|{k}|{par}|"
                if key + "zeta" in d.files:
                    out.setdefault(s, {}).setdefault(k, {})[par] = {f: d[key + f] for f in FIELDS}
    return out


def as_data(full, zeta_of=lambda v: v["zeta"], phi_of=lambda v: v["phi"]):
    """round2 data layout {site: {kind: {parity: (zeta, phi)}}}; missing kinds get empty arrays."""
    return {s: {k: {par: ((zeta_of(v[k][par]), phi_of(v[k][par])) if k in v and par in v[k] else EMPTY) for par in (0, 1)} for k in "mh"}
            for s, v in full.items()}


def summary(d, towers=None):
    """Median over physical towers of per-tower gains (Cardington eras averaged), tower-bootstrap CI; nonfinite counted."""
    d = {s: x for s, x in d.items() if towers is None or s in towers}
    n_nan = sum(1 for x in d.values() if not np.isfinite(x))
    ph = by_phys(d)
    if not ph:
        return {"n": 0, "n_nonfinite": n_nan}
    v = np.array([ph[t] for t in sorted(ph)])  # fixed order: the seeded bootstrap does not depend on dict order
    rng = np.random.default_rng(0)
    ci = np.percentile([np.median(rng.choice(v, len(v))) for _ in range(r2.N_BOOT)], [2.5, 97.5])
    return {"median": round(float(np.median(v)), 4), "ci95": ci.round(4).tolist(), "ci95_raw": ci.tolist(), "better": int((v < -r2.SCORE_TIE).sum()),
            "n": len(v), "n_nonfinite": n_nan}


def bias_of(ph, pr):
    ok = ph * pr > 0
    return float(np.median(np.log(ph[ok] / pr[ok]))) if ok.any() else np.nan


def score_bias(spec, p, kind, data, scale_of=None, full=None, towers=None):
    """(per-panel per-tower even-day log-RMSE, per-tower median log bias). scale_of(site, kind, rows) multiplies the
    prediction row by row (rows: even-day cache fields of the panel, from full). towers: score only these.
    A nonfinite or nonpositive prediction is fatal, so both arms of a comparison drop exactly the rows whose observed
    phi is nonpositive (round2.log_rmse sign rule) and nothing else."""
    fj = r2.jax.jit(r2.build(spec)[0])
    sc, bias = {}, {}
    for s, v in data.items():
        if towers is not None and s not in towers:
            continue
        z, ph = v[kind][0]
        if not len(z):
            continue
        for regime, sel in (("stable", r2.side(z) > 0), ("unstable", r2.side(z) < 0)):
            if sel.sum() < MIN:
                continue
            pr = r2.predict(fj, z[sel], p)
            if scale_of is not None:
                rows = full[s][kind][0]
                pr = scale_of(s, kind, {f: rows[f][sel] for f in rows}) * pr
            if not (np.isfinite(pr).all() and (pr > 0).all()):
                raise RuntimeError(f"invalid prediction at {s} {kind} {regime}")
            pn = f"{kind}_{regime}"
            sc.setdefault(pn, {})[s] = r2.log_rmse(ph[sel], pr)
            bias.setdefault(pn, {})[s] = bias_of(ph[sel], pr)
    return sc, bias


def spread(bias):
    out = {}
    for pn, v in bias.items():
        x = np.array(list(by_phys(v).values()))
        out[pn] = {"sd": round(float(np.std(x, ddof=1)), 4), "n": len(x)} if len(x) > 1 else None
    return out


def models(bench):
    j3m, j3h = r2.j3_specs(bench["global_fit"]["J3"])
    pv = lambda sp: [sp["params"][n][0] for n in sp["params"]]  # noqa: E731
    return {"dyer": {k: (r2.DYER[k], []) for k in "mh"}, "J3": {"m": (j3m, pv(j3m)), "h": (j3h, pv(j3h))}}


def compare(name, base, var, mods, scale_of=None, full=None, towers=None):
    """Per model and panel: gain (variant - baseline) over `towers` (default all), and spreads of both arms."""
    res = {}
    for mname, per_kind in mods.items():
        for k, (spec, p) in per_kind.items():
            sb, bb = score_bias(spec, p, k, base)
            sv, bv = score_bias(spec, p, k, var, scale_of, full, towers)
            for pn in sb:
                keep = set(sb[pn]) if towers is None else set(sb[pn]) & set(towers)
                missing = sorted(keep - set(sv.get(pn, {})))
                if missing:
                    raise RuntimeError(f"{name} {mname} {pn}: variant lacks towers {missing}")
                g = {s: sv[pn][s] - sb[pn][s] for s in keep}
                row = {"gain": summary(g), "spread_base": spread({pn: {s: bb[pn][s] for s in keep}}).get(pn),
                       "spread_var": spread({pn: {s: bv[pn][s] for s in keep}}).get(pn), "excluded": sorted(set(sb[pn]) - keep)}
                res[f"{mname}|{pn}"] = row
                print(name, mname, pn, row, flush=True)
    return res


def self_test(full, mods):
    """span_nodes reproduces the analytic ln z mean of a linear phi; the row-scaled scorer with scale 1 reproduces
    round2.score exactly (same towers, every score)."""
    z1, z2, il = np.array([2.0, 3.0]), np.array([24.0, 4.0]), np.array([0.05, -0.2])
    got = (1 + 5 * r2.span_nodes(z1, z2, il)) @ r2.GL_W
    want = 1 + 5 * (z2 - z1) * il / np.log(z2 / z1)
    assert np.allclose(got, want, rtol=1e-12), (got, want)
    base = as_data(full)
    for mname, per_kind in mods.items():
        for k, (spec, p) in per_kind.items():
            ref = r2.score(spec, p, k, base, MIN)
            got, _ = score_bias(spec, p, k, base, scale_of=lambda s, kk, rows: 1.0, full=full)
            assert ref.keys() == got.keys() and all(ref[pn].keys() == got[pn].keys() for pn in ref), (mname, k)
            for pn in ref:
                for s in ref[pn]:
                    a, b = ref[pn][s], got[pn][s]
                    assert a == b or (np.isnan(a) and np.isnan(b)), (mname, k, pn, s, a, b)
    print("SELFTEST span_nodes and unity scaling ok", flush=True)


# ---------------- P1
def p1(full, bench, mods):
    base = as_data(full)
    span = as_data(full, zeta_of=lambda v: r2.span_nodes(v["z1"], v["z2"], v["inv_l"]))
    for s, v in span.items():
        for k in "mh":
            for par in (0, 1):
                assert np.isfinite(v[k][par][0]).all(), (s, k, par)
    res = {"fixed": compare("P1", base, span, mods)}
    # refit J3 with the same code, rows, weights, bounds and starts under both estimators: momentum on stable rows
    # (as the benchmark), then heat pr0 on both regimes with the momentum parameters fixed
    j3m, _ = r2.j3_specs(bench["global_fit"]["J3"])
    fits = {}
    for arm, data in (("mid", base), ("span", span)):
        pm, dm = r2.fit(j3m, "m", data, MIN, restrict="stable")
        if not dm.get("success"):
            raise RuntimeError(f"P1 {arm} momentum fit failed: {dm}")
        a0, ai, zc = (float(x) for x in pm)
        hspec = {"stable": f"pr0 + {ai!r}*z + ({a0!r} - {ai!r})*z/(1 + z/{zc!r})", "unstable": "pr0*(1 + 16*x)**-0.5", "params": {"pr0": [1.0, 0, 9]}}
        ph_, dh = r2.fit(hspec, "h", data, MIN)
        if not dh.get("success"):
            raise RuntimeError(f"P1 {arm} heat fit failed: {dh}")
        fits[arm] = ({"m": (j3m, list(pm)), "h": (hspec, list(ph_))}, data,
                     {"a0": float(a0), "a_inf": float(ai), "zc": float(zc), "pr0": float(ph_[0]), "at_bound": dm["at_bound"] + dh["at_bound"]})
        print("P1 J3 refit", arm, fits[arm][2], flush=True)
    res["refit_params"] = {arm: f[2] for arm, f in fits.items()}
    res["refit"] = {}
    for k in "mh":
        sb, bb = score_bias(*fits["mid"][0][k], k, base)
        sv, bv = score_bias(*fits["span"][0][k], k, span)
        for pn in sb:
            g = {s: sv[pn][s] - sb[pn][s] for s in sb[pn]}
            res["refit"][pn] = {"gain": summary(g), "spread_base": spread({pn: bb[pn]}).get(pn), "spread_var": spread({pn: bv[pn]}).get(pn)}
            print("P1 refit span vs refit midpoint", pn, res["refit"][pn], flush=True)
    return res


# ---------------- P2
def fit_delta(v, zmin, lower=None):
    """Shift delta of all heights from odd-day near-neutral momentum pair ratios; None if unidentified.
    v: full[site]['m'][1]; zmin: lowest odd-day z1 of any pair of the tower (delta stays below it); lower: feasible
    lower bound (vote F1 bounded arm: -d_recorded), included exactly in the grid; point estimate and every bootstrap draw
    minimise over the feasible grid."""
    sel = (np.abs(v["h"]) < fs.OFFSET_MAX_ABS_H) & (v["ustar"] > fs.OFFSET_MIN_USTAR)
    pairs = np.unique(v["pair"][sel])
    if len(pairs) < 2:
        return None
    rows = {k: {t: i for t, i in zip(v["time"][sel & (v["pair"] == k)], np.flatnonzero(sel & (v["pair"] == k)))} for k in pairs}
    ref = min(pairs, key=lambda k: np.median(v["z1"][list(rows[k].values())]))
    blocks = []
    for k in pairs:
        if k == ref:
            continue
        t = sorted(set(rows[k]) & set(rows[ref]))
        i, j = np.array([rows[k][x] for x in t], int), np.array([rows[ref][x] for x in t], int)
        if not len(t):
            continue
        ok = (v["diff"][i] > 0) & (v["diff"][j] > 0)
        i, j = i[ok], j[ok]
        blocks.append((np.log(v["diff"][i] / v["diff"][j]), v["z1"][i], v["z2"][i], v["z1"][j], v["z2"][j], np.floor(v["time"][i] / 86400.0)))
    if not blocks:
        return None
    days = np.unique(np.concatenate([b[5] for b in blocks]))
    n_rows = sum(len(b[0]) for b in blocks)
    if n_rows < MIN_ROWS or len(days) < MIN_DAYS:
        return None
    grid = np.linspace(-5 * zmin, 0.95 * zmin, DELTA_GRID)
    if lower is not None:
        grid = np.unique(np.r_[lower, grid[grid > lower]])

    daily = np.zeros((len(days), len(grid)))  # loss per day and grid point; a day-block draw is a weighted sum of rows
    g = grid[None, :]
    for y, a1, a2, b1, b2, day in blocks:
        pred = np.log(np.log((a2[:, None] - g) / (a1[:, None] - g)) / np.log((b2[:, None] - g) / (b1[:, None] - g)))
        np.add.at(daily, np.searchsorted(days, day), (y[:, None] - pred) ** 2)
    best = grid[np.argmin(daily.sum(0))]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(r2.N_BOOT):
        cnt = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
        boot.append(grid[np.argmin(cnt @ daily)])
    return {"delta": float(best), "ci95": np.percentile(boot, [2.5, 97.5]).round(3).tolist(), "rows": int(n_rows), "days": int(len(days)),
            "grid": [float(grid[0]), float(grid[-1])], "at_grid_edge": bool(best in (grid[0], grid[-1])), "ref_pair": int(ref)}


def shift(v, delta):
    z1, z2 = v["z1"] - delta, v["z2"] - delta
    return np.sqrt(z1 * z2) * v["inv_l"], v["phi"] * np.log(v["z2"] / v["z1"]) / np.log(z2 / z1)


def neutral_phi(full, data, parity=0):
    """Per tower: even-day median phi_m over rows with |zeta_baseline| < NEUTRAL_ZETA (mask fixed on the baseline, so both
    arms use the same rows); towers with >= MIN such rows."""
    out = {}
    for s, v in full.items():
        if "m" not in v or parity not in v["m"]:
            continue
        mask = np.abs(v["m"][parity]["zeta"]) < NEUTRAL_ZETA
        if mask.sum() >= MIN:
            out[s] = float(np.median(data[s]["m"][parity][1][mask]))
    vals = np.array(list(by_phys(out).values()))
    out = {s: round(x, 3) for s, x in out.items()}  # rounded for the report only, after aggregation
    if not len(vals):
        return {"per_tower": out, "available": False}
    pos = vals[vals > 0]
    if not len(pos):
        return {"per_tower": out, "available": False, "n_nonpositive": int((vals <= 0).sum())}
    return {"per_tower": out, "min": float(pos.min()), "max": float(pos.max()), "n_nonpositive": int((vals <= 0).sum()),
            "sd_log": round(float(np.std(np.log(pos), ddof=1)), 4) if len(pos) > 1 else None}


def p2(full, mods, d_rec):
    fits = {}
    for s, v in full.items():
        if "m" in v and 1 in v["m"] and len(v["m"][1]["z1"]):
            zmin = min(float(np.min(v[k][1]["z1"])) for k in v if 1 in v[k] and len(v[k][1]["z1"]))
            f = fit_delta(v["m"][1], zmin)
            fb = fit_delta(v["m"][1], zmin, lower=-d_rec[s])  # vote F1: d_eff >= 0
            if f is None or fb is None:
                print("P2 delta", s, "unidentified", flush=True)
                continue
            f["d_recorded"] = d_rec[s]
            f["ci95_free"] = f.pop("ci95")
            f["delta_bounded"], f["ci95_bounded"], f["bounded_at_lower"] = fb["delta"], fb["ci95"], bool(fb["delta"] == -d_rec[s])
            fits[s] = f
            print("P2 delta", s, f, flush=True)
    base = as_data(full)
    res = {"fits": fits, "neutral_base": neutral_phi(full, base)}
    for arm, key in (("bounded", "delta_bounded"), ("free", "delta")):
        dl = {s: fits[s][key] for s in fits}
        bad = [s for s in dl for k in full[s] for par in full[s][k] if np.any(full[s][k][par]["z1"] - dl[s] <= 0)]
        if bad:
            print(f"P2-{arm} shift leaves a height <= 0 at", sorted(set(bad)), "-> those towers excluded", flush=True)
        dl = {s: x for s, x in dl.items() if s not in bad}
        # score both arms on the intersection of the original and the shifted benchmark domain
        b2, var, removed = {}, {}, {}
        for s, vv in full.items():
            b2[s], var[s] = {}, {}
            for k in "mh":
                b2[s][k], var[s][k] = {}, {}
                for par in (0, 1):
                    if not (s in dl and k in vv and par in vv[k]):
                        b2[s][k][par] = var[s][k][par] = base[s][k][par]
                        continue
                    o = vv[k][par]
                    zs, ps = shift(o, dl[s])
                    keep = np.abs((o["z2"] - dl[s]) * o["inv_l"]) < sf.ZETA_DOMAIN
                    if k == "h":
                        keep &= np.abs(zs) >= fs.MIN_HEAT_ABS_ZETA
                    removed[f"{s}|{k}|{par}"] = int((~keep).sum())
                    b2[s][k][par], var[s][k][par] = (o["zeta"][keep], o["phi"][keep]), (zs[keep], ps[keep])
        print(f"P2-{arm} rows removed by the shifted domain", {x: n for x, n in removed.items() if n}, flush=True)
        res[arm + "_removed_rows"] = removed
        res[arm] = compare(f"P2-{arm}", b2, var, mods, towers=set(dl))
        nfull = {s: {"m": {0: {"zeta": b2[s]["m"][0][0]}}} for s in dl}  # neutral mask on the baseline rows of the scored arm
        res[arm + "_neutral"] = neutral_phi(nfull, var)
        res[arm + "_neutral_base_same_towers"] = neutral_phi(nfull, b2)
        print(f"P2-{arm} neutral phi_m (shifted / baseline, same towers and rows)", res[arm + "_neutral"], res[arm + "_neutral_base_same_towers"], flush=True)
    return res


# ---------------- P5
def anchors(full, window):
    """Odd-day median phi_m/phi_dyer over |zeta| < window (both sides), towers with >= MIN rows."""
    out = {}
    fj = r2.jax.jit(r2.build(r2.DYER["m"])[0])
    for s, v in full.items():
        if "m" in v and 1 in v["m"]:
            z, ph = v["m"][1]["zeta"], v["m"][1]["phi"]
            sel = (np.abs(z) < window) & (ph > 0)
            if sel.sum() >= MIN:
                out[s] = float(np.median(ph[sel] / r2.predict(fj, z[sel], [])))
    return out


def covariates(full):
    """Tower covariates that do not use the target's phi (votes F3, G2): log median z_g of momentum pairs, log median pair
    ratio, ice/snow surface, log z0 from the odd-day two-level log law of the lowest scored momentum pair."""
    import windfix as wf
    cov, canopy, ds_z = {}, {}, {}
    for s, v in full.items():
        ds = xr.open_dataset(f"{TABLES}/{s}.nc")
        surf, d = ds.attrs.get("surface", "").lower(), float(fs.displacement(ds))
        ch = float(ds.attrs["canopy_height_m"])
        canopy[s] = ch if np.isfinite(ch) else 0.0
        ds_z[s] = ds.z_u.values.astype(float)
        ds.close()
        cov[s] = {"ice": float(any(x in surf for x in ("ice", "snow", "glacier"))), "log_zg": np.nan, "log_ratio": np.nan, "log_z0": np.nan}
        # pair geometry without fluxes: adjacent wind levels (whole-record median heights) whose pair is above the canopy
        # and has z_g <= MAX_ZG, the benchmark's pair rule applied to the sensor layout
        zr = ds_z[s]
        pz = []  # per adjacent pair: median row-wise z_g and z2/z1 over rows passing the benchmark geometry mask
        for i in range(zr.shape[1] - 1):
            z1, z2 = zr[:, i], zr[:, i + 1]
            ok = (z1 > canopy[s]) & (z2 > z1) & (z1 - d > 0)  # flux_gradient_sites.pair_samples
            if ok.any():
                zg = float(np.median(np.sqrt((z1[ok] - d) * (z2[ok] - d))))
                if zg <= MAX_ZG:
                    pz.append((zg, float(np.median((z2[ok] - d) / (z1[ok] - d)))))
        if pz:
            cov[s].update(log_zg=float(np.log(np.median([a for a, _ in pz]))), log_ratio=float(np.log(np.median([b for _, b in pz]))))
        if "m" not in v or 1 not in v["m"] or not len(v["m"][1]["z1"]):
            continue
        m = v["m"][1]
        _, w, z, _, zrow = wf.neutral_winds(s, TABLES, heights=True)
        lo = m["pair"] == m["pair"][np.argmin(m["z1"])]
        a1, a2 = float(np.median(m["z1"][lo])), float(np.median(m["z2"][lo]))

        def column(target):  # nearest sensor column, unambiguous: closer than half the gap to the next column
            dist = np.sort(np.abs(z - target))
            assert len(dist) == 1 or dist[0] < 0.5 * dist[1], (s, z, target)
            return int(np.argmin(np.abs(z - target)))
        i, j = column(a1 + d), column(a2 + d)
        u1, u2, h1, h2 = w[:, i], w[:, j], zrow[:, i] - d, zrow[:, j] - d
        ok = np.isfinite(u1) & np.isfinite(u2) & (u2 > u1) & (h1 > 0) & (h2 > h1)
        lz0 = float(np.median((u2[ok] * np.log(h1[ok]) - u1[ok] * np.log(h2[ok])) / (u2[ok] - u1[ok]))) if ok.sum() >= MIN_ROWS else np.nan
        cov[s]["log_z0"] = lz0
    return cov


def p5(full, mods):
    base = as_data(full)
    dyer_m = {"dyer": {"m": mods["dyer"]["m"]}}
    res = {"covariates": covariates(full)}
    print("P5b covariates", res["covariates"], flush=True)
    for window in ANCHOR_WINDOWS:
        tag = f"w{window}"
        a = anchors(full, window)
        res[f"anchor_{tag}"] = {s: round(x, 4) for s, x in a.items()}
        print("P5a anchors (momentum, vs Dyer)", tag, res[f"anchor_{tag}"], flush=True)
        res[f"a_{tag}"] = compare(f"P5a-{tag}", base, base, dyer_m, scale_of=lambda s, k, rows, a=a: a[s], full=full, towers=set(a))
        cov = res["covariates"]
        for cname in ("log_zg", "log_ratio", "ice", "log_z0"):
            eligible = sorted(s for s in cov if np.isfinite(cov[s][cname]))
            pred, pred0 = {}, {}
            n_phys = len({phys(s) for s in eligible if s in a})
            if len({cov[s][cname] for s in eligible if s in a}) < 2:
                print(f"P5b-{tag}-{cname}: covariate constant over the anchored towers, not tested", flush=True)
                res[f"loso_{tag}_{cname}"] = {"untestable": "constant covariate"}
                continue
            for t in eligible:
                tr = [s for s in eligible if s in a and phys(s) != phys(t)]
                if len({phys(s) for s in tr}) < 2:
                    continue  # fewer than two training physical towers: no fold
                y = np.log([a[s] for s in tr])
                x = np.array([cov[s][cname] for s in tr])
                w = np.array([1.0 / sum(phys(u) == phys(s) for u in tr) for s in tr])  # one unit of weight per physical tower
                pred0[t] = float(np.exp(np.average(y, weights=w)))
                if np.ptp(x) > 0:
                    pred[t] = float(np.exp(np.polyval(np.polyfit(x, y, 1, w=np.sqrt(w)), cov[t][cname])))
            common = set(pred) & set(pred0)
            if not common:
                print(f"P5b-{tag}-{cname}: no fold has two training physical towers, not tested", flush=True)
                res[f"loso_{tag}_{cname}"] = {"untestable": "no fold with two training physical towers", "n_anchored_phys": n_phys}
                continue
            # scales come from Dyer anchors (J3 is fitted on the held-out tower); applied to Dyer and, as the winner-rule
            # reference for stable panels, to J3 (phi_m(0) = 1 for both, so the neutral scale means the same)
            both = {"dyer": dyer_m["dyer"], "J3": {"m": mods["J3"]["m"]}}
            r_cov = compare(f"P5b-{tag}-{cname}", base, base, both, scale_of=lambda s, k, rows, p=pred: p[s], full=full, towers=common)
            r_int = compare(f"P5b-{tag}-{cname}-intercept", base, base, both, scale_of=lambda s, k, rows, p=pred0: p[s], full=full, towers=common)
            vs_int = {}  # covariate vs intercept on the same towers: difference of the two variant scores
            for mname, mk in both.items():
                sv, _ = score_bias(*mk["m"], "m", base, lambda s, k, rows, p=pred: p[s], full, common)
                s0, _ = score_bias(*mk["m"], "m", base, lambda s, k, rows, p=pred0: p[s], full, common)
                vs_int.update({f"{mname}|{pn}": summary({s: sv[pn][s] - s0[pn][s] for s in sv[pn] if s in common}) for pn in sv})
            print(f"P5b-{tag}-{cname} covariate vs intercept", vs_int, flush=True)
            # winner-rule comparison for the portable predictor: Dyer x predicted scale against unscaled J3, same rows and towers
            sd_, _ = score_bias(*mods["dyer"]["m"], "m", base, lambda s, k, rows, p=pred: p[s], full, common)
            sj, _ = score_bias(*mods["J3"]["m"], "m", base, None, None, common)
            vs_int["dyer_scaled_vs_J3_unscaled"] = {pn: summary({s: sd_[pn][s] - sj[pn][s] for s in sd_[pn] if s in sj.get(pn, {})}) for pn in sd_}
            print(f"P5b-{tag}-{cname} Dyer x scale vs unscaled J3", vs_int["dyer_scaled_vs_J3_unscaled"], flush=True)
            res[f"loso_{tag}_{cname}"] = {"n_anchored_phys": n_phys, "note": "J3|... arms scale J3, which is fitted on the held-out tower (sensitivity only)", "pred": pred, "pred_intercept": pred0, "vs_unscaled": r_cov, "intercept_vs_unscaled": r_int, "vs_intercept": vs_int}
    return res


# ---------------- P7
def search(f, lo=0.0, hi=14.0, n=561):
    """Global minimum of f on [lo, hi]: grid scan (endpoints included), then a bounded refinement around the best grid
    point; the refinement is kept only if it beats the grid. Returns (x, success)."""
    from scipy.optimize import minimize_scalar
    xs = np.linspace(lo, hi, n)
    vals = np.array([f(x) for x in xs])
    if not np.isfinite(vals).any():
        return np.nan, False
    v = np.where(np.isfinite(vals), vals, np.inf)
    # every grid local minimum (endpoints included) is refined; the best of grid points and refinements wins
    cand = [i for i in range(n) if v[i] <= v[max(i - 1, 0)] and v[i] <= v[min(i + 1, n - 1)]]
    best_x, best_f = float(xs[int(np.argmin(v))]), float(v.min())
    for i in cand:
        a, b = xs[max(i - 1, 0)], xs[min(i + 1, n - 1)]
        r = minimize_scalar(f, bounds=(a, b), method="bounded")
        if r.success and r.fun < best_f:
            best_x, best_f = float(r.x), float(r.fun)
    return best_x, True


def p7(full, mods):
    """Height-limited eddies: phi = phi_ref / (1 + z_g/lambda); one global lambda per kind (portable) and per tower (diagnostic)."""
    base = as_data(full)
    res = {}
    for mname in ("dyer", "J3"):
        for k in "mh":
            spec, p = mods[mname][k]
            fj = r2.jax.jit(r2.build(spec)[0])
            blocks = {}
            for s, v in full.items():
                if k in v and 1 in v[k]:
                    o = v[k][1]
                    ok = o["phi"] > 0
                    if ok.sum() >= MIN:
                        blocks[s] = (np.log(o["phi"][ok] / r2.predict(fj, o["zeta"][ok], p)), np.sqrt(o["z1"][ok] * o["z2"][ok]))
            if not blocks:
                raise RuntimeError(f"P7 {mname} {k}: no odd-day blocks")

            def cost(loglam, bl):
                return sum(np.mean((r + np.log1p(zg / np.exp(loglam))) ** 2) for r, zg in bl)

            def cost_phys(loglam):  # one unit of weight per physical tower (Cardington eras averaged)
                groups = {}
                for s, b in blocks.items():
                    groups.setdefault(phys(s), []).append(cost(loglam, [b]))
                return sum(np.mean(v) for v in groups.values())
            gx, gok = search(cost_phys)
            if not gok:
                raise RuntimeError(f"P7 {mname} {k}: global fit failed")
            lam = float(np.exp(gx))
            per, failed = {}, []
            for s, b in blocks.items():
                sx, sok = search(lambda q, b=b: cost(q, [b]))
                if sok:
                    per[s] = float(np.exp(sx))
                else:
                    failed.append(s)
            res[f"{mname}_{k}_lambda"] = {"global": lam, "at_bound": bool(gx < 0.01 or gx > 13.99), "per_tower": {s: round(x, 2) for s, x in per.items()}, "failed_fits": failed}
            print("P7 lambda", mname, k, res[f"{mname}_{k}_lambda"], flush=True)
            one = {mname: {k: (spec, p)}}
            res[f"{mname}_{k}_global"] = compare(f"P7-global-{mname}-{k}", base, base, one,
                                                  scale_of=lambda s, kk, rows, lam=lam: 1.0 / (1.0 + np.sqrt(rows["z1"] * rows["z2"]) / lam), full=full)
            res[f"{mname}_{k}_pertower"] = compare(f"P7-pertower-{mname}-{k}", base, base, one,
                                                    scale_of=lambda s, kk, rows, per=per: 1.0 / (1.0 + np.sqrt(rows["z1"] * rows["z2"]) / per[s]),
                                                    full=full, towers=set(per))
    return res


# ---------------- P4
def second_level_arms(full):
    """Rows at towers with a second flux level: valid second-level fluxes, the same sign of 1/L at both levels (and of
    theta* for heat), and the second level's own domain (|z2/L2| < ZETA_DOMAIN; heat |zeta2| >= MIN_HEAT_ABS_ZETA).
    Returns (baseline, {zeta2, indep}, towers, counts) in the round2 layout; all three use exactly these rows."""
    import round2_cache as rc
    from legoesm import constants
    sub, arms, towers, counts = {}, {"zeta2": {}, "indep": {}}, {}, {}
    for s, v in full.items():
        ds = fs.open_site(f"{TABLES}/{s}.nc")
        f2 = rc.second_level_flux(ds, MIN_USTAR)
        t_tab = ds.time.values.astype(float)
        ds.close()
        if f2 is None:
            continue
        towers[s] = f2["z_f"]
        for k in v:
            for par in v[k]:
                rows = v[k][par]
                i = np.searchsorted(t_tab, rows["time"])
                assert np.array_equal(t_tab[np.clip(i, 0, len(t_tab) - 1)], rows["time"]), (s, k, par)
                u2, h2, il2, rho2 = f2["ustar"][i], f2["h"][i], f2["inv_l"][i], f2["rho"][i]
                own = rows["ustar"] if k == "m" else -(rows["h"] / (rows["rho"] * constants.c_pd)) / rows["ustar"]
                assert np.allclose(own, rows["scale"], rtol=1e-12, equal_nan=True), (s, k, par)  # same formula as the cache
                sc2 = u2 if k == "m" else -(h2 / (rho2 * constants.c_pd)) / u2
                zg = np.sqrt(rows["z1"] * rows["z2"])
                fin = np.isfinite(u2) & np.isfinite(il2) & np.isfinite(sc2)
                same = fin & (np.sign(il2) == np.sign(rows["inv_l"])) & ((np.sign(sc2) == np.sign(rows["scale"])) if k == "h" else True)
                dom = same & (np.abs(rows["z2"] * il2) < sf.ZETA_DOMAIN) & ((np.abs(zg * il2) >= fs.MIN_HEAT_ABS_ZETA) if k == "h" else True)
                counts[f"{s}|{k}|{par}"] = {"rows": len(u2), "finite": int(fin.sum()), "same_sign": int(same.sum()), "in_domain": int(dom.sum())}
                r = {f: rows[f][dom] for f in rows}
                sub.setdefault(s, {}).setdefault(k, {})[par] = (r["zeta"], r["phi"])
                arms["zeta2"].setdefault(s, {}).setdefault(k, {})[par] = (zg[dom] * il2[dom], r["phi"])
                arms["indep"].setdefault(s, {}).setdefault(k, {})[par] = (zg[dom] * il2[dom], r["phi"] * r["scale"] / sc2[dom])
    fill = lambda d: {s: {k: {par: d[s].get(k, {}).get(par, EMPTY) for par in (0, 1)} for k in "mh"} for s in d}  # noqa: E731
    return fill(sub), {a: fill(d) for a, d in arms.items()}, towers, counts


def p4(full, mods):
    """Independent flux inputs (second_level_arms): zeta2 (zeta from level 2), indep (phi normalised by level 2 and zeta
    from level 2), each against the baseline on the same rows."""
    sub, arms, towers, counts = second_level_arms(full)
    res = {"towers": towers, "row_counts": counts}
    print("P4 towers with a second flux level", towers, flush=True)
    print("P4 row counts", counts, flush=True)
    for arm, d in arms.items():
        res[arm] = compare(f"P4-{arm}", sub, d, mods)
    return res


# ---------------- P8 (round 8)
J3_FREE = {"stable": "pr0 + a_inf*z + (a0 - a_inf)*z/(1 + z/zc)", "unstable": "pr0*(1 + 16*x)**-0.5",
           "params": {"a0": [4.0, 0.0, 99.0], "a_inf": [0.5, 0.0, 99.0], "zc": [1.0, 0.01, 99.0], "pr0": [1.0, 0.0, 9.0]}}
N_SHAPE_BOOT = 500  # vote H3


def stable_heat(data):
    """Keep only stable heat rows (round2 layout); momentum emptied, so fits and scores see stable heat only."""
    out = {}
    for s, v in data.items():
        out[s] = {"m": {0: EMPTY, 1: EMPTY}, "h": {}}
        for par in (0, 1):
            z, ph = v["h"][par]
            sel = r2.side(z) > 0 if len(z) else np.zeros(0, bool)
            out[s]["h"][par] = (z[sel], ph[sel])
    return out


def score_fn(fn, data):
    """Even-day per-tower log-RMSE of a predictor fn(zeta) on the stable heat panel. Every prediction must be finite and
    positive, so every predictor is scored on the same rows (those with phi_obs > 0, round2.log_rmse sign rule)."""
    out = {}
    for s, v in data.items():
        z, ph = v["h"][0]
        if len(z) >= MIN:
            pr = fn(z)
            if not (np.isfinite(pr).all() and (pr > 0).all()):
                raise ValueError(f"invalid prediction at {s}")
            out[s] = r2.log_rmse(ph, pr)
    return out


def kappa_phi(name):
    """Standard scheme on the cache's kappa scale, as the benchmark: phi_obs*s vs phi(s*zeta) <=> phi_obs vs phi(s*zeta)/s."""
    s = sf.SCHEMES[name][2] / sf.KAPPA
    return lambda z: sf.phi(name, "h", s * z) / s


def fit_score(spec, data, restrict=None):
    """Odd-day fit, even-day stable-heat scores; (params, diag, scores, screen pass)."""
    p, diag = r2.fit(spec, "h", data, MIN, restrict=restrict)
    if not diag.get("success"):
        return p, diag, {}, False
    fj = r2.jax.jit(r2.build(spec)[0])
    sc = score_fn(lambda z: r2.predict(fj, z, p), data)
    return p, diag, sc, bool(r2.screen(spec, p, "h")["pass"])


def merge_eras(data):
    """One block per physical tower (Cardington eras concatenated), so r2.fit weights each physical tower once."""
    out = {}
    for s, v in data.items():
        t = phys(s)
        if t not in out:
            out[t] = {"m": {0: EMPTY, 1: EMPTY}, "h": {par: v["h"][par] for par in (0, 1)}}
        else:
            out[t]["h"] = {par: tuple(np.concatenate([a, b]) for a, b in zip(out[t]["h"][par], v["h"][par])) for par in (0, 1)}
    return out


def shape_boot(arms, rng):
    """Paired physical-tower bootstrap of the free-J3 heat fit on both arms: differences zeta2 - zeta1 of a0, a_inf, zc, pr0."""
    merged = {arm: merge_eras(d) for arm, d in arms.items()}
    # pool: physical towers that contribute odd-day rows to the fit (identical in both arms, vote H2)
    towers = sorted(t for t, v in merged["zeta1"].items() if len(v["h"][1][1]) and (v["h"][1][1] > 0).sum() >= MIN)
    draws = []
    for _ in range(N_SHAPE_BOOT):
        pick = rng.choice(towers, len(towers))  # one draw, used by both arms (paired)
        fits = {}
        for arm in arms:
            d = {f"{t}#{i}": merged[arm][t] for i, t in enumerate(pick)}
            p, diag = r2.fit(J3_FREE, "h", d, MIN)
            fits[arm] = p if diag.get("success") else np.full(4, np.nan)
        draws.append(np.r_[fits["zeta1"], fits["zeta2"]])
    return np.array(draws)


def p8(full, bench):
    """Round 8: stable heat refitted with zeta from the second sonic (identical rows in both arms, vote H2)."""
    sub, arms2, towers, counts = second_level_arms(full)
    arms = {"zeta1": stable_heat(sub), "zeta2": stable_heat(arms2["zeta2"])}
    j3 = bench["global_fit"]["J3"]
    j3h = {"stable": f"pr0 + {j3['a_inf']!r}*z + ({j3['a0']!r} - {j3['a_inf']!r})*z/(1 + z/{j3['zc']!r})",
           "unstable": "pr0*(1 + 16*x)**-0.5", "params": {"pr0": [1.0, 0.0, 9.0]}}  # vote H4: momentum shape held
    cands = [c for f in ("round2/cand_r1.json", "round2/cand_r2.json") for c in json.load(open(f"{B}/coscientist/{f}")) if c["kind"] == "h"]
    cands += [c for c in json.load(open(f"{B}/coscientist/round4/cand_r4.json")) if c["kind"] == "h" and c.get("restrict") == "stable"]
    res = {"towers": sorted(s for s in arms["zeta1"] if len(arms["zeta1"][s]["h"][0][0]) >= MIN), "counts": counts,
           # rows of the stable-heat mask and those entering log-RMSE / the log fit (phi_obs > 0); identical in both arms
           "obs_rows": {f"{s}|{par}": {"mask": int(len(v["h"][par][1])), "phi_positive": int((v["h"][par][1] > 0).sum())}
                        for s, v in arms["zeta1"].items() for par in (0, 1)}}
    print("P8 towers with >= MIN even-day stable heat rows", res["towers"], flush=True)
    for arm, data in arms.items():
        out = {}
        pj, dj, sj, _ = fit_score(j3h, data)
        if not sj:
            raise RuntimeError(f"P8 {arm}: J3 heat fit failed {dj}")
        out["J3"] = {"params": {"pr0": float(pj[0])}, "scores": sj}
        pf, df = r2.fit(J3_FREE, "h", merge_eras(data), MIN)  # shape point estimate: one unit per physical tower, as the bootstrap
        if not df.get("success"):
            raise RuntimeError(f"P8 {arm}: free J3 shape fit failed {df}")
        fj = r2.jax.jit(r2.build(J3_FREE)[0])
        sfree, okf = score_fn(lambda z: r2.predict(fj, z, pf), data), bool(r2.screen(J3_FREE, pf, "h")["pass"])
        out["J3_free"] = {"params": dict(zip(J3_FREE["params"], map(float, pf))), "fit": df, "screen_pass": okf, "scores": sfree}
        for c in cands:
            try:
                p, diag, sc, ok = fit_score(c, data, restrict=c.get("restrict"))
            except Exception as e:  # a candidate that does not evaluate (or predicts nonfinite/nonpositive) is recorded, not dropped
                out[c["name"]] = {"error": repr(e)}
                continue
            stable_used = r2.build(c)[2]["stable"]
            unident = [n for n in c["params"] if n not in stable_used]  # unidentified on stable rows; values arbitrary
            scr = r2.screen(c, p, "h") if diag.get("success") else {}
            out[c["name"]] = {"params": dict(zip(c["params"], map(float, p))), "fit_success": bool(diag.get("success")), "scores": sc,
                              "params_not_on_stable_side": unident,
                              "screen_stable_side": bool(scr) and all(scr[k] for k in scr if k.startswith("stable_") and isinstance(scr[k], bool)),
                              "screen_pass": (ok if not unident else None)}  # two-sided verdict unavailable when it depends on unidentified params
            if not diag.get("success"):
                print("P8", arm, c["name"], "fit failed", diag, flush=True)
        for name in sf.SCHEMES:
            try:
                out[name] = {"scores": score_fn(kappa_phi(name), data)}
            except ValueError as e:  # recorded under the scheme and arm, the other results stay available
                out[name] = {"error": repr(e)}
        ref = out["J3"]["scores"]
        for name, e in out.items():
            if "scores" in e and e["scores"]:
                missing = sorted(set(ref) - set(e["scores"]))
                e["vs_J3"] = summary({s: e["scores"][s] - ref[s] for s in ref if s in e["scores"]})
                e["missing_towers"] = missing
                # voted rule on the unrounded CI and complete matched support; smoothness screen reported separately
                e["winner"] = bool(e["vs_J3"].get("n") and e["vs_J3"]["ci95_raw"][1] < 0 and not missing and e["vs_J3"]["n_nonfinite"] == 0)
                print("P8", arm, name, e.get("params"), e["vs_J3"], "missing", missing, "WINNER" if e["winner"] else "", flush=True)
        res[arm] = out
    # the same predictor scored on both arms: does switching zeta change each scheme's error?
    res["zeta2_minus_zeta1"] = {}
    for name in res["zeta1"]:
        a, b = res["zeta1"][name].get("scores", {}), res["zeta2"][name].get("scores", {})
        bad = sorted(t for t in res["towers"] if not (t in a and t in b and np.isfinite(a[t]) and np.isfinite(b[t])))
        res["zeta2_minus_zeta1"][name] = summary({t: b[t] - a[t] for t in res["towers"]}) if not bad else {"unavailable": bad}
    print("P8 zeta2 - zeta1 per scheme (own fits)", res["zeta2_minus_zeta1"], flush=True)
    # shape: free J3 on both arms, paired physical-tower bootstrap (votes H1, H3)
    point = np.r_[[res["zeta1"]["J3_free"]["params"][k] for k in J3_FREE["params"]], [res["zeta2"]["J3_free"]["params"][k] for k in J3_FREE["params"]]]
    draws = shape_boot(arms, np.random.default_rng(0))
    ok = np.isfinite(draws).all(1)
    names = list(J3_FREE["params"])
    shape = {"valid_draws": int(ok.sum()), "n_draws": len(draws)}
    pct = lambda x: np.percentile(x, [2.5, 97.5]).round(4).tolist() if len(x) else None  # noqa: E731  no valid draw: CI unavailable
    for i, n in enumerate(names):
        shape[n] = {"zeta1": float(point[i]), "zeta2": float(point[4 + i]), "zeta1_ci95": pct(draws[ok, i]), "zeta2_ci95": pct(draws[ok, 4 + i]),
                    "diff": float(point[4 + i] - point[i]), "diff_ci95": pct(draws[ok, 4 + i] - draws[ok, i])}
    res["shape"] = shape
    print("P8 shape (free J3 on stable heat; a0 near-neutral slope, a_inf large-zeta slope)", shape, flush=True)
    return res


# ---------------- P9 (round 9): instrument checks, votes I and J
SND = 0.51  # Schotanus et al. 1983: sonic temperature ~ T (1 + 0.51 q)
HUMID_MAX_ABS_H = 20.0  # vote I5 near-neutral window for the humidity test [W/m2]
GATE_DAY_MOD4 = 0  # solar variance gate uses even days with day % 4 == 0; a corrected tower is scored only on day % 4 == 2
MIN_VALID_BOOT = 0.95  # round-6 vote B2: share of bootstrap draws that must be identified
# H provenance from the loader notes (load_towers_d.py, load_towers_e.py): already Schotanus-corrected, or known raw sonic
KNOWN_SND_CORRECTED = {"ascos", "sheba", "liaise_cendrosa", "cardington_flux10m", "cardington_flux2m", "netheravon",
                       # standard processing applies the sonic humidity correction: KNMI Cabauw (TR-384), Falkenberg
                       # (EddyPro), ICOS ETC Level 2 (Sabbatini et al. 2018 protocol)
                       "cabauw", "falkenberg_2021", "icos_fr_aur", "icos_fr_gri", "icos_fr_lus", "icos_fr_tou",
                       # CHATS (Bonan et al. 2018 processing), N-ICE2015 (Walden et al. 2017)
                       "chats", "nice2015"}
KNOWN_UNCORRECTED = {"summit"}
# ARM NSA and SGP merge ECOR streams, one of which is already humidity-corrected (load_towers_a.NSA_STREAMS,
# arm_sgp_downloader dataset_builder surface streams); provenance per row is not kept, so their H is never corrected again
MIXED_PROVENANCE = {"arm_nsa", "arm_sgp"}


def day_block_ci(fun, day, n=None):
    """95% CI of fun(row_weights) under a day-block bootstrap; fun takes per-row integer weights and returns NaN when the
    draw does not identify the quantity. None unless at least MIN_VALID_BOOT of the draws are identified."""
    n = n or r2.N_BOOT
    days = np.unique(day)
    pos = np.searchsorted(days, day)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n):
        cnt = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
        v = fun(cnt[pos])
        if np.isfinite(v):
            vals.append(v)
    ok = len(vals) >= MIN_VALID_BOOT * n
    return (np.percentile(vals, [2.5, 97.5]).tolist() if ok else None), len(vals)


def wls(y, X, w):
    """Weighted least squares coefficients (w >= 0 integer bootstrap weights); NaN unless the weighted design has full rank."""
    sw = np.sqrt(w)
    A = X * sw[:, None]
    if np.linalg.matrix_rank(A) < X.shape[1]:
        return np.full(X.shape[1], np.nan)
    coef, *_ = np.linalg.lstsq(A, y * sw, rcond=None)
    return coef


def tower_inputs(s):
    """Raw (not offset-corrected) differences of the tower's scored heat and momentum pairs, keyed like the cache
    (cache pair index = position in the offset-corrected pair list of that day parity), lowest-level fluxes, table fields."""
    ds = fs.open_site(f"{TABLES}/{s}.nc")
    raw, flux = sf.site_pairs(ds, MIN_USTAR, offset_correct=False, max_zg=MAX_ZG)
    raw_by_key = {k: {p["key"]: p for p in raw[k]} for k in raw}
    ids = {par: {k: [p["key"] for p in sf.site_pairs(ds, MIN_USTAR, offset_correct=True, max_zg=MAX_ZG, day_parity=par)[0][k]] for k in "mh"}
           for par in (0, 1)}
    low = fs.lowest_flux_level(ds)
    t = ds.time.values.astype(float)  # open_site keeps epoch seconds, as the cache
    tab = {"time": t, "le": ds.le.values[:, low].astype(float), "le_buoy": ds.le.values[:, low].astype(float), "t_flux": ds.t_flux.values[:, low].astype(float),
           "p": ds.pressure.values.astype(float), "wind": np.where(ds.wind.values <= fs.MAX_WIND, ds.wind.values, np.nan).astype(float),
           "z_u": ds.z_u.values.astype(float), "lat": float(ds.attrs["latitude"]), "lon": float(ds.attrs["longitude"]),
           "avg_min": float(ds.attrs["averaging_minutes"]), "attrs": dict(ds.attrs), "d": float(fs.displacement(ds))}
    ds.close()
    if s == "mosaic_metcity":  # the table puts every Licor LE at 2 m; keep only rows whose Licor sat at the heat-flux level
        tab["le"] = np.where(lb.mosaic_licor_level(t) == low, tab["le"], np.nan)  # test and correction only; buoyancy keeps le_buoy as the cache
    scored = {k: [raw_by_key[k][key] for key in dict.fromkeys(ids[0][k] + ids[1][k])] for k in "mh"}  # scored pairs, raw arrays
    return scored, raw_by_key, ids, flux, tab, np.floor(t / sf.SECONDS_PER_DAY)


def cache_rows(rows, tab_time):
    """Index of each cache row in the table (exact time match)."""
    i = np.searchsorted(tab_time, rows["time"])
    assert np.array_equal(tab_time[np.clip(i, 0, len(tab_time) - 1)], rows["time"])
    return i


def pair_of(rows, kk, key, raw_by_key, kind, i):
    """Rows of cache pair kk, checked against the raw pair `key` by height at every row."""
    m = rows["pair"] == kk
    p = raw_by_key[kind][key]
    assert np.allclose(p["z1"][i[m]], rows["z1"][m]) and np.allclose(p["z2"][i[m]], rows["z2"][m]), (key, kind)
    return m, p


def sun_proxy(tab, z_lower):
    """Vote I1/I2: G = max(cos zenith, 0) / (1 + U/(1 m/s)) at the middle of the averaging period, U at the wind level
    nearest the pair's lower temperature sensor at each row (heights move with snow at some towers); NaN without one."""
    from legoesm.atmosphere.physics.radiation.solar import cos_zenith_angle
    mid = np.round(tab["time"] - 30.0 * tab["avg_min"]).astype(np.int64).astype("datetime64[s]")
    doy = (mid.astype("datetime64[D]") - mid.astype("datetime64[Y]")).astype(float) + 1.0
    yr = mid.astype("datetime64[Y]").astype(int) + 1970
    leap = (yr % 4 == 0) & ((yr % 100 != 0) | (yr % 400 == 0))
    doy = np.where(leap & (doy > 60), doy - 1.0, np.where(leap & (doy == 60), 59.5, doy))  # no-leap calendar of the solar routine; 29 Feb halfway
    hour = (mid - mid.astype("datetime64[D]")).astype(float) / 3600.0
    cz = np.asarray(cos_zenith_angle(np.deg2rad(tab["lat"]), np.deg2rad(tab["lon"]), doy, hour))
    if tab["z_u"].shape[1] == 0:  # heat-only table: no ventilation estimate, proxy unavailable
        return np.full(len(tab["time"]), np.nan)
    zrow = np.where(np.isfinite(tab["z_u"]), tab["z_u"], np.nanmedian(tab["z_u"], axis=0))  # a missing height record keeps the sensor's usual height
    dist = np.abs(zrow - z_lower[:, None])
    dist = np.where(np.isfinite(dist), dist, np.inf)  # nearest level by height alone; its wind missing -> proxy unavailable
    j = np.argmin(dist, axis=1)
    u = np.where(np.isfinite(dist[np.arange(len(j)), j]), tab["wind"][np.arange(len(j)), j], np.nan)
    return np.maximum(cz, 0.0) / (1.0 + u)


# drifting sea-ice stations: positions per time are not in the tables, and a fixed position misplaces local solar time
DRIFTING = {"ao2018", "ascos", "mosaic_metcity", "nice2015", "sheba"}


def solar_test(p, flux, tab, day):
    """Vote I1/I3: odd-day near-neutral (flux-selected) raw difference = a + b G; pass needs the day-block CI of b to
    exclude 0 with >= MIN_DAYS days and the even-day near-neutral variance to drop when b G is removed. Returns the
    result, G, and the even-day gate rows (excluded from the rescore so the gate and the score never share rows)."""
    g = sun_proxy(tab, p["z1"] + tab["d"])
    nn = flux["good"] & (np.abs(flux["h"]) < fs.OFFSET_MAX_ABS_H) & (flux["ustar"] > fs.OFFSET_MIN_USTAR) & np.isfinite(p["diff"]) & np.isfinite(g)
    odd, even = nn & (day % 2 == 1), nn & (day % 4 == GATE_DAY_MOD4)  # gate on one half of the even days only
    res = {"rows_odd": int(odd.sum()), "days_odd": int(len(np.unique(day[odd]))), "daytime_frac": float(np.mean(g[odd] > 0)) if odd.any() else None}
    if odd.sum() < MIN_ROWS or res["days_odd"] < MIN_DAYS:
        res["testable"] = False
        return res, g, even
    X = np.c_[np.ones(odd.sum()), g[odd]]
    y = p["diff"][odd]
    b = float(wls(y, X, np.ones(len(y)))[1])
    ci, nb = day_block_ci(lambda w: wls(y, X, w)[1], day[odd])
    var0 = float(np.var(p["diff"][even])) if even.sum() > 1 else np.nan
    var1 = float(np.var(p["diff"][even] - b * g[even])) if even.sum() > 1 and np.isfinite(b) else np.nan
    res.update(testable=bool(np.isfinite(b)), slope_K=b, ci95=ci, valid_draws=nb, even_rows=int(even.sum()), even_var=var0, even_var_corrected=var1,
               passes=bool(ci is not None and (ci[0] > 0 or ci[1] < 0) and np.isfinite(var1) and var1 < var0))
    return res, g, even


def humid_test(p, flux, tab, day):
    """Vote I5: odd-day rows with |H| < HUMID_MAX_ABS_H, u* > OFFSET_MIN_USTAR: raw difference = a + b H + c LE.
    Uncorrected sonic H predicts c/b = -SND c_p T / L_v. Unidentified draws (rank-deficient design or |b| ~ 0) are NaN."""
    from legoesm import constants
    sel = flux["good"] & (np.abs(flux["h"]) < HUMID_MAX_ABS_H) & (flux["ustar"] > fs.OFFSET_MIN_USTAR) & np.isfinite(p["diff"]) \
        & np.isfinite(tab["le"]) & np.isfinite(tab["t_flux"]) & (day % 2 == 1)
    res = {"rows_odd": int(sel.sum()), "days_odd": int(len(np.unique(day[sel])))}
    if sel.sum() < MIN_ROWS or res["days_odd"] < MIN_DAYS:
        res["testable"] = False
        return res
    X = np.c_[np.ones(sel.sum()), flux["h"][sel], tab["le"][sel]]
    y = p["diff"][sel]

    def ratio(w):
        c = wls(y, X, w)
        return c[2] / c[1] if np.isfinite(c).all() and c[1] != 0 else np.nan
    r = float(ratio(np.ones(len(y))))
    ci, nb = day_block_ci(ratio, day[sel])
    ci_b, _ = day_block_ci(lambda w: wls(y, X, w)[1], day[sel])  # the denominator must be identified (b excludes 0)
    pred = float(np.mean(-SND * constants.c_pd * tab["t_flux"][sel] / constants.L_v))  # latent-ok: follow-up: use tower flux temperature for LE conversion
    b_ok = ci_b is not None and (ci_b[0] > 0 or ci_b[1] < 0)
    res.update(testable=True, identified=bool(np.isfinite(r)), c_over_b=r, ci95=ci, valid_draws=nb, predicted=pred, b_ci95=ci_b,
               passes=bool(b_ok and ci is not None and (ci[0] > 0 or ci[1] < 0) and ci[0] <= pred <= ci[1]))
    return res


def cup_test(scored, flux, tab, day, populated):
    """Vote J2: odd-day near-neutral (flux-selected, as windfix) log(U_k/U_ref) on (u*/U_ref)^2 for every scored wind level
    against the lowest; day-block CI of the slope."""
    zu = np.nanmedian(tab["z_u"], axis=0)
    chans = {int(c) for p in scored["m"] if p["key"] in populated for c in p["levels"]}  # wind channels of pairs with cache rows
    levels = sorted(chans, key=lambda c: (zu[c], c))  # reference = lowest sensor by median height
    if len(levels) < 2:
        return {"testable": False, "reason": "fewer than two scored wind levels"}
    ref = levels[0]
    nn = flux["good"] & (np.abs(flux["h"]) < fs.OFFSET_MAX_ABS_H) & (flux["ustar"] > fs.OFFSET_MIN_USTAR) & (day % 2 == 1)
    res = {}
    for k in levels[1:]:
        u1, u2 = tab["wind"][:, ref], tab["wind"][:, k]
        sel = nn & np.isfinite(u1) & np.isfinite(u2) & (u1 > 0) & (u2 > 0)
        name = f"ch{ref}:{zu[ref]:.4g}-ch{k}:{zu[k]:.4g}"
        if sel.sum() < MIN_ROWS or len(np.unique(day[sel])) < MIN_DAYS:
            res[name] = {"testable": False, "rows": int(sel.sum()), "days": int(len(np.unique(day[sel])))}
            continue
        x, y = (flux["ustar"][sel] / u1[sel]) ** 2, np.log(u2[sel] / u1[sel])
        X = np.c_[np.ones(len(x)), x]
        b = float(wls(y, X, np.ones(len(y)))[1])
        ci, nb = day_block_ci(lambda w: wls(y, X, w)[1], day[sel])
        res[name] = {"testable": ci is not None, "slope": b, "ci95": ci, "rows": int(sel.sum()), "x_range": [float(x.min()), float(x.max())],
                     "negative": bool(ci is not None and ci[1] < 0), "includes_0": bool(ci is not None and ci[0] <= 0 <= ci[1])}
    return res


def cup_decision(cup):
    """Vote J2 gate: correct only if every testable cup level is negative, the sonic control includes 0 at every testable
    level, and the wind-ordering rule holds (checked when a correction is built; none is built unless the gate opens)."""
    cups = [t for s, c in cup.items() if "cup" in c["wind_kind"] for t in c.get("test", {}).values() if isinstance(t, dict) and t.get("testable")]
    sonic = [t for s, c in cup.items() if "sonic" in c["wind_kind"] for t in c.get("test", {}).values() if isinstance(t, dict) and t.get("testable")]
    reasons = []
    if not cups:
        reasons.append("no testable cup level")
    elif not all(t["negative"] for t in cups):
        reasons.append("cup slopes not all negative")
    if not sonic:
        reasons.append("no testable sonic control level")
    elif not all(t["includes_0"] for t in sonic):
        signs = sorted({"positive" if t["ci95"][0] > 0 else "negative" for t in sonic if not t["includes_0"]})
        reasons.append(f"sonic control slopes exclude 0 ({', '.join(signs)}): the wind ratio depends on u*/U without cups")
    gate = not reasons
    if gate:
        raise RuntimeError("cup gate open: a correction must be built and checked against the wind-ordering rule before rescoring")
    return {"apply": False, "reasons": reasons}


def p9(full, mods):
    from legoesm import constants
    res = {"solar": {}, "humidity": {}, "cup": {}}
    base = as_data(full)
    solar_var, humid_var, humid_all = {}, {}, {}
    for s, v in full.items():
        scored, raw_by_key, ids, flux, tab, day = tower_inputs(s)
        # (1) solar heating, per scored heat pair
        res["solar"][s], corr, gate_rows = {}, {}, {}
        for p in scored["h"]:
            if s in DRIFTING:
                res["solar"][s][p["key"]] = {"testable": False, "reason": "drifting station, position per time not in the table"}
                continue
            r, g, even = solar_test(p, flux, tab, day)
            res["solar"][s][p["key"]] = r
            if r.get("passes"):
                c = r["slope_K"] * g
                raw0 = np.where(np.isfinite(c), p["diff"], np.nan)
                offs = (_pair_offset(raw0, flux, day % 2 == 1), _pair_offset(raw0 - c, flux, day % 2 == 1))
                r["offsets_ok"] = bool(np.isfinite(offs).all())  # both matched offsets must exist before a correction is registered
                if r["offsets_ok"]:
                    corr[p["key"]], gate_rows[p["key"]] = c, even
        # (3) humidity, per scored heat pair; tower flagged only if every testable pair passes (vote J1)
        hres = {p["key"]: humid_test(p, flux, tab, day) for p in scored["h"]}
        testable = [x for x in hres.values() if x.get("testable")]  # an unavailable CI counts as not passing (vote J1)
        flagged = bool(testable) and all(x["passes"] for x in testable)
        prov = ("corrected" if s in KNOWN_SND_CORRECTED else "mixed" if s in MIXED_PROVENANCE
                else "uncorrected" if s in KNOWN_UNCORRECTED else "unknown")
        res["humidity"][s] = {"pairs": hres, "flagged": flagged, "provenance": prov, "eligible": flagged and prov not in ("corrected", "mixed")}
        # (2) cups only where metadata names the sensor (vote I4)
        kind = res["cup"][s] = {"wind_kind": tab["attrs"].get("wind_kind", "unknown")}
        if "cup" in kind["wind_kind"] or "sonic" in kind["wind_kind"]:
            populated = {ids[par]["m"][kk] for par in (0, 1) if par in v.get("m", {}) for kk in np.unique(v["m"][par]["pair"])}
            kind["test"] = cup_test(scored, flux, tab, day, populated)
        print("P9", s, "solar", {k: (round(x.get("slope_K", np.nan), 4), x.get("ci95"), x.get("passes")) for k, x in res["solar"][s].items()},
              "humidity", prov, "flagged", flagged, {k: (round(x.get("c_over_b", np.nan), 4), x.get("ci95"), round(x.get("predicted", np.nan), 4)) for k, x in hres.items()},
              "cup", kind.get("test"), flush=True)
        if corr:
            solar_var[s] = (raw_by_key, ids, flux, tab, day, corr, gate_rows)
        # missing LE: no moisture term, as the cache's buoyancy flux
        h_c = flux["h"] - np.where(np.isfinite(tab["le"]), SND * constants.c_pd * tab["t_flux"] * tab["le"] / constants.L_v, 0.0)  # latent-ok: follow-up: use tower flux temperature for LE conversion
        if prov not in ("corrected", "mixed") and np.isfinite(tab["le"] * flux["h"]).any():  # never re-correct; no LE, no correction
            humid_all[s] = (raw_by_key, ids, flux, tab, h_c)
            if flagged:
                humid_var[s] = humid_all[s]
    res["cup_decision"] = cup_decision(res["cup"])
    res["solar_corrected_towers"] = sorted(solar_var)
    res["humidity_flagged_towers"] = sorted(s for s, x in res["humidity"].items() if x["flagged"])
    res["humidity_corrected_towers"] = sorted(humid_var)
    print("P9 solar corrections at", res["solar_corrected_towers"], "humidity flagged (any provenance)",
          {s: res["humidity"][s]["provenance"] for s in res["humidity_flagged_towers"]},
          "humidity corrected (flagged, not already SND-corrected)", res["humidity_corrected_towers"], "cups", res["cup_decision"], flush=True)
    if solar_var:
        res["solar_rescore"] = rescore_solar(full, base, solar_var, mods)
    for arm, var in (("humidity_primary", humid_var), ("humidity_all_sensitivity", humid_all)):
        if var:
            res[arm] = rescore_humid(full, base, var, mods, arm)
    return res


def _pair_offset(raw, flux, odd, h=None):
    return fs.neutral_offset(np.where(odd, raw, np.nan), flux["h"] if h is None else h, flux["ustar"])


def _keep_report(rows, ids_k, s, k, par, keep, phi_var, phi_base=None):
    """Per pair and regime: cache rows, rows kept in both arms, rows entering log-RMSE (phi > 0 in both arms)."""
    out = {}
    pos = keep & ((rows["phi"] if phi_base is None else phi_base) > 0) & (phi_var > 0)
    for regime, sg in (("stable", rows["zeta"] > 0), ("unstable", rows["zeta"] < 0)):
        # the scorer uses even days only and needs MIN kept rows per tower and regime
        panel_scored = par == 0 and (keep & sg).sum() >= MIN
        for kk, key in enumerate(ids_k):
            mm = (rows["pair"] == kk) & sg
            if mm.any():
                out[f"{s}|{k}|{par}|{key}|{regime}"] = {"rows": int(mm.sum()), "kept": int((mm & keep).sum()),
                                                        "scored": int((mm & pos).sum()) if panel_scored else 0}
    populated = set(np.unique(rows["pair"]).tolist())
    assert populated <= set(range(len(ids_k))), (s, k, par, populated)  # every populated cache pair id resolves
    return out


def rescore_solar(full, base, var_in, mods):
    """Heat phi with b G removed from the raw difference and the odd-day neutral offset recomputed; zeta unchanged.
    Rows: both phi finite and positive, and no row of a solar gate day (day % 4 == GATE_DAY_MOD4) for ANY pair of a
    corrected tower, so gate and score never share a UTC day; identical in both arms. The baseline of a corrected tower is
    therefore its reduced population, not the benchmark's."""
    b2, v2 = {s: {k: dict(base[s][k]) for k in "mh"} for s in base}, {s: {k: dict(base[s][k]) for k in "mh"} for s in base}
    counts = {}
    for s, (raw_by_key, ids, flux, tab, day, corr, gate_rows) in var_in.items():
        odd = day % 2 == 1
        for par in (0, 1):
            if par not in full[s].get("h", {}):
                continue
            rows = full[s]["h"][par]
            i = cache_rows(rows, tab["time"])
            phi_base, phi_new = rows["phi"].copy(), rows["phi"].copy()
            gate = np.floor(rows["time"] / sf.SECONDS_PER_DAY) % 4 == GATE_DAY_MOD4  # gate days never scored, any pair of the tower
            for kk, key in enumerate(ids[par]["h"]):
                m, p = pair_of(rows, kk, key, raw_by_key, "h", i)
                assert np.allclose(p["diff"][i[m]] - _pair_offset(p["diff"], flux, odd), rows["diff"][m], rtol=1e-9, atol=1e-9), (s, key)
                if key not in corr:
                    continue
                # both offsets from the same calibration rows (finite G), so the arms differ only by the correction
                raw0 = np.where(np.isfinite(corr[key]), p["diff"], np.nan)
                raw_c = raw0 - corr[key]
                den = np.log(rows["z2"][m] / rows["z1"][m]) * rows["scale"][m] / sf.KAPPA  # phi = kappa diff / (ln(z2/z1) scale)
                assert np.allclose(rows["diff"][m] / den, rows["phi"][m], rtol=1e-9, atol=1e-12), (s, key)
                phi_base[m] = (raw0[i[m]] - _pair_offset(raw0, flux, odd)) / den
                phi_new[m] = (raw_c[i[m]] - _pair_offset(raw_c, flux, odd)) / den
            keep = np.isfinite(phi_base) & np.isfinite(phi_new) & (phi_base > 0) & (phi_new > 0) & ~gate
            counts.update(_keep_report(rows, ids[par]["h"], s, "h", par, keep, phi_new, phi_base))
            b2[s]["h"][par] = (rows["zeta"][keep], phi_base[keep])
            v2[s]["h"][par] = (rows["zeta"][keep], phi_new[keep])
    print("P9-solar rows kept", counts, flush=True)
    heat = {m: {"h": mods[m]["h"]} for m in mods}
    return {"rows": counts, "scores": compare("P9-solar", b2, v2, heat, towers=set(var_in))}


def rescore_humid(full, base, var_in, mods, name):
    """H -> H - SND c_p T LE / L_v at the lowest flux level: theta*, the heat offset selection, 1/L and zeta recomputed for
    every pair; rows kept in both arms only inside both domains, with zeta of the same sign and finite positive phi."""
    from legoesm import constants
    b2, v2 = {s: {k: dict(base[s][k]) for k in "mh"} for s in base}, {s: {k: dict(base[s][k]) for k in "mh"} for s in base}
    dz, counts = {}, {}
    for s, (raw_by_key, ids, flux, tab, h_c) in var_in.items():
        odd = np.floor(tab["time"] / sf.SECONDS_PER_DAY) % 2 == 1
        inv_l_c = 1.0 / fs.obukhov_length(flux["ustar"], fs.buoyancy_flux(h_c, tab["le_buoy"], tab["t_flux"], tab["p"]), tab["t_flux"])
        clean_c = fs.clean_flux({"ustar": flux["ustar"], "h": h_c, "le": tab["le_buoy"], "t_flux": tab["t_flux"]}, MIN_USTAR)  # benchmark QC on corrected H
        for k in "mh":
            for par in (0, 1):
                if par not in full[s].get(k, {}):
                    continue
                rows = full[s][k][par]
                i = cache_rows(rows, tab["time"])
                zeta_c = np.sqrt(rows["z1"] * rows["z2"]) * inv_l_c[i]
                phi_new = rows["phi"].copy()
                for kk, key in enumerate(ids[par][k]):
                    m, p = pair_of(rows, kk, key, raw_by_key, k, i)
                    if k == "h" and m.any():
                        off0, off1 = _pair_offset(p["diff"], flux, odd), _pair_offset(p["diff"], flux, odd, h=h_c)
                        assert np.allclose(p["diff"][i[m]] - off0, rows["diff"][m], rtol=1e-9, atol=1e-9), (s, key)
                        theta_c = -(h_c[i[m]] / (rows["rho"][m] * constants.c_pd)) / rows["ustar"][m]
                        phi_new[m] = rows["phi"][m] * (p["diff"][i[m]] - off1) / rows["diff"][m] * rows["scale"][m] / theta_c
                keep = np.isfinite(zeta_c) & (np.sign(zeta_c) == np.sign(rows["zeta"])) & (np.abs(rows["z2"] * inv_l_c[i]) < sf.ZETA_DOMAIN) & clean_c[i]
                keep &= np.isfinite(phi_new) & (rows["phi"] > 0) & (phi_new > 0)
                if k == "h":
                    keep &= np.abs(zeta_c) >= fs.MIN_HEAT_ABS_ZETA
                counts.update(_keep_report(rows, ids[par][k], s, k, par, keep, phi_new))
                b2[s][k][par] = (rows["zeta"][keep], rows["phi"][keep])
                v2[s][k][par] = (zeta_c[keep], phi_new[keep])
                nz = keep & (rows["zeta"] != 0) & (zeta_c != 0)
                if par == 0 and nz.any():
                    dz[f"{s}|{k}"] = {"median_log_ratio": float(np.median(np.log(np.abs(zeta_c[nz] / rows["zeta"][nz])))), "rows": int(nz.sum())}
    print(f"P9-{name} rows kept", counts, flush=True)
    print(f"P9-{name} median log(|zeta_corrected/zeta|) per tower and kind", dz, flush=True)
    return {"rows": counts, "zeta_change_median_log": dz, "scores": compare(f"P9-{name}", b2, v2, mods, towers=set(var_in))}


HYPOTHESES = ("p1", "p2", "p4", "p5", "p7", "p8", "p9")


def check_tables():
    """The tables read here (P2 displacement, P4 second level, P5 covariates) must be the ones the cache was built from."""
    import hashlib
    man = MANIFEST
    if hashlib.sha256(open(NPZ, "rb").read()).hexdigest() != man["sha256"]:
        raise SystemExit("ERROR cache digest differs from its manifest")
    for key in ("min_ustar", "max_zg"):  # the cache settings must be the benchmark's
        if float(man[key]) != float(json.load(open(BENCH))["args"][key]):
            raise SystemExit(f"ERROR cache {key} {man[key]} differs from the benchmark's")
    roster = sorted({k.split("|")[0] for k in np.load(NPZ).files})  # the sites actually in the cache
    if roster != sorted(man["sites"]):
        raise SystemExit(f"ERROR cache roster {roster} differs from the manifest roster")
    missing = sorted(s for s in roster if f"{s}.nc" not in man["table_sha256"])
    if missing:
        raise SystemExit(f"ERROR cache sites without a table digest: {missing}")
    if os.path.abspath(TABLES) != man["tables"]:
        raise SystemExit(f"ERROR tables {TABLES} != cache manifest {man['tables']}")
    for name, sha in man["table_sha256"].items():
        got = hashlib.sha256(open(f"{TABLES}/{name}", "rb").read()).hexdigest()
        if got != sha:
            raise SystemExit(f"ERROR table {name} differs from the cache manifest")
    print("CHECK tables match the cache manifest", len(man["table_sha256"]), flush=True)


def main():
    which = sys.argv[1:] or list(HYPOTHESES)
    unknown = sorted(set(which) - set(HYPOTHESES))
    if unknown:
        raise SystemExit(f"ERROR unknown hypotheses {unknown}")
    check_tables()
    full = load_full(NPZ)
    bench = json.load(open(BENCH))
    if not r2.check(r2.load(NPZ), bench, MIN) <= 1e-6:
        raise SystemExit("ERROR cache does not reproduce the benchmark")
    mods = models(bench)
    self_test(full, mods)
    out_path = os.environ.get("R7_OUT", f"{B}/coscientist/round7/r7_{'_'.join(which)}.json")
    d_rec = {}
    for s in full:
        ds = xr.open_dataset(f"{TABLES}/{s}.nc")
        d_rec[s] = float(fs.displacement(ds))
        ds.close()
    res = {"inputs": {"npz": NPZ, "bench": BENCH, "tables": TABLES}}

    def clean(o):  # strict JSON: nonfinite floats become null
        if isinstance(o, dict):
            return {str(k): clean(x) for k, x in o.items()}
        if isinstance(o, (list, tuple, set)):
            return [clean(x) for x in (sorted(o) if isinstance(o, set) else o)]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, (np.integer, np.bool_)):
            return o.item()
        return o
    for name, fn in (("p1", lambda: p1(full, bench, mods)), ("p2", lambda: p2(full, mods, d_rec)), ("p4", lambda: p4(full, mods)),
                     ("p5", lambda: p5(full, mods)), ("p7", lambda: p7(full, mods)), ("p8", lambda: p8(full, bench)), ("p9", lambda: p9(full, mods))):
        if name in which:
            res[name] = fn()
            json.dump(clean(res), open(out_path, "w"), indent=1, allow_nan=False)
    print("WROTE", out_path)


if __name__ == "__main__":
    main()

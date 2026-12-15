"""Score stable-heat phi_h = J3 * exp(a z/zi) in the round-4 protocol (user, 2026-11-27).

Global fit of log(phi_obs/phi_model) on odd UTC days (per-site block weight 1/sqrt(n), >= 30 rows), per-site log-RMSE on
even days, gain = model - J3 on the same rows, median over sites (per table) + site bootstrap; winner if CI upper < 0.
Forms (vote G V1): B (primary) = pr0 + exp(a eta) (J3 - pr0) on the stable side only; A = J3 * exp(a eta) on both sides
of phi_h, fitted on stable + unstable heat. eta = z_g / zi, rows with eta >= 1 dropped (V4).
Arms: ERA5 zi; sonde zi (existing matcher, +-1.5 h, <= 25 km; a refitted; sonde, ERA5 and J3 scored on one shared mask
with the all-site ERA5 a); null = ERA5 hourly zi shifted by whole hours >= 5 days on its own clock, real and null
both fitted and scored on their common rows, paired per draw. Short records (< 10 d): half-record shift (round-5 C1).
Both forms are continuous at zeta = 0 and nondecreasing in zeta on each side for every a (factor constant in zeta;
B: J3 - pr0 = 0 at zeta = 0 and J3' > 0); checked numerically with relative tolerance.
Prints numbers only, no verdicts.
"""
import json
import numpy as np
import xarray as xr
from scipy.optimize import least_squares

import groups as G  # noqa: E402  pinned PYTHONPATH from the sbatch
import zi_scaling as zs  # noqa: E402  sonde matcher

MIN_COUNT = 30
ETA_MAX = 1.0  # vote G V4
N_NULL = 20  # vote G V3
N_BOOT = 2000
BOUNDS = (-20.0, 20.0)  # same as the old HC_exp form
PR0 = G.J3["pr0"]
ZI_DIR = f"{G.B}/data/zi"
HOUR = 3600.0


def model(form, zeta, eta, a):
    base = G.ref("h", zeta)
    if form == "A":
        return base * np.exp(a * eta)
    return np.where(zeta > 0, PR0 + np.exp(a * eta) * (base - PR0), base)


def lrmse(phi, pred):
    return float(np.sqrt(np.mean(np.log(phi / pred) ** 2)))


def boot(v):
    r = np.random.default_rng(0)
    v = np.asarray(v)
    return np.percentile([np.median(r.choice(v, len(v))) for _ in range(N_BOOT)], [2.5, 97.5]).tolist()


def eta_ok(v, zi):
    eta = v["c"]["zg"] / zi
    return eta, np.isfinite(eta) & (zi > 0) & (eta < ETA_MAX)


def mask(v, zis, parity):
    m = v["c"]["par"] == parity
    for zi in zis:
        m &= eta_ok(v, zi)[1]
    return m


def fit(form, sites, zi_fun, common=()):
    """Global odd-day fit; rows must be valid for zi_fun and every zi in common. (a, at_bound, n_sites)."""
    blocks = []
    for s in sites:
        parts = []
        for p in (("h_stable", "h_unstable") if form == "A" else ("h_stable",)):
            if s in G.PANELS[p]:
                v = G.PANELS[p][s]
                zi = zi_fun(p, s, v)
                m = mask(v, [zi] + [c(p, s, v) for c in common], 1)
                parts.append((v["zeta"][m], eta_ok(v, zi)[0][m], v["phi"][m]))
        if parts:
            z, e, ph = (np.concatenate([x[i] for x in parts]) for i in range(3))
            if len(ph) >= MIN_COUNT:
                blocks.append((z, e, ph))
    if not blocks:
        return None, None, 0

    def res(p):
        return np.concatenate([np.log(ph / model(form, z, e, p[0])) / np.sqrt(len(ph)) for z, e, ph in blocks])
    best = None
    for x0 in (0.0, -5.0, 5.0):
        r = least_squares(res, [x0], bounds=BOUNDS)
        if r.success and (best is None or r.cost < best.cost):
            best = r
    a = float(best.x[0])
    return a, bool(min(abs(a - BOUNDS[0]), abs(a - BOUNDS[1])) < 1e-6), len(blocks)


def gains(form, sites, arms, common):
    """Even-day stable heat on one mask valid for every zi in common. arms: {name: (a, zi_fun)}. Per-site gain vs J3."""
    out = {k: {} for k in arms}
    for s in sites:
        if s not in G.PANELS["h_stable"]:
            continue
        v = G.PANELS["h_stable"][s]
        m = mask(v, [c("h_stable", s, v) for c in common], 0)
        if m.sum() < MIN_COUNT:
            continue
        z, ph = v["zeta"][m], v["phi"][m]
        j3 = lrmse(ph, G.ref("h", z))
        for k, (a, zf) in arms.items():
            out[k][s] = lrmse(ph, model(form, z, eta_ok(v, zf("h_stable", s, v))[0][m], a)) - j3
    return out


def summary(g):
    v = list(g.values())
    if not v:
        return {"n_sites": 0}
    ci = boot(v)
    return {"median_gain": float(np.median(v)), "ci95": ci, "winner_rule": bool(ci[1] < 0), "sites_better": int(sum(x < 0 for x in v)),
            "n_sites": len(v), "per_site": {k: round(x, 4) for k, x in g.items()}}


def smooth_check(form, a):
    zs_ = np.concatenate([-np.logspace(1, -6, 400), [0.0], np.logspace(-6, 1, 400)])
    ok = True
    for eta in (0.003, 0.03, 0.1, 0.3, 0.9):
        ph = model(form, zs_, np.full(zs_.shape, eta), a)
        left, right = (model(form, np.array([x]), np.array([eta]), a)[0] for x in (-1e-300, 1e-300))  # one-sided limits
        tol = 1e-9 * np.abs(ph[:-1])
        ok &= bool(abs(left - right) <= 1e-9 * max(abs(left), 1.0) and np.all(np.diff(ph) >= -tol))
    return ok


def main():
    _, extras = G.build_panels()
    sites = sorted(set(G.PANELS["h_stable"]) | set(G.PANELS["h_unstable"]))
    avg = {s: int(xr.open_dataset(f"{G.B}/data/flux_profile/{s}.nc").attrs["averaging_minutes"]) for s in sites}
    mid = lambda s, v: v["c"]["tt"] - avg[s] * 30  # noqa: E731  table time = interval end
    bench = json.load(open(f"{G.B}/out/standard_benchmark_v7.json"))
    diffs = []
    for s, v in G.PANELS["h_stable"].items():  # data pipeline vs benchmark, all panel rows (no zi cut)
        m = v["c"]["par"] == 0
        ref = bench["sites"].get(s, {}).get("offset_corrected", {}).get("h_stable", {}).get("J3_global", {}).get("gradient", {}).get("log_rmse", np.nan)
        if m.sum() >= MIN_COUNT and np.isfinite(ref):
            diffs.append(abs(lrmse(v["phi"][m], G.ref("h", v["zeta"][m])) - ref))
    print("CHECK J3 even-day reproduction max|ours-bench|", max(diffs), "over", len(diffs), "sites", flush=True)

    era5 = lambda p, s, v: v["c"]["zi"]  # noqa: E731
    sonde_path = {s: zs.sonde_file(s, ZI_DIR) for s in sites}
    sonde_sites = [s for s in sites if sonde_path[s]]
    cache = {}

    def sonde(p, s, v):
        if (p, s) not in cache:
            cache[(p, s)] = zs.sonde_zi(sonde_path[s], mid(s, v).astype(np.int64))
        return cache[(p, s)]
    hourly = {}
    for s in sites:
        e = xr.open_dataset(f"{ZI_DIR}/{s}_era5.nc", decode_times=False)
        ht, zh = e.hour_time.values.astype(np.int64).astype(float), e.zi_hourly.values.astype(float)
        assert np.all(np.diff(ht) == HOUR), s
        hourly[s] = (ht, zh)
    lag_rng = np.random.default_rng(1)
    lags = []  # drawn once, shared by both forms (paired)
    for _ in range(N_NULL):
        d = {}
        for s in sites:
            n = len(hourly[s][0])
            lo, hi = int(5 * 24), n - int(5 * 24)
            d[s] = HOUR * (lag_rng.integers(lo, hi + 1) if hi >= lo else n // 2)
        lags.append(d)

    def shifted_fun(lag):
        def f(p, s, v):
            ht, zh = hourly[s]
            n = len(ht)
            x = np.mod((mid(s, v) + lag[s] - ht[0]) / HOUR, n)
            i0 = np.floor(x).astype(int)
            w = x - i0
            return (1 - w) * zh[i0] + w * zh[(i0 + 1) % n]  # NaN brackets propagate; seam wraps to the record start
        return f
    out = {"protocol": "odd fit, even score, stable heat, eta < 1, per-table sites", "primary_form": "B", "forms": {}}
    for form in ("B", "A"):
        a_e, bd, nf = fit(form, sites, era5)
        r = {"era5": {"a": a_e, "a_at_bound": bd, "fit_sites": nf, "smooth_rule_pass": smooth_check(form, a_e),
                      **summary(gains(form, sites, {"m": (a_e, era5)}, [era5])["m"])}}
        a_s, bs, ns = fit(form, sonde_sites, sonde)  # all sonde-eligible odd rows; shared mask only in scoring
        g = gains(form, sonde_sites, {"sonde": (a_s, sonde), "era5": (a_e, era5)}, [era5, sonde]) if a_s is not None else {}
        r["sonde"] = {"a": a_s, "a_at_bound": bs, "fit_sites": ns, "smooth_rule_pass": smooth_check(form, a_s) if a_s is not None else None,
                      "sonde_model": summary(g.get("sonde", {})), "era5_model_same_rows": summary(g.get("era5", {}))}
        draws = []
        real0 = shifted_fun({s: 0.0 for s in sites})  # same hourly interpolator at zero lag (moving platforms included)
        for i, lag in enumerate(lags):
            sh = shifted_fun(lag)
            a_n, _, _ = fit(form, sites, sh, common=(real0,))
            a_r, _, _ = fit(form, sites, real0, common=(sh,))
            if a_n is None or a_r is None:
                draws.append({"valid": False})
                continue
            g = gains(form, sites, {"null": (a_n, sh), "real": (a_r, real0)}, [real0, sh])
            if not g["real"]:
                draws.append({"valid": False})
                continue
            mn, mr = float(np.median(list(g["null"].values()))), float(np.median(list(g["real"].values())))
            draws.append({"valid": True, "a_null": a_n, "a_real": a_r, "gain_null": mn, "gain_real": mr, "n_sites": len(g["real"]),
                          "smooth_null": smooth_check(form, a_n), "smooth_real": smooth_check(form, a_r)})
            print("NULL", form, i, round(a_n, 3), round(a_r, 3), round(mn, 4), round(mr, 4), flush=True)
        ok = [d for d in draws if d["valid"]]
        r["null"] = {"draws": draws, "valid_draws": len(ok),
                     "frac_null_le_real": float(np.mean([d["gain_null"] <= d["gain_real"] for d in ok])) if ok else None}
        out["forms"][form] = r
        show = lambda x: {k: v for k, v in x.items() if k != "per_site"} if isinstance(x, dict) else x  # noqa: E731
        print("FORM", form, "era5", show(r["era5"]), "| sonde", {k: show(v) for k, v in r["sonde"].items()},
              "| null frac", r["null"]["frac_null_le_real"], flush=True)
    json.dump(out, open(f"{G.OUT}/zi_exp_score_v1.json", "w"), indent=1)
    print("WROTE", f"{G.OUT}/zi_exp_score_v1.json")


if __name__ == "__main__":
    main()

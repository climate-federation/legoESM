"""Round 5b: (1) power / false-positive rate of the round-5 pass rule for every group that passed, (2) local scaling.

Local scaling (flux-divergence mechanism): the flux measured at z_f is referred to the gradient height z_g with
u*^2 ~ (1 - z/zi)^a and w'theta' ~ (1 - c z/zi)^b, ratios taken between z_g and z_f (votes L1, L2). Then
  u*_l/u* = qm^(a/2),  wth_l/wth = qh^b,  L_l = L (u*_l/u*)^3 / (wth_l/wth),
  phi_m_l = phi_m / (u*_l/u*),  phi_h_l = phi_h (u*_l/u*) / (wth_l/wth)   (theta* = -wth/u*).
Reference curves fixed (Dyer unstable, J3 stable; vote L3), so the test is parameter-free.
Assumption: virtual (in zeta) and sensible (in phi_h) heat fluxes share one vertical profile.
Prints numbers only, no verdicts.
"""
import json, sys, zlib
import multiprocessing as mp
import numpy as np

sys.argv = [a for a in sys.argv]
import groups as G  # noqa: E402  pinned PYTHONPATH from the sbatch

EXP = {"unstable": (1.0, 1.0, 1.2), "stable": (1.5, 1.0, 1.0)}  # (a, b, c), vote L1; stable Nieuwstadt 1984
QMAX = 0.5  # vote L2: rows with max(z_g, z_f)/zi >= QMAX excluded from both arms
N_NULL = 20  # vote L4
SIZES = (0.02, 0.03, 0.05)  # vote P1
TARGET = ("z_over_zi", "flux_height_gap_over_zi", "log_ustar")
OUT = G.OUT


def zi_shifted(e, tt, delta):
    """ERA5 zi from the FULL site record at tt + delta (wrapped), NaN where no exact stamp."""
    t = e["t"]
    span = t[-1] - t[0] + e["cadence"]
    target = t[0] + np.mod(tt - t[0] + delta, span)
    j = np.clip(np.searchsorted(t, target), 0, len(t) - 1)
    return np.where(np.abs(t[j] - target) < 1, e["zi"][j], np.nan)


def correct(v, kind, side, zi):
    """(mask, zeta_l, phi_l): rows inside the correction domain with the local-scaled zeta and phi."""
    a, b, c = EXP[side]
    zg, zf, zeta, phi = v["c"]["zg"], v["c"]["zf"], v["zeta"], v["phi"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(zi) & (zi > 0) & (np.maximum(zg, zf) / zi < QMAX)
        zis = np.where(ok, zi, 1.0)
        us_r = ((1 - zg / zis) / (1 - zf / zis)) ** (a / 2)
        w_r = ((1 - c * zg / zis) / (1 - c * zf / zis)) ** b
        zeta_l = zeta * w_r / us_r ** 3
        phi_l = phi / us_r if kind == "m" else phi * us_r / w_r
        il_l = zeta_l / zg
    ok &= np.abs(v["c"]["z2"] * il_l) < G.ZETA_DOMAIN
    if kind == "h":
        ok &= np.abs(zeta_l) >= G.fs.MIN_HEAT_ABS_ZETA
    return ok, zeta_l, phi_l


def rmse(x):
    return float(np.sqrt(np.mean(x ** 2)))


def arms(v, kind, side, zi):
    """Before/after residuals on the same rows."""
    ok, zeta_l, phi_l = correct(v, kind, side, zi)
    r_b = np.where(ok, v["r"], np.nan)
    r_a = np.where(ok, np.log(np.where(ok, phi_l, 1.0) / G.ref(kind, zeta_l)), np.nan)
    return ok, zeta_l, r_b, r_a


def effects(v, ok, zeta_l, r_b, r_a, side, gname):
    """1-SD within-site effect before/after (main cells; and pair + ln u* sensitivity)."""
    g = np.where(ok, v["G"][gname], np.nan)
    lab_b = np.where(ok, v["lab"], -1)
    lab_a = np.where(ok, G.cells(zeta_l, side), -1)
    lu = np.log(v["F"]["us"])
    out = []
    for r, lab, z in ((r_b, lab_b, v["zeta"]), (r_a, lab_a, zeta_l), (r_a, lab_b, v["zeta"])):
        w = G.within_slope(r, g, lab, z)
        pl = np.where(lab >= 0, lab * 1000 + v["c"]["pair"], -1)
        wp = G.within_slope(r, g, pl, z, lu) if gname != "log_ustar" else G.within_slope(r, g, pl, z)
        out += [w[0] * w[1] if w else np.nan, wp[0] * wp[1] if wp else np.nan]
    return out  # before, before_pair_us, after, after_pair_us, after_fixed_cells, after_fixed_cells_pair_us


def panel_summary(panel, zi_fun, zi_common=None):
    """zi_common: a second zi whose correction domain also restricts the rows (common support with a placebo)."""
    kind, side = panel.split("_")
    data = G.PANELS[panel]
    keys = ("b", "bp", "a", "ap", "af", "afp")
    gain, eff = {}, {g: {k: {} for k in keys} for g in TARGET}
    for s, v in data.items():
        ok, zeta_l, r_b, r_a = arms(v, kind, side, zi_fun(s, v))
        if zi_common is not None:
            ok2 = correct(v, kind, side, zi_common(s, v))[0]
            ok &= ok2
            r_b, r_a = np.where(ok, r_b, np.nan), np.where(ok, r_a, np.nan)
        ev = ok & (v["c"]["par"] == 0) & np.isfinite(r_a) & np.isfinite(r_b)
        if ev.sum() >= G.MIN_SITE:
            gain[s] = rmse(r_a[ev]) - rmse(r_b[ev])
        for gname in TARGET:
            for k, x in zip(keys, effects(v, ok, zeta_l, r_b, r_a, side, gname)):
                eff[gname][k][s] = x
    ph = G.by_phys(gain)
    out = {"gain_even_log_rmse": {"median": round(float(np.median(list(ph.values()))), 4) if ph else None,
                                  "ci95": G.boot(ph.values()), "sites_better": int(sum(x < 0 for x in ph.values())), "n_phys": len(ph)},
           "per_site_gain": {k: round(x, 4) for k, x in gain.items()}}
    for gname in TARGET:
        out[gname] = {k: G.med(d) for k, d in eff[gname].items()}
        out[gname]["n_phys"] = {k: len(G.by_phys(d)) for k, d in eff[gname].items()}
        for k_after, k_before in (("af", "b"), ("afp", "bp")):  # paired within-site change, fixed cells, same rows
            ch = G.by_phys({s: eff[gname][k_after][s] - eff[gname][k_before][s] for s in eff[gname][k_before]
                            if np.isfinite(eff[gname][k_after].get(s, np.nan)) and np.isfinite(eff[gname][k_before][s])})
            out[gname][f"change_{k_after}"] = {"median": round(float(np.median(list(ch.values()))), 4) if ch else None,
                                               "ci95": G.boot(ch.values()), "n_phys": len(ch)}
        out[gname]["ci95_after"] = G.boot(G.by_phys(eff[gname]["a"]).values())
    return out


def neutral(extras, side):
    """Near-neutral (|zeta|<0.05, zeta=0 included) phi_m / exact two-level MOST per site and pair, before and after
    the correction with the exponents of `side` applied to every neutral row; same rows in both arms."""
    out = {}
    for s in G.SITES:
        v, _ = G.samples(s, "m", extras[s])
        if v is None:
            continue
        ok, zeta_l, phi_l = correct(v, "m", side, v["c"]["zi"])
        m = ok & (np.abs(v["zeta"]) < 0.05)
        il = v["zeta"] / v["c"]["zg"]
        il_l = zeta_l / v["c"]["zg"]
        z1, z2 = v["c"]["z1"], v["c"]["z2"]
        lnr = np.log(z2 / z1)
        rb = v["phi"] / G.phi_two_level("m", z1 * il, z2 * il, lnr)
        ra = phi_l / G.phi_two_level("m", z1 * il_l, z2 * il_l, lnr)
        for q in np.unique(v["c"]["pair"][m]):
            mm = m & (v["c"]["pair"] == q)
            out.setdefault(s, {}).setdefault(int(q), []).append((v["c"]["zg"][mm], rb[mm], ra[mm]))
    res = {}
    for s, pairs in out.items():
        rows = []
        for q, parts in pairs.items():
            zg, rb, ra = (np.concatenate([p[i] for p in parts]) for i in range(3))
            if len(zg) >= 20:
                rows.append((float(np.median(zg)), len(zg), float(np.median(rb)), float(np.median(ra))))
        rows.sort()
        if not rows:
            continue
        x = np.log([r[0] for r in rows])
        trend = lambda k: float(np.polyfit(x, np.log([r[k] for r in rows]), 1)[0]) if len(rows) > 1 and np.ptp(x) > 0 else None  # noqa: E731
        res[s] = {"pairs": [[round(r[0], 2), r[1], round(r[2], 3), round(r[3], 3)] for r in rows],
                  "dlog_ratio_dlog_z_before": trend(2), "dlog_ratio_dlog_z_after": trend(3)}
    return res


def zi_true(s, v):
    return v["c"]["zi"]


# ---------- power and false-positive rate of the round-5 rule (vote P1 a) ----------
def null_per_site(data, sites, gname, rfun):
    """Per site, N_SHIFT single-shift null draws (null effect, observed effect on the same support), as null_medians."""
    per = {}
    for s in sites:
        got, tries = [], 0
        while len(got) < G.N_SHIFT and tries < 3 * G.N_SHIFT:
            tries += 1
            e = G.shift_effect(data[s], data[s]["G"][gname], rfun(s))
            if e is not None:
                got.append(e)
        per[s] = got
    return per


def meds(per, sites, i, col):
    return float(np.median(list(G.by_phys({s: per[s][i][col] for s in sites}).values())))


def power_task(task):
    panel, gname = task
    G.rng = np.random.default_rng(zlib.crc32(f"power|{panel}|{gname}".encode()))
    data = G.PANELS[panel]
    entry = json.load(open(f"{OUT}/tasks/{panel}__{gname}.json"))
    sites = [s for s in entry["per_site_effect"] if s not in entry.get("shift_untestable", {})]  # the original tested eras
    base, r0 = {}, {}
    for s in sites:
        v = data[s]
        w = G.within_slope(v["r"], v["G"][gname], v["lab"], v["zeta"])
        base[s] = w
        r0[s] = v["r"] - w[0] * np.nan_to_num(w[3])  # observed within-site effect removed exactly
    out = {"tested_sites": len(G.by_phys({s: 1.0 for s in sites}))}
    # false-positive rate: each observed null draw treated as the observed statistic against the other draws
    # false passes: null draws split in two independent halves; each draw of half A is a pseudo-observed statistic
    # (site bootstrap CI of its per-site null effects, size rule) ranked against the null medians of half B only.
    per = null_per_site(data, sites, gname, lambda s: data[s]["r"])
    k = min(len(per[s]) for s in sites)
    h = k // 2
    mB = np.array([meds(per, sites, i, 0) for i in range(h, 2 * h)])
    fp = []
    for i in range(h):
        e_i = G.by_phys({s: per[s][i][0] for s in sites})
        m_i = float(np.median(list(e_i.values())))
        ci = G.boot(e_i.values(), rounded=False)
        p = (1 + np.sum(np.abs(mB) >= abs(m_i))) / (1 + len(mB))
        fp.append(bool((ci[0] > 0 or ci[1] < 0) and p <= 0.05 and abs(m_i) >= 0.02))
    out["false_pass_rate"], out["false_pass_pseudo_obs"], out["false_pass_ref_draws"] = (round(float(np.mean(fp)), 3) if fp else None), h, len(mB)
    for size in SIZES:
        rp = {s: r0[s] + size * np.nan_to_num(base[s][3]) / base[s][1] for s in sites}
        eff = {}
        for s in sites:
            w = G.within_slope(rp[s], data[s]["G"][gname], data[s]["lab"], data[s]["zeta"])
            eff[s] = w[0] * w[1] if w else np.nan
        nulls = G.null_medians(data, sites, lambda s: data[s]["G"][gname], G.N_SHIFT, rfun=lambda s, pl=rp: pl[s])
        obs, ci, pval, passed = G.decide(eff, nulls)
        out[f"planted_{size}"] = {"recovered": round(obs, 4), "ci95": np.round(ci, 4).tolist(), "p": None if pval is None else round(pval, 4),
                                  "pass": passed, "valid_draws": len(nulls),
                                  "pass_tol": None if pval is None else bool((ci[0] > 0 or ci[1] < 0) and pval <= 0.05 and abs(obs) >= 0.02 - 1e-9), "note": "conditional recovery on the observed residual noise"}
    print("POWER", panel, gname, out, flush=True)
    return task, out


def check():
    """Correction vanishes as zi -> inf; above the flux sensor local u* and |wth| are smaller, so phi_m rises."""
    v = {"c": {"zg": np.array([10.0, 10.0]), "zf": np.array([2.0, 2.0]), "z2": np.array([14.0, 14.0])},
         "zeta": np.array([-0.5, 0.5]), "phi": np.array([1.0, 1.0])}
    for side, i in (("unstable", 0), ("stable", 1)):
        for kind in "mh":
            ok, zl, pl = correct(v, kind, side, np.array([1e15, 1e15]))
            assert ok[i] and abs(zl[i] / v["zeta"][i] - 1) < 1e-12 and abs(pl[i] - 1) < 1e-12, (side, kind)
        ok, zl, pl = correct(v, "m", side, np.array([100.0, 100.0]))
        a = EXP[side][0]
        assert abs(pl[i] - ((1 - 0.1) / (1 - 0.02)) ** (-a / 2)) < 1e-12 and pl[i] > 1, side
    print("CHECK local scaling ok", flush=True)


def main():
    check()
    res, extras = G.build_panels()
    passed = []
    for panel in G.PANELS:
        for gname in next(iter(G.PANELS[panel].values()))["G"]:
            try:
                e = json.load(open(f"{OUT}/tasks/{panel}__{gname}.json"))
            except FileNotFoundError:
                continue
            if e.get("PASS_rule_B4"):
                passed.append((panel, gname))
    result = {"exponents_a_b_c": EXP, "qmax": QMAX, "local": {}, "neutral": {}, "null": {}, "power": {}}
    for panel in G.PANELS:
        result["local"][panel] = panel_summary(panel, zi_true)
        print("LOCAL", panel, {k: v for k, v in result["local"][panel].items() if k != "per_site_gain"}, flush=True)
    for side in ("unstable", "stable"):
        result["neutral"][f"exponents_{side}"] = neutral(extras, side)
        for s, x in result["neutral"][f"exponents_{side}"].items():
            print("NEUTRAL_LOCAL", side, s, x, flush=True)
    G.rng = np.random.default_rng(1)
    for i in range(N_NULL):
        delta = {}
        zi_fun = lambda s, v: zi_shifted(extras[s], v["c"]["tt"], delta.setdefault(s, G.delta_draw(v)))  # noqa: E731
        draw = {p: panel_summary(p, zi_fun, zi_common=zi_true) for p in G.PANELS}  # both arms on the intersection
        true_c = {p: panel_summary(p, zi_true, zi_common=zi_fun) for p in G.PANELS}  # true zi on the placebo's support
        for p, d in draw.items():
            result["null"].setdefault(p, []).append({"placebo": {k: v for k, v in d.items() if k != "per_site_gain"},
                                                     "true_on_common": {k: v for k, v in true_c[p].items() if k != "per_site_gain"}})
        print("NULL", i, {p: (d["gain_even_log_rmse"]["median"], true_c[p]["gain_even_log_rmse"]["median"], {g: d[g]["a"] for g in TARGET}) for p, d in draw.items()}, flush=True)
    with mp.get_context("fork").Pool(G.N_PROC) as pool:
        for (p, g), o in pool.imap_unordered(power_task, passed):
            result["power"][f"{p}|{g}"] = o
    json.dump(result, open(f"{OUT}/local_scaling_v1.json", "w"), indent=1, default=float)
    print("WROTE", f"{OUT}/local_scaling_v1.json")


if __name__ == "__main__":
    main()

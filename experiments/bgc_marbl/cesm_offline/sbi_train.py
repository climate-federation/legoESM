"""Simulation-based inference: neural posterior estimation from the simulations of sbi4.py, with the checks
recommended by Deistler et al. (2025, arXiv:2508.12939). Needs the packages sbi, torch and matplotlib, in an
environment of its own (the model environment is not touched):

    /work/bb1596/b384036/b384036/envs/sbi_env/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/sbi_train.py train --name sbi1
    /work/bb1596/b384036/b384036/envs/sbi_env/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/sbi_train.py ppc --name sbi1

train  1. chooses the observed quantities that enter (by default the surface and the layers above 500 m, minus
          those the simulations cannot reach),
       2. adds the observational tolerance as noise to the simulated summaries (the simulator is deterministic),
       3. trains an ensemble of neural posterior estimators (normalising flows) on 90% of the simulations,
       4. checks them on the other 10%: recovery of the known parameters, coverage of the credible intervals and
          rank statistics (simulation-based calibration),
       5. conditions on the real observations: posterior of the ten parameters,
       6. writes the parameters for a 1 degree run and a design of posterior draws for a predictive check.
ppc    compares the 4 degree runs made at posterior draws with the observations and with the control.

Everything is written to /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/sbi/<name>/.
"""
import argparse
import json
import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("JAX_OFFLINE_OUT", os.path.join(HERE, "output"))
INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#d9d8d3", "#2a78d6", "#eb6834"


def sdir(name):
    return os.path.join(OUT, "sbi", name)


def huber(r):
    return np.where(np.abs(r) <= 3, 0.5 * r ** 2, 3 * (np.abs(r) - 1.5))


def layer_top(key):
    """Upper depth of an interior quantity such as 'O2 200-500 m::band'; 0 for surface quantities."""
    q = key.split("::")[0].split()
    return float(q[1].split("-")[0]) if len(q) > 1 else 0.0


def load(name):
    z = np.load(os.path.join(sdir(name), "sims.npz"))
    des = np.load(os.path.join(sdir(name), "design.npz"))
    d = dict(X=z["X"], S=z["S"], ok=z["ok"].astype(bool), keys=[str(k) for k in z["keys"]], obs=z["obs"], sigma=z["sigma"],
             par=[str(k) for k in z["par"]], member=z["member"], glob=z["glob"], ref=des["ref"], factor=des["factor"])
    return d


def physical(d, X):
    return d["ref"][None] * d["factor"][None] ** np.asarray(X)


def select(d, a, verbose=True):
    """Indices of the summary quantities that condition the posterior."""
    S, ok = d["S"][d["ok"]], None
    keep, why = [], []
    for j, k in enumerate(d["keys"]):
        lo, hi = np.percentile(S[:, j], [0.5, 99.5])
        z_lo, z_hi = (d["obs"][j] - lo) / d["sigma"][j], (d["obs"][j] - hi) / d["sigma"][j]
        reach = (z_lo > -a.reach) and (z_hi < a.reach)          # within `reach` tolerances of what the model can produce
        deep = layer_top(k) >= a.max_depth
        if deep:
            why.append((k, "below the depth limit"))
        elif not reach and not a.keep_unreachable:
            why.append((k, f"observed {d['obs'][j]:.3g} outside the simulated range {lo:.3g} to {hi:.3g}"))
        else:
            keep.append(j)
    if verbose:
        print(f"{len(keep)} of {len(d['keys'])} observed quantities condition the posterior; left out:")
        for k, w in why:
            print(f"   {k.replace('::', '  '):<40s} {w}")
    return np.array(keep, int)


def cmd_train(a):
    import torch
    from sbi.inference import NPE
    from sbi.inference.posteriors import EnsemblePosterior
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform
    warnings.filterwarnings("ignore")
    d = load(a.name)
    out = sdir(a.name)
    rng = np.random.default_rng(a.seed)
    keep = select(d, a)
    keys = [d["keys"][j] for j in keep]
    X, S = d["X"][d["ok"]], d["S"][d["ok"]][:, keep]
    obs, sig = d["obs"][keep], d["sigma"][keep]
    n, npar = X.shape
    perm = rng.permutation(n)
    nval = max(20, int(round(a.holdout * n)))
    iv, it = perm[:nval], perm[nval:]
    print(f"\n{n} usable simulations: {len(it)} for training, {nval} held out for the checks; {npar} parameters, {len(keys)} quantities")
    # the simulator is deterministic: the observational tolerance is the noise model, drawn afresh for every copy
    Xt = np.repeat(X[it], a.noise_copies, 0)
    St = np.repeat(S[it], a.noise_copies, 0) + sig[None] * rng.standard_normal((len(it) * a.noise_copies, len(keys)))
    Sv = S[iv] + sig[None] * rng.standard_normal((nval, len(keys)))
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=a.device)        # noqa: E731
    prior = BoxUniform(low=-torch.ones(npar, device=a.device), high=torch.ones(npar, device=a.device))
    posts = []
    for e in range(a.ensemble):
        torch.manual_seed(a.seed + e)
        inf = NPE(prior=prior, density_estimator=posterior_nn(a.flow, hidden_features=a.hidden, num_transforms=a.transforms),
                  device=a.device, show_progress_bars=False)
        est = inf.append_simulations(T(Xt), T(St)).train(training_batch_size=a.batch, stop_after_epochs=a.patience,
                                                         max_num_epochs=a.max_epochs, learning_rate=a.lr)
        s = inf.summary
        print(f"  estimator {e + 1}/{a.ensemble}: {len(s['validation_loss'])} epochs, best validation loss {min(s['validation_loss']):.3f}", flush=True)
        posts.append(inf.build_posterior(est))
    post = EnsemblePosterior(posts) if a.ensemble > 1 else posts[0]

    def sample(x, m):
        return post.sample((m,), x=T(x), show_progress_bars=False).cpu().numpy()

    # ---- checks on held-out simulations: the true parameters are known
    L = a.check_samples
    mean, sd, ranks = np.empty((nval, npar)), np.empty((nval, npar)), np.empty((nval, npar))
    levels = np.array([0.5, 0.8, 0.95])
    inside = np.zeros((len(levels), npar))
    cov_curve = np.zeros((19, npar)); alphas = np.linspace(0.05, 0.95, 19)
    for i in range(nval):
        th = sample(Sv[i], L)
        mean[i], sd[i] = th.mean(0), th.std(0)
        ranks[i] = (th < X[iv][i][None]).sum(0)
        for li, lv in enumerate(levels):
            lo, hi = np.percentile(th, [50 - 50 * lv, 50 + 50 * lv], axis=0)
            inside[li] += (X[iv][i] >= lo) & (X[iv][i] <= hi)
        for ai, al in enumerate(alphas):
            lo, hi = np.percentile(th, [50 - 50 * al, 50 + 50 * al], axis=0)
            cov_curve[ai] += (X[iv][i] >= lo) & (X[iv][i] <= hi)
    inside /= nval; cov_curve /= nval
    r2 = 1.0 - ((mean - X[iv]) ** 2).sum(0) / ((X[iv] - X[iv].mean(0)) ** 2).sum(0)
    prior_sd = 2.0 / np.sqrt(12.0)
    from scipy.stats import kstest
    ks = np.array([kstest((ranks[:, j] + 0.5) / (L + 1), "uniform").pvalue for j in range(npar)])
    print(f"\nchecks on {nval} held-out simulations (true parameters known)")
    print(f"{'parameter':<24s}{'recovery R2':>12s}{'sd/prior':>10s}{'in 50%':>8s}{'in 80%':>8s}{'in 95%':>8s}{'rank test p':>13s}")
    for j, k in enumerate(d["par"]):
        print(f"{k:<24s}{r2[j]:>12.2f}{np.mean(sd[:, j]) / prior_sd:>10.2f}{inside[0, j]:>8.2f}{inside[1, j]:>8.2f}{inside[2, j]:>8.2f}{ks[j]:>13.3f}")
    print(f"{'all parameters':<24s}{'':>12s}{'':>10s}{inside[0].mean():>8.2f}{inside[1].mean():>8.2f}{inside[2].mean():>8.2f}")
    print("a calibrated posterior has about 0.50, 0.80 and 0.95 in the last three columns and rank-test p above 0.01;")
    print("recovery R2 near 0 with sd/prior near 1 means the data do not constrain that parameter")

    # ---- is the real observation like the simulations? distance to the nearest simulation, in tolerances
    def nearest(x, pool):
        return np.sqrt((((pool - x[None]) / sig[None]) ** 2).mean(1)).min()
    pool = S[it]
    d_obs = nearest(obs, pool)
    d_val = np.array([nearest(Sv[i], pool) for i in range(nval)])
    pct = 100.0 * (d_val < d_obs).mean()
    print(f"\ndistance of the observations to the nearest simulation: {d_obs:.2f} tolerances (rms); held-out simulations: "
          f"median {np.median(d_val):.2f}, 95th percentile {np.percentile(d_val, 95):.2f}")
    print(("the observations lie FARTHER from the simulations than %.0f%% of the held-out simulations: the model cannot reproduce them "
           "well, and the posterior must be read with care" % pct) if pct > 95 else
          "the observations are as close to the simulations as the simulations are to each other")

    # ---- posterior given the real observations
    th = sample(obs, a.samples)
    ph = physical(d, th)
    xm = th.mean(0)
    pm = physical(d, xm[None])[0]
    q = np.percentile(ph, [5, 50, 95], axis=0)
    edge = ((np.abs(th) > 0.95).mean(0))
    print(f"\nposterior given the observations ({a.samples} draws)")
    print(f"{'parameter':<24s}{'CESM2':>11s}{'mean':>11s}{'5%':>11s}{'median':>11s}{'95%':>11s}{'change':>9s}{'sd/prior':>10s}{'at edge':>9s}")
    for j, k in enumerate(d["par"]):
        print(f"{k:<24s}{d['ref'][j]:>11.4g}{pm[j]:>11.4g}{q[0, j]:>11.4g}{q[1, j]:>11.4g}{q[2, j]:>11.4g}"
              f"{100 * (pm[j] / d['ref'][j] - 1):>+8.0f}%{th[:, j].std() / prior_sd:>10.2f}{edge[j]:>9.2f}")
    c = np.corrcoef(th.T)
    pairs = sorted(((abs(c[i, j]), i, j) for i in range(npar) for j in range(i)), reverse=True)[:5]
    print("strongest posterior correlations: " + "; ".join(f"{d['par'][i]} ~ {d['par'][j]} {c[i, j]:+.2f}" for _, i, j in pairs))

    # ---- files: posterior, parameters for the 1 degree run, design of the predictive check
    np.savez(os.path.join(out, "posterior.npz"), x=th, theta=ph, par=np.array(d["par"]), keys=np.array(keys), keep=keep,
             mean_x=xm, mean_theta=pm, r2=r2, coverage=inside, levels=levels, ks=ks, alphas=alphas, cov_curve=cov_curve,
             val_true=X[iv], val_mean=mean, val_sd=sd, d_obs=d_obs, d_val=d_val)
    pjson = os.path.join(OUT, f"calibration_sbi_{a.name}.json")
    json.dump(dict(theta={k: float(v) for k, v in zip(d["par"], pm)}, x=xm.tolist(), keys=keys, method="neural posterior estimation",
                   simulations=int(n), p05={k: float(v) for k, v in zip(d["par"], q[0])}, p95={k: float(v) for k, v in zip(d["par"], q[2])}),
              open(pjson, "w"), indent=1)
    pp = sdir(a.name + "_ppc")
    os.makedirs(pp, exist_ok=True)
    Xp = np.vstack([xm[None], np.zeros((1, npar)), th[rng.choice(len(th), a.ppc - 2, replace=False)]])
    np.savez(os.path.join(pp, "design.npz"), X=Xp, theta=physical(d, Xp), keys=np.array(d["par"]), ref=d["ref"], factor=d["factor"], seed=a.seed)
    figures(d, th, X[iv], mean, sd, alphas, cov_curve, out, a.name)
    print(f"\nwrote {os.path.join(out, 'posterior.npz')}")
    print(f"wrote {pjson}  (posterior mean, for the 1 degree confirmation run)")
    print(f"wrote {os.path.join(pp, 'design.npz')}  ({a.ppc} members for the predictive check: 0 = posterior mean, 1 = CESM2 values, rest = posterior draws)")


def figures(d, th, true, mean, sd, alphas, cov_curve, out, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
    npar = th.shape[1]
    ph = physical(d, th)
    # posterior marginals in physical units, on the prior range
    fig, axes = plt.subplots(2, 5, figsize=(180 / 25.4, 78 / 25.4), gridspec_kw=dict(left=0.03, right=0.99, top=0.86, bottom=0.14, wspace=0.18, hspace=0.75))
    for j, ax in enumerate(axes.ravel()):
        lo, hi = d["ref"][j] / d["factor"][j], d["ref"][j] * d["factor"][j]
        edges = np.geomspace(lo, hi, 31)
        h, _ = np.histogram(ph[:, j], bins=edges)
        ax.bar(edges[:-1], h / h.max(), width=np.diff(edges), align="edge", color=BLUE, lw=0)
        ax.axhline(1.0 / 30 * len(ph) / h.max(), color=MUTED, lw=0.7, ls=(0, (4, 3)))               # the prior, uniform in the logarithm
        ax.axvline(d["ref"][j], color=INK, lw=0.9)
        ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.set_yticks([])
        ax.set_xticks([lo, d["ref"][j], hi]); ax.set_xticklabels([f"{v:.3g}" for v in (lo, d["ref"][j], hi)], fontsize=6.2); ax.minorticks_off()
        ax.set_title(d["par"][j].replace("_per_day", "").replace(":", " "), fontsize=7, fontweight="bold", pad=3)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    fig.text(0.5, 0.965, "Posterior of the parameters (bars), prior (dashed) and CESM2 value (line)", ha="center", va="center", fontsize=7.6)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_sbi_{name}_posterior.{ext}"), dpi=400)
    plt.close(fig)
    # recovery of known parameters and coverage
    fig, axes = plt.subplots(2, 6, figsize=(180 / 25.4, 70 / 25.4), gridspec_kw=dict(left=0.05, right=0.99, top=0.88, bottom=0.14, wspace=0.42, hspace=0.75))
    ax_all = axes.ravel()
    for j in range(npar):
        ax = ax_all[j]
        ax.plot([-1, 1], [-1, 1], color=MUTED, lw=0.6)
        ax.errorbar(true[:, j], mean[:, j], yerr=sd[:, j], fmt="o", ms=1.6, color=BLUE, ecolor=BLUE, elinewidth=0.3, alpha=0.6)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.tick_params(labelsize=6, length=2)
        ax.set_title(d["par"][j].replace("_per_day", "").replace(":", " "), fontsize=6.6, fontweight="bold", pad=3)
    ax = ax_all[npar]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6)
    for j in range(npar):
        ax.plot(alphas, cov_curve[:, j], color=BLUE, lw=0.6, alpha=0.6)
    ax.plot(alphas, cov_curve.mean(1), color=INK, lw=1.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=6, length=2)
    ax.set_title("coverage", fontsize=6.6, fontweight="bold", pad=3)
    for ax in ax_all[npar + 1:]:
        ax.axis("off")
    fig.text(0.5, 0.965, "Held-out simulations: posterior mean against the true parameter (scaled to the prior range), and coverage of the credible intervals",
             ha="center", va="center", fontsize=7.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_sbi_{name}_checks.{ext}"), dpi=400)
    plt.close(fig)
    print(f"wrote {os.path.join(out, f'fig_sbi_{name}_posterior.png')} and {os.path.join(out, f'fig_sbi_{name}_checks.png')}")


def cmd_ppc(a):
    """Runs of the model at posterior draws against the observations: the posterior predictive check."""
    p = os.path.join(sdir(a.name + "_ppc"), "block_0000.npz")
    if not os.path.exists(p):
        raise SystemExit(f"{p} is missing: run the batch of the predictive check first")
    z = np.load(p)
    post = np.load(os.path.join(sdir(a.name), "posterior.npz"))
    keys, obs, sig, S, ok = [str(k) for k in z["keys"]], z["obs"], z["sigma"], z["S"], z["ok"].astype(bool)
    used = np.zeros(len(keys), bool); used[post["keep"]] = True
    mean, ctl, draws = S[0], S[1], S[2:][ok[2:]]
    lo, hi = np.percentile(draws, [5, 95], axis=0)
    print(f"posterior predictive check: {len(draws)} runs at posterior draws, the run at the posterior mean and the control (CESM2 values)")
    print(f"{'quantity, band':<40s}{'observed':>10s}{'control':>10s}{'post. mean':>12s}{'draws 5%':>10s}{'draws 95%':>11s}{'(mean-obs)/s':>14s}")
    for j, k in enumerate(keys):
        print(f"{k.replace('::', '  '):<40s}{obs[j]:>10.3f}{ctl[j]:>10.3f}{mean[j]:>12.3f}{lo[j]:>10.3f}{hi[j]:>11.3f}{(mean[j] - obs[j]) / sig[j]:>+14.2f}"
              + ("" if used[j] else "   (not used)"))
    J = lambda v, sel: float(huber((v[sel] - obs[sel]) / sig[sel]).sum())                    # noqa: E731
    Jd = np.array([J(s, used) for s in draws])
    print(f"\n{'cost against observations':<34s}{'control':>10s}{'post. mean':>12s}{'draws, median':>15s}{'draws, 5-95%':>16s}")
    print(f"{'quantities used in the inference':<34s}{J(ctl, used):>10.1f}{J(mean, used):>12.1f}{np.median(Jd):>15.1f}{np.percentile(Jd, 5):>9.1f}-{np.percentile(Jd, 95):<6.1f}")
    print(f"{'all quantities':<34s}{J(ctl, ~np.zeros(len(keys), bool)):>10.1f}{J(mean, ~np.zeros(len(keys), bool)):>12.1f}")
    inside = ((obs >= lo - sig) & (obs <= hi + sig))[used].mean()
    print(f"{100 * inside:.0f}% of the used observations lie within the 5-95% range of the draws widened by one tolerance")
    print("the posterior mean " + ("lowers" if J(mean, used) < J(ctl, used) else "DOES NOT lower") + " the cost of the 4 degree model itself")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train"); p.add_argument("--name", default="sbi1")
    p.add_argument("--max-depth", type=float, default=500.0, help="interior layers starting at or below this depth are left out")
    p.add_argument("--reach", type=float, default=2.0, help="an observation farther than this many tolerances outside the simulated range is left out")
    p.add_argument("--keep-unreachable", action="store_true")
    p.add_argument("--holdout", type=float, default=0.1); p.add_argument("--noise-copies", type=int, default=10)
    p.add_argument("--ensemble", type=int, default=5); p.add_argument("--flow", default="nsf")
    p.add_argument("--hidden", type=int, default=64); p.add_argument("--transforms", type=int, default=5)
    p.add_argument("--batch", type=int, default=256); p.add_argument("--patience", type=int, default=20)
    p.add_argument("--max-epochs", type=int, default=500); p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--check-samples", type=int, default=500); p.add_argument("--samples", type=int, default=20000)
    p.add_argument("--ppc", type=int, default=32); p.add_argument("--seed", type=int, default=1); p.add_argument("--device", default="cpu")
    p = sub.add_parser("ppc"); p.add_argument("--name", default="sbi1")
    a = ap.parse_args()
    dict(train=cmd_train, ppc=cmd_ppc)[a.cmd](a)


if __name__ == "__main__":
    main()

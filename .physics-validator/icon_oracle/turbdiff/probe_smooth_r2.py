"""Review round 2 probe (GLM findings 1-3 on the RULE 5 smoothing of turbtran).

    python probe_smooth_r2.py BANK_DIR

(a) solve_turb_budgets_sfc over a (fm2, fh2, tls) sweep: non-finite outputs at the
    default widths vs at the hard limit, and how many points sit in the blend band of
    the stability-matrix / correction selection (GLM 1b: sqrt of a negative
    discriminant in the band).
(b) turb_cloud over rcld -> 0 with dq > 0 and dq < 0: max |clwc_default - clwc_hard|
    relative to |clwc_hard| (GLM 2: in-band dq/sig).
(c) reverse-mode gradient of every turbtran output w.r.t. a relative perturbation of
    rcld on each banked call at the default widths: all finite? (GLM 3)
Prints numbers only; interpretation belongs in RULES.md.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import smooth_gaps as sg
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it

jax.config.update("jax_enable_x64", True)


def sweep_solve():
    fm2 = np.logspace(-8, -1, 50)
    fh2 = np.concatenate([-np.logspace(-9, -1, 50), [0.0], np.logspace(-9, -1, 50)])
    tls = np.array([4e-4, 4e-2, 4e-1])
    fm, fh, ls = (x.ravel() for x in np.meshgrid(fm2, fh2, tls, indexing="ij"))
    out = {}
    for name, w in (("default", {}), ("hard", it.ICON_TURB_HARD_LIMIT)):
        cfg = it.IconTurbConfig()._replace(**w)
        cl = it.closure(cfg)
        r = it.solve_turb_budgets_sfc(
            cfg, cl, last_iter=True, fm2=jnp.asarray(fm), fh2=jnp.asarray(fh),
            fh2_scale=2.0 * jnp.abs(jnp.asarray(fh)), lsm=jnp.asarray(0.5 * ls),
            lsh=jnp.asarray(0.5 * ls), tls=jnp.asarray(ls), velmin=jnp.full(fm.shape, 0.01),
            tke_nvor=jnp.full(fm.shape, 0.3), exner=jnp.ones(fm.shape),
            qst_t=jnp.full(fm.shape, 1e-3), grd_tet_l=jnp.full(fm.shape, 1e-3),
            grd_h2o_g=jnp.full(fm.shape, 1e-6), grd_liq=jnp.zeros(fm.shape))
        out[name] = [np.asarray(x) for x in r]
        bad = np.zeros(fm.shape, bool)
        for x in out[name]:
            bad |= ~np.isfinite(x)
        print(f"(a) solve sweep {name}: {fm.size} points, {int(bad.sum())} non-finite")
    return out


def sweep_cloud():
    cfg_d, cfg_h = it.IconTurbConfig(), it.IconTurbConfig()._replace(**it.ICON_TURB_HARD_LIMIT)
    t = jnp.full(200, 285.0)
    prs = jnp.full(200, 1.0e5)
    qs = float(it.zqvap(it.zpsat_w(t[:1]), prs[:1] * 0.99)[0])
    rcld = jnp.concatenate([jnp.zeros(1), jnp.logspace(-14, -1, 99)] * 2)
    qv = jnp.concatenate([jnp.full(100, 1.01 * qs), jnp.full(100, 0.99 * qs)])
    for name, sl in (("dq>0", slice(0, 100)), ("dq<0", slice(100, 200))):
        _, cd = it.turb_cloud(cfg_d, prs[sl], t[sl], qv[sl], rcld[sl])
        _, ch = it.turb_cloud(cfg_h, prs[sl], t[sl], qv[sl], rcld[sl])
        cd, ch = np.asarray(cd), np.asarray(ch)
        rel = np.abs(cd - ch) / np.maximum(np.abs(ch), 1e-300)
        i = int(np.argmax(np.abs(cd - ch)))
        print(f"    worst at rcld {float(rcld[sl][i]):.3e}: clwc_d {cd[i]:.4e} clwc_h {ch[i]:.4e}")
        print(f"(b) turb_cloud {name}: finite {np.isfinite(cd).all()}, max |clwc_d - clwc_h| = "
              f"{np.abs(cd - ch).max():.3e}, max relative {rel.max():.3e}, max |clwc_h| "
              f"{np.abs(ch).max():.3e}")


def rcld_gradients(bank):
    for c, _, a in sg.turbtran_calls(bank):
        run = sg.call_fn(it.IconTurbConfig(), c)

        def f(u, a=a, run=run):
            o = run(dict(a, rcld=a["rcld"] * (1.0 + u)))._asdict()
            return sum(jnp.sum(v) for v in o.values())
        g = np.asarray(jax.jit(jax.grad(f))(jnp.zeros_like(a["rcld"])))
        print(f"(c) {c['file']} iini {c['iini']}: d(sum outputs)/d(rel rcld) finite "
              f"{np.isfinite(g).all()}, max |g| {np.abs(g).max():.3e}")


if __name__ == "__main__":
    sweep_solve()
    sweep_cloud()
    rcld_gradients(Path(sys.argv[1]))

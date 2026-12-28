"""Oracle-match figure for cam6_hetfrz_classnuc: legoESM at the hard limit vs cesm-jax (CAM CMIP6 Fortran translation)
on the fixture points, and the RULE 5 deck-width gap per point.

    JAX_ENABLE_X64=1 python plot_cam6_hetfrz_oracle.py --fixture NPZ --out PNG
"""
from __future__ import annotations

import argparse
import json

import numpy as np

OKABE = ("#E69F00", "#56B4E9", "#009E73")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from legoesm.atmosphere.physics.microphysics import cam6_hetfrz_classnuc as H

    F = np.load(a.fixture)
    meta = json.loads(str(F["meta"]))
    col = lambda x: jnp.asarray(x)[:, None]  # noqa: E731
    args = [col(F[k]) for k in ("T", "p", "q_c", "n_c", "ast")]
    aer = {k: col(F[f"aer_{k}"]) for k in H.HETFRZ_FIELDS}
    props = H.HetfrzProps(**meta["props"])
    hard = [np.asarray(x)[:, 0] for x in H.cam6_hetfrz_rates(*args, aer, meta["ratio"], props, meta["dt"], 0, 0.0, 0.0)]
    deck = [np.asarray(x)[:, 0] for x in H.cam6_hetfrz_rates(*args, aer, meta["ratio"], props, meta["dt"], 0,
                                                              *meta["deck_widths"])]
    names = ("immersion", "contact", "deposition")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    lines = []
    for k, n, h, d, c in zip(("frzimm", "frzcnt", "frzdep"), names, hard, deck, OKABE):
        o = F[k]
        m = np.isfinite(o) & (o > 0)
        rel = np.abs(h[m] / o[m] - 1.0)
        ax[0].loglog(o[m], h[m], ".", ms=3, color=c, label=f"{n}: {m.sum()} pts, max |rel| {rel.max():.1e}")
        g = np.abs(d - h) / np.maximum(np.abs(h), 1e-300)
        gp = g[(h > 0) & (g > 0)]
        if gp.size:
            ax[1].hist(np.log10(gp), bins=40, histtype="step", lw=2, color=c, label=f"{n}: {gp.size} pts differ")
        lines.append(f"{n}: hard max |rel| {rel.max():.2e} on {m.sum()}; deck differs at {gp.size}")
    lo = min(F[k][np.isfinite(F[k]) & (F[k] > 0)].min() for k in ("frzimm", "frzcnt", "frzdep"))
    ax[0].plot([lo, 1e3], [lo, 1e3], "k-", lw=0.8)
    ax[0].set_xlabel("cesm-jax (CAM CMIP6 hetfrz_classnuc) rate [cm-3 s-1]")
    ax[0].set_ylabel("legoESM, hard limit (widths 0) [cm-3 s-1]")
    ax[0].set_title(f"Oracle match, {F['T'].size} fixture points (synthetic), x64")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("log10 |deck - hard| / hard  (deck widths T 0.1 K, rel 0.01)")
    ax[1].set_ylabel("points")
    ax[1].set_title("RULE 5 recorded gap (points where they differ)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

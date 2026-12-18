"""Locate the worst cell of one RULE 5 gap: one field at its default (others
hard) vs the hard limit, on one banked graupel_run fixture.  Prints the cell,
its input state and both outputs; and the same with graupel phase 3
(sedimentation) skipped by k_start = nlev (phases 1-2 only) to say which phase
carries the gap.

    python localize_gap.py FIXTURE_DIR CASE FIELD ARRAY
"""
import json
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smooth_gaps import one_field, run  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402


def main(fdir, case, field, arr):
    z = np.load(Path(fdir) / f"{case}.npz")
    opts = json.loads((Path(fdir) / "meta.json").read_text())[case]
    a = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    hard, soft = run(a, opts, ag.ICON_AES_GRAUPEL_HARD_LIMIT), run(a, opts, one_field(field))
    d = np.abs(soft[arr] - hard[arr])
    i, k = np.unravel_index(np.argmax(d), d.shape)
    print(f"RESULT worst {arr} cell col {i} lev {k}: hard {hard[arr][i, k]:.6e} soft {soft[arr][i, k]:.6e}")
    print("inputs: " + " ".join(f"{n}={a[n][i, k]:.6e}" for n in ("t", "p", "rho", "qv", "qc", "qi", "qr", "qs", "qg")))
    print("column hard/soft " + arr + ": " + " ".join(f"{kk}:{hard[arr][i, kk]:.2e}/{soft[arr][i, kk]:.2e}"
                                                    for kk in range(max(0, k - 3), min(d.shape[1], k + 3))))
    print("column inputs qi: " + " ".join(f"{a['qi'][i, kk]:.2e}" for kk in range(max(0, k - 3), min(d.shape[1], k + 3))))
    print("column inputs qs: " + " ".join(f"{a['qs'][i, kk]:.2e}" for kk in range(max(0, k - 3), min(d.shape[1], k + 3))))
    print("column inputs t:  " + " ".join(f"{a['t'][i, kk]:.2f}" for kk in range(max(0, k - 3), min(d.shape[1], k + 3))))
    a1 = {kk: v[i:i + 1] for kk, v in a.items()}
    o1 = dict(opts, ivstart=1, ivend=1)
    h1, s1 = run(a1, o1, ag.ICON_AES_GRAUPEL_HARD_LIMIT), run(a1, o1, one_field(field))
    nlev = a["t"].shape[1]
    for kst in (k + 1, k + 2):    # k_start (1-based) = this level: phase 3 from this level only; +1: not this level
        o2 = dict(o1, kstart=kst) if kst <= nlev else None
        if o2:
            h2, s2 = run(a1, o2, ag.ICON_AES_GRAUPEL_HARD_LIMIT), run(a1, o2, one_field(field))
            print(f"RESULT kstart={kst}: {arr}[lev {k}] hard {h2[arr][0, k]:.6e} soft {s2[arr][0, k]:.6e}")
    print(f"RESULT single column: hard {h1[arr][0, k]:.6e} soft {s1[arr][0, k]:.6e}")


if __name__ == "__main__":
    main(*sys.argv[1:5])

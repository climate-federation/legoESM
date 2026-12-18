"""Water and internal-energy closure of graupel_run's per-cell block (phase 2) of the
ICON AES port, hard form vs RULE 5 widths, on the banked fixtures (x64).

Per cell: water  dW = sum_b (q_new_b - q_b), reported as max |dW| / max q_tot;
energy dU = U(t_new, q_new) - U(t, q) (mo_aes_thermo internal_energy, J/m2 per
unit dz), reported as max |dU| / max |U|.  Measures, prints no verdict.

    python cell_closure.py FIXTURE_DIR
"""
import sys

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches  # noqa: E402
from smooth_gaps import cases, default_widths, one_field, run, FIELDS  # noqa: E402

SP = ("v", "c", "i", "r", "s", "g")


def closure(arrays, opts, widths):
    c = ag.icon_aes_graupel_constants()
    x = {k: jnp.asarray(arrays[k]) for k in ("t", "p", "rho")}
    x.update({f"q{s}": jnp.asarray(arrays[f"q{s}"]) for s in SP})
    nc = jnp.asarray(arrays["qnc"])[opts["ivstart"] - 1]
    t_new, out = jax.jit(lambda x: ag._cell(Switches(widths), c, opts["dt"], opts["cia"], nc, x))(x)

    def u(t, q):
        return ag._internal_energy(c, t, q["v"], q["c"] + q["r"], q["i"] + q["s"] + q["g"], x["rho"],
                                   jnp.asarray(arrays["dz"]))
    q0 = {s: x[f"q{s}"] for s in SP}
    w0 = sum(q0[s] for s in SP)
    dw = sum(out[s] for s in SP) - w0
    u0 = u(x["t"], q0)
    du = u(t_new, out) - u0
    return float(jnp.abs(dw).max() / jnp.abs(w0).max()), float(jnp.abs(du).max() / jnp.abs(u0).max())


def column(arrays, opts, widths):
    """Whole graupel_run: max over columns of |sum_k rho dz dq_tot + dt * surface precip| / sum_k rho dz q_tot."""
    o = run(arrays, opts, widths)
    m = arrays["rho"] * arrays["dz"]
    q0 = sum(arrays[f"q{s}"] for s in SP)
    q1 = sum(o[f"q{s}"] for s in SP)
    res = (m * (q1 - q0)).sum(1) + opts["dt"] * (o["prr_gsp"] + o["pri_gsp"] + o["prs_gsp"] + o["prg_gsp"])
    sl = slice(opts["ivstart"] - 1, opts["ivend"])
    return float(np.abs(res[sl]).max() / (m * q0).sum(1)[sl].max())


def main(fdir):
    for name, arrays, opts in cases(fdir):
        for label, wd in [("hard", ag.ICON_AES_GRAUPEL_HARD_LIMIT), ("all_default", default_widths())] + \
                [(f, one_field(f)) for f in FIELDS]:
            w, e = closure(arrays, opts, wd)
            print(f"CLOSURE {name:12s} {label:24s} cell water {w:.3e}  cell energy {e:.3e}  "
                  f"column water {column(arrays, opts, wd):.3e}")


if __name__ == "__main__":
    main(sys.argv[1])

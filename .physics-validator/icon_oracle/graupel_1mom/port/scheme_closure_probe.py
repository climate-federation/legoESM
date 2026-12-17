"""Water / energy closure and gradient sanity of microphysics="icon_graupel"
(icon_graupel_microphysics: repo satad -> graupel -> repo satad) on the banked
synthetic fixtures, x64.  Measures, prints; asserts nothing.  The scheme runs its
own driver arguments (IconGraupelConfig); the fixtures supply state and dt only.
The energy budget is c_pd's: it closes for l_cv=False (default); the icon_cv arm's
residual is the c_vd heating it applies, not a leak.

water residual per column = sum_k rho dz (q_tot_out - q_tot_in) + precip dt,
relative to sum_k rho dz q_tot_in.
energy residual (l_cv=False, ithermo_water=0) per column =
sum_k rho dz (c_pd dT - L_v d(q_c + q_r) - L_s d(q_i + q_s + q_g)) - dt (L_v prr + L_s (prs+pri+prg)) ...
printed for the ICON latent heats (alv, als) and for legoesm's (L_v, L_s).

    python scheme_closure_probe.py FIXTURE_DIR
"""
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from smooth_gaps import cases  # noqa: E402

Q = ("q_c", "q_r", "q_i", "q_s", "q_g")
SRC = dict(q_c="qc", q_r="qr", q_i="qi", q_s="qs", q_g="qg")


def call(a, cfg, dt):
    z = jnp.zeros_like(jnp.asarray(a["t"]))
    h = HydrometeorState(**{k: jnp.asarray(a[v]) for k, v in SRC.items()},
                         **{f: z for f in HydrometeorState._fields if f not in SRC})
    out = jax.jit(ig.icon_graupel_microphysics, static_argnums=(8,))(
        jnp.asarray(a["t"]), jnp.asarray(a["qv"]), h, jnp.asarray(a["p"]), None,
        jnp.asarray(a["rho"]), jnp.asarray(a["dz"]), dt, cfg)
    return out


def main():
    fdir = sys.argv[1]
    for name, a, init, opts in cases(fdir):
        dt = float(opts["zdt"])
        mass = np.asarray(a["rho"]) * np.asarray(a["dz"])
        qtot = a["qv"] + sum(a[v] for v in SRC.values())
        for label, cfg in (("default", ig.IconGraupelConfig()),
                           ("icon_cv", ig.IconGraupelConfig(l_cv=True))):
            o = call(a, cfg, dt)
            dq = (np.asarray(o.dq_v_dt) + sum(np.asarray(getattr(o, f"dq_{s[2:]}_dt")) for s in Q)) * dt
            res = ((mass * dq).sum(1) + np.asarray(o.precipitation) * dt) / (mass * qtot).sum(1)
            dliq = (np.asarray(o.dq_c_dt) + np.asarray(o.dq_r_dt)) * dt
            dice = (np.asarray(o.dq_i_dt) + np.asarray(o.dq_s_dt) + np.asarray(o.dq_g_dt)) * dt
            dT = np.asarray(o.dT_dt) * dt
            prr = np.asarray(o.precipitation - o.precip_frozen) * dt
            prf = np.asarray(o.precip_frozen) * dt
            line = [f"RESULT closure {name} {label}: water rel max {np.abs(res).max():.3e}"]
            for lv, ls, tag in ((ig._ICON_ALV, ig._ICON_ALS, "icon_L"),
                                (constants.L_v, constants.L_s, "legoesm_L")):
                e = (mass * (constants.c_pd * dT - lv * dliq - ls * dice)).sum(1) - lv * prr - ls * prf
                scale = (mass * constants.c_pd * np.asarray(a["t"])).sum(1)
                line.append(f"energy[{tag}] rel max {np.abs(e / scale).max():.3e}")
            print("  ".join(line), flush=True)
            fin = all(np.isfinite(np.asarray(x)).all() for x in o if x is not None and not isinstance(x, dict))
            print(f"RESULT finite {name} {label}: {fin}", flush=True)


if __name__ == "__main__":
    main()

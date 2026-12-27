"""Oracle fixture for ``cam6_ndrop_bam``: runs the cesm-jax translation of CESM 2.2.2
``ndrop_bam.F90`` (unmodified code) with the species properties it reads from the CAM
physprops files.

    python make_fixture.py --cesm-jax <checkout with inputdata/> --out <npz>

Two reference results: with the translation's own (CESM) constants, and with the
physical constants replaced by legoESM's (module attributes set before the call), which
is what the port must reproduce to round-off.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cesm-jax", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    sys.path.insert(0, a.cesm_jax)
    from cesm_jax.cam.physics import ndrop_bam as NB
    from cesm_jax.cam.physics import wv_sat_methods as wsm
    from cesm_jax.cam.physics import wv_saturation as wvs
    from cesm_jax.cam.utils import physconst as pc
    from legoesm import constants as C

    r = np.random.default_rng(0)
    n, ns = a.n, len(NB.aername)
    wbar = np.where(r.uniform(size=n) < 0.05, r.uniform(-1.0, 0.0, n), 10.0 ** r.uniform(-3, 1.3, n))
    tair = r.uniform(200.0, 310.0, n)
    rho = r.uniform(0.2, 1.3, n)
    na = 10.0 ** r.uniform(3, 10, (n, ns)) * (r.uniform(size=(n, ns)) > 0.25)
    na[r.uniform(size=n) < 0.03] = 0.0                       # no aerosol at all
    ma = na / NB.num_to_mass_aer * 10.0 ** r.uniform(-0.5, 0.5, (n, ns))
    ma[r.uniform(size=(n, ns)) < 0.03] = 0.0                 # number without mass
    na[r.uniform(size=(n, ns)) < 0.03] = 0.0                 # mass without number
    args = [jnp.asarray(x) for x in (wbar, tair, rho, na, ma)]
    ref_cam = np.asarray(NB.ndrop_bam_run(*args))
    qs_cam = np.asarray(wvs.qsat(args[1], pc.rair * args[2] * args[1])[1])
    cam = dict(rair=pc.rair, rh2o=pc.rh2o, latvap=pc.latvap, cpair=pc.cpair, gravit=pc.gravit, rhoh2o=pc.rhoh2o,
               mwh2o=pc.mwh2o, r_universal=pc.r_universal, epsilo=wsm.EPSILO)
    # legoESM constants in the translation's modules (read at call time)
    pc.rair, pc.rh2o, pc.latvap, pc.cpair, pc.gravit, pc.rhoh2o = C.R_d, C.R_v, C.L_v, C.c_pd, C.g, C.rho_water  # latent-ok: ndrop_bam oracle constant
    NB.aten = 2.0 * C.M_water * NB.surften / (C.R_universal * pc.tmelt * C.rho_water)
    wsm.EPSILO, wsm.OMEPS = C.epsilon, 1.0 - C.epsilon
    ref_lego = np.asarray(NB.ndrop_bam_run(*args))
    qs_lego = np.asarray(wvs.qsat(args[1], pc.rair * args[2] * args[1])[1])
    sha = subprocess.run(["git", "-c", "safe.directory=*", "-C", a.cesm_jax, "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    meta = dict(cesm_jax=sha, names=list(NB.aername), surften=NB.surften, tmelt=pc.tmelt, cam_constants=cam,
                files=[x[2] for x in __import__("cesm_jax.cam.physics.rad_constituents", fromlist=["x"]).AEROSOLS])
    np.savez_compressed(a.out, meta=json.dumps(meta), wbar=wbar, tair=tair, rho=rho, na=na, ma=ma, ref_cam=ref_cam,
                        ref_lego=ref_lego, qs_cam=qs_cam, qs_lego=qs_lego, density=NB.density_aer,
                        dispersion=NB.dispersion_aer, hygro=NB.hygro_aer, num_to_mass=NB.num_to_mass_aer,
                        dryrad=NB.dryrad_aer)
    print("cases", n, "species", ns, "activated>0", int((ref_cam > 0).sum()), "max rel constants gap",
          float(np.max(np.abs(ref_lego - ref_cam) / np.maximum(ref_cam, 1e-300) * (ref_cam > 0))))
    for i, nm in enumerate(NB.aername):
        print(f"{nm:10s} hygro {NB.hygro_aer[i]:.3e} dispersion {NB.dispersion_aer[i]:.3f} dryrad_um {NB.dryrad_aer[i]*1e6:.4f} "
              f"density {NB.density_aer[i]:.0f} num_to_mass {NB.num_to_mass_aer[i]:.3e}")


if __name__ == "__main__":
    main()

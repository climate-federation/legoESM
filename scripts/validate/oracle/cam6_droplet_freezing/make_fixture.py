"""Oracle fixture for CAM's bulk-aerosol droplet freezing (``_warm_rain.mg2_droplet_freezing``
and the Meyers term of ``cam6_nucleate_ice.nucleati``): runs the cesm-jax translation of
CESM 2.2.2 ``micro_pumas_utils.F90::immersion_freezing`` / ``contact_freezing`` and
``nucleate_ice.F90::nucleati`` (unmodified) on random points.

    python make_fixture.py --cesm-jax <checkout> --out <npz>

The kernels read only tmelt, rhow and pi from the physical constants, which equal
legoESM's (asserted), so one reference serves.  Meyers uses CAM's Goff-Gratch svp.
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
    from cesm_jax.cam.physics import nucleate_ice as NI
    from cesm_jax.cam.physics.pumas import micro_pumas_utils as U
    from cesm_jax.cam.utils import physconst as pc
    from legoesm import constants as C
    assert U.tmelt == C.T_freeze and U.rhow == C.rho_water, (U.tmelt, U.rhow)

    r = np.random.default_rng(11)
    n = a.n
    t = np.where(r.uniform(size=n) < 0.1, r.uniform(269.15, 280.0, n), r.uniform(230.0, 269.15, n))
    p = r.uniform(2.0e4, 1.0e5, n)
    qcic = np.where(r.uniform(size=n) < 0.05, 0.0, 10.0 ** r.uniform(-8.0, np.log10(5e-3), n))
    ncic = 10.0 ** r.uniform(6.0, 9.0, n)                     # [1/kg]
    pgam = r.uniform(2.0, 15.0, n)
    lamc = (pgam + 1.0) / 10.0 ** r.uniform(np.log10(2e-6), np.log10(50e-6), n)
    relvar = 10.0 ** r.uniform(-3.0, 1.0, n)
    nacon = 10.0 ** r.uniform(2.0, 6.0, (n, 4)) * (r.uniform(size=(n, 4)) > 0.1)
    nacon[:, 0] = 0.0                                         # microp_aero bulk: bin 1 unused
    J = jnp.asarray
    mnuccc, nnuccc = U.immersion_freezing(J(t), J(pgam), J(lamc), J(qcic), J(ncic), J(relvar))
    rndst = jnp.broadcast_to(J(np.array([0.258e-6, 0.717e-6, 1.576e-6, 3.026e-6])), (n, 4))
    mnucct, nnucct = U.contact_freezing(J(t), J(p), rndst, J(nacon), J(pgam), J(lamc), J(qcic), J(ncic), J(relvar))

    # Meyers: nucleati (use_hetfrz_classnuc = .false.) with no aerosol, so only nimey remains
    tm = r.uniform(225.0, 278.0, n)
    pm = r.uniform(2.0e4, 1.0e5, n)
    qcm = np.where(r.uniform(size=n) < 0.3, 10.0 ** r.uniform(-14.0, -11.0, n), 10.0 ** r.uniform(-8.0, -3.0, n))
    rhom = pm / (pc.rair * tm)
    z = np.zeros(n)
    m = NI.nucleati(J(np.full(n, 0.5)), J(tm), J(pm), J(np.full(n, 1.0)), J(np.full(n, 0.5)), J(qcm), J(z),
                    J(z), J(rhom), J(z), J(z), J(z), 1.2)
    sha = subprocess.run(["git", "-c", "safe.directory=*", "-C", a.cesm_jax, "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    np.savez_compressed(
        a.out, meta=json.dumps(dict(cesm_jax=sha, rair=pc.rair, bimm=U.bimm, aimm=U.aimm)),
        t=t, p=p, qcic=qcic, ncic=ncic, pgam=pgam, lamc=lamc, relvar=relvar, nacon=nacon,
        mnuccc=np.asarray(mnuccc), nnuccc=np.asarray(nnuccc), mnucct=np.asarray(mnucct),
        nnucct=np.asarray(nnucct), mey_t=tm, mey_p=pm, mey_qc=qcm, mey_rho=rhom,
        onimey=np.asarray(m["onimey"]), nuci=np.asarray(m["nuci"]))
    print("points", n, "immersion>0", int((np.asarray(nnuccc) > 0).sum()), "contact>0",
          int((np.asarray(nnucct) > 0).sum()), "meyers>0", int((np.asarray(m["onimey"]) > 0).sum()))


if __name__ == "__main__":
    main()

"""Oracle fixture for ``cam6_bulk_aerosol_optics``: runs the cesm-jax translation of CESM 2.2.2
``aer_rad_props.F90`` (unmodified) on random columns.

    python make_fixture.py --cesm-jax <root with cesm_jax/ and inputdata/> --out <npz>

The translation reads the CAM property files (inputdata/atm/cam/physprops) at import.  Cases cover relative
humidity from 0 to above saturation (exact 0, 1 and table nodes included) and volcanic radii inside, outside
and at the ends of the radius table (zero radius included).
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np

SPECIES = ("sulf", "dust1", "dust2", "dust3", "dust4", "bcar1", "bcar2", "ocar1", "ocar2",
           "sslt1", "sslt2", "sslt3", "sslt4", "VOLC_MMR1", "VOLC_MMR2", "VOLC_MMR3")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cesm-jax", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.cesm_jax)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from cesm_jax.cam.physics import aer_rad_props as arp, rad_constituents as rc, wv_saturation

    assert tuple(x[1] for x in rc.AEROSOLS) == SPECIES, rc.AEROSOLS
    rng = np.random.default_rng(20261202)
    ncol, pver = 40, 6
    T = rng.uniform(190.0, 310.0, (ncol, pver))
    p = rng.uniform(5.0e3, 1.0e5, (ncol, pver))
    qs = np.asarray(wv_saturation.qsat(jnp.asarray(T), jnp.asarray(p))[1])
    rh = rng.uniform(0.0, 1.3, (ncol, pver))
    rh[0, :] = [0.0, 1.0, 0.5, 0.999, 1.0005, 0.9995]          # ends, a node, either side of the cap
    rh[1, :] = [0.0005, 0.001, 0.0015, 0.9985, 0.9975, 1.2]    # first and last table intervals
    q = rh * qs
    pdeldry = rng.uniform(200.0, 3000.0, (ncol, pver))
    mmr = {s: rng.uniform(0.0, 2.0e-8, (ncol, pver)) for s in SPECIES}
    radius = {k: np.exp(rng.uniform(np.log(1.0e-9), np.log(1.0e-5), (ncol, pver))) for k in (1, 2, 3)}
    for k in (1, 2, 3):
        radius[k][2, :2] = 0.0
    state = dict(t=jnp.asarray(T), pmid=jnp.asarray(p), q=jnp.asarray(q)[..., None], pdeldry=jnp.asarray(pdeldry))
    pbuf = {s: jnp.asarray(v) for s, v in mmr.items()}
    pbuf.update({f"VOLC_RAD_GEOM{k}": jnp.asarray(v) for k, v in radius.items()})
    sw = [np.asarray(x)[:, 1:] for x in arp.aer_rad_props_sw(0, state, pbuf)]  # drop the Fortran 0 layer (zeros)
    lw = np.asarray(arp.aer_rad_props_lw(0, state, pbuf))
    files = [x[2] for x in rc.AEROSOLS]
    sha = subprocess.run(["git", "-C", a.cesm_jax, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    np.savez_compressed(a.out, T=T, p=p, q=q, qs=qs, pdeldry=pdeldry, mmr=np.stack([mmr[s] for s in SPECIES]),
                        radius=np.stack([radius[k] for k in (1, 2, 3)]), tau=sw[0], tau_w=sw[1], tau_w_g=sw[2],
                        tau_w_f=sw[3], lw_abs=lw, species=np.array(SPECIES), files=np.array(files),
                        rga=float(arp.rga), cesm_jax=np.array(sha or "28bac06 (copy without .git)"))
    print("wrote", a.out, "tau max", sw[0].max(), "lw max", lw.max())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

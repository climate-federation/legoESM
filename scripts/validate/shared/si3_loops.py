"""SI3 traced-loop inputs."""
import jax.numpy as jnp
import numpy as np

from legoesm.ice import bitz_lipscomb as bl
from legoesm.ice.constants_config import NEMO_SI3_CONSTANTS_CONFIG
from scripts.validate.shared import si3_columns
from scripts.validate.shared.si3_ponds import (
    DECK_PND_NML,
    GRAVITY,
    R1_NLAY_I,
    R1_NLAY_S,
    R1_RDT,
    RDT,
    RHO_I,
    RHO_S,
    RHO_W,
)

JPJ = JPI = 6


def _fixture():
    namelist = {**si3_columns._deck(), **si3_columns.NML, **DECK_PND_NML,
                "ln_icedA": True, "rn_beta": 0.5, "rn_dmin": 8.0}
    categories = si3_columns._categories(seed=19)
    rng = np.random.default_rng(20261205)
    entries, flux0 = [], None
    for jl in range(5):
        cells = [categories[jl][i % len(categories[jl])] for i in range(JPJ * JPI)]
        e1, f1 = si3_columns._entry(cells)
        entry = {k: v.reshape((JPJ, JPI) + v.shape[1:]) for k, v in e1.items()}
        entry.update(at_i=jnp.full((JPJ, JPI), 0.75), sst=jnp.full((JPJ, JPI), 0.2),
                     o_i=jnp.full((JPJ, JPI), 10.0), hfx_err_dif=jnp.zeros((JPJ, JPI)),
                     hfx_dif=jnp.zeros((JPJ, JPI)))
        if flux0 is None:
            flux0 = bl.SI3DHFluxes(**{f: getattr(f1, f).reshape(JPJ, JPI) for f in f1._fields})
        entries.append(entry)
    a_ip = jnp.asarray(rng.uniform(0.02, 0.08, (JPJ, JPI, 5)))
    h_ip = jnp.asarray(rng.uniform(0.05, 0.14, (JPJ, JPI, 5)))
    h_il = jnp.asarray(rng.uniform(0.0, 0.02, (JPJ, JPI, 5)))
    a_i = np.stack([np.asarray(e["a_i"]) for e in entries], axis=-1)
    zero = jnp.zeros((JPJ, JPI))
    arrays = dict(
        category_entries=tuple(entries), category_fluxes=flux0, sfx_bri=zero, sfx_lam=zero,
        hfx_thd=zero, wfx_lam=zero, a_ip=a_ip, v_ip=h_ip * a_ip, h_ip=h_ip, v_il=h_il * a_ip,
        h_il=h_il, a_ip_frac=jnp.asarray(np.asarray(a_ip) / np.maximum(a_i, 1.0e-10)), wfx_pnd=zero,
    )
    static = dict(namelist=namelist, rDt_ice=RDT, r1_Dt_ice=R1_RDT, r1_nlay_i=R1_NLAY_I,
                  r1_nlay_s=R1_NLAY_S, rho_i=RHO_I, rho_s=RHO_S, rho_w=RHO_W, gravity=GRAVITY,
                  nn_hls=2, constants=NEMO_SI3_CONSTANTS_CONFIG)
    return arrays, static

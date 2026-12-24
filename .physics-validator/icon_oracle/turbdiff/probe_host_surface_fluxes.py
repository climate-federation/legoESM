"""W1 (2026-12-16) flux mismatch on the first banked runtime turbtran call.

Both schemes receive the same lowest-level wind, temperature and moisture,
surface temperature, moisture and roughness. The host uses the default
ICON lane bulk law and its lowest-level air density. ICON flux outputs
are downward. The table uses atmospheric signs for both schemes. The
latent-heat comparison converts ICON evaporation with the host's latent
heat convention. This is a diagnostic for one banked call, without a
tolerance or a trajectory claim.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics._shared import compute_rho
from legoesm.atmosphere.physics.turbulence.icon_turb import IconTurbLaneConfig
from legoesm.atmosphere.physics.turbulence.icon_turb_utilities import IconTurbConfig
from legoesm.atmosphere.physics.turbulence.surface_layer import surface_fluxes_at_lowest_level
from legoesm import constants
from legoesm.thermo import charged_latent_heat

from smooth_gaps import call_fn, turbtran_calls


def compare(bank):
    """Return the caller and both flux arrays in SH, LH, tau_x, tau_y order."""
    entry, data, fields = next(
        (entry, data, fields) for entry, data, fields in turbtran_calls(bank)
        if entry["iini"] == 0)
    data.close()
    icon = call_fn(IconTurbConfig(), entry)(fields)
    air_t = fields["t"][:, -1]
    air_q = fields["qv"][:, -1]
    surface_t = fields["t_g"]
    height = 0.5 * (fields["hhl"][:, -2] - fields["hhl"][:, -1])
    p_full = constants.p_ref * fields["epr"][:, -1] ** (1. / constants.kappa)
    rho = compute_rho(air_t, p_full, air_q)
    surface_cfg = IconTurbLaneConfig().surface

    def host(u, v, t, q, t_s, q_s, density, z, gz0):
        return surface_fluxes_at_lowest_level(
            u, v, t, q, t_s, q_s, density,
            surface_cfg._replace(z0=gz0 / constants.g), z)

    tx, ty, sh, lh, _ = jax.vmap(host)(
        fields["u"][:, -1], fields["v"][:, -1], air_t, air_q, surface_t,
        fields["qv_s"], rho, height, fields["gz0"])
    latent_heat = charged_latent_heat(surface_cfg.bulk_scheme, surface_t)
    icon_values = -jnp.stack(
        (icon.shfl_s, latent_heat * icon.qvfl_s, icon.umfl_s, icon.vmfl_s), axis=-1)
    return entry["file"], np.asarray(icon_values), np.asarray(jnp.stack((sh, lh, tx, ty), axis=-1))


def main():
    jax.config.update("jax_enable_x64", True)
    entry, icon, host = compare(Path(__file__).with_name("banked"))
    print(f"Runtime bank {entry}; JAX {jax.__version__}; each cell is ICON / host.")
    print("| Column | SH (W/m²) | LH (W/m²) | τx (Pa) | τy (Pa) |")
    print("|---:|---:|---:|---:|---:|")
    for index, (ref, model) in enumerate(zip(icon, host, strict=True)):
        print(f"| {index} | " + " | ".join(
            f"{a:.7g} / {b:.7g}" for a, b in zip(ref, model, strict=True)) + " |")
    print("max absolute differences (SH, LH, τx, τy):", np.max(np.abs(host - icon), axis=0))


if __name__ == "__main__":
    main()

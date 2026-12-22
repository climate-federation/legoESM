"""Synthetic spectral tracer carry."""
import jax.numpy as jnp
from legoesm.core.tracers import make_full_moisture_registry

_EXTRA = make_full_moisture_registry().names[3:]   # q_i q_s q_g N_c N_r N_i


def _carry(n_lat=8, n_lon=16, nlev=4, extras=False):
    """A minimal SegmentCarry, with or without the six optional species."""
    from legoesm.core.state import HydrostaticState
    from legoesm.driver.compiled_segments import pack_carry
    from legoesm.core.field import Field

    d3, d2 = ("lat", "lon", "level"), ("lat", "lon")
    s3, s2 = (n_lat, n_lon, nlev), (n_lat, n_lon)
    z3, z2 = jnp.zeros(s3), jnp.zeros(s2)
    hstate = HydrostaticState(
        u=Field(z3, name="u", dims=d3, units="m/s"),
        v=Field(z3, name="v", dims=d3, units="m/s"),
        T=Field(jnp.full(s3, 280.0), name="T", dims=d3, units="K"),
        p_s=Field(jnp.full(s2, 1.0e5), name="p_s", dims=d2, units="Pa"),
        phis=Field(z2, name="phis", dims=d2, units="m2/s2"),
    )
    # Distinct NON-ZERO values per species: a converter that creates the six
    # keys but drops or zeroes their contents would pass with zero seeds.
    seeds = ({name: jnp.full(s3, 1.0 + i) for i, name in enumerate(_EXTRA)}
             if extras else {})
    return pack_carry(
        hstate, q_v=jnp.full(s3, 1e-3), q_c=z3, q_r=z3,
        held_dT_rad=z3, held_sw_net_sfc=z2, held_lw_net_sfc=z2,
        held_sw_up_toa=z2, held_lw_up_toa=z2, held_sw_down_toa=z2,
        step_index=0, **seeds,
    )

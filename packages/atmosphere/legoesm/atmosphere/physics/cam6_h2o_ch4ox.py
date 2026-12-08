"""CAM6 prescribed water-vapour source from methane oxidation.

ORACLE.  CAM6 (cesm2.1) ``bld/build-namelist`` "for cam6 add h2o source from
methane oxidation" (``h2o_ch4ox_ext_file`` -> ``ext_frc_specifier`` 'H2O'),
read by ``mozart/mo_extfrc.F90`` through ``utils/tracer_data.F90``
(INTERP_MISSING_MONTHS, linear-in-pressure ``vert_interp``) and applied by the
trop_mam4 chemistry as a production of H2O [molecules/cm3/s]:
d(vmr)/dt = F / n_air, n_air = p / (k_B T) [molecules/m3], and
d(mmr)/dt = d(vmr)/dt * M_h2o / M_dry (trop_mam4 mbar = dry-air molar mass).
Temperature is not changed (chemistry tendency carries only q).

Budget (RULE 0).  Water: an EXTERNAL source (the CH4 it comes from is not a
model tracer).  Column water gains sum_k dq_k/dt * dp_k / g, which equals the
file's molecular production integrated over the column's height (test
``test_column_water_equals_molecules_produced``).  The module's own
surface-pressure tendency is zero: the MPAS lane applies water tendencies
with their mass (``apply_physics_water_mass``: p_s rises by the added
water, dry mass exact; test ``test_lane_water_mass_routing_closes``), and
the ledger books the source in its "other" row.
Energy: the vapour enters at the local temperature with no latent release,
as in CAM (vote V5 A) -- an external source of vapour enthalpy and latent
content, not compensated.  Momentum: untouched.

KNOWN DIFFERENCES from CAM (votes V1-V4, recorded in DEPARTURES_FUNCTIONS):
zonal mean of the lat-lon file; the file is put on fixed pressure levels
``hyam*P0 + hybm*1e5`` offline (exact above the hybrid levels' pure-pressure
part).  As in CAM, the source is interpolated every physics step to the
step's time and pressures (vote S2 C): the two bracketing monthly records
(on the columns' latitudes) are held as forcing, blended with the step's
time weight and interpolated linearly in pressure here, holding the end
values; above the file's top level CAM scales by p/p_top -- never reached,
the file top (WACCM L70, ~5e-4 Pa) is far above any model top (vote D2 A).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants

__physics_contract__ = {
    "summary": "CAM6 prescribed H2O production from CH4 oxidation (h2o_ch4ox_ext_file).",
    "inputs": {"h2o_ch4ox_lo/hi": "molecules/cm3/s (bracketing records on plev)",
               "T": "K", "p_full": "Pa"},
    "outputs": {"dq_dt": "kg/kg/s (specific-humidity tendency)"},
    "sign_convention": "dq_dt >= 0 wherever the prescribed production is >= 0 (source).",
    "conserves": ["none"],
    "differentiable": True,
    "reference": ("CAM6 bld/build-namelist h2o_ch4ox_ext_file; "
                  "src/chemistry/mozart/mo_extfrc.F90; utils/tracer_data.F90"),
    "idealized_test": ("tests/atmosphere/hydrostatic/unit/test_cam6_h2o_ch4ox.py: "
                       "column water gain equals molecules produced (fp64)."),
}

_CM3_PER_M3 = 1.0e6


def h2o_ch4ox_tendency(prod, T, p_full):
    """Specific-humidity tendency [kg/kg/s] from H2O production ``prod``
    [molecules/cm3/s] at temperature ``T`` [K] and pressure ``p_full`` [Pa]."""
    return (prod * _CM3_PER_M3 * constants.k_B * T / p_full
            * constants.M_h2o / constants.M_dry)


def h2o_ch4ox_on_levels(lo, hi, w, plev, p_full):
    """Production [molecules/cm3/s] at ``p_full`` (ncol, nlev): records
    ``lo``/``hi`` (ncol, nplev) on ascending ``plev`` blended with time
    weight ``w``, linear in pressure, end values held (CAM vert_interp)."""
    f = lo + w * (hi - lo)
    return jax.vmap(jnp.interp, in_axes=(0, None, 0))(p_full, plev, f)


def make_cam6_h2o_ch4ox_physics():
    """MPAS-lane physics module: the source from ``forcing["h2o_ch4ox_*"]``."""
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticTendencies

    def physics_fn(state, mesh, sigma_coord, forcing=None):
        if forcing is None or "h2o_ch4ox_lo" not in forcing:
            raise ValueError("cam6_h2o_ch4ox_file is set but no h2o_ch4ox "
                             "forcing reached the physics this step")
        if not state.tracers or "q_v" not in state.tracers:     # vote D1 A
            raise ValueError("cam6_h2o_ch4ox needs a q_v tracer: a dry state "
                             "would discard the water source")
        T = state.T.data
        p_full = sigma_coord.pressure_at_full(state.p_s.data).reshape(T.shape)
        ncol = p_full.reshape(-1, p_full.shape[-1]).shape[0]
        prod = h2o_ch4ox_on_levels(
            jnp.asarray(forcing["h2o_ch4ox_lo"], T.dtype).reshape(ncol, -1),
            jnp.asarray(forcing["h2o_ch4ox_hi"], T.dtype).reshape(ncol, -1),
            jnp.asarray(forcing["h2o_ch4ox_w"], T.dtype),
            jnp.asarray(forcing["h2o_ch4ox_plev"], T.dtype),
            p_full.reshape(ncol, -1)).reshape(T.shape)
        dq = h2o_ch4ox_tendency(prod, T, p_full)
        zero = jnp.zeros_like
        return HydrostaticTendencies(
            du_dt=state.u.replace(data=zero(state.u.data), name="du_dt_ch4ox"),
            dv_dt=(None if state.v is None
                   else state.v.replace(data=zero(state.v.data), name="dv_dt_ch4ox")),
            dT_dt=state.T.replace(data=zero(T), name="dT_dt_ch4ox"),
            dp_s_dt=state.p_s.replace(data=zero(state.p_s.data), name="dp_s_dt_ch4ox"),
            dphis_dt=state.phis.replace(data=zero(state.phis.data), name="dphis_dt_ch4ox"),
            tracer_tendencies={"q_v": Field(data=dq, name="dq_v_dt_ch4ox",
                                            dims=state.T.dims, units="kg/kg/s")},
        )

    physics_fn._wants_forcing = True
    physics_fn.reset_state = lambda: None
    return physics_fn

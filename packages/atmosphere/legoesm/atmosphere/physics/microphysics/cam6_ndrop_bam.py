"""CAM bulk-aerosol droplet activation (``ndrop_bam.F90``, CESM 2.2.2).

The supersaturation balance is the one ``ndrop.F90`` uses for modal aerosol
(Abdul-Razzak & Ghan 2000), already ported as
:func:`arg_activation.cam6_activate_single_updraft`; ``ndrop_bam_run`` differs
only in its inputs: one lognormal mode per bulk species with file properties,
volume = mass / density, the melting point as reference temperature, CAM's
tabulated saturation curve, and the cell's own updraft in the empty-species
limit.  Checked against the cesm-jax translation (28bac06) of ``ndrop_bam_run``.

``ndrop_bam_ccn`` (history diagnostics only) is not ported.  The switches on
model state (species present, updraft positive) are the modal port's HARD ones,
so the result is differentiable away from them only (it steps at zero updraft
when a species has number but no mass).  As in CAM, the three volcanic species
have a geometric standard deviation below 1 in the property files and count as
fully activated; their number is negligible.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.arg_activation import cam6_activate_single_updraft
from legoesm.thermo import saturation_specific_humidity_cam_table

__physics_contract__ = {
    "summary": "CAM ndrop_bam_run: droplets activated from prescribed bulk aerosol at a given updraft.",
    "inputs": {"wbar": "m/s", "tair": "K", "rhoair": "kg/m^3", "na": "1/m^3 (per species)",
               "ma": "kg/m^3 (per species)"},
    "outputs": {"nact": "1/kg (activated droplet number, in cloud)"},
    "sign_convention": "nact >= 0; 0 where the updraft is not positive",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "CESM 2.2.2 ndrop_bam.F90 (Abdul-Razzak & Ghan 2000)",
    "idealized_test": "cesm-jax ndrop_bam_run on identical inputs and constants, fp64 rtol 1e-12",
}


# An empty species enters the supersaturation sum with eta = 2e10 here (ndrop_bam.F90:
# etafactor1 = 2 alw sqrt(alw), etafactor2max = 1e10/(alpha wbar)^1.5) and with 1e10 in
# ndrop.F90's modal form (etafactor1 without the 2, wmaxf fixed).  Handing the shared kernel
# the updraft divided by 2^(2/3) as its "maximum updraft" gives the bulk value.
_EMPTY_SPECIES_UPDRAFT_FACTOR = 2.0 ** (-2.0 / 3.0)


class BulkAerosolProps(NamedTuple):
    """Per-species bulk properties from the CAM physprops files (``bulk_props_init``)."""
    names: tuple            # species names, file order
    density: tuple          # [kg/m^3]
    dispersion: tuple       # geometric standard deviation [-]
    hygro: tuple            # hygroscopicity [-]
    num_to_mass: tuple      # [1/kg]


def bulk_number_and_mass(mmr, rho, props: BulkAerosolProps, sulfate_scale):
    """``(naer2 [1/m^3], maerosol [kg/m^3])`` with a leading species axis, from mass mixing
    ratios ``mmr`` ``(nspecies,) + F`` (microp_aero.F90: sulfate number scaled by
    ``microp_aero_bulk_scale``)."""
    shape = (len(props.names),) + (1,) * (mmr.ndim - 1)
    maer = mmr * rho
    scale = jnp.asarray([sulfate_scale if n == "SULFATE" else 1.0 for n in props.names]).reshape(shape)
    return maer * jnp.asarray(props.num_to_mass).reshape(shape) * scale, maer


def ndrop_bam_run(wbar, tair, rhoair, na, ma, props: BulkAerosolProps, qs=None):
    """Activated droplet number [1/kg] (ndrop_bam.F90 ``ndrop_bam_run``).

    ``na`` [1/m^3] and ``ma`` [kg/m^3] carry a leading species axis; ``rhoair`` is
    CAM's ``p/(R_d T)``.  ``qs`` [kg/kg]: saturation specific humidity; default CAM's
    tabulated ``qsat`` at its smooth defaults (``legoesm.thermo``; pass the hard-limit
    value to reproduce the reference exactly).
    """
    shape = (len(props.names),) + (1,) * jnp.ndim(tair)
    volume = ma / jnp.asarray(props.density).reshape(shape)
    hygro = jnp.broadcast_to(jnp.asarray(props.hygro).reshape(shape), jnp.shape(na))
    if qs is None:
        qs = saturation_specific_humidity_cam_table(tair, constants.R_d * rhoair * tair)
    up = wbar > 0.0
    fn = cam6_activate_single_updraft(
        wbar, tair, rhoair, na, volume, hygro, jnp.asarray(props.dispersion),
        jnp.where(up, wbar, 1.0) * _EMPTY_SPECIES_UPDRAFT_FACTOR, t_ref=constants.T_freeze, qs=qs)[0]
    return jnp.sum(fn * na, axis=0) / rhoair

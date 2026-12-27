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
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics._warm_rain import MG2_QSMALL
from legoesm.atmosphere.physics.microphysics.arg_activation import cam6_activate_single_updraft
from legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice import MINCLD
from legoesm.core.smooth import floor_ln, ramp_above_ln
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


SULFATE_BULK_SCALE = 2.0         # microp_aero_bulk_scale namelist default (microp_aero.F90)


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
    scale = jnp.asarray([sulfate_scale if n == "SULFATE" else 1.0 for n in props.names], maer.dtype).reshape(shape)
    return maer * jnp.asarray(props.num_to_mass, maer.dtype).reshape(shape) * scale, maer


def ndrop_bam_run(wbar, tair, rhoair, na, ma, props: BulkAerosolProps, qs=None):
    """Activated droplet number [1/kg] (ndrop_bam.F90 ``ndrop_bam_run``).

    ``na`` [1/m^3] and ``ma`` [kg/m^3] carry a leading species axis; ``rhoair`` is
    CAM's ``p/(R_d T)``.  ``qs`` [kg/kg]: saturation specific humidity; default CAM's
    tabulated ``qsat`` at its smooth defaults (``legoesm.thermo``; pass the hard-limit
    value to reproduce the reference exactly).
    """
    shape = (len(props.names),) + (1,) * jnp.ndim(tair)
    volume = ma / jnp.asarray(props.density, tair.dtype).reshape(shape)
    hygro = jnp.broadcast_to(jnp.asarray(props.hygro, tair.dtype).reshape(shape), jnp.shape(na))
    if qs is None:
        qs = saturation_specific_humidity_cam_table(tair, constants.R_d * rhoair * tair)
    up = wbar > 0.0
    fn = cam6_activate_single_updraft(
        wbar, tair, rhoair, na, volume, hygro, jnp.asarray(props.dispersion, tair.dtype),
        jnp.where(up, wbar, 1.0) * _EMPTY_SPECIES_UPDRAFT_FACTOR, t_ref=constants.T_freeze, qs=qs)[0]
    return jnp.sum(fn * na, axis=0) / rhoair


def load_bulk_aerosol_props(paths) -> BulkAerosolProps:
    """``bulk_props_init`` (phys_prop.F90) of each CAM physprops file, in ``paths`` order."""
    import netCDF4

    rows = []
    for path in paths:
        with netCDF4.Dataset(str(path)) as d:
            d.set_auto_mask(False)
            g = lambda n: float(np.asarray(d[n][:], dtype=np.float64).reshape(-1)[0])  # noqa: E731
            rows.append((d["name"][:].tobytes().decode().strip("\0 "), g("density"), g("sigma_logr"),
                         g("hygroscopicity"), g("num_to_mass_ratio")))
    return BulkAerosolProps(*(tuple(c) for c in zip(*rows)))


# microp_aero.F90 bulk branch: contact nuclei nacon(:,:,1:4) = 0, DUST2, DUST3, DUST4 number
CONTACT_DUST_SPECIES = (None, "DUST2", "DUST3", "DUST4")


def cam6_bulk_contact_nacon(mmr, tair, pmid, props: BulkAerosolProps, top_lev,
                            sulfate_scale=SULFATE_BULK_SCALE):
    """MG2 contact-freezing nuclei ``nacon`` (4, ncol, nlev) [1/m^3] from the bulk aerosol
    mixing ratios ``mmr`` (nspecies, ncol, nlev) in ``props`` order (microp_aero_run bulk
    branch; the same number bulk activation uses).  Zero above ``top_lev`` (static).  CAM
    also zeroes it at T >= 269.15 K; that gate is the freezing kernels' own
    (:func:`_warm_rain.mg2_droplet_freezing`).  A missing dust species raises."""
    rho = pmid / (constants.R_d * tair)
    na, _ = bulk_number_and_mass(mmr, rho, props, sulfate_scale)
    below = (jnp.arange(tair.shape[-1]) >= top_lev).astype(tair.dtype)
    z = jnp.zeros_like(tair)
    return jnp.stack([z if n is None else na[props.names.index(n)] * below
                      for n in CONTACT_DUST_SPECIES])


class Cam6BulkActivation(NamedTuple):
    """Start-up constants of bulk droplet activation: the CAM radiation aerosol setup
    (``Cam6RadiationAerosol``: files, species order), the species' bulk properties in
    that order, CAM's ``trop_cloud_top_lev`` (0-based) and the RULE 5 log widths of
    :func:`cam6_bulk_npccn`'s two switches (cloud-water gate, cloud-fraction floor)."""
    aerosol: object
    props: BulkAerosolProps
    top_lev: int
    qc_log_width: float
    cf_log_width: float


def cam6_bulk_npccn(nc, tair, pmid, q_c, wsub, ast, mmr, props: BulkAerosolProps, top_lev, dtmicro,
                    qc_log_width, cf_log_width, sulfate_scale=SULFATE_BULK_SCALE):
    """CAM6 ``microp_aero_run`` bulk-aerosol branch: ``npccn`` [1/kg/s] (ncol, nlev).

    ``npccn = (dum max(ast, mincld) - nc) / dt`` with ``dum = ndrop_bam_run(wsub, ...)`` where
    ``q_c >= qsmall``, else 0; zero above ``top_lev`` (static).  ``nc`` grid-mean droplet
    number [1/kg]; ``mmr`` (nspecies, ncol, nlev) [kg/kg] in ``props`` order;
    ``rho = p/(R_d T)``.  Number source only: no mass or energy changes here.

    KNOWN DIFFERENCE (RULE 5): both switches act on model state.  At ``qc_log_width > 0``
    the ``q_c >= qsmall`` gate is a C2 ramp in ``ln q_c`` (0 at qsmall, 1 from
    ``qsmall e^qc_log_width``; :func:`ramp_above_ln`); at ``cf_log_width > 0``
    ``max(ast, mincld)`` is a C1 max in ``ln`` space (:func:`floor_ln`).  Each width at 0
    is that switch of CAM exactly.  Separate widths: vote B (GLM B, codex B, author A).
    """
    rho = pmid / (constants.R_d * tair)
    na, ma = bulk_number_and_mass(mmr, rho, props, sulfate_scale)
    gate = ((q_c >= MG2_QSMALL).astype(tair.dtype) if qc_log_width == 0
            else ramp_above_ln(q_c, MG2_QSMALL, qc_log_width))
    dum = gate * ndrop_bam_run(wsub, tair, rho, na, ma, props)
    npccn = (dum * floor_ln(ast, MINCLD, cf_log_width) - nc) / dtmicro
    return jnp.where(jnp.arange(tair.shape[-1]) >= top_lev, npccn, 0.0)

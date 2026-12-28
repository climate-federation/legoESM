"""CAM6 bulk-aerosol and by-radius stratospheric aerosol optics.

Port of CESM 2.2.2 CAM ``physics/cam/phys_prop.F90`` (table readers) and
``physics/cam/aer_rad_props.F90`` (band optics), as translated in cesm-jax
28bac06 (``cam/physics/phys_prop.py``, ``cam/physics/aer_rad_props.py``):

* ``hygroscopic`` species (sulfate, sea salt, hydrophilic carbon): the file's
  8-point relative-humidity tables are densified at load to ``nrh = 1000``
  points (``hygroscopic_optics_init``: exponential interpolation for
  extinction and longwave absorption, linear for single-scattering albedo and
  asymmetry, each normalised by its first entry); at run time
  ``r = min(q/qs, 1)``, ``k = min(floor(nrh r) + 1, nrh - 1)``,
  ``w = nrh r - k`` (1-based ``k``) and ``value = (1 + w) a(k+1) - w a(k)``
  (``get_hygro_rad_props``);
* ``insoluble`` species (dust, hydrophobic carbon): the first humidity entry;
* ``volcanic_radius{1,2,3}`` modes: tables on ``mu = log(geometric radius)``,
  ``mu`` clamped to the table, linear interpolation of extinction, scattering
  and asymmetry-weighted scattering (``get_volcanic_radius_rad_props``);
* per species ``tau = mass ext``, ``tau_w = tau ssa``, ``tau_w_g = tau_w g``,
  ``tau_w_f = tau_w_g g``, summed over species; longwave absorption optical
  depth ``mass abs`` per band.  ``mass = mmr * dry pressure thickness / g``
  [kg/m2] is the caller's.

Bands are RRTMG's (14 shortwave, 16 longwave) as on the files;
:func:`rrtmg_sw_to_solver_bands` rotates the shortwave axis to the RRTMGP
order (820-2600 1/cm last -> first; band-to-band, as the CAM cloud tables).

KNOWN DIFFERENCE (RULE 5): the humidity truncation ``min(q/qs, 1)`` depends on
the model's humidity.  At the default it is ``smooth_min_c1`` of width
``Cam6BulkAerosolConfig.rh_cap_width`` (relative-humidity units): equal to CAM
outside ``|q/qs - 1| < width/2`` and at most ``width/8`` below it at
saturation.  ``rh_cap_width = 0`` is CAM exactly.  The table lookup itself is
continuous in humidity (piecewise linear).  The radius lookup depends only on
the prescribed file radius and is ported exactly.

KNOWN DIFFERENCE: for a NEGATIVE humidity CAM's table index is 0 (out of
bounds in Fortran; the cesm-jax translation wraps to the last entry).  The port
keeps the first interval and extrapolates it linearly below zero.  Measured on
the July day-180 state: 700 of 1.3 million layers carry negative vapour (down
to -7e-6 kg/kg); there the two differ by up to 39 % of the largest layer
optical depth, elsewhere by 1.5e-5 relative (constants).

PRESCRIBED OPTICS (:class:`Cam6PrescribedOptics`): in place of species and
tables, the layer optics the original CAM6 itself handed to RRTMG, as monthly
means per pascal (sunlit means weighted with the cosine of the solar zenith
angle; the humidity growth of the particles and the volcanic part are already
in them).

The property files stay outside the repo (CESM inputdata
``atm/cam/physprops``).  Prescribed aerosol: no model mass or energy is touched.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.smooth import smooth_min_c1

__param_spec__ = {
    "Cam6BulkAerosolConfig": {
        "scheme_key": "atm.rad.Cam6BulkAerosolConfig",
        "excluded": {
            "rh_cap_width": "numerics: RULE 5 smoothing width of CAM's min(q/qs, 1) "
                            "(aer_rad_props.F90 get_hygro_rad_props), 0 = CAM",
        },
        "params": {},
    },
}

# --- CAM radconstants.F90 ---
NRH = 1000          # densified relative-humidity points
N_SW_BANDS = 14     # RRTMG nswbands
N_LW_BANDS = 16     # RRTMG nlwbands

_HYGRO = "hygroscopic"
_INSOL = "insoluble"
_VOLC = ("volcanic_radius", "volcanic_radius1", "volcanic_radius2", "volcanic_radius3")


class Cam6BulkAerosolConfig(NamedTuple):
    # --- smoothing (RULE 5) ---
    rh_cap_width: float = 0.01


class Cam6AerosolSpecies(NamedTuple):
    """One physprops file.  ``kind`` hygroscopic: tables (NRH, nband);
    insoluble: (nband,); volcanic_radius*: (nmu, nband) with ``mu`` (nmu,) and
    ``sw_ssa`` = scattering, ``sw_asm`` = asymmetry-weighted scattering."""
    kind: str
    sw_ext: np.ndarray
    sw_ssa: np.ndarray
    sw_asm: np.ndarray
    lw_abs: np.ndarray
    mu: np.ndarray | None = None


def _interp_index(x, y):
    """Interval index of ``exp_interpol`` / ``lin_interpol`` (phys_prop.F90)."""
    return np.clip(np.searchsorted(x[1:], y, side="left"), 0, x.size - 2)


def _exp_interpol(x, f, y):
    k = _interp_index(x, y)
    a = np.log(f[k + 1] / f[k]) / (x[k + 1] - x[k])
    return f[k] * np.exp(a * (y - x[k]))


def _lin_interpol(x, f, y):
    k = _interp_index(x, y)
    return f[k] + (f[k + 1] - f[k]) / (x[k + 1] - x[k]) * (y - x[k])


def load_cam6_aerosol_species(path) -> Cam6AerosolSpecies:
    """Read one CAM ``*_rrtmg_*.nc`` / ``volc_camRRTMG_byradius_*.nc`` property
    file (``aerosol_optics_init``).  Raises on an optics method outside the
    three above, and on a band count other than RRTMG's."""
    import netCDF4

    with netCDF4.Dataset(str(path)) as d:
        d.set_auto_mask(False)
        if (d.dimensions["sw_band"].size, d.dimensions["lw_band"].size) != (N_SW_BANDS, N_LW_BANDS):
            raise ValueError(f"{path}: not on the RRTMG {N_SW_BANDS}/{N_LW_BANDS} bands")
        kind = d["opticsmethod"][:].tobytes().decode().strip("\0 ")

        def get(name):  # (rh or mu, band), float64
            return np.asarray(d[name][:], dtype=np.float64).T

        if kind == _HYGRO:
            frh = np.asarray(d["rh"][:], dtype=np.float64)
            rh = np.arange(NRH) / NRH
            dens = lambda f, fn: np.stack(  # noqa: E731
                [fn(frh, f[:, b] / f[0, b], rh) * f[0, b] for b in range(f.shape[1])], axis=1)
            return Cam6AerosolSpecies(kind, dens(get("ext_sw"), _exp_interpol), dens(get("ssa_sw"), _lin_interpol),
                                      dens(get("asm_sw"), _lin_interpol), dens(get("abs_lw"), _exp_interpol))
        if kind == _INSOL:
            return Cam6AerosolSpecies(kind, get("ext_sw")[0], get("ssa_sw")[0], get("asm_sw")[0], get("abs_lw")[0])
        if kind in _VOLC:
            # file layout (mu, band) after the transpose of cesm-jax's (band, mu)
            t = lambda name: np.asarray(d[name][:], dtype=np.float64)  # noqa: E731
            return Cam6AerosolSpecies(kind, t("bext_sw"), t("bsca_sw"), t("basc_sw"), t("babs_lw"),
                                      np.asarray(d["mu_samples"][:], dtype=np.float64))
    raise ValueError(f"{path}: optics method {kind!r} is not ported (hygroscopic, insoluble, volcanic_radius*)")


def rh_table_weights(rh, config: Cam6BulkAerosolConfig = Cam6BulkAerosolConfig()):
    """CAM's humidity index and weight for ``rh = q/qs``: 0-based ``k`` such that
    the value is ``(1 + w) a[k] - w a[k - 1]``."""
    r = smooth_min_c1(rh, 1.0, config.rh_cap_width)
    x = r * NRH
    # lower bound: rounding guard only (rh >= 0); upper bound is CAM's min(., nrh - 1)
    k = jnp.clip(jnp.floor(x) + 1.0, 1.0, NRH - 1.0)
    return k.astype(jnp.int32), x - k


def _zeros(mass, nband):
    return jnp.zeros(mass.shape[1:] + (nband,), dtype=mass.dtype)


def cam6_aerosol_optics(species, mass, rh, radius=None,
                        config: Cam6BulkAerosolConfig = Cam6BulkAerosolConfig()):
    """Band optics of ``aer_rad_props_sw`` / ``aer_rad_props_lw``.

    species: sequence of :class:`Cam6AerosolSpecies`; mass (nspecies, ...)
    [kg/m2] per layer; rh (...) = q/qs; radius: {species index: (...) geometric
    radius [m]} for the volcanic_radius* entries.
    Returns (tau, tau_w, tau_w_g, tau_w_f) (..., 14) and the longwave
    absorption optical depth (..., 16), RRTMG band order."""
    k, w = rh_table_weights(rh, config)
    w = w[..., None]
    acc = [_zeros(mass, N_SW_BANDS) for _ in range(4)]
    lw = _zeros(mass, N_LW_BANDS)
    for i, sp in enumerate(species):
        m = mass[i][..., None]
        if sp.kind == _HYGRO:
            at = lambda a: (1.0 + w) * jnp.asarray(a, mass.dtype)[k] - w * jnp.asarray(a, mass.dtype)[k - 1]  # noqa: E731
            ext, ssa, asm = at(sp.sw_ext), at(sp.sw_ssa), at(sp.sw_asm)
            t = (m * ext, m * ext * ssa, m * ext * ssa * asm, m * ext * ssa * asm * asm)
            lw = lw + m * at(sp.lw_abs)
        elif sp.kind == _INSOL:
            ext, ssa, asm = (jnp.asarray(a, mass.dtype) for a in (sp.sw_ext, sp.sw_ssa, sp.sw_asm))
            t = (m * ext, m * ext * ssa, m * ext * ssa * asm, m * ext * ssa * asm * asm)
            lw = lw + m * jnp.asarray(sp.lw_abs, mass.dtype)
        elif sp.kind in _VOLC:
            if radius is None or i not in radius:
                raise ValueError(f"species {i} ({sp.kind}) needs its geometric radius")
            kmu, wmu = _volcanic_mu_weights(radius[i], sp.mu)
            wm = wmu[..., None]
            at = lambda a: (1.0 - wm) * jnp.asarray(a, mass.dtype)[kmu - 1] + wm * jnp.asarray(a, mass.dtype)[kmu]  # noqa: E731
            ext, scat, ascat = at(sp.sw_ext), at(sp.sw_ssa), at(sp.sw_asm)
            pos = scat > 0.0
            g = jnp.where(pos, ascat / jnp.where(pos, scat, 1.0), 0.0)
            t = (m * ext, m * scat, m * ascat, m * g * ascat)
            lw = lw + m * at(sp.lw_abs)
        else:
            raise ValueError(f"species {i}: unknown optics kind {sp.kind!r}")
        acc = [a + b for a, b in zip(acc, t)]
    return (*acc, lw)


def _volcanic_mu_weights(geometric_radius, r_mu):
    """1-based ``kmu`` and weight of ``get_volcanic_radius_rad_props``; the
    radius is prescribed file data, so the clamps are CAM's (not smoothed)."""
    nmu = r_mu.shape[0]
    mu_max, mu_min = float(r_mu[nmu - 1]), float(r_mu[0])
    pos = geometric_radius > 0.0
    mu = jnp.where(pos, jnp.log(jnp.where(pos, geometric_radius, 1.0)), 0.0)
    mutrunc = jnp.maximum(jnp.minimum(mu, mu_max), mu_min)
    kmu = jnp.trunc(jnp.maximum(jnp.minimum(
        1.0 + (mutrunc - mu_min) / (mu_max - mu_min) * (nmu - 1), nmu - 1.0), 1.0)).astype(jnp.int32)
    rmu = jnp.asarray(r_mu, mutrunc.dtype)
    wmu = jnp.maximum(jnp.minimum((mutrunc - rmu[kmu - 1]) / (rmu[kmu] - rmu[kmu - 1]), 1.0), 0.0)
    return kmu, wmu


def rrtmg_sw_to_solver_bands(x):
    """Rotate the last (band) axis from RRTMG order (820-2600 1/cm last) to the
    RRTMGP order the solver uses (820-2680 1/cm first)."""
    return jnp.concatenate([x[..., -1:], x[..., :-1]], axis=-1)


def aerosol_layer_optics(tau, tau_w, tau_w_g, tau_w_f=None):
    """``(optical depth, single-scattering albedo, asymmetry)`` per band from the
    sums of :func:`cam6_aerosol_optics`.  With ``tau_w_f`` the aerosol is
    delta-scaled by CAM's forward term ``f = tau_w_f / tau_w`` (``f = g^2``
    per species): ``tau (1 - w f)``, ``w (1 - f) / (1 - w f)``,
    ``(g - f) / (1 - f)``, which keeps ``tau (1 - w)`` and ``tau (1 - w g)``.

    KNOWN DIFFERENCE: CAM's RRTMG delta-scales the Rayleigh + aerosol mixture
    with the mixture's ``g^2``; the RRTMGP solver here does not delta-scale
    what it is handed, so the scaling is applied to the aerosol alone."""
    pos_t, pos_w = tau > 0.0, tau_w > 0.0
    w = jnp.where(pos_t, tau_w / jnp.where(pos_t, tau, 1.0), 0.0)
    g = jnp.where(pos_w, tau_w_g / jnp.where(pos_w, tau_w, 1.0), 0.0)
    if tau_w_f is None:
        return tau, w, g
    f = jnp.where(pos_w, tau_w_f / jnp.where(pos_w, tau_w, 1.0), 0.0)
    return tau * (1.0 - w * f), w * (1.0 - f) / (1.0 - w * f), (g - f) / (1.0 - f)


# --- CAM prescribed aerosol as the radiation solver's aerosol -----------------
# rad_climate of the bulk-aerosol CAM6 configuration (model name, property file),
# and CAM6's three stratospheric sulfate modes (mass name, radius name, file).
BULK_PROPERTY_FILES = (
    ("sulf", "sulfate_rrtmg_c080918.nc"), ("dust1", "dust1_rrtmg_c080918.nc"), ("dust2", "dust2_rrtmg_c080918.nc"),
    ("dust3", "dust3_rrtmg_c080918.nc"), ("dust4", "dust4_rrtmg_c080918.nc"), ("bcar1", "bcpho_rrtmg_c080918.nc"),
    ("bcar2", "bcphi_rrtmg_c080918.nc"), ("ocar1", "ocpho_rrtmg_c080918.nc"), ("ocar2", "ocphi_rrtmg_c080918.nc"),
    ("sslt1", "seasalt1_rrtmg_c080918.nc"), ("sslt2", "seasalt2_rrtmg_c080918.nc"),
    ("sslt3", "seasalt3_rrtmg_c080918.nc"), ("sslt4", "seasalt4_rrtmg_c080918.nc"))
STRAT_PROPERTY_FILES = (
    ("VOLC_MMR1", "VOLC_RAD_GEOM1", "volc_camRRTMG_byradius_sigma1.6_mode1_c170214.nc"),
    ("VOLC_MMR2", "VOLC_RAD_GEOM2", "volc_camRRTMG_byradius_sigma1.6_mode2_c170214.nc"),
    ("VOLC_MMR3", "VOLC_RAD_GEOM3", "volc_camRRTMG_byradius_sigma1.2_mode3_c170214.nc"))


class Cam6RadiationAerosol(NamedTuple):
    """Start-up constants: the files' statics (``None`` = that source is off),
    the species tables aligned with ``names``, and the selections."""
    bulk_file: object
    strat_file: object
    names: tuple
    species: tuple
    radius_names: tuple          # per species: its radius field name or None
    optics_config: Cam6BulkAerosolConfig
    strat_config: object
    delta_scale: bool


def open_cam6_radiation_aerosol(physprops_dir, lat_rad, lon_rad, *, bulk_path, strat_path, strat_cyclic,
                                strat_config, delta_scale: bool,
                                optics_config: Cam6BulkAerosolConfig = Cam6BulkAerosolConfig()):
    """Read the property tables and the files' statics for the model columns.
    ``bulk_path`` / ``strat_path`` ``None`` switch that source off; at least one is needed."""
    from pathlib import Path

    from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as clim
    if bulk_path is None and strat_path is None:
        raise ValueError("CAM radiation aerosol needs the bulk file, the stratospheric file, or both")
    if strat_path is not None and strat_config is None:
        raise ValueError("the stratospheric aerosol file needs its Cam6StratAerosolConfig (use_chemtrop)")
    rows = ([(n, None, f) for n, f in BULK_PROPERTY_FILES] if bulk_path is not None else []) + (
        [(n, r, f) for n, r, f in STRAT_PROPERTY_FILES] if strat_path is not None else [])
    return Cam6RadiationAerosol(
        bulk_file=None if bulk_path is None else clim.open_bulk_aerosol_file(bulk_path, lat_rad, lon_rad),
        strat_file=None if strat_path is None else clim.open_strat_aerosol_file(strat_path, lat_rad, strat_cyclic),
        names=tuple(r[0] for r in rows),
        species=tuple(load_cam6_aerosol_species(Path(physprops_dir) / r[2]) for r in rows),
        radius_names=tuple(r[1] for r in rows), optics_config=optics_config, strat_config=strat_config,
        delta_scale=bool(delta_scale))


def cam6_radiation_aerosol_mmr(setup: Cam6RadiationAerosol, forcing, T, p_full, p_half, lat_rad):
    """CAM's ``rad_cnst`` aerosol mixing ratios at the model levels: ``(mmr (nspecies,
    ncol, nlev) [kg/kg] in ``setup.names`` order, {radius name: (ncol, nlev) [m]})``.
    The same species feed radiation and bulk droplet activation (ndrop_bam)."""
    from legoesm.atmosphere.physics.clouds.cloud_fraction import cam_chem_tropopause_level
    from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as clim
    mmr, rad = {}, {}
    if setup.bulk_file is not None:
        mmr.update(clim.bulk_aerosol_at_model_levels(forcing["cam6_bulk_aerosol"], setup.bulk_file, p_full))
    if setup.strat_file is not None:
        keep = clim.strat_aerosol_keep(p_full, lat_rad, cam_chem_tropopause_level(T, p_full, p_half, lat_rad),
                                       setup.strat_config)
        m, rad = clim.strat_aerosol_at_model_levels(forcing["cam6_strat_aerosol"], setup.strat_file, p_full, keep)
        mmr.update(m)
    return jnp.stack([mmr[n] for n in setup.names]).astype(T.dtype), rad


OPTICS_FIELDS = tuple(f"AER{q}{b + 1:02d}" for q in "TWGF" for b in range(N_SW_BANDS)) + tuple(
    f"AERL{b + 1:02d}" for b in range(N_LW_BANDS))


class Cam6PrescribedOptics(NamedTuple):
    """Start-up constants of the prescribed particle optics: the file's hybrid coefficients and record times
    (``CirrusAerosolSetup``).  OPTICS_FIELDS [1/Pa]: extinction optical depth (T), times single-scattering albedo
    (W), times asymmetry (G), times forward fraction (F) in RRTMG's 14 shortwave bands, and absorption optical depth
    (L) in its 16 longwave bands."""
    file: object
    delta_scale: bool


def load_prescribed_optics(npz_path, delta_scale: bool) -> Cam6PrescribedOptics:
    """``cam6_radiation_aerosol_optics_file``; refuses a file without all of OPTICS_FIELDS."""
    from legoesm.atmosphere.physics.microphysics.cam6_cirrus_aerosol import load_activation_setup
    return Cam6PrescribedOptics(load_activation_setup(npz_path, 0, OPTICS_FIELDS), bool(delta_scale))


def _prescribed_optics_inputs(setup: Cam6PrescribedOptics, forcing, p_full, p_half, dtype):
    """:func:`cam6_radiation_aerosol_inputs` from ``forcing["cam6_aerosol_optics"]``: linear in time and pressure
    (CAM ``tracer_data``), times the layer's pressure thickness."""
    from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as clim
    aer, f = forcing["cam6_aerosol_optics"], setup.file
    per_pa = jax.vmap(lambda r: clim.interpolate_to_model(r[0].T, r[1].T, aer["PS"][0], aer["PS"][1], aer["fact1"],
                                                          f.hyam, f.hybm, f.p0, p_full), out_axes=-1)(
        jnp.stack([aer["rec"][k] for k in OPTICS_FIELDS]))
    x = (per_pa * (p_half[:, 1:] - p_half[:, :-1])[..., None]).astype(dtype)
    tau, tau_w, tau_w_g, tau_w_f = (x[..., i * N_SW_BANDS:(i + 1) * N_SW_BANDS] for i in range(4))
    return (tau, tau_w, tau_w_g, tau_w_f), x[..., 4 * N_SW_BANDS:]


def cam6_radiation_aerosol_inputs(setup: Cam6RadiationAerosol | Cam6PrescribedOptics, forcing, T, p_full, p_half,
                                  q_v, lat_rad):
    """The solver's per-band aerosol for one radiation call, columns top-down:
    ``(optical depth, single-scattering albedo, asymmetry)`` (ncol, nlev, 14) in
    the SOLVER's shortwave band order and the longwave absorption optical depth
    (ncol, nlev, 16).  ``forcing["cam6_bulk_aerosol"]`` /
    ``forcing["cam6_strat_aerosol"]`` hold the bracketing file records.
    Mass per layer = mixing ratio x dry pressure thickness / g (CAM ``pdeldry``);
    humidity = q / CAM-table qsat (legoesm.thermo).  Prescribed fields only: no
    model water, mass or energy is changed here."""
    from legoesm import constants
    from legoesm.thermo import saturation_specific_humidity_cam_table
    if isinstance(setup, Cam6PrescribedOptics):
        (tau, tau_w, tau_w_g, tau_w_f), lw = _prescribed_optics_inputs(setup, forcing, p_full, p_half, T.dtype)
    else:
        mmr, rad = cam6_radiation_aerosol_mmr(setup, forcing, T, p_full, p_half, lat_rad)
        dry = (p_half[:, 1:] - p_half[:, :-1]) * (1.0 - q_v) / constants.g
        mass = mmr * dry
        radius = {i: rad[r].astype(T.dtype) for i, r in enumerate(setup.radius_names) if r is not None}
        rh = q_v / saturation_specific_humidity_cam_table(T, p_full)
        tau, tau_w, tau_w_g, tau_w_f, lw = cam6_aerosol_optics(setup.species, mass, rh, radius, setup.optics_config)
    t, w, g = aerosol_layer_optics(tau, tau_w, tau_w_g, tau_w_f if setup.delta_scale else None)
    return tuple(rrtmg_sw_to_solver_bands(x) for x in (t, w, g)), lw

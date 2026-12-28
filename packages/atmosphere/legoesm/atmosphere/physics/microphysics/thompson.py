"""Thompson microphysics: host adapter of the faithful WRF v4.8.0 port.

``microphysics: thompson`` runs :func:`.thompson_wrf.thompson_wrf_step`, the
port of WRF ``phys/module_mp_thompson.F`` (tag v4.8.0, commit
06d4240ae989cc3e50af412bb472df3d9048783c, ``mp_physics=8``) matched to the
running oracle in ``tests/atmosphere/microphysics/unit/
test_thompson_wrf_oracle.py``.  This module only maps legoESM's column state
onto the oracle's representation and back (votes H1-H9, J1-J10):

* species: specific humidities [kg/kg moist air] <-> mixing ratios per kg DRY
  air, ``r_x = q_x / (1 - q_tot)`` and back ``q_x = r_x * (1 - q_tot)`` with
  the INPUT total water of the six species: the host holds its layer mass
  fixed through physics, so this is the conversion that keeps the host's
  water budget equal to the port's own (vote V1b, measured; supersedes H3);
* numbers: per-volume ``N_r`` [1/m^3] and per-kg ``N_i`` -> per kg dry air with the scheme's OWN air density
  (:func:`.thompson_wrf.thompson_air_density`, input state), so the scheme's
  ``n * rho`` recovers the host number exactly (J4); back with the same
  input factors, the basis of the returned species (vote V2b);
* droplet number: WRF's prescribed ``Nt_c`` = 100e6 /m^3 as in mp_physics=8
  (user decision 2026-11-04); the carried ``N_c`` is not read and
  ``dN_c_dt`` is zero (no prognostic droplet number, J5);
* layer mass: the port's layer thickness is derived from the HOST layer mass
  ``dp/g`` (``p_half``; on the non-hydrostatic lanes their ``rho*dz`` by
  construction), ``dz = dp / (g * rho_dry * (1 + r_tot))``, so the port's
  masses ``rho_dry * dz`` are the host's dry masses exactly (vote V3b,
  supersedes J9; the lane's ``dz`` is not read);
* orientation: top-down host columns <-> the oracle's bottom-up ones, the
  resolved vertical velocity ``w``
  [m/s] (H2/J6; the oracle reads it only for its low-level cloud-water
  sedimentation switch);
* tendencies: ``(new - old) / dt`` of the converted updated state, T from the
  scheme's updated temperature (H4/J10); surface precipitation per step / dt,
  rain liquid and snow + graupel + ice frozen (H5).

``microphysics: thompson_aerosol`` runs the same port with WRF's aerosol lines
on (``mp_physics=28``, no black carbon), selected by the config's type
(:class:`.config.ThompsonAerosolConfig`):

* aerosols: ``nwfa`` and ``nifa`` per kg of moist air, mapped as ``N_i``;
* droplet number: the carried ``N_c`` is read and changed.  Droplets, rain,
  crystals and aerosols hand particles to each other, so here all five numbers
  are mapped on the host's layer mass: ``N_c`` and ``N_r`` with the density
  ``rho`` the lane made them per-volume with.  An aerosol that becomes a
  droplet then counts the same in both columns; with the scheme's own density
  (J4) the two differ by the condensate's share of the layer mass;
* surface sources enter the lowest level after the step, as in WRF's driver;
  a seeding layer adds ``rate`` times the part of each layer's mass between
  two pressures, so the column receives ``rate * (p_bottom - p_top) / g``
  [1/(m^2 s)].  Both are per kg of moist air, the tracers' own unit.

KNOWN DIFFERENCES of the aerosol-aware scheme.  Its default is the smooth form
(``ThompsonAerosolConfig.smoothing``); ``smoothing="wrf"`` is WRF bit for bit,
and the gap is recorded per column with :mod:`.thompson_wrf_smooth`.  With
``nwfa_surface_source=None`` WRF computes its nwfa emission once, from the start
state's layer heights; here every step uses the present ones, so a restart needs
no extra field: the emission follows the relative change of the lowest layer's
thickness, that is of its temperature.

Without aerosols the scheme keeps WRF's hard switches (user-approved exception,
2026-11-03).
One departure from WRF, on by default (user 2026-11-09): cloud water settling
out of the lowest level is surface rain (``ThompsonConfig.
cloud_sedimentation_to_precip``); WRF removes it and books it nowhere, 2.86x
the reported rain over 3 days on the small MPAS test atmosphere.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.config import (
    SED_CFL_SUBSTEPS_MAX_LIMIT,
    ThompsonAerosolConfig,
    ThompsonConfig,
    thompson_smoothing,
    validate_thompson_aerosol_config,
)
from legoesm.atmosphere.physics.microphysics.output import (
    HydrometeorState,
    MicrophysicsOutput,
)
from legoesm.atmosphere.physics.microphysics.thompson_wrf import (
    thompson_air_density,
    thompson_wrf_step,
)
from legoesm.atmosphere.physics.microphysics.thompson_wrf_aerosol import (
    wrf_aerosol_profiles,
)
from legoesm.atmosphere.physics.microphysics.thompson_wrf_tables import AM_R
from legoesm.core.tracers import THOMPSON_AEROSOL_SCHEME

__physics_contract__ = {
    "summary": (
        "Host adapter of the WRF v4.8.0 Thompson port (mp_physics=8): "
        "specific humidity <-> dry mixing ratio, per-volume <-> per-kg "
        "numbers, top-down <-> bottom-up, WRF's fixed droplet number; with "
        "ThompsonAerosolConfig mp_physics=28: prognostic droplet and aerosol "
        "numbers with surface and seeding sources."
    ),
    "inputs": {
        "T": "K", "q_v": "kg/kg", "q_c..q_g": "kg/kg",
        "N_r": "1/m^3", "N_i": "1/kg", "p_full": "Pa", "p_half": "Pa",
        "w": "m/s", "dt": "s", "N_c": "1/m^3", "nwfa": "1/kg", "nifa": "1/kg",
        "rho": "kg/m^3", "z_sfc": "m",
    },
    "outputs": {
        "dT_dt": "K/s", "dq_*_dt": "kg/kg/s", "dN_r_dt": "1/(m^3 s)",
        "dN_i_dt": "1/(kg s)", "precipitation": "kg/m^2/s",
        "dN_c_dt": "1/(m^3 s)", "dnwfa_dt": "1/(kg s)", "dnifa_dt": "1/(kg s)",
    },
    "sign_convention": (
        "Tendencies positive into the species; precipitation >= 0 leaves the "
        "column at the bottom (positive into the surface)."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": "WRF v4.8.0 phys/module_mp_thompson.F (Thompson et al. 2008)",
    "idealized_test": "tests/unit/test_thompson_adapter.py",
}


# --- Start value of the droplet number (WRF v4.8.0 dyn_em/module_initialize_real.F,
# make_DropletNumber, :9127-9166, the branch with aerosols) ---
_NC_NWFA_MIN, _NC_NWFA_MAX = 99.0e6, 5.0e10   # [1/m^3] range of nwfa it reads
_NC_SHAPE_SCALE = 2.5e10                      # [1/m^3] nu_c = this / nwfa, rounded
_NC_SHAPE_MIN, _NC_SHAPE_MAX = 2, 15          # [1]
_NC_D_CLEAN, _NC_D_SLOPE = 30.0e-6, 20.0e-6 / 9.0   # [m] mean size, and per 1e9 aerosols/m^3
_NC_AEROSOL_UNIT, _NC_AEROSOL_TOP = 1.0e9, 10.0     # [1/m^3], [1] where the size stops shrinking


def _flip(x):
    return x[:, ::-1]


def _port_layer_thickness(rho_p, p_half, dry):
    """Bottom-up layer thickness [m] of the port from the host layer mass:
    ``dp/g = rho_dry * dz * (1 + r_tot) = rho_dry * dz / dry``."""
    return _flip(p_half[:, 1:] - p_half[:, :-1]) * _flip(dry) / (constants.g * rho_p)


def _wrf_profiles(dzb, z_sfc):
    """WRF's default aerosol profiles and nwfa emission on bottom-up layers of
    thickness ``dzb``; ``thompson_init`` reads the height of each layer's lower
    interface above sea level (WRF's w levels)."""
    return wrf_aerosol_profiles(z_sfc[:, None] + jnp.cumsum(dzb, axis=-1) - dzb)


def initial_aerosol_numbers(T, q_v, q_c, p_full, p_half, z_sfc,
                            config: ThompsonAerosolConfig = ThompsonAerosolConfig()):
    """``{"nwfa", "nifa"}`` [1/kg moist air] of WRF's default profiles times the
    config's scales, for ``(ncol, nlev)`` top-down columns whose only condensate
    is cloud water.

    ``z_sfc``: surface height above sea level [m], ``(ncol,)``."""
    validate_thompson_aerosol_config(config)
    out_dtype = T.dtype
    T, q_v, q_c, p_full, p_half, z_sfc = (
        jnp.asarray(x, jnp.float64) for x in (T, q_v, q_c, p_full, p_half, z_sfc))
    dry = 1.0 - q_v - q_c
    rho_p = thompson_air_density(_flip(T), _flip(p_full), _flip(q_v / dry))
    nwfa, nifa, _ = _wrf_profiles(_port_layer_thickness(rho_p, p_half, dry), z_sfc)
    return {"nwfa": (config.nwfa_init_scale * _flip(nwfa) * dry).astype(out_dtype),
            "nifa": (config.nifa_init_scale * _flip(nifa) * dry).astype(out_dtype)}


def initial_droplet_number(q_c, nwfa, rho):
    """Droplet number [1/kg] WRF gives a start state that holds cloud water but
    no number: mean droplets of 30 um in clean and 10 um in polluted air.

    ``q_c`` [kg/kg], ``nwfa`` [1/kg] and the density ``rho`` [kg/m^3] refer to
    the same air.  Zero where there is no cloud water."""
    n = jnp.clip(nwfa * rho, _NC_NWFA_MIN, _NC_NWFA_MAX)
    # Fortran's NINT: a half goes up
    nu = jnp.clip(jnp.floor(_NC_SHAPE_SCALE / n + 0.5), _NC_SHAPE_MIN, _NC_SHAPE_MAX)
    x = jnp.clip(n / _NC_AEROSOL_UNIT, 1.0, _NC_AEROSOL_TOP) - 1.0
    lam = (4.0 + nu) / (_NC_D_CLEAN - _NC_D_SLOPE * x)
    return q_c * lam**3 / ((nu + 1.0) * (nu + 2.0) * (nu + 3.0) * AM_R)


def require_aerosols(nwfa):
    """Refuse a start state ``(..., nlev)`` with a column without water-friendly
    aerosols (host check, once at start-up): the scheme would lift it to its
    lower bound unseen.  WRF reads such a field as "no data" and fills in its
    default profile."""
    if not isinstance(nwfa, jax.core.Tracer) and not bool(jnp.all(jnp.max(nwfa, axis=-1) > 0.0)):
        raise ValueError(
            "microphysics='thompson_aerosol' starts with nwfa = 0 in a whole column; start from "
            "WRF's default profile (initial_aerosol_numbers) or pass a profile")


def _is_zero(x):
    """A source the config leaves off; a traced or array source never is."""
    return isinstance(x, float | int) and x == 0


def _aerosol_inputs(h, config, dzb, dry, rho_n, z_sfc):
    """The kernel's aerosol arguments (bottom-up, per kg dry air)."""
    dry_sfc = dry[:, -1]
    if config.nwfa_surface_source is None:
        nwfa2d = config.nwfa_init_scale * _wrf_profiles(dzb, z_sfc)[2]
    else:
        nwfa2d = config.nwfa_surface_source / dry_sfc
    return dict(nc=_flip(h.N_c) / rho_n, nwfa=_flip(h.nwfa / dry), nifa=_flip(h.nifa / dry),
                nwfa2d=nwfa2d, nifa2d=config.nifa_surface_source / dry_sfc,
                aer_init_opt=int(config.aer_init_opt),
                smoothing=thompson_smoothing(config.smoothing))


def nifa_layer_tendency(config: ThompsonAerosolConfig, p_half):
    """The seeding source [1/(kg s)] on ``(ncol, nlev)`` layers: the rate times
    the fraction of each layer's mass between the two pressures."""
    inside = (jnp.minimum(p_half[:, 1:], config.nifa_layer_p_bottom_pa)
              - jnp.maximum(p_half[:, :-1], config.nifa_layer_p_top_pa))
    return config.nifa_layer_source * jnp.maximum(inside, 0.0) / (p_half[:, 1:] - p_half[:, :-1])


def thompson_microphysics(
    T: jax.Array,
    q_v: jax.Array,
    hydrometeors: HydrometeorState,
    p_full: jax.Array,
    p_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dt,
    config: ThompsonConfig | ThompsonAerosolConfig = ThompsonConfig(),
    *,
    w: jax.Array | None = None,
    z_sfc: jax.Array | None = None,
) -> MicrophysicsOutput:
    """One WRF Thompson step on ``(ncol, nlev)`` top-down host columns.

    ``dz`` is not read, ``rho`` and ``N_c`` only with aerosols: the scheme
    uses its own density and the layer thickness of the host layer mass
    ``p_half`` (module docstring).  ``w`` and ``p_half`` are required (no
    fallback).  A :class:`ThompsonAerosolConfig` selects ``mp_physics=28``,
    which also needs ``N_c``, ``nwfa``, ``nifa``, the density ``rho`` of the
    per-volume numbers and the surface height above sea level ``z_sfc`` [m]
    ``(ncol,)``.
    """
    del dz
    aerosol = isinstance(config, ThompsonAerosolConfig)
    name = THOMPSON_AEROSOL_SCHEME if aerosol else "thompson"
    n_sed = int(config.sed_substeps_max)
    if not 1 <= n_sed <= SED_CFL_SUBSTEPS_MAX_LIMIT:
        raise ValueError(
            f"{type(config).__name__}.sed_substeps_max={n_sed} must lie in "
            f"[1, {SED_CFL_SUBSTEPS_MAX_LIMIT}]")
    if w is None:
        raise ValueError(
            f"microphysics={name!r} (WRF port) needs the resolved vertical "
            "velocity w; this lane did not supply it")
    if p_half is None:
        raise ValueError(
            f"microphysics={name!r} (WRF port) needs p_half, the host layer "
            "mass it derives the port's layer thickness from")
    if not jax.config.read("jax_enable_x64"):
        raise ValueError(
            f"microphysics={name!r} runs the fp64-certified WRF port as an "
            "fp64 island, which needs jax_enable_x64 (vote U9a)")
    h = hydrometeors
    if h.N_r is None or h.N_i is None:
        raise ValueError(
            f"microphysics={name!r} needs the carried N_r and N_i")
    if aerosol:
        validate_thompson_aerosol_config(config)
        if any(x is None for x in (h.N_c, h.nwfa, h.nifa, rho, z_sfc)):
            raise ValueError(
                f"microphysics={name!r} needs the carried N_c, nwfa and nifa, the density "
                "rho of the per-volume numbers and the surface height z_sfc; this lane did "
                "not supply them")
        z_sfc = jnp.asarray(z_sfc, jnp.float64)
    # Run the oracle-certified fp64 port as an fp64 island (vote J11a): its
    # NumPy float64 constants would otherwise promote an fp32 state mid-step.
    # Tendencies are cast back to the state dtype.
    out_dtype = T.dtype
    up = lambda x: jnp.asarray(x, jnp.float64)                 # noqa: E731
    T, q_v, p_full, p_half, w = up(T), up(q_v), up(p_full), up(p_half), up(w)
    dt = up(dt)                     # may be traced (coupled pipeline jit, X1a)
    h = HydrometeorState(*(None if x is None else up(x) for x in h))
    qs = (q_v, h.q_c, h.q_i, h.q_r, h.q_s, h.q_g)
    dry = 1.0 - sum(qs)                       # 1 - q_tot (H3)
    r = [_flip(q / dry) for q in qs]
    Tb, pb = _flip(T), _flip(p_full)
    rho_p = thompson_air_density(Tb, pb, r[0])
    dzb = _port_layer_thickness(rho_p, p_half, dry)
    # kg of dry air per m^3 of the per-volume numbers
    rho_n = _flip(up(rho) * dry) if aerosol else rho_p
    aer = _aerosol_inputs(h, config, dzb, dry, rho_n, z_sfc) if aerosol else {}
    o = thompson_wrf_step(
        Tb, pb, dzb, _flip(w), *r,
        _flip(h.N_i / dry),
        _flip(h.N_r) / rho_n, dt,
        n_sed_max=n_sed,
        cloud_sed_to_rain=bool(config.cloud_sedimentation_to_precip), **aer)
    r_new = (o.qv, o.qc, o.qi, o.qr, o.qs, o.qg)
    q_new = [_flip(x) * dry for x in r_new]   # input dry factor (V1b)
    rate = [(qn - qo) / dt for qn, qo in zip(q_new, qs)]
    dq_v, dq_c, dq_i, dq_r, dq_s, dq_g = rate
    # numbers back: per kg dry -> per kg moist (N_i) / per m^3 (N_r) with the
    # input factors, the basis of the returned species (vote V2b)
    N_i_new = _flip(o.ni) * dry
    N_r_new = _flip(o.nr * rho_n)
    if aerosol:
        # droplets as N_r, aerosols as N_i: the same input factors
        numbers = dict(dN_c_dt=(_flip(o.nc * rho_n) - h.N_c) / dt,
                       dnwfa_dt=(_flip(o.nwfa) * dry - h.nwfa) / dt,
                       dnifa_dt=(_flip(o.nifa) * dry - h.nifa) / dt)
        if not _is_zero(config.nifa_layer_source):
            numbers["dnifa_dt"] = numbers["dnifa_dt"] + nifa_layer_tendency(config, p_half)
    else:
        numbers = dict(dN_c_dt=jnp.zeros_like(T))
    frozen = (o.pptsnow + o.pptgraul + o.pptice) / dt
    cast = lambda x: x.astype(out_dtype)                       # noqa: E731
    return jax.tree_util.tree_map(cast, MicrophysicsOutput(
        dT_dt=(_flip(o.T) - T) / dt,
        dq_v_dt=dq_v, dq_c_dt=dq_c, dq_r_dt=dq_r, dq_i_dt=dq_i,
        dq_s_dt=dq_s, dq_g_dt=dq_g,
        dN_r_dt=(N_r_new - h.N_r) / dt,
        dN_i_dt=(N_i_new - h.N_i) / dt,
        precipitation=o.pptrain / dt + frozen,
        precip_frozen=frozen,
        **numbers,
    ))

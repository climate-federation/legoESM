"""Unified tracer management for legoESM.

Provides a ``TracerRegistry`` that maps tracer names to metadata, and
helper functions for creating, stacking, and transporting tracer arrays.

All tracers are stored in a ``dict[str, jax.Array]`` which is a native
JAX pytree, enabling automatic differentiation, ``jit``, and ``vmap``
over the full tracer set.

Example
-------
>>> registry = make_moisture_registry()
>>> tracers = init_tracers(registry, shape_3d=(6, 48, 48, 40))
>>> tracers["q_v"] = tracers["q_v"].at[...].set(initial_q_v)
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from legoesm.core.precision import get_policy


# Schemes sharing ICON's advected activated ice-nuclei inventory.
N_INACT_SCHEMES = frozenset({"icon_cloudice2mom"})
N_INACT_TRACER = "n_inact"
# Slot after the nine standard tracers in the packed cloudice2mom layout.
N_INACT_PACKED_SLOT = 9


class TracerInfo(NamedTuple):
    """Metadata for a single tracer species."""
    name: str
    units: str = "kg/kg"
    positive_definite: bool = True
    transported: bool = True
    long_name: str = ""


N_INACT_INFO = TracerInfo(N_INACT_TRACER, "1/kg", True, True, "activated ice nuclei")

_ICON_2MOM_TRACERS = (
    TracerInfo("N_s", "1/kg", True, True, "snow number"),
    TracerInfo("N_g", "1/kg", True, True, "graupel number"),
    TracerInfo("q_h", "kg/kg", True, True, "hail"),
    TracerInfo("N_h", "1/kg", True, True, "hail number"),
    N_INACT_INFO,
)

# Liquid already included in the corresponding total particle mass.
PARTICLE_LIQUID_PARENTS = (("qgl", "q_g"), ("qhl", "q_h"))
_ICON_2MOM_LWF_TRACERS = (
    TracerInfo("qgl", long_name="liquid within graupel"),
    TracerInfo("qhl", long_name="liquid within hail"),
)


# WRF's aerosol-aware Thompson scheme (mp_physics=28): the two advected aerosol
# numbers.  The droplet number is N_c of the nine standard tracers.
THOMPSON_AEROSOL_SCHEME = "thompson_aerosol"
THOMPSON_AEROSOL_TRACERS = (
    TracerInfo("nwfa", "1/kg", True, True, "water-friendly aerosol number"),
    TracerInfo("nifa", "1/kg", True, True, "ice-friendly aerosol number"),
)


def option_tracers(microphysics_config) -> tuple[TracerInfo, ...]:
    """Extra tracers in packed order after the nine standard slots.

    Accept the microphysics config or the public experiment config, where
    the same selection is expressed as flat fields.
    """
    if hasattr(microphysics_config, "scheme"):
        scheme = microphysics_config.scheme
        icon_2mom = (scheme == "seifert_beheng"
                     and microphysics_config.seifert_beheng.variant == "icon_2mom")
        lwf = icon_2mom and microphysics_config.seifert_beheng.icon_2mom_lprogmelt
    else:
        scheme = microphysics_config.microphysics
        icon_2mom = (scheme == "seifert_beheng"
                     and microphysics_config.seifert_beheng_variant == "icon_2mom")
        lwf = icon_2mom and getattr(microphysics_config, "icon_2mom_lprogmelt", False)
    if lwf:
        return _ICON_2MOM_TRACERS + _ICON_2MOM_LWF_TRACERS
    if icon_2mom:
        return _ICON_2MOM_TRACERS
    if scheme in N_INACT_SCHEMES:
        return (N_INACT_INFO,)
    if scheme == THOMPSON_AEROSOL_SCHEME:
        return THOMPSON_AEROSOL_TRACERS
    return ()


def needs_n_inact(microphysics_config) -> bool:
    """Whether the selected microphysics carries activated ice nuclei."""
    return N_INACT_INFO in option_tracers(microphysics_config)


def needs_host_omega(config) -> bool:
    """Whether a scheme reads the dycore's own pressure velocity (``config``: the
    experiment's, or the microphysics' alone)."""
    scheme = getattr(config, "scheme", None) or config.microphysics
    return (scheme == "thompson" or needs_n_inact(config)
            or getattr(config, "convection", None) in ("kain_fritsch", "kuo", "tiedtke")
            or getattr(config, "turbulence", None) == "mynn25")


def option_tracer_slots(microphysics_config) -> dict[str, int]:
    """Map the selected extra tracer names to the slots after the standard nine."""
    return {tracer.name: slot for slot, tracer in
            enumerate(option_tracers(microphysics_config), start=N_INACT_PACKED_SLOT)}


def option_tracer_units() -> dict[str, str]:
    """Metadata for rebuilding named Fields from the packed segment carry."""
    return {tracer.name: tracer.units for tracer in
            _ICON_2MOM_TRACERS + _ICON_2MOM_LWF_TRACERS + THOMPSON_AEROSOL_TRACERS}


def checkpoint_option_tracers(names) -> tuple[str, ...]:
    """Recognize option tracers in a named checkpoint's tracer inventory.

    Hail or particle-liquid names identify the ICON Seifert–Beheng layout.
    Snow and graupel numbers alone also appear in legacy layouts.
    """
    liquid = tuple(t.name for t in _ICON_2MOM_LWF_TRACERS if t.name in names)
    if "q_h" in names or "N_h" in names or liquid:
        return tuple(t.name for t in _ICON_2MOM_TRACERS if t.name in names) + liquid
    if N_INACT_TRACER in names:
        return (N_INACT_TRACER,)
    return tuple(t.name for t in THOMPSON_AEROSOL_TRACERS if t.name in names)


class TracerRegistry(NamedTuple):
    """Ordered registry of tracer species.

    ``names`` is the canonical ordering — tracer index ``i`` corresponds
    to ``names[i]``.  The ordering is stable across the simulation.
    """
    tracers: tuple[TracerInfo, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tracers)

    @property
    def n_tracers(self) -> int:
        return len(self.tracers)

    def index(self, name: str) -> int:
        """Return the integer index for a named tracer."""
        for i, t in enumerate(self.tracers):
            if t.name == name:
                return i
        raise KeyError(f"Tracer {name!r} not in registry: {self.names}")

    def has(self, name: str) -> bool:
        return name in self.names


def make_moisture_registry() -> TracerRegistry:
    """Standard water-species tracer set (vapor + cloud + rain)."""
    return TracerRegistry(tracers=(
        TracerInfo("q_v", "kg/kg", True, True, "specific humidity"),
        TracerInfo("q_c", "kg/kg", True, True, "cloud liquid water"),
        TracerInfo("q_r", "kg/kg", True, True, "rain water"),
    ))


def make_full_moisture_registry(snow_number: bool = False) -> TracerRegistry:
    """Full microphysics tracer set (6 species + 3 number concentrations),
    plus the snow number ``N_s`` [#/kg] as slot [9] when ``snow_number``
    (two-moment snow: Morrison's CAM6 MG2 mode)."""
    return TracerRegistry(tracers=(
        TracerInfo("q_v", "kg/kg", True, True, "specific humidity"),
        TracerInfo("q_c", "kg/kg", True, True, "cloud liquid water"),
        TracerInfo("q_r", "kg/kg", True, True, "rain water"),
        TracerInfo("q_i", "kg/kg", True, True, "cloud ice"),
        TracerInfo("q_s", "kg/kg", True, True, "snow"),
        TracerInfo("q_g", "kg/kg", True, True, "graupel"),
        # UNIT CONVENTION — all three numbers are STORED AND TRANSPORTED PER
        # MASS [#/kg], so a dycore's mass-mixing-ratio advection is the right
        # operator for them and the ratio q/N that sets particle size is
        # transport-invariant.  The microphysics formulas and the radiation
        # r_eff coupling still work in PER-VOLUME [#/m³] for N_c and N_r
        # (x_c=q_c·ρ/N_c, dN_r_au∝ρ/x*; see _warm_rain.effective_Nc +
        # morrison/seifert_beheng); the conversion happens at the physics
        # bridge, where ρ is in hand — microphysics/integration.py,
        # ``number_per_mass_to_per_volume``.  N_i was always per-mass.
        # Storing N_c/N_r per volume instead, as this did until 2026-08-14,
        # let them drift against their own mass by the density change along a
        # trajectory.  A wrong label here injects a ρ-factor error into
        # restarts and any diagnostic that keys off the registry units.
        TracerInfo("N_c", "1/kg", True, True, "cloud droplet number"),
        TracerInfo("N_r", "1/kg", True, True, "rain droplet number"),
        TracerInfo("N_i", "1/kg", True, True, "ice crystal number"),
    ) + ((TracerInfo("N_s", "1/kg", True, True, "snow number"),)
         if snow_number else ()))


def init_tracers(
    registry: TracerRegistry,
    shape_3d: tuple,
) -> dict[str, jnp.ndarray]:
    """Allocate zero-initialized tracer arrays.

    Parameters
    ----------
    registry : TracerRegistry
    shape_3d : tuple
        Shape of 3D atmospheric fields, e.g. ``(6, n, n, nlev)``.

    Returns
    -------
    dict[str, jax.Array]
        Mapping from tracer name to zero-filled array of *shape_3d*.
    """
    _sd = get_policy().storage
    return {info.name: jnp.zeros(shape_3d, dtype=_sd) for info in registry.tracers}



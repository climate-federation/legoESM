"""Collect spec-declared tunable physics parameters into a trainable module.

This is the machine-readable tunable/fixed split (user requirement) made usable
for the ML training loop. Each physics scheme ``*Config`` declares a
``__param_spec__`` (validated by ``tests/test_param_specs.py``) recording, per
field: bounds, a ``tunable_tier`` (the conservative<->broad continuum), a
constraint transform, and an optional array ``shape`` dimension key. This module
walks the registered spec modules and builds a :class:`TrainablePhysicsParams`
containing exactly the parameters selected by a tier threshold (and/or explicit
include/exclude), with **per-parameterization sizes** resolved from the active
config (e.g. a per-PFT field becomes an ``(n_pft,)`` array). Trained values are
spliced back into the owning ``*Config`` NamedTuples via
:func:`legoesm.core.param_overrides.apply_param_overrides` inside the loss, so
the leaves are *traced* (the SegmentForcing doctrine) while production keeps
static Python-float leaves.

Design notes:
  * The registry is an explicit list of spec-carrying modules (``SPEC_MODULES``),
    mirroring ``driver/kernel_registry``. A drift test
    (``tests/unit/test_param_collector.py``) asserts it matches the set the
    ``__param_spec__`` gate sees, so a spec added without registration (or vice
    versa) goes red.
  * Default *values* come from the live NamedTuple ``_field_defaults`` — the
    single source of truth (the spec carries no defaults).
  * Unknown scheme_key / dim / field raise ``ValueError`` (never a silent skip).
"""

from __future__ import annotations

import importlib
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.training.trainable_params import (
    ParamConstraint,
    TrainablePhysicsParams,
    range_to_sigmoid_array,
)

# Dotted module paths that carry a validated ``__param_spec__``. Append as
# scheme configs are migrated; the drift test keeps this in sync with the gate.
SPEC_MODULES: tuple[str, ...] = (
    "legoesm.land.snow_bands",
    "legoesm.land.snow_column",
    "legoesm.land.soil_thermal",
    "legoesm.ocean.physics.shortwave_penetration",
    "legoesm.ice.config",
    "legoesm.ice.constants_config",
    "legoesm.ice.si3_orca2_state",
    "legoesm.ice.shortwave",
    "legoesm.ice.prescribed_cover",
    "legoesm.coupler.config",
    "legoesm.coupler.coupled_latlon_band",
    "legoesm.atmosphere.physics.radiation.icon_radheat",
    "legoesm.coupler.lake.config",
    "legoesm.land.canopy.config",
    "legoesm.land.canopy.interception",
    "legoesm.land.canopy.plant_hydraulics",      # CLM5's traits and constants: none is tunable
    "legoesm.land.canopy.sif",
    "legoesm.atmosphere.physics.radiation.ozone_icon_nwp",
    "legoesm.land.carbon.config",
    "legoesm.land.stomata",
    "legoesm.land.config",
    "legoesm.land.global_surface_data",
    "legoesm.atmosphere.physics.microphysics.icon_aerosol_cloud_number",
    "legoesm.land.land_use_change",
    "legoesm.land.pedotransfer",
    "legoesm.land.richards",
    "legoesm.land.soil_albedo",
    "legoesm.atmosphere.physics.clouds.icon_aes_droplet_number",
    "legoesm.land.soil_grid",
    "legoesm.land.soil_hydraulics",
    "legoesm.land.surface_scheme.patch_mosaic",
    "legoesm.land.topmodel_runoff",
    "legoesm.atmosphere.physics.microphysics.icon_aes_ice_reff",
    "legoesm.ocean.physics.convection.config",
    "legoesm.ocean.physics.ice_shelf",
    "legoesm.ocean.physics.lateral_mixing.backscatter",
    "legoesm.ocean.physics.lateral_mixing.config",
    "legoesm.atmosphere.physics.radiation.icon_aes_rad_host",
    "legoesm.ocean.physics.lateral_mixing.eke",
    "legoesm.ocean.physics.lateral_mixing.mle",
    "legoesm.ocean.physics.surface_forcing.config",
    "legoesm.ocean.physics.tidal_forcing",
    "legoesm.atmosphere.physics.radiation.icon_kinne_aerosol",
    "legoesm.ocean.physics.vertical_mixing.config",
    "legoesm.ocean.physics.vertical_mixing.double_diffusion",
    "legoesm.ocean.physics.vertical_mixing.internal_wave_mixing",
    "legoesm.ocean.physics.vertical_mixing.tidal",
    "legoesm.atmosphere.physics.radiation.icon_macv2sp",
    # --- atmosphere physics (Phase 4 spec migration) ---
    "legoesm.atmosphere.physics.gravity_wave_drag.config",
    "legoesm.atmosphere.physics.gravity_wave_drag.ifs_sso",
    "legoesm.atmosphere.physics.gravity_wave_drag.ifs_wms",
    "legoesm.atmosphere.physics.gravity_wave_drag.icon_sso",
    "legoesm.atmosphere.physics.dry_adjustment",
    "legoesm.atmosphere.physics.methane_oxidation",
    "legoesm.atmosphere.physics.icon_nwp_util_phys",
    "legoesm.atmosphere.physics.radiation.ozone_cariolle",
    "legoesm.atmosphere.physics.radiation.icon_upatmo_heating",
    "legoesm.atmosphere.physics.clouds.config",
    "legoesm.atmosphere.physics.icon_cape_parcel",
    "legoesm.atmosphere.physics.convection.config",
    "legoesm.atmosphere.physics.convection.icon_stoch_deep",
    "legoesm.atmosphere.physics.microphysics.config",
    "legoesm.atmosphere.physics.microphysics.thompson_wrf_smooth",
    "legoesm.atmosphere.physics.icon_pmsl",
    "legoesm.atmosphere.physics.microphysics.sdm.config",
    "legoesm.atmosphere.physics.microphysics.fast_sbm.config",
    "legoesm.atmosphere.physics.microphysics.icon_radar_reflectivity",
    "legoesm.atmosphere.physics.microphysics.ifs_cloudsc",
    "legoesm.atmosphere.physics.microphysics.icon_graupel",
    "legoesm.atmosphere.physics.radiation.icon_ecrad_interface",
    "legoesm.atmosphere.physics.microphysics.icon_cloudice",
    "legoesm.atmosphere.physics.microphysics.icon_cloudice2mom",
    "legoesm.atmosphere.physics.microphysics.icon_aes_graupel",
    "legoesm.atmosphere.physics.turbulence.icon_turb_utilities",
    "legoesm.atmosphere.physics.icon_slowphys_interface",
    "legoesm.atmosphere.physics.microphysics._icon_2mom",
    "legoesm.atmosphere.physics.radiation.ecrad_ifs.config",
    "legoesm.atmosphere.physics.microphysics.aerosol_activation",
    "legoesm.atmosphere.physics.microphysics.arg_activation",
    "legoesm.atmosphere.physics.clouds.icon_cloud_diag_fsd",
    "legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology",
    "legoesm.atmosphere.physics.microphysics.prognostic_aerosol",
    "legoesm.atmosphere.physics.microphysics.icon_aerosol_2d",
    "legoesm.atmosphere.physics.turbulence.config",
    "legoesm.atmosphere.physics.turbulence.clubb",
    "legoesm.atmosphere.physics.turbulence.icon_tkesv",
    "legoesm.atmosphere.physics.turbulence.pbl_height",
    "legoesm.atmosphere.physics.icon_upatmo_drag_diffusion",
    "legoesm.atmosphere.physics.turbulence.myj_wrf",
    "legoesm.atmosphere.physics.turbulence.icon_tmx",
    "legoesm.atmosphere.physics.turbulence.icon_vdiff",
    "legoesm.atmosphere.physics.turbulence.icon_les_metric",
    "legoesm.atmosphere.physics.radiation.config",
    "legoesm.atmosphere.physics.radiation.icon_tegen_aerosol",
    "legoesm.atmosphere.physics.radiation.rrtmgp.optics.cam6_bulk_aerosol_optics",
    "legoesm.atmosphere.physics.ml_parameterization",
    "legoesm.atmosphere.physics.radiation.icon_upatmo_nlte",
    # ifs_vdf's only tunable, tofd_alpha, is explicit_only; the other six exclude every field
    "legoesm.atmosphere.physics.clouds.icon_cloud_cover",
    "legoesm.atmosphere.physics.icon_nwp_diagnosis",
    "legoesm.atmosphere.physics.five",
    "legoesm.atmosphere.physics.icon_stoch_pattern",
    "legoesm.atmosphere.physics.icon_sppt",
    "legoesm.atmosphere.physics.microphysics.icon_effective_radius",
    "legoesm.atmosphere.physics.microphysics.icon_hail_radar_diagnostics",
    "legoesm.atmosphere.physics.microphysics.icon_hailcast",
    "legoesm.atmosphere.physics.tofd",
    "legoesm.atmosphere.physics.icon_wind_thermo_diagnostics",
    "legoesm.atmosphere.physics.turbulence.clubb_mf",
    "legoesm.atmosphere.physics.convection.icon_stoch_shallow",
    "legoesm.atmosphere.physics.turbulence.ifs_vdf",
    "legoesm.ocean.physics.frazil",
)

# Tier thresholds for the conservative<->broad continuum. ``build_trainable_params``
# includes every parameter with ``1 <= tunable_tier <= level``.
_TIER_LEVELS: dict[str, int] = {"core": 1, "extended": 2, "aggressive": 3}


class ParamMeta(NamedTuple):
    """Resolved metadata for one spec-declared parameter."""
    scheme_key: str
    qualified_name: str          # f"{scheme_key}.{field}"
    field: str                   # NamedTuple field name
    module: str                  # dotted module path
    config_class: str
    default: float | None        # None only for an explicit_only parameter
    bounds: tuple                # (lo, hi) scalar, or (lo_tuple, hi_tuple)
    tunable_tier: int
    transform: str
    units: str
    category: str
    reference: str
    shape_key: str | None        # dimension key for array params (else None)
    legacy_name: str | None
    explicit_only: bool = False  # never tier-selected; needs include + init value


def _load_spec(module_path: str):
    mod = importlib.import_module(module_path)
    spec = getattr(mod, "__param_spec__", None)
    if spec is None:
        raise ValueError(f"{module_path} has no __param_spec__ (stale SPEC_MODULES?)")
    return mod, spec


def build_registry(skipped: list[str] | None = None) -> list[ParamMeta]:
    """Read every importable registered spec module into a flat ``ParamMeta`` list.

    Defaults are pulled from the live NamedTuple ``_field_defaults`` so they can
    never drift from the class. A spec module whose **component is not installed**
    (federation members are separately installable) raises ``ModuleNotFoundError``
    on import; such a module is SKIPPED (its path appended to ``skipped`` if
    provided) so an e.g. ocean-only install can still collect ocean parameters
    without ``legoesm-land`` present. The drift test
    (``test_spec_modules_matches_gate_annotated_set``) runs under a full install,
    so a genuinely wrong ``SPEC_MODULES`` path is still caught in CI. Raises
    ``ValueError`` on a malformed registration (missing class, field not on the
    NamedTuple)."""
    out: list[ParamMeta] = []
    seen_keys: dict[str, str] = {}
    for module_path in SPEC_MODULES:
        try:
            mod, spec = _load_spec(module_path)
        except ModuleNotFoundError as exc:
            # Only treat this as a not-installed federation component when the
            # MISSING module is on the path TO the spec module (its own dotted
            # path or an ancestor package). A ModuleNotFoundError naming some
            # OTHER module is a broken transitive import inside an installed spec
            # module (renamed internal dep, packaging error) — that must fail
            # loudly, not silently drop the scheme's parameters.
            missing = exc.name or ""
            on_path = missing and (
                module_path == missing or module_path.startswith(missing + ".")
            )
            if not on_path:
                raise
            if skipped is not None:
                skipped.append(module_path)
            continue
        for cls_name, entry in spec.items():
            cls = getattr(mod, cls_name, None)
            if cls is None:
                raise ValueError(f"{module_path}.{cls_name} not found for its __param_spec__")
            defaults = dict(getattr(cls, "_field_defaults", {}))
            # an unset (None) field: the value its resolver gives the class
            # default (the default flavour); a run config refines it at seed
            for _f, _res in getattr(mod, "__param_unset_defaults__", {}).get(
                    cls_name, {}).items():
                defaults[_f] = getattr(_res(cls()), _f)
            scheme_key = entry["scheme_key"]
            if scheme_key in seen_keys:
                raise ValueError(
                    f"duplicate scheme_key {scheme_key!r} in {module_path}:{cls_name} "
                    f"and {seen_keys[scheme_key]}"
                )
            seen_keys[scheme_key] = f"{module_path}:{cls_name}"
            for field, p in entry.get("params", {}).items():
                if field not in defaults:
                    raise ValueError(
                        f"{module_path}.{cls_name}.{field} is in __param_spec__ but is "
                        f"not a defaulted NamedTuple field"
                    )
                explicit_only = bool(p.get("explicit_only", False))
                if defaults[field] is None and not explicit_only:
                    raise ValueError(
                        f"{module_path}.{cls_name}.{field} has no library default; "
                        f"spec it explicit_only so a run must give its start value")
                out.append(
                    ParamMeta(
                        scheme_key=scheme_key,
                        qualified_name=f"{scheme_key}.{field}",
                        field=field,
                        module=module_path,
                        config_class=cls_name,
                        default=(None if defaults[field] is None
                                 else float(defaults[field])),
                        bounds=tuple(p["bounds"]),
                        tunable_tier=int(p["tunable_tier"]),
                        transform=p["transform"],
                        units=p["units"],
                        category=p["category"],
                        reference=p["reference"],
                        shape_key=p.get("shape"),
                        legacy_name=p.get("legacy_name"),
                        explicit_only=explicit_only,
                    )
                )
    return out


def _resolve_shape(meta: ParamMeta, dims: dict[str, int] | None) -> tuple[int, ...]:
    if meta.shape_key is None:
        return ()
    if not dims or meta.shape_key not in dims:
        raise ValueError(
            f"parameter {meta.qualified_name!r} needs dimension {meta.shape_key!r}; "
            f"pass dims={{'{meta.shape_key}': N}} to build_trainable_params"
        )
    n = int(dims[meta.shape_key])
    if n <= 0:
        raise ValueError(f"dimension {meta.shape_key!r} must be > 0, got {n}")
    return (n,)


# The clamp ``range_to_sigmoid_array`` applies in normalized coordinates. A
# seed this close to either bound does not survive the round trip, and its leaf
# has no usable gradient; kept next to the check that enforces it.
_SIGMOID_SEED_MARGIN = 0.001


def _unset_seed(meta: ParamMeta, cfg) -> float | None:
    """The run's value of an unset-able field (``__param_unset_defaults__``),
    through the same resolver the scheme uses: by the run config's selection,
    or its explicit value.  None for every other field."""
    mod = importlib.import_module(meta.module)
    res = getattr(mod, "__param_unset_defaults__", {}).get(
        meta.config_class, {}).get(meta.field)
    if res is None:
        return None
    cls = getattr(mod, meta.config_class)
    if not isinstance(cfg, cls):
        raise TypeError(
            f"scheme_configs[{meta.scheme_key!r}] is a {type(cfg).__name__}, "
            f"not the {meta.config_class} that seeds {meta.qualified_name}")
    val = getattr(res(cfg), meta.field)
    if val is None:
        raise ValueError(
            f"{meta.qualified_name} is unset and its resolver gives no value "
            f"for this {meta.config_class} (unknown selection?); set it "
            "explicitly or pass init_values")
    return float(val)


def _seed_raw(meta: ParamMeta, shape: tuple[int, ...], dtype,
              value: float | None = None) -> jax.Array:
    """Raw (unconstrained) seed for one parameter.

    ``value`` replaces the spec default, which is how a run starts training
    from a TUNED configuration rather than from the library default: seeding
    the raw leaf keeps the parameter trainable, where a static override would
    freeze it.  It must lie inside the spec bounds -- the sigmoid inverse of
    an out-of-range value is +-inf and would seed a dead leaf.
    """
    seed_value = meta.default if value is None else value
    if value is not None:
        lo, hi = meta.bounds
        if not (lo <= float(value) <= hi):
            raise ValueError(
                f"init value {value!r} for {meta.qualified_name} is outside "
                f"its spec bounds ({lo}, {hi})")
    base = jnp.full(shape, seed_value, dtype=dtype) if shape else jnp.asarray(
        seed_value, dtype=dtype
    )
    if value is not None and meta.transform == "sigmoid":
        # Tested in NORMALIZED coordinates, because that is where the transform
        # actually clips: ``range_to_sigmoid_array`` clamps (v-lo)/(hi-lo) to
        # [_SIGMOID_SEED_MARGIN, 1-_SIGMOID_SEED_MARGIN], so a value at or past
        # that margin seeds a DIFFERENT number than the deck asked for, on a
        # leaf whose gradient is saturated there anyway. An absolute tolerance
        # on the round-trip would pass or fail with the parameter's UNITS
        # rather than with its position in range (codex: q_c_diagnostic at its
        # 1e-6 lower bound slipped through at 1e-6 absolute). A parameter
        # wanted at its bound is a FIXED setting, not a starting point.
        lo, hi = meta.bounds
        t = (float(value) - lo) / (hi - lo)
        if not (_SIGMOID_SEED_MARGIN < t < 1.0 - _SIGMOID_SEED_MARGIN):
            raise ValueError(
                f"init value {value!r} for {meta.qualified_name} sits at "
                f"{t:.4g} of its range ({lo}, {hi}), within the transform's "
                f"{_SIGMOID_SEED_MARGIN:g} clamp of the edge: it would seed a "
                f"different value on a leaf whose gradient is saturated "
                f"there. Pin it as a fixed setting instead of a starting "
                f"value, or move it inside the range.")
    if meta.transform == "sigmoid":
        lo, hi = meta.bounds
        return range_to_sigmoid_array(base, lo, hi).astype(dtype)
    if meta.transform == "softplus":
        # Exact inverse of the forward softplus (``as_dict`` uses
        # ``jax.nn.softplus``): softplus_inv(y) = y + log1p(-e^{-y}).  The naive
        # ``log(expm1(y))`` overflows in float32 for y >~ 88 (expm1 -> inf ->
        # log -> inf), which corrupts the seed of every large-magnitude positive
        # scale (averaging lengths AL ~ 1e5 m, number concentrations ~ 1e8 m^-3,
        # relaxation timescales tau ~ 1e3-1e5 s).  Seeds are deliberately pinned
        # to float32 (test_seed_raw_dtype_pinned) to dodge the float64->float32
        # scan-carry hazard, so the inverse MUST be float32-overflow-safe.  The
        # log1p(-e^{-y}) form is overflow-free (-> y for large y) and round-trips
        # through ``jax.nn.softplus`` to float32 precision for all y.
        y = jnp.maximum(base, 1e-6)
        return (y + jnp.log1p(-jnp.exp(-y))).astype(dtype)
    return base


def build_trainable_params(
    *,
    active_scheme_keys: set[str] | None = None,
    tier: str | int = "core",
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
    include_tier0: tuple[str, ...] = (),
    dims: dict[str, int] | None = None,
    dtype=None,
    init_values: dict[str, float] | None = None,
    scheme_configs: dict | None = None,
) -> TrainablePhysicsParams:
    """Build a :class:`TrainablePhysicsParams` from the registered specs.

    Parameters
    ----------
    active_scheme_keys
        If given, keep only parameters whose ``scheme_key`` is in this set
        (modularity: the trainable set shrinks/grows with the active schemes).
    tier
        ``"core"`` (tier 1), ``"extended"`` (<=2), ``"aggressive"`` (<=3), or an
        int level — the conservative<->broad continuum. A parameter is included
        iff ``1 <= tunable_tier <= level`` (or it is named in ``include``).
    include / exclude
        Qualified names (``"scheme_key.field"``) to force-include (any tier,
        except tier 0 which is fixed) / force-exclude.
    include_tier0
        Qualified names of tier-0 parameters to admit anyway.  **For
        DERIVATIVE-FREE calibration only.**  Tier 0 covers two disjoint kinds of
        parameter and only one of them is genuinely fixed: numerics floors,
        smoothing widths and iteration-coupled constants (never tunable), and
        physically real closure parameters excluded because their AD GRADIENT
        VANISHES in the regimes a training run visits — the CAPE triggers, whose
        spec reference says exactly that (``see _CAPE_TRIGGER_AD_NOTE``,
        #1417).  A gradient-free search does not care that the derivative is
        zero, so refusing them would leave a "tune every parameter" campaign
        with the trigger of eight convection schemes untouched.  A name given
        here must still exist in the registry, and the caller is stating that it
        will not be used to seed a gradient-based trainer.
    dims
        Map of array dimension keys -> sizes (e.g. ``{"n_pft": 14}``) for
        variable-size parameters.
    dtype
        Raw-value dtype; defaults to the precision policy's compute dtype
        (guards the float64-into-float32-scan-carry hazard).
    scheme_configs
        ``{scheme_key: config}`` of the run: an unset-able field
        (``__param_unset_defaults__``, e.g. Morrison DCS) is seeded from it
        through the scheme's own resolver (its flavour, or its explicit value)
        instead of the class default.  ``init_values`` still wins.
    """
    level = _TIER_LEVELS.get(tier, tier) if isinstance(tier, str) else int(tier)
    if not isinstance(level, int):
        raise ValueError(f"unknown tier {tier!r}; use 'core'/'extended'/'aggressive' or an int")
    if dtype is None:
        try:
            from legoesm.core.precision import get_policy
            dtype = get_policy().compute
        except Exception:
            dtype = jnp.float32

    skipped: list[str] = []
    registry = build_registry(skipped=skipped)
    by_name = {m.qualified_name: m for m in registry}
    unknown_inc = [n for n in include if n not in by_name]
    unknown_exc = [n for n in exclude if n not in by_name]
    unknown_t0 = [n for n in include_tier0 if n not in by_name]
    if unknown_inc or unknown_exc or unknown_t0:
        raise ValueError(
            f"include/exclude name unknown parameters: include={unknown_inc}, "
            f"exclude={unknown_exc}, include_tier0={unknown_t0}; "
            f"known={sorted(by_name)}"
            + (f" (uninstalled spec modules skipped: {skipped})" if skipped else "")
        )
    # Naming a NON-tier-0 parameter in include_tier0 is a caller error, not a
    # harmless no-op: it means the caller believes a parameter is excluded when
    # it is not, and a silently-accepted list would hide a stale name after a
    # tier is re-classified.
    mis_t0 = [n for n in include_tier0 if by_name[n].tunable_tier != 0]
    if mis_t0:
        raise ValueError(
            f"include_tier0 names parameters that are NOT tier 0: {mis_t0}; "
            "use `include` (or the tier level) for those."
        )
    if active_scheme_keys is not None:
        known_schemes = {m.scheme_key for m in registry}
        unknown_schemes = sorted(set(active_scheme_keys) - known_schemes)
        if unknown_schemes:
            hint = (
                f" — some spec modules were not importable ({skipped}); the "
                f"requested scheme may belong to a component that is not installed"
                if skipped
                else ". A typo/stale key would otherwise yield an empty set"
            )
            raise ValueError(
                f"active_scheme_keys names unknown scheme(s): {unknown_schemes}; "
                f"known={sorted(known_schemes)}{hint}."
            )
    include_set, exclude_set = set(include), set(exclude)
    tier0_set = set(include_tier0)
    # Asking to train a parameter the caller also excludes (inactive, pinned,
    # owned elsewhere) is ill-posed: refuse it here, at setup, rather than
    # silently dropping the request (owner 2026-10-15).
    both = sorted((include_set | tier0_set) & exclude_set)
    if both:
        raise ValueError(
            f"parameter(s) {both} are both requested (include / include_tier0) "
            "and excluded; "
            "an excluded parameter has no gradient and cannot be trained.")

    # An explicit_only parameter is trained only when named WITH its start
    # value; check every such request before any skip can drop it silently.
    for name in include:
        meta = by_name[name]
        if not meta.explicit_only:
            continue
        if init_values is None or name not in init_values:
            raise ValueError(
                f"{name!r} is explicit_only: pass its start value in "
                f"init_values alongside include")
        if name in exclude_set or (active_scheme_keys is not None
                                   and meta.scheme_key not in active_scheme_keys):
            raise ValueError(
                f"{name!r} is explicitly requested but not reachable: it is "
                f"excluded or its scheme {meta.scheme_key!r} is not active")

    raw: dict[str, jax.Array] = {}
    constraints: list[ParamConstraint] = []
    for meta in registry:
        if active_scheme_keys is not None and meta.scheme_key not in active_scheme_keys:
            continue
        if meta.qualified_name in exclude_set:
            continue
        if meta.explicit_only and meta.qualified_name not in include_set:
            continue  # a tier threshold never reaches it
        selected = ((1 <= meta.tunable_tier <= level and not meta.explicit_only)
                    or (meta.qualified_name in include_set))
        if meta.tunable_tier == 0:
            # tier 0 is fixed for GRADIENT training and cannot be reached via
            # `include`; only the explicit derivative-free opt-in admits it.
            if meta.qualified_name not in tier0_set:
                if meta.qualified_name in include_set:
                    raise ValueError(
                        f"{meta.qualified_name!r} is tier 0 (fixed) and cannot "
                        "be included; pass include_tier0=(...) if this is a "
                        "derivative-free calibration"
                    )
                continue
        elif not selected:
            continue
        shape = _resolve_shape(meta, dims)
        seed = (None if init_values is None
                else init_values.get(meta.qualified_name))
        if seed is None and scheme_configs and meta.scheme_key in scheme_configs:
            seed = _unset_seed(meta, scheme_configs[meta.scheme_key])
        raw[meta.qualified_name] = _seed_raw(meta, shape, dtype, seed)
        lo, hi = meta.bounds
        constraints.append(
            ParamConstraint(
                name=meta.qualified_name,
                min_val=lo,
                max_val=hi,
                transform=meta.transform,
                shape=shape,
                scheme_key=meta.scheme_key,
                field=meta.field,
            )
        )
    if scheme_configs:
        # like init_values: a run config for a scheme this selection does not
        # carry would silently seed nothing
        _cls_of = {m.scheme_key: (m.module, m.config_class) for m in registry}
        for _k, _cfg in scheme_configs.items():
            if _k not in _cls_of:
                continue
            _mod = importlib.import_module(_cls_of[_k][0])
            # only a scheme with unset-able fields reads its config here
            # (others may legitimately pass a wrapping sub-config)
            if _cls_of[_k][1] in getattr(_mod, "__param_unset_defaults__", {}):
                _cls = getattr(_mod, _cls_of[_k][1])
                if not isinstance(_cfg, _cls):
                    raise TypeError(
                        f"scheme_configs[{_k!r}] is a {type(_cfg).__name__}, "
                        f"not the {_cls_of[_k][1]} that scheme uses")
        _scope = (set(active_scheme_keys) if active_scheme_keys is not None
                  else {m.scheme_key for m in registry})
        unreached_cfg = sorted(set(scheme_configs) - _scope)
        if unreached_cfg:
            raise ValueError(
                f"scheme_configs for {unreached_cfg} reached no trainable "
                "parameter: not an active (or registered) scheme")
    if init_values:
        # An init value naming a parameter this selection does not carry is a
        # SILENT no-op otherwise: the deck says "start Bechtold's mass-flux cap
        # at the tuned value" and the run trains from the library default.
        unreached = sorted(set(init_values) - set(raw))
        if unreached:
            raise ValueError(
                f"init value(s) for {unreached} reached no trainable "
                f"parameter: the name is not in the registry, its scheme is "
                f"not active, or its tier is outside this selection.")
    return TrainablePhysicsParams(raw_values=raw, constraints=constraints)


def build_orca2_rung10_trainable_params(**kwargs) -> TrainablePhysicsParams:
    """:func:`build_trainable_params` for the ORCA2 rung-10 card: the card's
    frozen parameters (DECISION 149) are always excluded, and naming one in
    ``include``/``include_tier0``/``init_values`` is refused."""
    from legoesm.ocean.fidelity.nemo_testcase_recipe import ORCA2_RUNG10_FROZEN_PARAMS

    frozen = set(ORCA2_RUNG10_FROZEN_PARAMS)
    asked = (set(kwargs.get("include", ())) | set(kwargs.get("include_tier0", ()))
             | set(kwargs.get("init_values") or ()))
    if asked & frozen:
        raise ValueError(
            f"{sorted(asked & frozen)} frozen on ORCA2 rung 10: "
            f"{[ORCA2_RUNG10_FROZEN_PARAMS[n] for n in sorted(asked & frozen)]}")
    kwargs["exclude"] = tuple(kwargs.get("exclude", ())) + tuple(sorted(frozen))
    return build_trainable_params(**kwargs)

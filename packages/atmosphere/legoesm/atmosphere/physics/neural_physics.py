"""Neural network replacement / augmentation for physics parameterization.

Provides an Equinox-based column MLP that can serve as a drop-in
replacement for the traditional physics pipeline, or as a learned
correction in hybrid mode.  All functions produce outputs compatible
with ``PhysicsOutput`` from ``legoesm.driver.physics_pipeline``.

Architecture
------------
``NeuralPhysics`` is a column MLP that operates independently per
atmospheric column.  It is vmapped over the spatial dimensions at
call time, so the network itself is defined for a single column.

Input features per column (nlev * 4 + 4):
    T, u, v, q_v at each level  +  p_s  +  solar forcing scalar
    +  T_sfc (prescribed surface temperature: SST/sea-ice blend over
    ocean, lowest-level air T proxy over land)  +  sea-ice fraction

The two surface-forcing features are what give the learned physics a
prescribed-SST (AMIP) pathway: without them the network cannot respond
to interannual SST variability (AIMIP Phase-1 protocol).

Output per column (nlev * 6 + 6):
    dT_dt, dq_v_dt, dq_c_dt, dq_r_dt, du_dt, dv_dt at each level
    + precip, sw_net_sfc, lw_net_sfc, sw_up_toa, lw_up_toa, sw_down_toa

Integration modes
-----------------
1. **Pure neural**: ``make_neural_step_unified`` returns a function
   matching the ``step_unified`` signature from ``PhysicsPipeline``,
   suitable as a drop-in replacement in ``build_segment_fn``.
"""

from __future__ import annotations

import jax
import numpy as np
import jax.numpy as jnp
import equinox as eqx

from legoesm import constants
from legoesm.core.physics_output import PhysicsOutput
from legoesm.core.grid_adapters import ColumnAdapter
from legoesm.core.smooth import smooth_max_c1, smooth_min_c1

# Machine-checked scheme contract (see tests/test_physics_contracts.py). Learned
# column MLP -> no hard conservation guarantee.
__physics_contract__ = {
    "summary": (
        "Column MLP (Equinox) emitting full physics tendencies plus surface / "
        "TOA radiative fluxes per column; a pure-neural drop-in for the physics "
        "pipeline or an alpha-weighted learned correction (hybrid mode)."
    ),
    "inputs": {
        "T": "K", "u": "m/s", "v": "m/s", "q_v": "kg/kg",
        "p_s": "Pa", "solar": "W/m^2",
    },
    "outputs": {
        "dT_dt": "K/s", "dq_v_dt": "kg/kg/s", "dq_c_dt": "kg/kg/s",
        "dq_r_dt": "kg/kg/s", "precip": "kg/m^2/s",
        "sw_net_sfc": "W/m^2", "lw_net_sfc": "W/m^2",
        "sw_up_toa": "W/m^2", "lw_up_toa": "W/m^2", "sw_down_toa": "W/m^2",
    },
    "sign_convention": (
        "Learned mapping: no enforced sign or conservation. residual_scale "
        "(default 0.01) keeps an untrained network near zero tendency; in "
        "hybrid mode output = traditional + alpha * neural_correction, so "
        "alpha=0 recovers the traditional step exactly."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Rasp, Pritchard & Gentine (2018), PNAS 115(39), 9684-9689 -- "
        "column-MLP physics replacement (gridded step_unified + spectral adapters)"
    ),
    "idealized_test": (
        "tests/unit/test_learned_column.py; untrained NeuralPhysics "
        "(residual_scale=0.01) -> near-zero tendencies; hybrid alpha=0 "
        "reproduces the traditional step_unified; per-column vmap, no "
        "horizontal coupling"
    ),
}

# Neural-physics feature-normalization scales + default architecture (structural).
_NORM_T_K = 300.0
_NORM_WIND_M_S = 30.0
NORM_SOLAR_W_M2 = 1400.0


def toa_incoming_sw(lat, lon, day_of_year, seconds_of_day, s_0=constants.S_0):
    """TOA incoming shortwave [W/m^2], computed as the classical lane does.

    The diurnal branch of ``radiation.integration.compute_insolation`` on the
    real orbit (``earth_orbit``): ``S_0 (a/r)^2 max(cos SZA, 0)``.  Geometry
    only, no radiative transfer.  ``lat``/``lon`` [rad] broadcast together.
    """
    from legoesm.atmosphere.physics.radiation.config import (
        GrayRadiationConfig, RadiationConfig)
    from legoesm.atmosphere.physics.radiation.integration import (
        compute_insolation)
    from legoesm.core.solar import earth_orbit
    cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig(S_0=s_0),
                          diurnal_cycle=True, orbit=earth_orbit())
    return compute_insolation(lat, cfg, lon=lon, day_of_year=day_of_year,
                              seconds_of_day=seconds_of_day)[0]


# Optional per-column input groups (both OFF unless the network is built with
# the matching flag).
# Spatial embedding, NeuralGCM-style (Kochkov et al. 2024, Methods): sin(lat),
# cos(lat), land-sea fraction, orography [km], plus a LEARNED per-grid-point
# embedding of 8 channels (their 2.8-degree setting; zero-initialised as in
# their ``LearnedPositionalFeatures``, then trained).
N_COLUMN_STATIC_FEATURES = 4
N_COLUMN_POS_EMBED = 8
# Prescribed ERA5 surface fluxes as extra inputs: stress x/y, sensible, latent,
# upwelling SW, upwelling LW — the order of ``SFC_FLUX_FORCING_KEYS``.
N_SFC_FLUX_INPUT_CHANNELS = 6
SFC_FLUX_FORCING_KEYS = ("sfc_tau_x", "sfc_tau_y", "sfc_shf", "sfc_lhf",
                         "sfc_sw_up", "sfc_lw_up")
# step_unified (driver-path) keyword names of the six prescribed surface
# flux planes, position-for-position onto SFC_FLUX_FORCING_KEYS above: the
# stress names differ (sfc_tau_x -> sfc_taux_override) and shf/lhf carry
# the _override suffix; the radiative plane names coincide.
SFC_FLUX_STEP_UNIFIED_KEYS = (
    "sfc_taux_override", "sfc_tauy_override",
    "sfc_shflx_override", "sfc_lhflx_override",
    "sfc_sw_up", "sfc_lw_up",
)
# Public: the WB sfno_full mode scales its ERA5 flux inputs by the same two.
NORM_SFC_FLUX_W_M2 = 100.0  # coeff-ok: input normalisation to O(1)
NORM_SFC_STRESS_PA = 0.1  # coeff-ok: input normalisation to O(1)
_M_PER_KM = 1000.0  # coeff-ok: unit conversion, metres per kilometre
SFC_FLUX_INPUT_NORMS = ((NORM_SFC_STRESS_PA, NORM_SFC_STRESS_PA)
                        + (NORM_SFC_FLUX_W_M2,) * 4)
_DEFAULT_HIDDEN_DIM = 256
_DEFAULT_RESIDUAL_SCALE = 0.01
# Radiation fluxes are O(100 W/m^2), not per-second tendencies, so the flux
# head outputs use a separate physical scale: raw network output (O(1)) x
# this maps to W/m^2.  Untrained -> ~0 (stable); training drives toward ERA5.
_DEFAULT_FLUX_OUTPUT_SCALE = 100.0
# Tendency-head SATURATION cap (in raw-output units).  The tendency head is a
# raw linear map x residual_scale; left unbounded, training grows its weights
# until a single step's tendency tips the multi-step moist rollout past CFL
# (saturation latent-heat feedback) into inf/nan — the NN-variant training
# blow-up.  tanh(raw/cap)*cap keeps the head ~linear and ~0 at init (untrained
# rollout = pure dynamics) but caps |tendency| at residual_scale*cap, removing
# the blow-up at its source while staying smoothly differentiable.
_DEFAULT_TENDENCY_CAP = 5.0
# Spectral column-adapter moisture-head rescale.  The NeuralPhysics rate head
# shares one residual_scale calibrated for TEMPERATURE tendencies (K/s).
# Moisture tendencies live ~3 orders lower (dT 1e-4 K/s vs dq 1e-7 kg/kg/s), so
# make_column_physics_fn multiplies the q_v head by this factor before it enters
# the tracer tendency; without it an UNTRAINED head emits O(1e-3 kg/kg/s) and
# q_v explodes within a 6 h rollout (probe 2026-07-03).  The gridded
# make_neural_step_unified path applies the same factor to its q_v, q_c and
# q_r heads in _unpack_column_output (user decision 2026-11-06; before it the
# grid-point moisture heads ran at the temperature scale).
_Q_HEAD_TENDENCY_FACTOR = 1.0e-4
# Wind-head rescale (both adapters): with residual_scale 0.01 one raw unit is
# 1e-4 m/s^2 and the tanh cap 5e-4 m/s^2 (~43 m/s per day).
_WIND_HEAD_TENDENCY_FACTOR = 1.0e-2



_OPTIONAL_3D_OUTPUT_FIELDS = (
    "du_dt",
    "dv_dt",
    "dq_i_dt",
    "dq_s_dt",
    "dq_g_dt",
    "dN_c_dt",
    "dN_r_dt",
    "dN_i_dt",
)
_PHYSICS_OUTPUT_FIELDS = set(getattr(PhysicsOutput, "_fields", ()))


def parse_step_unified_tail(args):
    """Support both legacy and conv_prog-extended step_unified signatures."""
    if len(args) == 19:  # coeff-ok: positional-arg count dispatch
        return None, args
    if len(args) == 20:  # coeff-ok: positional-arg count dispatch
        return args[0], args[1:]
    raise TypeError(
        "step_unified expected 19 positional tail arguments "
        "(legacy) or 20 (with conv_prog)"
    )


def build_physics_output_kwargs(
    *,
    dT_dt,
    dq_v_dt,
    dq_c_dt,
    dq_r_dt,
    precip,
    sw_net_sfc,
    lw_net_sfc,
    sw_up_toa,
    lw_up_toa,
    sw_down_toa,
    reference_3d,
    template=None,
    conv_prog=None,
    du_dt=None,
    dv_dt=None,
):
    kwargs = dict(
        dT_dt=dT_dt,
        dq_v_dt=dq_v_dt,
        dq_c_dt=dq_c_dt,
        dq_r_dt=dq_r_dt,
        precip=precip,
        sw_net_sfc=sw_net_sfc,
        lw_net_sfc=lw_net_sfc,
        sw_up_toa=sw_up_toa,
        lw_up_toa=lw_up_toa,
        sw_down_toa=sw_down_toa,
    )
    zeros_3d = jnp.zeros_like(reference_3d)
    for field_name in _OPTIONAL_3D_OUTPUT_FIELDS:
        if field_name in _PHYSICS_OUTPUT_FIELDS:
            kwargs[field_name] = (
                getattr(template, field_name, zeros_3d)
                if template is not None else zeros_3d
            )
    if du_dt is not None:
        kwargs["du_dt"] = du_dt
        kwargs["dv_dt"] = dv_dt
    if "conv_prog" in _PHYSICS_OUTPUT_FIELDS:
        conv_prog_value = (
            getattr(template, "conv_prog", conv_prog)
            if template is not None else conv_prog
        )
        if conv_prog_value is None:
            conv_prog_value = jnp.asarray(0.0, dtype=reference_3d.dtype)
        kwargs["conv_prog"] = conv_prog_value
    return kwargs


# ======================================================================
# Neural network module
# ======================================================================

#: Output groups of the column network, in layout order: six per-level
#: tendencies, then precipitation and the five radiation fluxes.
COLUMN_OUTPUT_GROUPS = ("T", "q_v", "q_c", "q_r", "u", "v", "precip",
                        "sw_net_sfc", "lw_net_sfc", "sw_up_toa", "lw_up_toa",
                        "sw_down_toa")


def column_output_index(group: str, nlev: int, top: int = 0):
    """Indices of ``group`` in the full ``nlev * 6 + 6`` output vector, without the
    first ``top`` layers of a per-level group."""
    i = COLUMN_OUTPUT_GROUPS.index(group)
    if i < 6:
        return np.arange(i * nlev + top, (i + 1) * nlev)
    return np.asarray([6 * nlev + (i - 6)])


# --- inputs of the flow (``flow_inputs``): the unit each is divided by, about its
# size in the troposphere at T63.  Per level: vorticity and divergence [1/s],
# horizontal gradients of T [K/m] and q_v [kg/kg/m]; then of p_s [Pa/m] ---
_FLOW_LEVEL_UNITS = {"vor": 5e-5, "div": 1e-5, "dTdx": 1e-5, "dTdy": 1e-5,
                     "dq_vdx": 2e-9, "dq_vdy": 2e-9}
_FLOW_SURFACE_UNITS = {"dpsdx": 1e-2, "dpsdy": 1e-2}


def flow_features(T, u, v, q_v, p_s, lat, lon, radius):
    """The flow's inputs of every column, ``(ncol, 6 * nlev + 2)``, in the units
    above: centred differences on a latitude x longitude grid (``T`` ... ``q_v``
    ``(n_lat, n_lon, nlev)``, ``p_s`` ``(n_lat, n_lon)``, ``lat``, ``lon`` [rad],
    ``lon`` even over the full circle).  At the first and the last latitude the
    meridional difference is one-sided."""
    p_s = p_s[:, :, None]
    cos = jnp.cos(lat)[:, None, None]
    two_dx = 2.0 * (lon[1] - lon[0]) * radius * cos

    def ddx(f):
        return (jnp.roll(f, -1, axis=1) - jnp.roll(f, 1, axis=1)) / two_dx

    def ddy(f):
        return jnp.gradient(f, lat, axis=0) / radius

    parts = {
        "vor": ddx(v) - ddy(u * cos) / cos, "div": ddx(u) + ddy(v * cos) / cos,
        "dTdx": ddx(T), "dTdy": ddy(T), "dq_vdx": ddx(q_v), "dq_vdy": ddy(q_v),
        "dpsdx": ddx(p_s), "dpsdy": ddy(p_s),
    }
    units = _FLOW_LEVEL_UNITS | _FLOW_SURFACE_UNITS
    out = jnp.concatenate([parts[k] / unit for k, unit in units.items()], axis=-1)
    return out.reshape(-1, out.shape[-1])


# What ``pack_column_features`` divides each input by, in its pack order
# (static features are packed as they are).
_INPUT_UNITS = {
    "T": _NORM_T_K, "u": _NORM_WIND_M_S, "v": _NORM_WIND_M_S, "q_v": 1e-3,
    "p_s": constants.p_ref, "solar": NORM_SOLAR_W_M2, "T_sfc": _NORM_T_K,
    "sic": 1.0, "sin_lat": 1.0, "cos_lat": 1.0, "land_frac": 1.0,
    "orography_km": 1.0,
}
_LEVEL_INPUTS = ("T", "u", "v", "q_v")


def _numbers(where, value, n, positive=True):
    out = np.asarray(value, dtype=float).reshape(-1)
    if (out.shape != (n,) or not np.isfinite(out).all()
            or (positive and not (out > 0).all())):
        raise ValueError(f"neural_gcm.scales: {where} needs {n} finite "
                         f"number(s){' > 0' if positive else ''}")
    return out


def input_scales(inputs: dict, nlev: int, flow_inputs: bool):
    """``(mean, std)`` of each packed input (without the learned embedding) in
    the network's own units, from ``neural_gcm.scales.inputs`` (see
    :func:`column_scales`)."""
    units, per_level = dict(_INPUT_UNITS), set(_LEVEL_INPUTS)
    if flow_inputs:
        units |= _FLOW_LEVEL_UNITS | _FLOW_SURFACE_UNITS
        per_level |= set(_FLOW_LEVEL_UNITS)
    if set(inputs) != set(units):
        raise ValueError(f"neural_gcm.scales: inputs must be {sorted(units)}, "
                         f"got {sorted(inputs)}")
    mean, std = [], []
    for name, unit in units.items():
        n = nlev if name in per_level else 1
        mean.append(_numbers(f"{name} mean", inputs[name]["mean"], n, False) / unit)
        std.append(_numbers(f"{name} std", inputs[name]["std"], n) / unit)
    return np.concatenate(mean), np.concatenate(std)


def _held_near_mean(x, mean, std, limit):
    """``x`` with its first ``len(mean)`` elements within ``limit`` standard
    deviations of their means: unchanged up to ``limit`` - 0.5, constant from
    ``limit`` + 0.5, with a continuous slope between."""
    mean, std = jnp.asarray(mean, x.dtype), jnp.asarray(std, x.dtype)
    n = mean.size
    z = (x[:n] - mean) / std
    held = smooth_max_c1(smooth_min_c1(z, limit, 1.0), -limit, 1.0)
    return jnp.concatenate([jnp.where(held == z, x[:n], mean + std * held), x[n:]])


def column_scales(scales: dict, net: "NeuralPhysics"):
    """``(mean, std, unit)`` arrays in ``net``'s own units: mean and spread of
    each packed input (without the learned embedding) and the size of each
    created output, from a deck's ``neural_gcm.scales`` block.

    ``scales["inputs"][name]`` = ``{"mean", "std"}`` in physical units (T [K],
    u, v [m/s], q_v [kg/kg] per level; p_s [Pa], solar [W/m^2], T_sfc [K], sic
    and the four static features as numbers).  ``scales["outputs"][name]`` = the
    size of the tendency per level: T [K/s], q_v [kg/kg/s], u, v [m/s^2].
    With ``flow_inputs`` also the inputs of :func:`flow_features` in SI units.
    Every input and every created output must be named."""
    kept, nlev = net.kept_outputs or (), net.nlev
    if (not net.n_static or net.n_flux or not kept
            or not set(kept) <= {"T", "q_v", "u", "v"}):
        raise ValueError(
            "neural_gcm.scales needs spatial_embedding, no ERA5 surface-flux "
            "inputs and prune_unused_weights with outputs out of T, q_v, u, v")
    if set(scales) != {"inputs", "outputs"}:
        raise ValueError("neural_gcm.scales needs the blocks inputs and outputs")
    outputs = scales["outputs"]
    if set(outputs) != set(kept):
        raise ValueError(f"neural_gcm.scales: outputs must be {sorted(kept)}, "
                         f"got {sorted(outputs)}")
    mean, std = input_scales(scales["inputs"], nlev, bool(net.n_flow))
    head = {"T": 1.0, "q_v": _Q_HEAD_TENDENCY_FACTOR,
            "u": _WIND_HEAD_TENDENCY_FACTOR, "v": _WIND_HEAD_TENDENCY_FACTOR}
    unit = [_numbers(f"output {g}", outputs[g], nlev)[net.top_layers_without_output:]
            / (net.residual_scale * head[g]) for g in kept]
    return mean, std, np.concatenate(unit)


class NeuralPhysics(eqx.Module):
    """Column MLP for learned physics tendencies.

    Operates on a single atmospheric column.  Use ``jax.vmap`` to apply
    over spatial dimensions.

    Parameters
    ----------
    nlev : int
        Number of vertical levels.
    hidden_dim : int
        Width of each hidden layer.
    n_layers : int
        Number of hidden layers (total layers = n_layers + 1).
    key : jax.Array
        PRNG key for weight initialization.
    residual_scale : float
        Multiplicative scale applied to the raw tendency + precip outputs.
        Defaults to 0.01 so that an untrained network produces
        near-zero tendencies, preventing instability.
    flux_output_scale : float
        Separate scale for the 5 radiation-flux outputs (W/m^2), which are
        O(100), not per-second rates.  Defaults to 100 so the flux head can
        reach observed magnitudes while untrained output stays ~0.
    spatial_embedding : bool
        Append ``N_COLUMN_STATIC_FEATURES`` static features (sin lat, cos
        lat, land-sea fraction, orography [km]) plus a learned per-grid-point
        embedding of ``N_COLUMN_POS_EMBED`` channels (zero-initialised,
        trained) — the NeuralGCM recipe.  Off by default.
    learned_embedding : bool
        With ``spatial_embedding``, whether the learned per-grid-point
        embedding is included (False = the static features only, the
        ablation of the learned map).
    era5_surface_fluxes : bool
        Append the ``N_SFC_FLUX_INPUT_CHANNELS`` normalised ERA5 surface-flux
        / stress planes as extra per-column inputs.  Off by default.
    flow_inputs : bool
        Append :func:`flow_features` (vorticity, divergence and horizontal
        gradients), as the published NeuralGCM reads them.  Off by default.
    n_blocks : int
        0 = the plain network of ``n_layers`` hidden layers.  Above 0: one
        input layer, ``n_blocks`` residual blocks of three layers each and the
        output layer (NeuralGCM: five blocks of width 384); ``n_layers`` is
        then not used.
    top_layers_without_output : int
        The network gives no tendency in this many layers from the top (it still
        reads them): for layers above the last level of the data it is trained
        on.  Needs ``kept_outputs``.
    input_range : tuple | None
        ``(mean, std, limit)`` with the mean and standard deviation of every
        input but the learned embedding, in its packed units
        (:func:`input_scales`): the network sees no input farther than about
        ``limit`` standard deviations from its mean.  None = as they come.
    n_columns : int | None
        Grid column count (n_lat * n_lon), sizes the embedding table;
        required iff ``spatial_embedding``.
    """

    layers: list
    nlev: int = eqx.field(static=True)
    n_input: int = eqx.field(static=True)
    n_output: int = eqx.field(static=True)
    residual_scale: float = eqx.field(static=True)
    flux_output_scale: float = eqx.field(static=True)
    tendency_cap: float = eqx.field(static=True)
    n_static: int = eqx.field(static=True)
    n_embed: int = eqx.field(static=True)
    n_flux: int = eqx.field(static=True)
    n_flow: int = eqx.field(static=True)
    n_blocks: int = eqx.field(static=True)
    top_layers_without_output: int = eqx.field(static=True)
    input_range: tuple | None = eqx.field(static=True)
    # The output groups the network CREATES (``COLUMN_OUTPUT_GROUPS`` names,
    # layout order); every other group is emitted as exact zeros in the full
    # ``nlev * 6 + 6`` layout (see __call__).  ``None`` = every group.
    kept_outputs: tuple | None = eqx.field(static=True)
    # Learned per-grid-point embedding table, (n_columns, n_embed); None
    # unless ``spatial_embedding``.
    pos_embed: jax.Array | None

    @property
    def n_extra_dyn(self) -> int:
        """Per-column dynamic extras (static + flux + flow features) a caller supplies."""
        return self.n_static + self.n_flux + self.n_flow

    def __init__(
        self,
        nlev: int,
        hidden_dim: int = _DEFAULT_HIDDEN_DIM,
        n_layers: int = 4,
        *,
        key: jax.Array,
        residual_scale: float = _DEFAULT_RESIDUAL_SCALE,
        flux_output_scale: float = _DEFAULT_FLUX_OUTPUT_SCALE,
        tendency_cap: float = _DEFAULT_TENDENCY_CAP,
        spatial_embedding: bool = False,
        era5_surface_fluxes: bool = False,
        n_columns: int | None = None,
        learned_embedding: bool = True,
        kept_outputs: tuple | None = None,
        flow_inputs: bool = False,
        n_blocks: int = 0,
        top_layers_without_output: int = 0,
        input_range: tuple | None = None,
    ):
        self.nlev = nlev
        if kept_outputs is not None:
            kept_outputs = tuple(kept_outputs)
            bad = [g for g in kept_outputs if g not in COLUMN_OUTPUT_GROUPS]
            if bad or not kept_outputs:
                raise ValueError(f"kept_outputs {kept_outputs!r}: unknown groups "
                                 f"{bad} (valid: {COLUMN_OUTPUT_GROUPS})")
            # layout order, no duplicates
            kept_outputs = tuple(g for g in COLUMN_OUTPUT_GROUPS
                                 if g in kept_outputs)
        self.kept_outputs = kept_outputs
        self.n_static = N_COLUMN_STATIC_FEATURES if spatial_embedding else 0
        self.n_embed = (N_COLUMN_POS_EMBED
                        if spatial_embedding and learned_embedding else 0)
        self.n_flux = N_SFC_FLUX_INPUT_CHANNELS if era5_surface_fluxes else 0
        self.n_flow = (nlev * len(_FLOW_LEVEL_UNITS) + len(_FLOW_SURFACE_UNITS)
                       if flow_inputs else 0)
        if n_blocks < 0:
            raise ValueError(f"n_blocks must be >= 0, got {n_blocks}")
        self.n_blocks = n_blocks
        top = top_layers_without_output
        if not 0 <= top < nlev or (top and kept_outputs is None):
            raise ValueError(f"top_layers_without_output={top} must lie in 0..{nlev - 1}"
                             " and needs kept_outputs")
        self.top_layers_without_output = top
        if spatial_embedding and n_columns is None:
            raise ValueError(
                "spatial_embedding=True requires n_columns = n_lat * n_lon of "
                "the grid (it sizes the learned per-grid-point embedding)")
        # T, u, v, q_v per level + p_s + solar + T_sfc + sea-ice fraction.
        # The last two are prescribed surface forcings (AMIP SST pathway).
        # Then the optional groups, in pack order: static spatial features,
        # ERA5 surface-flux planes, flow features, learned embedding.
        self.n_input = (nlev * 4 + 4 + self.n_static + self.n_flux + self.n_flow
                        + self.n_embed)
        if input_range is not None:
            mean, std, limit = input_range
            n = self.n_input - self.n_embed
            input_range = (tuple(_numbers("input mean", mean, n, False).tolist()),
                           tuple(_numbers("input std", std, n).tolist()),
                           float(_numbers("input limit", limit, 1)[0]))
            if input_range[2] < 1.0:   # the two joins are one standard deviation wide
                raise ValueError(f"input limit must be >= 1, got {limit!r}")
        self.input_range = input_range
        # T, q_v, q_c, q_r, u, v tendencies per level + precip + 5 fluxes;
        # with ``kept_outputs`` only those groups.  The final layer is
        # zero-initialised, so the surviving rows start exactly as the full
        # network's do and the dropped outputs were 0.
        self.n_output = (nlev * 6 + 6 if kept_outputs is None else
                         int(np.sum([column_output_index(g, nlev, top).size
                                     for g in kept_outputs])))
        self.residual_scale = residual_scale
        self.flux_output_scale = flux_output_scale
        self.tendency_cap = tendency_cap

        n_hidden = 1 + 3 * n_blocks if n_blocks else n_layers
        keys = jax.random.split(key, n_hidden + 1)
        dims = [self.n_input] + [hidden_dim] * n_hidden + [self.n_output]
        self.layers = [
            eqx.nn.Linear(dims[i], dims[i + 1], key=keys[i])
            for i in range(n_hidden + 1)
        ]
        # Zero-init the FINAL layer so an untrained network emits EXACTLY
        # zero tendencies (epoch-0 rollout = the pure dycore, finite by
        # construction).  residual_scale alone is not enough: random O(1)
        # outputs x 0.01 are still ~0.04 in physical tendency units, which
        # destroys q_v (~1e-3 kg/kg) within a few dycore steps (#797
        # neural_gcm smoke loss=nan).  Learning is unaffected — the final
        # layer's gradient is nonzero on step 1, after which gradients
        # reach the earlier (randomly initialized) layers.
        last = self.layers[-1]
        self.layers[-1] = eqx.tree_at(
            lambda l: (l.weight, l.bias), last,
            (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)),
        )
        # NeuralGCM-style learned per-grid-point embedding: zero-init, trained
        # (its gradient is W^T delta on the first layer, non-zero from step 1).
        self.pos_embed = (
            jnp.zeros((int(n_columns), self.n_embed),
                      dtype=self.layers[0].weight.dtype)
            if self.n_embed else None)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Forward pass for a single column.

        Parameters
        ----------
        x : jax.Array, shape (n_input,)
            Concatenated column input features.

        Returns
        -------
        jax.Array, shape (n_output,)
            Raw network output (before unpacking into PhysicsOutput).
        """
        if self.input_range is not None:
            x = _held_near_mean(x, *self.input_range)
        if self.n_blocks:
            x = self.layers[0](x)
            for i in range(1, len(self.layers) - 1, 3):
                a, b, c = self.layers[i:i + 3]
                x = x + c(jax.nn.gelu(b(jax.nn.gelu(a(x)))))
        else:
            for layer in self.layers[:-1]:
                x = jax.nn.gelu(layer(x))
        raw = self.layers[-1](x)
        # Tendencies (6*nlev) + precip are per-second rates -> residual_scale,
        # tanh-BOUNDED so a trained weight blow-up can never push a single
        # step's tendency past CFL into an inf/nan moist rollout (the NN-variant
        # training crash). The 5 radiation fluxes (sw_net_sfc, lw_net_sfc,
        # sw_up_toa, lw_up_toa, sw_down_toa) are O(100 W/m^2) ->
        # flux_output_scale (they do not drive the state, so left unbounded).
        cap = self.tendency_cap
        if self.kept_outputs is not None:
            # The full (nlev * 6 + 6) layout with exact zeros where the
            # pruned groups were, each kept element under the same element-
            # wise map as in the full network: every consumer reads the same
            # vector.
            idx = np.concatenate([column_output_index(
                g, self.nlev, self.top_layers_without_output)
                                  for g in self.kept_outputs])
            n_rate = self.nlev * 6 + 1
            is_rate = jnp.asarray(idx < n_rate)
            val = jnp.where(is_rate,
                            self.residual_scale * cap * jnp.tanh(raw / cap),
                            raw * self.flux_output_scale)
            return jnp.zeros((self.nlev * 6 + 6,), raw.dtype).at[idx].set(val)
        n_rate = self.nlev * 6 + 1  # tendencies + precip
        rate = self.residual_scale * cap * jnp.tanh(raw[:n_rate] / cap)
        return jnp.concatenate([rate, raw[n_rate:] * self.flux_output_scale])


# ======================================================================
# Column feature packing / unpacking
# ======================================================================

def pack_column_features(
    T: jax.Array,
    u: jax.Array,
    v: jax.Array,
    q_v: jax.Array,
    p_s: jax.Array,
    solar: jax.Array,
    t_sfc: jax.Array,
    sic: jax.Array,
    extra: jax.Array | None = None,
    pos_embed: jax.Array | None = None,
) -> jax.Array:
    """Pack column state + surface forcing into a flat feature vector.

    All inputs are for a single column:
        T, u, v, q_v : shape (nlev,)
        p_s, solar, t_sfc, sic : scalars

    ``t_sfc`` is the prescribed surface temperature (SST/sea-ice blend
    over ocean per the AMIP protocol; lowest-level air T proxy over
    land) and ``sic`` the sea-ice fraction in [0, 1] (0 over land).
    These give the learned physics its prescribed-SST response — the
    interannual-variability pathway.

    ``extra`` (shape ``(n_extra_dyn,)``, already normalised: static spatial
    features then ERA5 surface-flux planes) and ``pos_embed`` (the column's
    learned embedding row, ``(n_embed,)``) are appended when given.

    Returns shape (nlev * 4 + 4 [+ n_extra_dyn] [+ n_embed],).
    """
    # Normalize to O(1) for stable training
    feats = jnp.concatenate([
        T / _NORM_T_K,
        u / _NORM_WIND_M_S,
        v / _NORM_WIND_M_S,
        q_v * 1e3,
        jnp.atleast_1d(p_s / constants.p_ref),
        jnp.atleast_1d(solar / NORM_SOLAR_W_M2),
        jnp.atleast_1d(t_sfc / _NORM_T_K),
        jnp.atleast_1d(sic),
    ])
    if extra is not None:
        feats = jnp.concatenate([feats, extra])
    if pos_embed is not None:
        feats = jnp.concatenate([feats, pos_embed])
    return feats


def _unpack_column_output(
    y: jax.Array,
    nlev: int,
) -> PhysicsOutput:
    """Unpack raw network output into a PhysicsOutput for one column.

    Parameters
    ----------
    y : jax.Array, shape (nlev * 6 + 6,)
    nlev : int

    Returns
    -------
    PhysicsOutput
        All fields are single-column: 3-D tendencies have shape (nlev,),
        surface fluxes are scalars.
    """
    dT_dt = y[:nlev]
    # Moisture heads at moisture magnitudes, the spectral adapter's factor
    # (user 2026-11-06): at the temperature scale one optimizer step put
    # 0.49 kg/kg of cloud water into a 6 h grid-point rollout.
    dq_v_dt = y[nlev:2 * nlev] * _Q_HEAD_TENDENCY_FACTOR
    dq_c_dt = y[2 * nlev:3 * nlev] * _Q_HEAD_TENDENCY_FACTOR
    dq_r_dt = y[3 * nlev:4 * nlev] * _Q_HEAD_TENDENCY_FACTOR
    du_dt = y[4 * nlev:5 * nlev] * _WIND_HEAD_TENDENCY_FACTOR
    dv_dt = y[5 * nlev:6 * nlev] * _WIND_HEAD_TENDENCY_FACTOR
    sfc = y[6 * nlev:]
    return PhysicsOutput(
        **build_physics_output_kwargs(
            dT_dt=dT_dt,
            dq_v_dt=dq_v_dt,
            dq_c_dt=dq_c_dt,
            dq_r_dt=dq_r_dt,
            precip=sfc[0],
            sw_net_sfc=sfc[1],
            lw_net_sfc=sfc[2],
            sw_up_toa=sfc[3],
            lw_up_toa=sfc[4],
            sw_down_toa=sfc[5],
            reference_3d=dT_dt,
            du_dt=du_dt,
            dv_dt=dv_dt,
        )
    )


# ======================================================================
# Shared column preprocessing + forward (both dycore adapters)
# ======================================================================

def neural_column_forward(
    neural_physics: NeuralPhysics,
    T_col: jax.Array,
    u_col: jax.Array,
    v_col: jax.Array,
    q_col: jax.Array,
    p_s_col: jax.Array,
    solar_col: jax.Array,
    sst_col: jax.Array,
    sic_col: jax.Array,
    treat_nonpositive_sst_as_missing: bool = True,
    extra_col: jax.Array | None = None,
) -> jax.Array:
    """Select surface T, sanitize sea-ice, pack features, vmap the network.

    Shared by BOTH dycore adapters — gridded ``make_neural_step_unified`` and
    spectral ``make_column_physics_fn`` — so one column-preprocessing path
    feeds one network with no divergence between the AIMIP spectral and the
    WeatherBench / lat-lon step_unified pipelines.

    All arrays are per-column (already flattened):
        T_col, u_col, v_col, q_col : (ncol, nlev)
        p_s_col, solar_col, sst_col, sic_col : (ncol,)

    ``sst_col`` is the prescribed surface temperature; where it is non-finite
    it is replaced by the lowest-level air-T proxy.  ``treat_nonpositive_sst_
    as_missing`` (default True) ALSO routes finite non-positive values to the
    proxy — the gridded pipelines pass zeros, not NaN, for "no SST" and 0 K is
    never a physical temperature.  The spectral path passes NaN over land and
    real Kelvin SST over ocean, so it keeps the flag False to preserve its
    finite-only convention exactly.  ``nan_to_num`` runs BEFORE the select
    because ``jnp.where`` propagates NaN cotangents from the untaken branch in
    reverse mode (codex HIGH).  ``sic_col`` -> nan->0, clipped to [0, 1].

    ``extra_col`` (``(ncol, n_extra_dyn)``, already normalised) is REQUIRED
    iff the network was built with ``spatial_embedding`` and/or
    ``era5_surface_fluxes``: a missing or wrong-width array is a ValueError
    at trace time naming the expected count, so a flag-on network can never
    be fed the flag-off feature vector silently (or vice versa).  The learned
    embedding table, when present, is vmapped over its leading axis so the
    embedding leaf receives a gradient.

    Returns raw network output (ncol, n_output).
    """
    valid = jnp.isfinite(sst_col)
    if treat_nonpositive_sst_as_missing:
        valid = valid & (sst_col > 0.0)
    t_sfc_col = jnp.where(
        valid, jnp.nan_to_num(sst_col, nan=0.0), T_col[:, -1],
    )
    sic_flat = jnp.clip(jnp.nan_to_num(sic_col, nan=0.0), 0.0, 1.0)
    n_extra = int(neural_physics.n_extra_dyn)
    ncol = T_col.shape[0]
    if extra_col is None:
        if n_extra != 0:
            raise ValueError(
                f"neural_physics expects {n_extra} per-column extra feature(s) "
                f"(n_static={neural_physics.n_static}, "
                f"n_flux={neural_physics.n_flux}, "
                f"n_flow={neural_physics.n_flow}); pass extra_col of shape "
                f"(ncol, {n_extra})")
    else:
        extra_col = jnp.asarray(extra_col)
        if extra_col.shape != (ncol, n_extra):
            raise ValueError(
                f"extra_col must have shape (ncol, n_extra_dyn) = "
                f"({ncol}, {n_extra}); got {tuple(extra_col.shape)} "
                f"(n_static={neural_physics.n_static}, "
                f"n_flux={neural_physics.n_flux}, "
                f"n_flow={neural_physics.n_flow})")
    pos_embed = neural_physics.pos_embed
    if pos_embed is not None and pos_embed.shape[0] != ncol:
        raise ValueError(
            f"the learned embedding table has {pos_embed.shape[0]} rows but "
            f"this grid has {ncol} columns; the network was built for a "
            "different grid")
    features = jax.vmap(
        pack_column_features,
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0,
                 None if extra_col is None else 0,
                 None if pos_embed is None else 0),
    )(T_col, u_col, v_col, q_col, p_s_col, solar_col, t_sfc_col, sic_flat,
      extra_col, pos_embed)
    return jax.vmap(neural_physics)(features)


# ======================================================================
# Neural step_unified builder
# ======================================================================

def make_neural_step_unified(
    neural_physics: NeuralPhysics,
    adapter: ColumnAdapter,
):
    """Build a ``step_unified``-compatible function from a NeuralPhysics model.

    The returned function has the same signature as the one produced by
    ``PhysicsPipeline.build_step_unified()``, so it can be used as a
    drop-in replacement in ``build_segment_fn``.

    Parameters
    ----------
    neural_physics : NeuralPhysics
        Trained (or untrained) Equinox column MLP.
    adapter : ColumnAdapter
        Grid adapter for flatten/unflatten operations.

    Returns
    -------
    callable
        Supports both the legacy signature
        ``step_unified(..., q_r, u, v, ...)`` and the newer
        ``step_unified(..., q_r, conv_prog, u, v, ...)`` layout.
    """
    nlev = neural_physics.nlev

    def step_unified(need_rad, T, p_s, q_v, q_c, q_r, *args, **kwargs):
        conv_prog, tail = parse_step_unified_tail(args)
        (
            u,
            v,
            sst,
            sic,
            lat,
            lon,
            day_of_year,
            seconds_of_day,
            dt,
            solar_weights,
            s_0,
            o3_vmr,
            aerosol_od,
            held_dT_rad,
            held_sw_net_sfc,
            held_lw_net_sfc,
            held_sw_up_toa,
            held_lw_up_toa,
            held_sw_down_toa,
        ) = tail
        del need_rad, dt
        del solar_weights, o3_vmr, aerosol_od
        # Optional prescribed-input columns, built from the driver-path
        # kwargs EXACTLY like the spectral wrapper builds them from the
        # spectral forcing dict: static [sin(lat), cos(lat), land_frac,
        # orography in km] then the six surface fluxes in
        # SFC_FLUX_FORCING_KEYS order divided by SFC_FLUX_INPUT_NORMS (the
        # driver-path key names differ -- SFC_FLUX_STEP_UNIFIED_KEYS).
        # Every plane is flattened with the adapter, so this is
        # grid-agnostic (lat-lon, cubed sphere, MPAS).  A flag on with its
        # keyword missing is an error naming it, never silent zeros.
        # Flags off -> no extras, legacy path unchanged.
        if neural_physics.n_extra_dyn > 0:
            planes = []
            if neural_physics.n_static > 0:
                land_frac = kwargs.get("land_frac")
                phis = kwargs.get("phis")
                if land_frac is None:
                    raise ValueError(
                        "NeuralPhysics(spatial_embedding=True) requires "
                        "'land_frac' in the step_unified kwargs, got None")
                if phis is None:
                    raise ValueError(
                        "NeuralPhysics(spatial_embedding=True) requires "
                        "'phis' in the step_unified kwargs, got None")
                lat_flat = adapter.flatten_2d(lat)
                planes += [
                    jnp.sin(lat_flat),
                    jnp.cos(lat_flat),
                    adapter.flatten_2d(land_frac),
                    adapter.flatten_2d(phis) / constants.g / _M_PER_KM,
                ]
            if neural_physics.n_flux > 0:
                for key, norm in zip(
                        SFC_FLUX_STEP_UNIFIED_KEYS, SFC_FLUX_INPUT_NORMS):
                    plane = kwargs.get(key)
                    if plane is None:
                        raise ValueError(
                            f"NeuralPhysics(era5_surface_fluxes=True) "
                            f"requires {key!r} in the step_unified kwargs, "
                            "got None")
                    planes.append(adapter.flatten_2d(plane) / norm)
            extra_col = jnp.stack(planes, axis=-1)  # (ncol, n_extra_dyn)
        else:
            del kwargs
            extra_col = None

        # Flatten to columns
        T_col = adapter.flatten_3d(T)           # (ncol, nlev)
        u_col = adapter.flatten_3d(u)           # (ncol, nlev)
        v_col = adapter.flatten_3d(v)           # (ncol, nlev)
        q_v_col = adapter.flatten_3d(q_v)       # (ncol, nlev)
        p_s_flat = adapter.flatten_2d(p_s)      # (ncol,)

        # TOA incoming SW per column (seasonal + diurnal cycle + Earth-Sun
        # distance), the classical lane's computation.
        solar_flat = toa_incoming_sw(
            adapter.flatten_2d(lat), adapter.flatten_2d(lon),
            day_of_year, seconds_of_day, s_0)

        # Shared column preprocessing + forward (see neural_column_forward):
        # SST->t_sfc proxy select, sea-ice sanitize, feature pack, vmap net.
        # Same convention as the AIMIP spectral path so one trained network
        # serves both pipelines.  (ncol, n_output)
        y = neural_column_forward(
            neural_physics, T_col, u_col, v_col, q_v_col, p_s_flat,
            solar_flat, adapter.flatten_2d(sst), adapter.flatten_2d(sic),
            extra_col=extra_col,
        )

        # Unpack into per-column PhysicsOutput, then unflatten
        col_out = jax.vmap(lambda yi: _unpack_column_output(yi, nlev))(y)

        phys_out = PhysicsOutput(
            **build_physics_output_kwargs(
                dT_dt=adapter.unflatten_3d(col_out.dT_dt),
                dq_v_dt=adapter.unflatten_3d(col_out.dq_v_dt),
                dq_c_dt=adapter.unflatten_3d(col_out.dq_c_dt),
                dq_r_dt=adapter.unflatten_3d(col_out.dq_r_dt),
                precip=adapter.unflatten_2d(col_out.precip),
                sw_net_sfc=adapter.unflatten_2d(col_out.sw_net_sfc),
                lw_net_sfc=adapter.unflatten_2d(col_out.lw_net_sfc),
                sw_up_toa=adapter.unflatten_2d(col_out.sw_up_toa),
                lw_up_toa=adapter.unflatten_2d(col_out.lw_up_toa),
                sw_down_toa=adapter.unflatten_2d(col_out.sw_down_toa),
                reference_3d=T,
                conv_prog=conv_prog,
                du_dt=adapter.unflatten_3d(col_out.du_dt),
                dv_dt=adapter.unflatten_3d(col_out.dv_dt),
            )
        )

        # Flux head: write the network's predicted TOA/surface radiation
        # fluxes into held_* so the radiation-flux loss supervises them (the
        # NN learns to radiate like ERA5 -> generalizes to a new climate).
        # held_dT_rad stays at its IC value (0): the NN's dT_dt is the TOTAL
        # tendency and already includes radiative heating, so applying a
        # separate held_dT_rad would double-count.  sw_down_toa (insolation)
        # is an external forcing, not predicted -> passthrough.
        del held_sw_net_sfc, held_lw_net_sfc, held_sw_up_toa, held_lw_up_toa
        held_new = (
            held_dT_rad,
            phys_out.sw_net_sfc, phys_out.lw_net_sfc,
            phys_out.sw_up_toa, phys_out.lw_up_toa,
            held_sw_down_toa,
        )
        return phys_out, held_new

    return step_unified


def make_neural_mpas_physics_fn(neural_physics: NeuralPhysics, mesh):
    """The column network as an MPAS ``physics_fn`` (``MPASPrimitiveEquation
    Model.step_pure``): ``physics_fn(state, mesh, sigma, phys_state=None,
    forcing=None) -> HydrostaticTendencies``.

    The SAME :func:`make_neural_step_unified` the grid-point cores run, fed
    cell columns: the cell (east, north) wind is reconstructed from the
    edge-normal ``state.u`` (``reconstruct_cell_velocity``), and the network's
    cell wind tendency goes back to the edge normals with
    ``cell_vector_to_edge_normal`` (plain two-cell average, as the MPAS
    turbulence bridge; voted 3-0).  T and the tracer tendencies stay at cells
    (only for tracers the state carries); dp_s/dt = 0 (step_pure applies the
    water tendencies WITH their mass).  ``forcing`` is the grid-point
    ``SegmentForcing`` as a dict (``_asdict()``) with ``(nCells,)`` planes;
    its ``day_of_year`` / ``seconds_of_day`` are the step's clock.  The
    network's flux outputs have no MPAS carry to land in and are dropped.
    """
    from legoesm.core.grid_adapters import make_adapter
    from legoesm.core.state import HydrostaticTendencies
    from legoesm.grids.voronoi import (
        cell_vector_to_edge_normal, reconstruct_cell_velocity)

    step_unified = make_neural_step_unified(neural_physics, make_adapter(mesh))

    def physics_fn(state, mesh_, sigma_coord, phys_state=None, forcing=None):
        del sigma_coord, phys_state
        if forcing is None:
            raise ValueError("the MPAS column network needs the forcing dict "
                             "(SST, sea ice, clock, insolation)")
        T = state.T.data
        tr = state.tracers or {}
        z3, z2 = jnp.zeros_like(T), jnp.zeros_like(state.p_s.data)
        q = {k: tr[k].data if k in tr else z3 for k in ("q_v", "q_c", "q_r")}
        u, v = reconstruct_cell_velocity(state.u.data, mesh_)
        out, _ = step_unified(
            True, T, state.p_s.data, q["q_v"], q["q_c"], q["q_r"], u, v,
            forcing["sst"], forcing["sic"], mesh_.latCell, mesh_.lonCell,
            forcing["day_of_year"], forcing["seconds_of_day"], None, None,
            forcing["s_0"], None, None, z3, z2, z2, z2, z2, z2,
            land_frac=forcing.get("land_frac"), phis=state.phis.data)
        du = cell_vector_to_edge_normal(out.du_dt, out.dv_dt, mesh_)
        dq = {"q_v": out.dq_v_dt, "q_c": out.dq_c_dt, "q_r": out.dq_r_dt}
        return HydrostaticTendencies(
            du_dt=state.u.replace(data=du.astype(state.u.data.dtype)),
            dT_dt=state.T.replace(data=out.dT_dt.astype(T.dtype)),
            dp_s_dt=state.p_s.replace(data=z2),
            dphis_dt=state.phis.replace(data=jnp.zeros_like(state.phis.data)),
            tracer_tendencies={k: f.replace(data=dq[k].astype(f.data.dtype))
                               for k, f in tr.items() if k in dq} or None)

    return physics_fn


# ======================================================================
# Spectral-PE column adapter (Rasp et al. 2018)
# ======================================================================
# Folded in from the former learned_column.py: the SAME NeuralPhysics network,
# wrapped for the spectral primitive-equation dycore instead of the gridded
# step_unified pipeline.  Column preprocessing is shared via
# neural_column_forward; only the spectral<->grid transforms and the T/q_v
# tendency packing are adapter-specific.

def build_column_physics(
    nlev: int,
    hidden_dim: int = _DEFAULT_HIDDEN_DIM,
    n_layers: int = 4,
    residual_scale: float = _DEFAULT_RESIDUAL_SCALE,
    *,
    key: jax.Array,
    spatial_embedding: bool = False,
    era5_surface_fluxes: bool = False,
    n_columns: int | None = None,
    learned_embedding: bool = True,
    kept_outputs: tuple | None = None,
    flow_inputs: bool = False,
    n_blocks: int = 0,
    top_layers_without_output: int = 0,
    input_range: tuple | None = None,
) -> NeuralPhysics:
    """Create a column MLP physics model for the spectral PE dycore.

    Thin factory over ``NeuralPhysics``; kept as the spectral-path entry point
    (Rasp, Pritchard & Gentine 2018) so callers need not know the network's
    constructor kwargs.

    Parameters
    ----------
    nlev : int
        Number of vertical levels.
    hidden_dim, n_layers : int
        Width and depth of the column MLP.
    residual_scale : float
        Output scaling for stable init (untrained -> near-zero tendencies).
    key : jax.Array
        PRNG key for weight initialization.
    spatial_embedding, era5_surface_fluxes, n_columns, learned_embedding,
    flow_inputs, n_blocks, top_layers_without_output, input_range
        See :class:`NeuralPhysics`; ``n_columns`` is required iff
        ``spatial_embedding``.
    """
    return NeuralPhysics(
        learned_embedding=learned_embedding,
        kept_outputs=kept_outputs,
        flow_inputs=flow_inputs,
        n_blocks=n_blocks,
        top_layers_without_output=top_layers_without_output,
        input_range=input_range,
        nlev=nlev,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        key=key,
        residual_scale=residual_scale,
        spatial_embedding=spatial_embedding,
        era5_surface_fluxes=era5_surface_fluxes,
        n_columns=n_columns,
    )


def make_column_physics_fn(
    neural_physics: NeuralPhysics,
    grid,
    momentum_physics_fn=None,
):
    """Create a spectral PE ``physics_fn`` from a column MLP (Rasp et al. 2018).

    Returns a function with the interface expected by
    ``SpectralPrimitiveEquationModel.step(physics_fn=...)``::

        physics_fn(state, grid, sigma_coord, forcing=None)
            -> SpectralHydrostaticState  (tendencies)

    The column MLP operates per-column via ``jax.vmap`` (no horizontal
    coupling — the spectral dycore handles resolved transport):

    1. Spectral -> grid (SH synthesis)
    2. Flatten to columns, build surface forcing, forward (neural_column_forward)
    3. Extract dT/dt (+ rescaled dq_v/dt, du/dt, dv/dt) and analyse back to
       spectral (winds via the exact (u, v) -> (vor, div) inverse)

    MOMENTUM (#1464).  The network's wind head is ADDED to the vor/div of
    ``momentum_physics_fn``; without one the network is the only momentum
    physics, and the arm has **no surface turbulent drag**.

    STATED PRECISELY, because the first version of this note overclaimed and
    adversarial review refuted it: this is NOT "no momentum sink of any kind".
    The spectral PE RHS hyperdiffuses vor and div independently of
    ``physics_fn``, and the WB campaign additionally applies a per-step
    high-wavenumber spectral filter, so both arms carry substantial NUMERICAL
    momentum damping.  What the learned arm lacks is the PHYSICAL surface
    stress that the classical arm gets from its inherited
    ``TurbulenceConfig.scheme = "smagorinsky"``.

    That asymmetry is real and worth removing, but it is a HYPOTHESIS for the
    T106 result, not a demonstration: the degradation there ranked as a missing
    drag would predict (``wind_speed_10m`` 3.83x, ``u10`` 3.02x at 240 h,
    monotone in height, ``z500`` the only field that improved), and the
    decisive test is a controlled re-score, not this docstring.

    Pass ``momentum_physics_fn`` — any ``physics_fn(state, grid, sigma_coord)``
    returning a tendency state — to add a physical drag to the network's own
    wind tendency.

    ``lnps`` is deliberately NOT taken from that source.  Surface stress has no
    surface-pressure tendency; the PE already forms ``dlnps/dt`` from
    continuity and merely ADDS any physics contribution, so letting an
    arbitrary momentum source inject a mean ``dlnps/dt`` would break dry-mass
    conservation with mass anchoring off (codex).  T and the tracers likewise
    always come from the network.

    NOT A CLOSED BUDGET, deliberately: taking a turbulence scheme's stress
    while dropping its heat flux is a hybrid, not "the same physics with a
    different parameterisation".  The alternative — importing the scheme's
    ``dT/dt`` too — would put a second thermodynamic parameterisation next to
    the network, which is the confound this exists to remove.

    SPATIAL EMBEDDING / ERA5 SURFACE FLUXES.  When the network was built with
    ``spatial_embedding`` and/or ``era5_surface_fluxes``, the per-column extras
    are assembled here from the grid, the state and the forcing dict: static
    features ``[sin lat, cos lat, land fraction, orography in km]`` (the
    NeuralGCM set; ``forcing["land_frac"]`` required) then the six normalised
    ERA5 surface-flux planes (``SFC_FLUX_FORCING_KEYS``).  Such a network
    rejects ``forcing=None``.  ``momentum_physics_fn`` is called with
    ``forcing=forcing`` so a prescribed ERA5 stress reaches the drag scheme.
    """
    # Deferred imports (spectral dycore + Gaussian grid) to avoid a physics <->
    # dynamics package import cycle at module load; run once at adapter build.
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralHydrostaticState,
        spectral_pe_to_grid,
    )
    from legoesm.grids.gaussian import sh_analysis_3d, vordiv_from_uv_exact_3d
    from legoesm.atmosphere.physics._shared import zero_like_tracers

    nlev = neural_physics.nlev
    use_static = neural_physics.n_static > 0
    use_flux = neural_physics.n_flux > 0
    use_flow = neural_physics.n_flow > 0
    # A momentum source is handed the forcing only if it declares the kwarg:
    # the historical ``(state, grid, sigma)`` callables keep working, the
    # turbulence-only builder (which reads the ERA5 stress) declares it.
    _mom_wants_forcing = False
    if momentum_physics_fn is not None:
        import inspect
        try:
            _mom_wants_forcing = "forcing" in inspect.signature(
                momentum_physics_fn).parameters
        except (TypeError, ValueError):
            _mom_wants_forcing = False

    def physics_fn(state, grid_, sigma_coord, forcing=None):
        # Spectral -> grid-space fields
        fields = spectral_pe_to_grid(state, grid_, sigma_coord)
        T = fields['T']          # (n_lat, n_lon, nlev)
        u = fields['u']
        v = fields['v']
        p_s = fields['p_s']      # (n_lat, n_lon)

        n_lat, n_lon = T.shape[:2]

        T_col = T.reshape(-1, nlev)
        u_col = u.reshape(-1, nlev)
        v_col = v.reshape(-1, nlev)
        # Pull q_v from state.tracers when present (spectral PE tracers); fall
        # back to zeros for the legacy dry pipeline, else the column MLP sees
        # dry inputs even when ERA5 humidity is in the IC.
        if state.tracers is not None and "q_v" in state.tracers:
            _qv_raw = state.tracers["q_v"]
            _qv_data = _qv_raw.data if hasattr(_qv_raw, "data") else _qv_raw
            q_col = _qv_data.reshape(-1, nlev).astype(T_col.dtype)
        else:
            q_col = jnp.zeros_like(T_col)
        p_s_col = p_s.reshape(-1)

        # Surface forcing -> (solar, sst, sic) columns.  forcing dict (all
        # traced; see spectral_amip_rollout): "T_sfc" (NaN over land), "sic",
        # "day_of_year", "seconds_of_day".  None branch (idealized / legacy):
        # constant insolation, NaN SST (-> lowest-air proxy in
        # neural_column_forward), zero sea-ice.
        if forcing is not None:
            solar_col = toa_incoming_sw(
                jnp.broadcast_to(grid_.lat[:, None], (n_lat, n_lon)).reshape(-1),
                jnp.broadcast_to(grid_.lon[None, :], (n_lat, n_lon)).reshape(-1),
                forcing["day_of_year"], forcing["seconds_of_day"])
            sst_col = forcing["T_sfc"]
            sic_col = forcing["sic"]
        else:
            if use_static or use_flux:
                raise ValueError(
                    "a column network built with spatial_embedding and/or "
                    "era5_surface_fluxes needs a forcing dict (land fraction "
                    "/ ERA5 surface-flux planes); forcing=None callers cannot "
                    "use it")
            solar_col = jnp.full_like(p_s_col, constants.S_0)
            # NaN (not zero): finite-only select below -> lowest-air proxy,
            # exactly the pre-refactor unforced branch (t_sfc = T_col[:, -1]).
            sst_col = jnp.full_like(p_s_col, jnp.nan)
            sic_col = jnp.zeros_like(p_s_col)

        # Per-column extras, already normalised, in pack order: static then
        # flux.  None on the legacy path so the feature vector is unchanged.
        extra_col = None
        if use_static or use_flux or use_flow:
            parts = []
            if use_static:
                if "land_frac" not in forcing:
                    raise KeyError(
                        "spatial_embedding=True requires forcing['land_frac'] "
                        "(land-sea fraction in [0, 1] per column)")
                lat_col = jnp.broadcast_to(
                    grid_.lat[:, None], (n_lat, n_lon)).reshape(-1)
                land_col = jnp.clip(jnp.asarray(forcing["land_frac"]),
                                    0.0, 1.0).reshape(-1)
                parts += [
                    jnp.sin(lat_col),
                    jnp.cos(lat_col),
                    land_col,
                    # orography as geopotential height [km]
                    jnp.asarray(fields['phis']).reshape(-1)
                    / constants.g / _M_PER_KM,
                ]
            if use_flux:
                for _k, _norm in zip(SFC_FLUX_FORCING_KEYS,
                                     SFC_FLUX_INPUT_NORMS):
                    if _k not in forcing:
                        raise KeyError(
                            f"era5_surface_fluxes=True requires "
                            f"forcing[{_k!r}]")
                    parts.append(jnp.asarray(forcing[_k]).reshape(-1) / _norm)
            parts = [jnp.stack(parts, axis=-1)] if parts else []
            if use_flow:
                parts.append(flow_features(
                    T, u, v, q_col.reshape(T.shape), p_s, grid_.lat, grid_.lon,
                    grid_.radius))
            extra_col = jnp.concatenate(parts, axis=-1).astype(T_col.dtype)

        # Spectral convention: T_sfc is NaN over land, real Kelvin over ocean;
        # a finite value is always valid (finite-only select, no >0 gate) to
        # match the pre-refactor learned_column behavior exactly.
        y = neural_column_forward(
            neural_physics, T_col, u_col, v_col, q_col, p_s_col,
            solar_col, sst_col, sic_col,
            treat_nonpositive_sst_as_missing=False,
            extra_col=extra_col,
        )  # (ncol, n_output)

        # dT/dt (first nlev outputs) -> spectral temperature tendency
        dT_dt = y[:, :nlev].reshape(n_lat, n_lon, nlev)
        dT_hat = sh_analysis_3d(grid_, dT_dt.astype(jnp.float64))

        # Column physics: T tendency (spectral) + q_v tendency (grid-space
        # tracer path); vor/div below; zero lnps.  Mirror remaining tracers as
        # zeros so orchestrator + dycore RHS see a consistent tendency pytree.
        zero_3d = jnp.zeros_like(state.vor_hat.data)
        zero_2d = jnp.zeros_like(state.lnps_hat.data)

        # Drag vor/div: from the supplied physics when given, else zero
        # (#1464 -- see the factory docstring for why zero is not neutral).
        # Python-level branch on a build-time argument, so only one side is
        # ever traced (the CLAUDE.md feature-gating exception).
        if momentum_physics_fn is None:
            vor_t, div_t = zero_3d, zero_3d
        else:
            _mom = (momentum_physics_fn(state, grid_, sigma_coord,
                                        forcing=forcing)
                    if _mom_wants_forcing else
                    momentum_physics_fn(state, grid_, sigma_coord))
            vor_t = _mom.vor_hat.data
            div_t = _mom.div_hat.data
        # Network wind head (outputs 4*nlev:6*nlev), ADDED to the drag.
        du_dt = (y[:, 4 * nlev:5 * nlev] * _WIND_HEAD_TENDENCY_FACTOR
                 ).reshape(n_lat, n_lon, nlev)
        dv_dt = (y[:, 5 * nlev:6 * nlev] * _WIND_HEAD_TENDENCY_FACTOR
                 ).reshape(n_lat, n_lon, nlev)
        dvor_nn, ddiv_nn = vordiv_from_uv_exact_3d(
            grid_, du_dt.astype(jnp.float64), dv_dt.astype(jnp.float64))
        vor_t = vor_t + dvor_nn.astype(vor_t.dtype)
        div_t = div_t + ddiv_nn.astype(div_t.dtype)
        # lnps stays ZERO regardless of the source — see the factory docstring
        # (a momentum source has no surface-pressure tendency, and injecting a
        # mean dlnps/dt here would break dry-mass conservation).
        lnps_t = zero_2d

        tracers_out = zero_like_tracers(state.tracers)
        if tracers_out is not None and "q_v" in tracers_out:
            # dq_v/dt from the moisture head (outputs nlev:2*nlev), rescaled to
            # moisture magnitudes (_Q_HEAD_TENDENCY_FACTOR).
            dq_v_dt = (
                y[:, nlev:2 * nlev] * _Q_HEAD_TENDENCY_FACTOR
            ).reshape(n_lat, n_lon, nlev)
            template = state.tracers["q_v"]
            if hasattr(template, "data") and hasattr(template, "replace"):
                tracers_out["q_v"] = template.replace(
                    data=dq_v_dt.astype(template.data.dtype),
                )
            else:
                tracers_out["q_v"] = dq_v_dt.astype(template.dtype)

        return SpectralHydrostaticState(
            vor_hat=state.vor_hat.replace(data=vor_t),
            div_hat=state.div_hat.replace(data=div_t),
            T_hat=state.T_hat.replace(data=dT_hat),
            lnps_hat=state.lnps_hat.replace(data=lnps_t),
            # phis is orography: a physics tendency on it is always zero.
            phis_hat=state.phis_hat.replace(data=zero_2d),
            tracers=tracers_out,
        )

    return physics_fn

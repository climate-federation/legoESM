"""Water stress of plants from the water they must lift: roots, stem and leaves as resistances in a row.

CLM5's plant hydraulic stress (Kennedy et al. 2019, doi:10.1029/2018MS001500; ``calcstress``, ``spacF``,
``getvegwp``, ``plc`` of PhotosynthesisMod.F90).  The leaves ask for the water they would lose without
stress.  Water flows from the soil layers into the root, up the stem and into sunlit and shaded leaves,
each step driven by the difference of water potential; a tissue conducts less the drier it is, and so do
the stomata.  In the steady state the flows are equal.  The stress factor is the stomatal conductance
that goes with that flow over the unstressed one; it multiplies the leaf capacity.

Potentials are heads of water [m], negative when dry, relative to free water at the same place; heights
and depths enter as gravity.  Flows are kg m-2 s-1 per ground area, positive from soil to leaf.

KNOWN DIFFERENCES from CLM5: the conductance of a tissue follows its curve to the end and the stress ends
smoothly at ``least_stress`` (CLM5 cuts conductances below 0.5 % and stresses below 1 % to 0, jumps that
``clm5_cutoffs`` brings back); the demand starts smoothly over ``demand_width`` (at most 4/27 of it is
missing); fine roots weigh ``fine_root_per_leaf`` times the leaves, CLM5 predicts their carbon; the
uppermost ``rootless_depth_m`` of the soil gives no water, CLM5's uppermost layer.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.core.smooth import positive_part_c1
from legoesm.land.soil_grid import above_bedrock

__physics_contract__ = {
    "summary": "plant water potentials and stress factor from the demand of the leaves (CLM5)",
    "inputs": {"demand": "kg m-2 s-1", "psi_soil": "m", "conductivity": "m s-1"},
    "outputs": {"stress": "1 (0 closed, 1 unstressed)", "uptake": "kg m-2 s-1 per layer"},
    "sign": "flow positive from soil to leaf; uptake positive = the layer loses water",
    "conserves": ["water: the layers' uptake sums to the transpiration"],
    "differentiable": True,
    "reference": "Kennedy et al. 2019; CLM5 PhotosynthesisMod.F90",
    "idealized_test": "tests/land/unit/test_plant_hydraulics.py",
}

__param_spec__ = {
    "PlantHydraulicsConfig": {
        "scheme_key": "land.plant_hydraulics",
        "excluded": {
            "max_conductance_per_s": "CLM5 plant trait, one value for all types (clm5_params kmax)",
            "vulnerability_shape": "CLM5 plant trait, one value for all types (clm5_params ck)",
            "lateral_root_length_m": "CLM5 constant (croot_lateral_length)",
            "fine_root_radius_m": "CLM5 constant (pftconMod root_radius)",
            "fine_root_density_g_m3": "CLM5 constant (pftconMod root_density)",
            "rootless_depth_m": "geometry: CLM5's uppermost layer, which gives no water",
            "least_stress": "numerics: keeps the stomata of a dead dry plant differentiable",
            "demand_width": "numerics: smooth start of the demand at zero transpiration",
        },
        "params": {},
    },
}


class PlantHydraulicsConfig(NamedTuple):
    """Constants of the flow of water through a plant (CLM5's)."""

    max_conductance_per_s: float = 2.0e-8    # [1/s] mm/s per mm of head, leaf (per leaf area) and stem
    vulnerability_shape: float = 3.95        # [-] exponent of the loss of conductance
    lateral_root_length_m: float = 0.25
    fine_root_radius_m: float = 2.9e-4
    fine_root_density_g_m3: float = 3.1e5    # [g biomass m-3]
    rootless_depth_m: float = 0.02
    least_stress: float = 0.01               # [-] left in a dead dry plant
    demand_width: float = 1.0e-7             # [kg m-2 s-1] (0.25 W m-2); 0 = CLM5's switch at zero transpiration
    clm5_cutoffs: bool = False               # jumps to 0: no derivative there; ``least_stress`` is not read


# --- Plant types, in the order of ``CLM5_PFT_NAMES`` (clm5_params.c171117; wheat for C3, corn for C4 crops) ---
PSI50_M = (150.0, 530.0, 400.0, 380.0, 250.0, 270.0, 340.0, 270.0, 200.0, 400.0, 390.0, 390.0,
           340.0, 340.0, 340.0, 340.0, 340.0)            # suction that halves a tissue's conductance
ROOT_CONDUCTANCE = (0.0, 1.0e-11, 1.995e-10, 3.162e-10, 6.31e-9, 3.981e-9, 7.943e-9, 3.981e-9, 1.995e-8,
                    1.995e-10, 2.512e-10, 2.512e-10, 7.943e-10, 7.943e-10, 7.943e-10, 7.943e-10,
                    7.943e-10)                           # krmax [m/s] (over a length it is a conductance; the file says 1/s)
ROOT_PROFILE_BETA = (0.976, 0.976, 0.943, 0.943, 0.993, 0.966, 0.993, 0.966, 0.943, 0.964, 0.964, 0.914,
                     0.914, 0.943, 0.943, 0.943, 0.943)  # Jackson et al. 1996, per cm
FINE_ROOT_PER_LEAF = (0.0,) + (1.5,) * 14 + (2.0, 2.0)   # [gC/gC], also root over plant area
LEAF_AREA_PER_CARBON = (0.01, 0.01, 0.01, 0.02018, 0.019, 0.019, 0.0308, 0.0308, 0.0308, 0.01798, 0.03072,
                        0.03072, 0.04024, 0.04024, 0.03846, 0.035, 0.05)            # slatop [m2/gC]
LEAF_LIFE_YEARS = (0.0, 3.3092, 3.3092, 0.5067, 1.4025, 1.4025, 0.4833, 0.4833, 0.4833, 1.3233, 0.39,
                   0.39, 0.3208, 0.3208, 0.14, 1.0, 1.0)                            # leaf_long

LOWEST_POTENTIAL_M = -1.0e5      # CLM5 smpmin: traces of water in frozen or bone-dry soil
_M_TO_MM = 1000.0
_BIOMASS_PER_CARBON = 2.0        # [g/gC]
_MIN_ROOT_CARBON = 1.0           # [gC m-3 soil] CLM5's least root density
_MIN_CONDUCTANCE = 1.0e-16       # [1/s] CLM5's floor of the soil and root conductance
_CUT_CONDUCTANCE, _CUT_STRESS = 0.005, 0.01   # CLM5's cut-offs (plc, bsun)
_MAX_DRYNESS = 6.0               # suction over psi50 beyond which nothing flows (2**-1185)
_MIN_STEM_AREA = 1.0e-3
_N_HALVINGS = 20                 # 1e-6, squared by the Newton step after it


class PlantWater(NamedTuple):
    """Steady flow through a plant: potentials [m], conductance left in the leaves, total flow."""

    psi_sun: jax.Array
    psi_shade: jax.Array
    psi_stem: jax.Array
    psi_root: jax.Array
    open_sun: jax.Array      # transpiration over the demand
    open_shade: jax.Array
    flow: jax.Array          # [kg m-2 s-1]


def vulnerability(psi, psi50_m, shape):
    """Share of a tissue's conductance left at the potential ``psi`` [m]: 2**-(suction / psi50)**shape."""
    dryness = jnp.clip(-psi / psi50_m, 0.0, _MAX_DRYNESS)
    return 2.0 ** (-(dryness ** shape))


def root_profile(beta, z_interface):
    """Share of the roots per layer, ``(n, layers)``: ``beta**depth_cm`` (Jackson et al. 1996) over the column."""
    left = jnp.asarray(beta)[..., None] ** (100.0 * jnp.asarray(z_interface))
    share = left[..., :-1] - left[..., 1:]
    return share / jnp.sum(share, axis=-1, keepdims=True)


def soil_to_root_conductance(kind, leaf_area, stem_area, psi_soil, conductivity, z_interface, cfg, bedrock=None):
    """Conductance from every soil layer into the root [1/s] (kg m-2 s-1 per mm of head), ``(n, layers)``.

    ``kind``: plant type ``(n,)`` in the order of ``CLM5_PFT_NAMES``; areas [m2/m2]; ``conductivity``: of
    the soil with its ice [m/s], ``psi_soil`` [m], both ``(n, layers)``.  Never 0 in the deepest layer of soil.
    ``bedrock`` ``(n, layers)``: True for rock below soil, where it is 0; the roots go to the soil above."""
    of = lambda table: jnp.asarray(table, psi_soil.dtype)[kind]  # noqa: E731
    dz, z_node = z_interface[1:] - z_interface[:-1], 0.5 * (z_interface[1:] + z_interface[:-1])
    root_frac = above_bedrock(root_profile(of(ROOT_PROFILE_BETA), z_interface), bedrock)
    per_leaf = of(FINE_ROOT_PER_LEAF)
    root_carbon = per_leaf * leaf_area / of(LEAF_AREA_PER_CARBON)                    # [gC m-2]
    biomass = jnp.maximum(_BIOMASS_PER_CARBON * root_carbon[:, None] * root_frac / dz,
                          _BIOMASS_PER_CARBON * _MIN_ROOT_CARBON)
    length_density = biomass / (cfg.fine_root_density_g_m3 * jnp.pi * cfg.fine_root_radius_m ** 2)
    half_distance = jnp.sqrt(1.0 / (jnp.pi * length_density))                        # [m]
    soil = conductivity / half_distance
    left = vulnerability(psi_soil, of(PSI50_M)[:, None], cfg.vulnerability_shape)
    if cfg.clm5_cutoffs:
        left = jnp.where(left < _CUT_CONDUCTANCE, 0.0, left)
    root = (left * root_frac
            * ((leaf_area + stem_area) * per_leaf * of(ROOT_CONDUCTANCE))[:, None]) / (
                cfg.lateral_root_length_m + z_node)
    soil, root = jnp.maximum(soil, _MIN_CONDUCTANCE), jnp.maximum(root, _MIN_CONDUCTANCE)
    rootless = (z_node < cfg.rootless_depth_m) & (z_node < z_node[-1])
    if bedrock is not None:
        rootless = rootless | bedrock
    return jnp.where(rootless, 0.0, soil * root / (soil + root))


def _root_of_increasing(f, args, hi):
    """x in [0, hi] with f(x, args) = 0 for f increasing in x; halving, then one Newton step that carries the
    FIRST derivative to ``args`` (implicit function theorem); second derivatives through it are wrong."""
    held = jax.lax.stop_gradient(args)
    hi = jax.lax.stop_gradient(hi)

    def halve(_, ends):
        a, b = ends
        mid = 0.5 * (a + b)
        high = f(mid, held) > 0.0
        return jnp.where(high, a, mid), jnp.where(high, mid, b)
    a, b = jax.lax.fori_loop(0, _N_HALVINGS, halve, (jnp.zeros_like(hi), hi))
    x = jax.lax.stop_gradient(0.5 * (a + b))
    slope = jax.jvp(lambda v: f(v, held), (x,), (jnp.ones_like(x),))[1]
    return x - f(x, args) / jax.lax.stop_gradient(slope)


def plant_water(demand_sun, demand_shade, leaf_sun, leaf_shade, stem_area, height, conductance, psi_soil,
                z_node, kind, cfg) -> PlantWater:
    """Steady flow of water from the soil to the leaves that ask for ``demand`` [kg m-2 s-1] (all ``(n,)``).

    ``leaf_*``, ``stem_area``: areas [m2/m2]; ``height`` [m]; ``conductance`` [1/s] and ``psi_soil`` [m] per
    layer, ``z_node`` [m] positive down.  Nested scalar equations: the flow, and for a given flow the
    opening of sunlit and shaded leaves; each has one solution (more flow leaves less for the leaves)."""
    per_m = _M_TO_MM * cfg.max_conductance_per_s
    psi50_m = jnp.asarray(PSI50_M, psi_soil.dtype)[kind]
    demand = demand_sun + demand_shade
    total = jnp.sum(conductance, axis=-1)
    at_rest = jnp.sum(conductance * (psi_soil - z_node), axis=-1) / total
    def per_leaf(d, area):  # noqa: E306  demand over the largest conductance of the leaf [m]
        return jnp.where(area > 0.0, d / (per_m * jnp.where(area > 0.0, area, 1.0)), 0.0)
    pull_sun, pull_shade = per_leaf(demand_sun, leaf_sun), per_leaf(demand_shade, leaf_shade)
    args = (demand_sun, demand_shade, pull_sun, pull_shade, total, at_rest, height,
            jnp.maximum(stem_area, _MIN_STEM_AREA), psi50_m)

    def left(psi, p50):
        return vulnerability(psi, p50, cfg.vulnerability_shape)

    def stem_and_root(flow, a):
        _, _, _, _, tot, rest, h, stem, p50 = a
        psi_root = rest - flow / (_M_TO_MM * tot)
        rise = flow * h / (per_m * stem * jnp.maximum(left(psi_root, p50), 1e-12))
        return psi_root - h - rise, psi_root

    def opening(psi_stem, pull, p50):
        def gap(y, a):
            stem_, pull_, p50_ = a
            return y - left(stem_ - y * pull_ / jnp.maximum(left(stem_, p50_), 1e-12), p50_)
        return _root_of_increasing(gap, (psi_stem, pull, p50), jnp.ones_like(psi_stem))

    def openings(flow, a):
        psi_stem, psi_root = stem_and_root(flow, a)
        return opening(psi_stem, a[2], a[8]), opening(psi_stem, a[3], a[8]), psi_stem, psi_root

    def surplus(flow, a):
        sun, shade, *_ = openings(flow, a)
        return flow - (a[0] * sun + a[1] * shade)

    flow = _root_of_increasing(surplus, args, demand)
    sun, shade, psi_stem, psi_root = openings(flow, args)
    drop = lambda y, pull: y * pull / jnp.maximum(left(psi_stem, psi50_m), 1e-12)  # noqa: E731
    return PlantWater(psi_stem - drop(sun, pull_sun), psi_stem - drop(shade, pull_shade), psi_stem, psi_root,
                      sun, shade, flow)


def stress_from_opening(opening, stomata_over_boundary):
    """Stomatal conductance over the unstressed one when the transpiration is ``opening`` times the demand.
    ``stomata_over_boundary``: unstressed stomatal over leaf boundary-layer conductance (in series)."""
    return opening / (1.0 + (1.0 - opening) * stomata_over_boundary)


def leaf_stress(demand_sun, demand_shade, ratio_sun, ratio_shade, leaf_sun, leaf_shade, stem_area, height,
                conductance, psi_soil, z_node, kind, cfg):
    """Factor on carboxylation and respiration of sunlit and shaded leaves that ask for ``demand`` (see
    ``plant_water``; dew, below 0, asks for nothing); ``ratio``: unstressed stomatal over leaf
    boundary-layer conductance."""
    sharp = 1.0 / cfg.demand_width if cfg.demand_width else jnp.inf
    asked = [positive_part_c1(d, sharp) for d in (demand_sun, demand_shade)]
    water = plant_water(*asked, leaf_sun, leaf_shade, stem_area, height, conductance,
                        psi_soil, z_node, kind, cfg)
    opened = (water.open_sun, water.open_shade)
    stress = [stress_from_opening(o, r) for o, r in zip(opened, (ratio_sun, ratio_shade))]
    if cfg.clm5_cutoffs:   # on the solved balance: with a jump inside it has no solution near the jump
        psi50_m = jnp.asarray(PSI50_M, psi_soil.dtype)[kind]
        reach = jnp.minimum(*(vulnerability(psi, psi50_m, cfg.vulnerability_shape)
                              for psi in (water.psi_root, water.psi_stem)))
        return tuple(jnp.where((jnp.minimum(reach, o) < _CUT_CONDUCTANCE) | (s < _CUT_STRESS), 0.0, s)
                     for o, s in zip(opened, stress))
    return tuple(cfg.least_stress + (1.0 - cfg.least_stress) * s for s in stress)


def layer_uptake(transpiration, area, conductance, psi_soil, z_node):
    """Water every layer gives to the root [kg m-2 s-1]; sums to ``transpiration`` ``(n,)`` of plants that cover
    ``area`` ``(n,)`` of the ground.  A layer drier than the root gets water from it (CLM5).
    ``conductance`` from ``soil_to_root_conductance``: layers with roots keep CLM5's floor, so the column can
    always give what is asked."""
    head = psi_soil - z_node
    total = jnp.sum(conductance, axis=-1, keepdims=True)
    mean = jnp.sum(conductance * head, axis=-1, keepdims=True) / total
    return conductance * (_M_TO_MM * area[:, None] * (head - mean) + transpiration[:, None] / total)

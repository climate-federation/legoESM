"""Burned-area fire: what a burning month takes from the carbon pools.

The equations are those of DALEC993 (Fang et al. 2026, doi:10.1038/s41467-026-73395-4; file
``DALEC993.py`` of DifferLand-Global at commit 02f4668).  Where a share ``A`` of the land burns in
a month, a pool ``C`` loses

    A * C * burnt                    to the atmosphere,
    A * C * (1 - burnt) * killed     to dead matter: labile, leaf and root carbon to litter,
                                     wood and litter to the active soil pool.

``burnt`` is the combustion completeness and ``killed`` the share of the remainder that dies
(DALEC993: one minus its resilience).  The land model steps by the hour, so a step that covers the
share ``f`` of the month takes ``1 - (1 - L)**f`` of the pool, with ``L = A (burnt + (1 - burnt)
killed)``: the steps of a month compound to exactly ``L``.  All losses are taken from the same
state, then the transfers are added, so the column loses exactly what the atmosphere receives.

Known differences from DALEC993, which steps by the month:

* carbon that fire moves to litter or soil can burn there later in the same month;
* of the three soil pools only the active one burns (DALEC993 has a single soil pool);
* the default values are CLM5's per plant type, not DALEC993's fitted ones.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.land.carbon.config import CarbonState, FireParams
from legoesm.land.observation_operators import DAYS_IN_MONTH, SECONDS_PER_DAY
from legoesm.land.surface_params import CLM5_PFT_NAMES, is_woody

_MONTH_OF_DAY = np.repeat(np.arange(12), DAYS_IN_MONTH)     # no leap years
_SERIES_BELOW = 1e-6            # monthly loss share below which its series replaces the quotient

# --- Combustion completeness and mortality (CLM5 Technical Note, Table 2.24.1) ---------------
# Columns: CC_leaf, CC_stem, CC_ts, M_leaf, M_deadstem, M_root, M_ts; "ts" is transfer and storage
# carbon, here the labile pool.  CC_root is 0 for every type.  One row per CLM5 plant type, in the
# order of CLM5_PFT_NAMES; bare ground carries no plants.
_NEEDLELEAF = (.80, .30, .50, .80, .15, .15, .50)
_EVERGREEN_BROADLEAF = (.80, .27, .45, .80, .13, .13, .45)
_DECIDUOUS_BROADLEAF = (.80, .27, .45, .80, .10, .10, .35)
_SHRUB = (.80, .35, .55, .80, .17, .17, .55)
_GRASS_AND_CROP = (.80, .80, .80, .80, .20, .20, .80)
_CLM5_FIRE = (
    (0.,) * 7,
    _NEEDLELEAF, _NEEDLELEAF, _NEEDLELEAF,
    _EVERGREEN_BROADLEAF, _EVERGREEN_BROADLEAF,
    _DECIDUOUS_BROADLEAF, _DECIDUOUS_BROADLEAF, _EVERGREEN_BROADLEAF,       # the boreal type has the evergreen values
    _SHRUB, _SHRUB, _SHRUB,
    _GRASS_AND_CROP, _GRASS_AND_CROP, _GRASS_AND_CROP, _GRASS_AND_CROP, _GRASS_AND_CROP,
)
_CLM5_LITTER_BURNT = .5         # same section: half of the litter burns; what does not burn stays litter
assert len(_CLM5_FIRE) == len(CLM5_PFT_NAMES)


class Burning(NamedTuple):
    """The fire forcing of one step."""
    area: jax.Array             # share of the land that burns in the month, 0 <= area < 1 [-]
    month_share: jax.Array      # share of the month this step covers [-]


def burning_at(monthly_area, doy, dt):
    """:class:`Burning` of a step of ``dt`` seconds on day ``doy`` (0 = January 1, 0h) from (12, ncol) areas."""
    month = jnp.asarray(_MONTH_OF_DAY)[jnp.floor(jnp.asarray(doy)).astype(int) % len(_MONTH_OF_DAY)]
    return Burning(monthly_area[month], dt / (SECONDS_PER_DAY * jnp.asarray(DAYS_IN_MONTH)[month]))


def clm5_fire_params(pft_frac) -> FireParams:
    """CLM5's values at each column: the mean over its plants, weighted by their cover ``(ncol, 17)``.

    Wood belongs to the trees and shrubs, so only they count in its two values.
    """
    plants = np.asarray(pft_frac, float)[:, 1:]
    if plants.shape[1] != len(_CLM5_FIRE) - 1 or not np.all(plants >= 0):
        raise ValueError(f"expected the cover of the {len(_CLM5_FIRE)} CLM5 plant types, finite and not negative")
    values = np.array(_CLM5_FIRE[1:])

    def mean_over(kind):
        cover = (plants * kind).sum(1, keepdims=True)
        # A column without such plants has nothing of theirs to burn; the equal weights only keep it finite.
        return np.where(cover > 0, plants / np.where(cover > 0, cover, 1.), 1. / kind.sum()) * kind @ values

    leaf, _, stored, dead_leaf, _, dead_root, dead_stored = mean_over(np.ones(len(values))).T
    _, stem, _, _, dead_stem, _, _ = mean_over(np.array([is_woody(name) for name in CLM5_PFT_NAMES[1:]], float)).T
    zero = np.zeros_like(leaf)
    return jax.tree.map(jnp.asarray, FireParams(
        burnt_lab=stored, burnt_fol=leaf, burnt_root=zero, burnt_wood=stem,
        burnt_lit=zero + _CLM5_LITTER_BURNT, burnt_som_active=zero,
        killed_lab=dead_stored, killed_fol=dead_leaf, killed_root=dead_root, killed_wood=dead_stem, killed_lit=zero))


def burn(state: CarbonState, burning: Burning, fire: FireParams):
    """One step of fire: ``(state, burnt, wood_loss, som_active_gain)``, all fluxes in gC/m2 over the step.

    ``burnt`` goes to the atmosphere; ``wood_loss`` (burnt and killed) and ``som_active_gain`` (net)
    are the fire terms of the slow pools' own budgets.
    """
    def losses(pool, burnt, killed):
        to_air, to_dead = burnt, (1. - burnt) * killed
        monthly = burning.area * (to_air + to_dead)
        some = monthly > _SERIES_BELOW
        # Loss of the step divided by the monthly loss share; it tends to month_share where nothing burns.
        per_share = jnp.where(
            some,
            -jnp.expm1(burning.month_share * jnp.log1p(-jnp.where(some, monthly, .5))) / jnp.where(some, monthly, .5),
            burning.month_share * (1. + .5 * (1. - burning.month_share) * monthly))
        taken = pool * burning.area * per_share
        return taken * to_air, taken * to_dead

    air_lab, dead_lab = losses(state.C_lab, fire.burnt_lab, fire.killed_lab)
    air_fol, dead_fol = losses(state.C_fol, fire.burnt_fol, fire.killed_fol)
    air_root, dead_root = losses(state.C_root, fire.burnt_root, fire.killed_root)
    air_wood, dead_wood = losses(state.C_wood, fire.burnt_wood, fire.killed_wood)
    air_lit, dead_lit = losses(state.C_lit, fire.burnt_lit, fire.killed_lit)
    air_som, _ = losses(state.C_som_active, fire.burnt_som_active, 0.)
    new = state._replace(
        C_lab=state.C_lab - air_lab - dead_lab,
        C_fol=state.C_fol - air_fol - dead_fol,
        C_root=state.C_root - air_root - dead_root,
        C_wood=state.C_wood - air_wood - dead_wood,
        C_lit=state.C_lit - air_lit - dead_lit + dead_lab + dead_fol + dead_root,
        C_som_active=state.C_som_active - air_som + dead_wood + dead_lit)
    return (new, air_lab + air_fol + air_root + air_wood + air_lit + air_som,
            air_wood + dead_wood, dead_wood + dead_lit - air_som)

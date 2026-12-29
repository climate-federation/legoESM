"""Wood and soil carbon in yearly steps, driven by what the hourly land model did in single years.

Wood and soil carbon turn over in decades to centuries and hardly act back on the plants: wood through
the 2-5 % of photosynthesis that it respires, soil not at all (no nitrogen cycle).  Their turnover can
therefore be fitted to observed stocks without running the hourly model again.  The pools follow the
rules of :func:`legoesm.land.carbon.carbon_cycle.step_carbon_differland` and
:func:`legoesm.land.carbon.fire.burn`; the driver's ``annual`` output of a year gives their gains and
their loss rates, and the fit multiplies the rates of turnover.

SIGN CONVENTION: gains are positive into a pool, losses and harvest positive out of it.  Every step closes:
end = start + gain - loss - harvest, and what wood and the soil pools hand on is a share of their loss.

KNOWN DIFFERENCES from the hourly model: what wood pays for respiration beyond its growth is a loss in
proportion to the wood, up to its growth it does not depend on it; the growth of a year does not follow
the respiration of the changed wood (twice the turnover for 30 years: 4 % less wood in a forest than
the hourly equations give, for 150 years 7 %, with 6 % less active and slow soil carbon; half of that at
half the tree cover); gains are spread evenly over the year.  Where people want more wood than there is, the
last of it goes evenly through the year (in hours: within days), and the soil still gets the litter of the
harvest of the hourly run.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.land.carbon.config import CarbonConfig, CarbonState
from legoesm.land.land_use_change import LandProducts, clear_plants
from legoesm.land.surface_params import CLM5_PFT_NAMES

__physics_contract__ = {
    "summary": "Yearly steps of wood and of active, slow and passive soil carbon with constant gains and first-order losses.",
    "inputs": {"flows": "SlowFlows: gains [gC/m2/yr], loss rates [1/yr] and shares [1] of one year",
               "pools": "SlowPools [gC/m2]", "wood_factor, soil_factor": "factors on the turnover rates [1]",
               "litter_factor": "factor on the share of litter that becomes soil carbon [1]"},
    "outputs": {"end, mean": "SlowPools after the year and as its mean [gC/m2]"},
    "sign_convention": "gain positive into the pool, loss positive out of it",
    "conserves": "carbon: end - start = gain - loss - harvest for every pool",
    "differentiable": True,
    "reference": "exact solution of dC/dt = I - k C over a year; semi-analytic spin-up of Xia et al. (2012), doi:10.5194/gmd-5-1259-2012",
    "idealized_test": "tests/land/unit/test_slow_pools.py",
}

DAYS_PER_YEAR = 365
# Loss rate [1/yr] below which a pool counts as inert; it keeps the equilibrium of a frozen soil finite.
_SLOWEST_RATE = 1e-6
# The output of the driver's ``annual`` tape that this model needs: fluxes [gC/m2/day] and mean pools [gC/m2].
TAPE = ("a_wood", "wood_litter", "wood_deficit_draw", "wood_fire", "lit_to_som", "som_active_fire",
        "som_active_loss", "som_slow_loss", "som_passive_loss", "C_wood", "C_som_active", "C_som_slow", "C_som_passive")


class SlowFlows(NamedTuple):
    """What drives the slow pools in one year, any shape: gains [gC/m2/yr], loss rates [1/yr], shares [1]."""
    wood_gain: jax.Array            # growth of wood, less the respiration it pays
    wood_turnover: jax.Array        # litter of wood; the fit multiplies it
    wood_other: jax.Array           # fire, and what wood pays beyond its growth
    other_to_soil: jax.Array        # share of ``wood_other`` that the active soil gets
    litter_to_soil: jax.Array       # leaf and root litter that becomes active soil
    active: jax.Array
    slow: jax.Array                 # the fit multiplies this and the next
    passive: jax.Array


class SlowPools(NamedTuple):
    wood: jax.Array
    active: jax.Array
    slow: jax.Array
    passive: jax.Array


def _ratio(part, whole):
    return jnp.where(whole > 0, part / jnp.where(whole > 0, whole, 1.0), 0.0)


def slow_flows(tape) -> SlowFlows:
    """:class:`SlowFlows` from yearly means ``{name: values}`` of the names in ``TAPE``."""
    t = {k: jnp.asarray(tape[k], dtype=float) for k in TAPE}
    growth = t["a_wood"] - t["wood_deficit_draw"]
    other = t["wood_fire"] + jnp.maximum(-growth, 0.0)
    rate = lambda loss, pool: DAYS_PER_YEAR * _ratio(loss, t[pool])
    return SlowFlows(
        wood_gain=DAYS_PER_YEAR * jnp.maximum(growth, 0.0),
        wood_turnover=rate(t["wood_litter"], "C_wood"),
        wood_other=rate(other, "C_wood"),
        other_to_soil=_ratio(t["som_active_fire"], other),
        litter_to_soil=DAYS_PER_YEAR * t["lit_to_som"],
        active=rate(t["som_active_loss"], "C_som_active"),
        slow=rate(t["som_slow_loss"], "C_som_slow"),
        passive=rate(t["som_passive_loss"], "C_som_passive"))


def _wood_to_soil(flows, wood_factor, config):
    """Loss rate of wood, and the share of the loss that the active soil gets."""
    turnover = flows.wood_turnover * wood_factor
    total = turnover + flows.wood_other
    return total, _ratio(config.cwd_humification_eff * turnover + flows.other_to_soil * flows.wood_other, total)


def slow_equilibrium(flows: SlowFlows, wood_factor, soil_factor, config: CarbonConfig, harvest=0.0) -> SlowPools:
    """Pools that the flows of one year and its ``harvest`` of wood [gC/m2/yr], repeated for ever, leave unchanged."""
    at_rest = lambda gain, rate: gain / jnp.maximum(rate, _SLOWEST_RATE)
    rate, to_soil = _wood_to_soil(flows, wood_factor, config)
    wood = jnp.maximum(flows.wood_gain - harvest, 0.0)
    active = flows.litter_to_soil + to_soil * wood
    slow = config.f_active_to_slow * active
    return SlowPools(at_rest(wood, rate), at_rest(active, flows.active),
                     at_rest(slow, flows.slow * soil_factor),
                     at_rest(config.f_slow_to_passive * slow, flows.passive * soil_factor))


def _after(pool, gain, rate, harvest=0.0):
    """Pool a year later, its loss, and the rate used.  ``harvest`` is taken evenly through the year, no more than leaves nothing."""
    rate = jnp.maximum(rate, _SLOWEST_RATE)
    stays = -jnp.expm1(-rate) / rate                       # of what comes or is taken evenly, the part that counts at the end
    end = pool * jnp.exp(-rate) + gain * stays
    harvest = jnp.minimum(harvest, end / stays)
    end = end - harvest * stays
    return end, pool + gain - harvest - end, rate


def slow_year(pools: SlowPools, flows: SlowFlows, wood_factor, soil_factor, config: CarbonConfig, harvest=0.0):
    """:class:`SlowPools` one year later, and their means over that year (loss / rate).

    ``harvest``: wood with its coarse roots that people take [gC/m2/yr]; ``flows`` hold its litter.
    """
    rate, to_soil = _wood_to_soil(flows, wood_factor, config)
    wood = _after(pools.wood, flows.wood_gain, rate, harvest)
    active = _after(pools.active, flows.litter_to_soil + to_soil * wood[1], flows.active)
    slow = _after(pools.slow, config.f_active_to_slow * active[1], flows.slow * soil_factor)
    passive = _after(pools.passive, config.f_slow_to_passive * slow[1], flows.passive * soil_factor)
    each = (wood, active, slow, passive)
    return SlowPools(*(end for end, _, _ in each)), SlowPools(*(lost / rate for _, lost, rate in each))


def cleared_wood_to_soil(config: CarbonConfig) -> float:
    """Share of cleared wood that becomes active soil: its coarse roots are litter, and of litter this part is not respired."""
    nothing = jnp.zeros(1)
    wood = CarbonState(*(nothing,) * len(CarbonState._fields))._replace(C_wood=jnp.ones(1))
    conifers = jnp.eye(len(CLM5_PFT_NAMES))[1:2]
    litter = clear_plants(wood, LandProducts(*(nothing,) * len(LandProducts._fields)), conifers, 0.0 * conifers)[0].C_lit[0]
    return litter * config.decomp_rate / (config.decomp_rate + config.tor_litter)


def slow_history(flows: SlowFlows, position, wood_left, harvest, wood_factor, soil_factor, litter_factor, config: CarbonConfig) -> SlowPools:
    """Mean pools of every year, ``(year, place)``, from the equilibrium of the first known year on.

    flows : :class:`SlowFlows`, ``(known year, place)``, in the order of the calendar.
    position : ``(year,)``, where each year lies between the known ones: 2.25 is a quarter of the way from the third to the fourth.
    wood_left : ``(year, place)``, share of the wood that the land-use change of the New Year leaves standing.
        ``flows`` hold the litter of what the hourly run cleared.  Its wood is that of this model with factors
        of 1, which runs along; the soil gets the roots of what is cleared beyond that.  Where less is
        cleared, their share is taken from the litter of this and, if that is not enough, the following years;
        what is still to be taken counts as missing from the active soil.
    harvest : ``(1 + year, place)``, wood with its coarse roots that people take [gC/m2/yr] (``land_use_change.yearly_harvest``),
        first that of the equilibrium.  ``flows`` hold the litter it leaves.
    wood_factor, soil_factor : ``(place,)`` or ``(year, place)``, on the turnover of wood and of slow and passive soil.
    litter_factor : the same for the share of leaf and root litter that becomes active soil; the rest is respired.
    """
    n = len(position)
    before = jnp.clip(jnp.floor(position).astype(int), 0, max(flows.active.shape[0] - 2, 0))
    after = jnp.minimum(before + 1, flows.active.shape[0] - 1)
    factors = [jnp.broadcast_to(f, (n,) + flows.active.shape[1:]) for f in (wood_factor, soil_factor, litter_factor)]

    root_share = cleared_wood_to_soil(config)

    def year(carry, x):
        (pools, hourly_wood, owed), (i, j, share, left, taken, wood, soil, litter) = carry, x
        now = jax.tree.map(lambda f: f[i] + share * (f[j] - f[i]), flows)
        due = owed + litter * (now.litter_to_soil + root_share * (1.0 - left) * (pools.wood - hourly_wood))
        now, owed = now._replace(litter_to_soil=jnp.maximum(due, 0.0)), jnp.minimum(due, 0.0)
        end, mean = slow_year(pools._replace(wood=pools.wood * left), now, wood, soil, config, taken)
        hourly_wood, _, _ = _after(hourly_wood * left, now.wood_gain, now.wood_turnover + now.wood_other, taken)
        return (end, hourly_wood, owed), mean._replace(active=mean.active + owed)
    first = jax.tree.map(lambda f: f[0], flows)
    hourly_wood = slow_equilibrium(first, 1.0, 1.0, config, harvest[0]).wood
    first = first._replace(litter_to_soil=factors[2][0] * first.litter_to_soil)
    start = slow_equilibrium(first, factors[0][0], factors[1][0], config, harvest[0]), hourly_wood, 0.0 * hourly_wood
    return jax.lax.scan(year, start, (before, after, position - before, wood_left, harvest[1:], *factors))[1]

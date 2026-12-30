"""Read-only GCB2026 observation operators (TASK 2, round 1 reviewed).

Model arrays are time-first, column-last; spatial inputs are native flattened
lat/lon arrays. Missing targets stay NaN with explicit masks. A bad model value
on fixed observation support is never silently removed. No physics is advanced.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.solar import daily_mean_insolation
from legoesm.grids.regridding import conservative_latlon_regrid_weights
from legoesm.land.carbon.config import som_total

# Calendar/unit identities, not fitted coefficients.
DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
SECONDS_PER_DAY = 24 * 60 * 60
GRAMS_PER_KG = 1000
HALFHOURS_PER_DAY = 48
HOURS_PER_DAY = 24
# Plant-cover fractions in the DifferLand driver file; finite where the file has land.
DRIVER_PLANT_COVER = ('NF', 'DBF', 'EBF', 'MF', 'SH', 'SAV', 'GRA', 'WET', 'CRO', 'NVG')
# The driver file's biomass is dry matter: ``agb_yan + bgb_yan`` sums to 744.9 Pg in 2010, the original map of
# Xu et al. (2021, doi:10.5281/zenodo.4161694, carbon density in MgC/ha) to 380.6 PgC; correlation 0.991 on 1 degree cells.
CARBON_IN_DRY_MATTER = 0.5
# Local towers: smallest valid share of half-hours in a daily mean (vote V6, 2026-12-21).
TOWER_MIN_VALID_FRACTION = 0.8
# Native cells (vote 2026-12-25): whole-cell-mean products need at least this land
# fraction to be put on a land basis; ET, which rises with open water, needs more.
MIN_LAND_FRACTION = 0.5
MIN_LAND_FRACTION_ET = 0.95
LEAST_OVERLAP = 1e-6                     # share of a column from which a native cell lies in it; 1/64 for cells of .25 in columns of 2 degrees
# Monthly tower means outside these are processing errors, not fluxes: photosynthesis of -31 to 40 gC/m2/day occurs
# (14 of 10,844 months), as does its evaporation [mm/day].
TOWER_RANGE = {'gpp_fluxnet': (-1.0, 30.0), 'et_fluxnet': (-1.0, 15.0)}
# Towers catch only part of the energy that leaves the ground: heat and vapour add up to 0.84 +- 0.20 of what is
# available (173 towers, Stoy et al. 2013, doi:10.1016/j.agrformet.2012.11.004).  The driver's evaporation is as
# measured (closer to the measured than to the corrected flux at 45 of 51 PLUMBER2 towers, whose median closure is
# 0.83), so it is divided by this, as if vapour missed the same share as heat.  FLUXNET's own correction is larger, a
# median factor of 1.27 against 1.19 here.
TOWER_ENERGY_CLOSURE = 0.84
# A cell with more irrigated land [%] says nothing about a model in which nobody irrigates.
MOST_IRRIGATED = 5.
LAND_USE_FIRST_YEAR = 850                # of the LUH3 files
# A month of a 0.25-degree cell counts from this many TROPOMI soundings on: one alone is uncertain by 0.4 mW m-2 sr-1 nm-1, half of
# what a corn field shows in July.
MIN_SOUNDINGS = 10
# The network of the fluorescence: what it knows of the weather in the driver file, and its arrays (first axis: one entry per network).
FLUORESCENCE_WEATHER = ('SOLR', 'T_mean', 'VPD')
FLUORESCENCE_WEIGHTS = ('constant', 'plants', 'inner', 'shift', 'outer')
MIN_SUNLIGHT, MIN_DRYNESS = 0.5, 0.1     # [MJ/m2/day], [hPa]: polar night has no share of sunlight, and saturated air no logarithm


class Target(NamedTuple):
    value: object
    valid: object
    coverage: object
    weight: object


def native_land_fraction(water_percent, supported):
    """Driver WATER [percent of cell] -> land fraction; unknown cover gives 0."""
    water = np.asarray(water_percent, dtype=float).reshape(-1)
    known = np.isfinite(water)
    if np.any((water[known] < 0) | (water[known] > 100)):  # coeff-ok: percent range
        raise ValueError('WATER must be a percentage of the cell')
    return np.where(known & np.asarray(supported, dtype=bool).reshape(-1),
                    1 - water / 100, 0.0)  # coeff-ok: percent to fraction


def per_land_area(values, land_fraction):
    """Whole-cell mean (water counts as zero) -> mean over the cell's land."""
    land = np.asarray(land_fraction, dtype=float)
    keep = land >= MIN_LAND_FRACTION
    return np.where(keep, values, np.nan) / np.where(keep, land, 1)


def spatial_weights(src_lat, src_lon, tgt_lat, tgt_lon):
    """Use exactly the forcing regrid's conservative overlap builder [degrees], without the cells next to a column.

    Those overlap it by a rounding error of the coordinates, on graphics cards more often than on processors, and one of
    them alone gives the column its full value: a flux tower would count in two columns.
    """
    weights = conservative_latlon_regrid_weights(src_lat, src_lon, tgt_lat, tgt_lon)
    return weights._replace(weights=jnp.where(weights.weights > LEAST_OVERLAP, weights.weights, 0.))


def aggregate_observations(values, weights, eligible, *, min_coverage,
                           quality=None):
    """Valid-area mean and independent product weight on eligible land support.

    ``eligible`` is native land fraction, supplied explicitly (not inferred from
    monthly data availability). Coverage is geometric, not quality weighted.
    Quality <=0/nonfinite means missing. Satellite threshold is the voted 0.5;
    sparse FLUXNET callers explicitly use 0.0 (VOTED).
    """
    x = jnp.asarray(values)
    idx, area = weights.src_indices, weights.weights
    land = jnp.asarray(eligible)[idx] * area
    q = jnp.ones_like(x) if quality is None else jnp.asarray(quality)
    v, q = x[..., idx], q[..., idx]
    support = jnp.isfinite(v) & jnp.isfinite(q) & (q > 0) & (land > 0)
    valid_area = jnp.sum(jnp.where(support, land, 0), axis=-1)
    total_area = jnp.sum(land, axis=-1)
    coverage = valid_area / jnp.where(total_area > 0, total_area, 1)
    valid = (valid_area > 0) & (coverage >= min_coverage)
    den = jnp.where(valid_area > 0, valid_area, 1)
    value = jnp.sum(jnp.where(support, v, 0) * land, axis=-1) / den
    quality_mean = jnp.sum(jnp.where(support, q, 0) * land, axis=-1) / den
    return Target(jnp.where(valid, value, jnp.nan), valid, coverage,
                  jnp.where(valid, quality_mean, 0))


def accumulate_sample(carry, value, period):
    """In-scan sum/count update; post-step value, scalar period, fixed shape.

    Missing model values propagate in the sum; counts are clock samples, not
    finite-value counts. Same carry serves monthly, daily and fit-window means.
    """
    total, count = carry
    return total.at[period].add(value), count.at[period].add(1)


def finish_means(carry, expected_count):
    """Require complete clock periods, never shrink a model denominator."""
    total, count = carry
    expected = jnp.asarray(expected_count)
    valid = (count == expected) & (expected > 0)
    scale = jnp.where(count > 0, count, 1)
    shape = count.shape + (1,) * (total.ndim - count.ndim)
    return jnp.where(valid.reshape(shape), total / scale.reshape(shape), jnp.nan)


def record_month_end(month_ends, post_step_state, month):
    """In-scan overwrite: last post-step state of each month, without a tape.

    Only finish/scoring with complete monthly clock counts is valid; initialise
    absent months to NaN. This is separate from the monthly sum used for fluxes.
    """
    return month_ends.at[month].set(post_step_state)


def noleap_month_index():
    """One year's hourly month IDs and expected counts (plan V4)."""
    count = DAYS_IN_MONTH * HOURS_PER_DAY
    return np.repeat(np.arange(12), count), count


def lai_grid_mean(foliar_carbon, lcma, vegetation_fraction):
    """C_fol/LCMA [m2/m2 vegetation] -> column (land) mean, fraction explicit.

    Pass the MODEL's own cover, 1 - FNonVeg: a column is wholly its dominant plant
    type, and its GPP, ET and biomass carry no other cover factor (vote 2026-12-25).
    No cover is inferred from LAI itself; LCMA must be positive.
    """
    lcma = jnp.asarray(lcma)
    return jnp.where(lcma > 0, foliar_carbon / jnp.where(lcma > 0, lcma, 1)
                     * vegetation_fraction, jnp.nan)


def et_mm_day(surface_mass_flux):
    """Realized net upward kgH2O/m2/s -> mm/day; preserve condensation sign."""
    return surface_mass_flux * SECONDS_PER_DAY * GRAMS_PER_KG / constants.rho_water


def gpp_g_day(gpp_g_second):
    """Model surface GPP [gC/m2/s] -> driver FLUXNET [gC/m2/day]."""
    return gpp_g_second * SECONDS_PER_DAY


def live_biomass(carbon):
    """Labile+foliage+root+wood [gC/m2], matching DifferLand identity loader."""
    return carbon.C_lab + carbon.C_fol + carbon.C_root + carbon.C_wood


def annual_month_end_mean(month_end_values, valid):
    """Mean of 12 month-end states; complete-year target mask (not day weights).

    Leading dimensions are (year, 12); a partial year is an input error.
    """
    x = jnp.asarray(month_end_values)
    if x.shape[1] != 12:
        raise ValueError('biomass needs exactly 12 month-end states per year')
    # valid is OBSERVATION support: a failed model state must not shrink it.
    support = jnp.all(jnp.asarray(valid), axis=1)
    result = jnp.sum(jnp.where(jnp.asarray(valid), x, 0), axis=1) / 12
    return jnp.where(support, result, jnp.nan), support


def total_water_storage(state, dz, *, band_fraction=None):
    """TWS [mm liquid-equivalent] from the multilayer state; ice counted once.

    theta_soil is TOTAL water at liquid density, already including frozen water.
    snow_depth already aggregates layered and band snow, so do not sum them again.
    Optional canopy liquid/snow and ponding are zero only when absent in state.
    KNOWN DIFFERENCE: no groundwater, lake or river storage. Caller must supply
    an explicit GRACE groundwater screening mask or inflated uncertainty.
    CLM-ML's internal h2ocan is unsupported: refuse rather than omit its water.
    """
    if state.canopy_state is not None:
        raise ValueError('TWS requires the shared canopy stores; CLM-ML not mapped')
    mass = jnp.sum(state.theta_soil * dz, axis=-1) * constants.rho_water
    mass = mass + state.snow_depth
    for store in (state.W_canopy, state.W_canopy_snow):
        if store is not None:
            mass = mass + store
    if state.surface_water is not None:
        mass = mass + state.surface_water * constants.rho_water
    if state.ice_bands is not None:
        if band_fraction is None:
            raise ValueError('perennial ice requires explicit elevation-band fractions')
        mass = mass + jnp.sum(state.ice_bands * band_fraction, axis=-1)
    return mass * GRAMS_PER_KG / constants.rho_water


def training_anomaly(values, valid_training, *, reference=None):
    """Centre on fixed valid TRAINING months, or reuse that reference for validation.

    Do not mask a nonfinite prediction on support out of the reference. The same
    mask must be supplied for model and observation; no validation leakage.
    Returns (anomaly, reference). Differentiates through the training reference.
    """
    x, valid = jnp.asarray(values), jnp.asarray(valid_training)
    if reference is None:
        count = jnp.sum(valid, axis=0)
        reference = jnp.sum(jnp.where(valid, x, 0), axis=0) / jnp.where(count > 0, count, 1)
        reference = jnp.where(count > 0, reference, jnp.nan)
    return x - reference, reference


def soil_carbon_stock(carbon):
    """Litter + all SOM [kgC/m2], to accumulate over the fit window.

    KNOWN DIFFERENCE: these model pools have no depth and include litter; HWSD
    and WoSIS targets describe 0–1 m below the mineral surface, excluding organic
    surface layers. Latest TASK 2 brief explicitly requests litter+SOM despite
    the older plan section 14 SOM-only vote. No depth fraction is invented.
    """
    return (carbon.C_lit + som_total(carbon)) / GRAMS_PER_KG


def load_soil_targets(path):
    """Read existing HWSD/WoSIS stocks and uncertainties [kgC/m2], no data writes.

    Supplied JSON sidecar has counts/totals, not units. Units verified from the
    target builder docstrings and arithmetic; sigma already includes its voted
    representativeness term, so do not add another term here.
    """
    with np.load(path) as z:
        if not (np.array_equal(z['lat'], np.arange(-89, 90, 2))  # coeff-ok: fixed 2-degree grid geometry
                and np.array_equal(z['lon'], np.arange(0, 360, 2))):
            raise ValueError('soil target coordinates do not match model columns')
        result = {}
        for name in ('hwsd', 'wosis', 'hwsd_mineral'):          # the last without peat and permafrost soils
            if name == 'hwsd_mineral' and name + '_stock' not in z:
                continue
            x, sigma = z[name + '_stock'], z[name + '_sigma']
            if x.shape != (90, 180) or sigma.shape != x.shape:  # coeff-ok: fixed 2-degree grid geometry
                raise ValueError('soil target shape mismatch')
            valid = np.isfinite(x) & np.isfinite(sigma) & (sigma > 0)
            if name != 'wosis':
                part = z['hwsd_valid_frac' if name == 'hwsd' else 'hwsd_mineral_frac']
                valid &= (z['land_fraction'] > 0) & (part >= 0.5 * z['land_fraction'])
            else:
                valid &= z['wosis_n'] > 0
            result[name] = (np.where(valid, x, np.nan), np.where(valid, sigma, np.nan), valid)
    return result


def containing_column(lat, lon):
    """Containing 2-degree row-major column; reuse soil-builder convention.

    Half-open cell boundaries; exact pole assigned to outermost row. Longitudes
    wrap, including the cell centred on zero spanning [-1,1) degrees.
    """
    lat, lon = np.asarray(lat), np.asarray(lon)
    if not (np.all(np.isfinite(lat) & (lat >= -90) & (lat <= 90))  # coeff-ok: latitude range
            and np.all(np.isfinite(lon))):
        raise ValueError('finite coordinates and latitude in [-90,90] required')
    row = np.floor((lat + 90) / 2).astype(int).clip(0, 89)  # coeff-ok: fixed 2-degree grid geometry
    col = np.floor(((lon + 1) % 360) / 2).astype(int)
    return row * 180 + col


def daily_tower_targets(times, values, valid, *, min_valid_fraction):
    """Daily mean of valid half-hours; absent records count against 48 slots.

    Host observation preparation. Per-variable finite/QC support; >=80% means
    >=39 unique half-hours. Feb 29 omitted for the noleap model comparison.
    Retains an empty day as NaN rather than silently deleting it.
    """
    times = np.asarray(times, dtype='datetime64[ns]')
    if times.ndim != 1 or len(times) == 0 or np.isnat(times).any():
        raise ValueError('nonempty finite one-dimensional tower clock required')
    slot = times.astype('datetime64[m]')
    phase = np.unique(slot.astype(np.int64) % 30)  # coeff-ok: minutes in a half-hour slot
    if (len(np.unique(slot)) != len(times)
            or np.any(times != slot.astype('datetime64[ns]'))
            or len(phase) != 1 or phase[0] not in (0, 15)):
        raise ValueError('tower stamps must be unique exact half-hour slots at phase 0 or 15')
    day = times.astype('datetime64[D]')
    days = np.arange(day.min(), day.max() + np.timedelta64(1, 'D'))
    x = np.asarray(values)
    qc = np.broadcast_to(np.asarray(valid, dtype=bool), x.shape) & np.isfinite(x)
    if x.shape[0] != len(times):
        raise ValueError('tower clock/value length mismatch')
    shape = (len(days),) + x.shape[1:]
    total, count = np.zeros(shape), np.zeros(shape, dtype=int)
    idx = (day - days[0]).astype(int)
    np.add.at(total, idx, np.where(qc, x, 0))
    np.add.at(count, idx, qc)
    coverage = count / HALFHOURS_PER_DAY
    good = coverage >= min_valid_fraction
    mean = np.where(good, total / np.maximum(count, 1), np.nan)
    keep = np.array([str(d)[5:] != '02-29' for d in days])
    return days[keep], Target(mean[keep], good[keep], coverage[keep], good[keep].astype(float))


def add_representativeness_error(sigma, representativeness_sigma):
    """Independent errors in quadrature, in identical units; no hidden size."""
    s, r = jnp.asarray(sigma), jnp.asarray(representativeness_sigma)
    return jnp.where((s > 0) & (r >= 0), jnp.sqrt(s * s + r * r), jnp.nan)


def tower_flux(read, name):
    """Monthly tower flux on the driver's cells, evaporation for a closed energy balance.

    NaN without a tower, at zero quality and outside ``TOWER_RANGE``.
    """
    value, quality = read(name), read(name + '_weight')
    low, high = TOWER_RANGE[name]
    known = np.where((quality > 0) & (value >= low) & (value <= high), value, np.nan)
    return known / TOWER_ENERGY_CLOSURE if name == 'et_fluxnet' else known


def irrigated_share(cfg, lat, lon):
    """Percent of every native cell that was irrigated in the last training year."""
    import xarray as xr
    with xr.open_dataset(cfg['land_use_states'], decode_times=False) as states, xr.open_dataset(cfg['land_use_management'], decode_times=False) as how:
        cell = dict(lat=lat, lon=(lon + 180) % 360 - 180, method='nearest', tolerance=.01)      # coeff-ok: [deg], the grids must agree
        part = lambda v: np.nan_to_num(np.asarray(v.isel(time=cfg['held_out_from'] - 1 - LAND_USE_FIRST_YEAR).sel(**cell), float))
        return 100 * sum(part(states[crop]) * part(how['irrig_' + crop]) for crop in ('c3ann', 'c4ann', 'c3per', 'c4per', 'c3nfx')).reshape(-1)


def fluorescence_weather(sunlight, warmth, dryness, lat, month):
    """What the network of the fluorescence knows of a month's weather, (cell, 4): sunlight [MJ/m2/day] and its share of that above the
    air, temperature [deg C], and the logarithm of the vapour deficit [hPa].  ``lat`` [deg] is that of every cell."""
    rows, row = np.unique(lat, return_inverse=True)
    m = np.datetime64(month, 'M').astype(int) % len(DAYS_IN_MONTH)
    days = DAYS_IN_MONTH[:m].sum() + 1 + np.arange(DAYS_IN_MONTH[m])
    above = np.mean([daily_mean_insolation(jnp.deg2rad(rows), d) for d in days], axis=0)[row] * SECONDS_PER_DAY * 1e-6     # J to MJ
    share = np.divide(sunlight, above, out=np.zeros(len(above)), where=above > MIN_SUNLIGHT)
    return np.stack([sunlight, share, warmth, np.log(np.maximum(dryness, MIN_DRYNESS))], axis=-1)


def fluorescence_yield(network, weather, cover):
    """Fluorescence per photosynthesis of cells [mW m-2 sr-1 nm-1 per gC m-2 day-1].

    ``network`` is what ``scripts/run/fit_fluorescence_network.py`` learned at flux towers: several small networks of the month's
    ``weather`` (:func:`fluorescence_weather`), each with a term linear in the plants' ``cover`` (type, cell) [%]; the logarithm
    of the yield is their mean.
    """
    x, share = (weather - network['centre']) / network['spread'], np.nan_to_num(cover).T / 100      # coeff-ok: percent to fraction
    each = [constant + share @ plants + np.tanh(x @ inner + shift) @ outer
            for constant, plants, inner, shift, outer in zip(*(network[k] for k in FLUORESCENCE_WEIGHTS), strict=True)]
    return np.exp(np.mean(each, axis=0))


def monthly_fluorescence(path, month):
    """TROPOMI's mean of a month in every native cell, flattened [mW m-2 sr-1 nm-1]; NaN where it saw too little or did not fly yet."""
    import xarray as xr
    with xr.open_dataset(path) as ds:
        pick = np.flatnonzero(np.asarray(ds.time.values, dtype='datetime64[M]') == np.datetime64(month, 'M'))
        if not len(pick):
            return np.full(ds.sizes['lat'] * ds.sizes['lon'], np.nan)
        now = ds.isel(time=int(pick[0])).transpose('lat', 'lon', ...)
        return np.where(now.soundings.values >= MIN_SOUNDINGS, now.fluorescence.values.astype(float), np.nan).reshape(-1)


def fluxnet_holdout(pft, observed, *, fraction, seed):
    """Deterministic PFT-stratified native-cell holdout, reused for all years."""
    pft, observed = np.asarray(pft), np.asarray(observed, dtype=bool)
    if pft.shape != observed.shape or not 0 <= fraction <= 1:
        raise ValueError('PFT/observed shapes or holdout fraction invalid')
    rng = np.random.default_rng(seed)
    held = np.zeros_like(observed)
    for group in np.unique(pft[observed]):
        indices = np.flatnonzero(observed & (pft == group))
        held[rng.permutation(indices)[:int(np.ceil(fraction * len(indices)))]] = True
    return held


def uncontaminated_training_cells(weights, native_holdout):
    """Exclude training columns overlapping any held native FLUXNET cell."""
    return ~jnp.any(jnp.asarray(native_holdout)[weights.src_indices]
                    & (weights.weights > 0), axis=-1)


def local_last_year_holdout(times):
    """Last record calendar year for one site, shared across its variables."""
    years = np.asarray(times, dtype='datetime64[Y]')
    if years.size == 0 or np.isnat(years).any():
        raise ValueError('nonempty finite tower timestamps required')
    return years == years.max()


def load_driver_month(path, month, weights, eligible, *, model_land_fraction, groundwater_ok,
                      glacier_columns, native_training=None, fluorescence=None):
    """One read-only DifferLand month, conservative targets and product weights.

    ``month`` is a numpy datetime64-compatible YYYY-MM string. Biomass is given
    in carbon [gC/m2]; the other products keep the units of the file.
    GRACE uncertainty is an area mean on EXACTLY the value's valid support,
    not independent-pixel error propagation. ``groundwater_ok`` is an explicit
    target-column mask: do not default to accepting unrepresented stores.
    ``glacier_columns`` is the target-grid result of the land model's existing
    ``boundary_data.glacier_mask(gsd)``. LAI excludes those columns regardless
    of finite zero-fill in the driver. This makes LAI target support explicitly
    model-dependent; no value-based zero filter is used on non-ice land.
    AREA BASIS, measured by the drop with water cover inside the driver: LAI and
    Yan biomass are whole-cell means and are put on a land basis; fluorescence is
    kept as measured; ET rises with open water, so watery cells are dropped.
    ``eligible`` must therefore be the native LAND FRACTION, not a yes/no mask.
    ``model_land_fraction`` is the model's own target-column land fraction.
    Satellite products additionally require finite observed native land area
    to cover at least half that model land area; unknown cover is not observed.
    Optional native_training tells the native cells whose towers count;
    coarse leakage protection remains mandatory for training losses.
    ``fluorescence`` is TROPOMI's monthly file on the same native grid and the
    network that knows its yield: they add the stream TROPOMI, as measured, and
    ``yield``, the mean over the cells it saw of the fluorescence per photosynthesis.
    """
    import xarray as xr
    with xr.open_dataset(path) as ds:
        months = np.asarray(ds.time.values, dtype='datetime64[M]')
        pick = np.flatnonzero(months == np.datetime64(month, 'M'))
        if len(pick) != 1:
            raise ValueError('driver needs exactly one record for requested month')
        def read(name):
            return np.asarray(ds[name].isel(time=int(pick[0])).transpose('lat', 'lon').values, dtype=float).reshape(-1)
        streams = {}
        for name in ('LAI', 'ET', 'gpp_fluxnet', 'et_fluxnet'):
            tower = name.endswith('_fluxnet')
            quality = read(name + '_weight') if tower else None
            data = tower_flux(read, name) if tower else read(name)
            if name == 'LAI':
                data = per_land_area(data, eligible)
            elif name == 'ET':
                data = np.where(np.asarray(eligible) >= MIN_LAND_FRACTION_ET, data, np.nan)
            if native_training is not None and tower:
                data = np.where(native_training, data, np.nan)
            streams[name] = aggregate_observations(data, weights, eligible,
                min_coverage=0.0 if tower else 0.5, quality=quality)
        if fluorescence is not None:
            file, network = fluorescence
            seen = monthly_fluorescence(file, month)
            at, light = np.flatnonzero(np.isfinite(seen)), np.full(seen.size, np.nan)
            cover = np.stack([ds[n].transpose('lat', 'lon').values.reshape(-1)[at] for n in DRIVER_PLANT_COVER])
            weather = (read(n)[at] for n in FLUORESCENCE_WEATHER)
            light[at] = fluorescence_yield(network, fluorescence_weather(*weather, np.repeat(ds.lat.values, ds.sizes['lon'])[at], month), cover)
            for name, data in (('TROPOMI', np.where(np.isfinite(light), seen, np.nan)), ('yield', light)):
                streams[name] = aggregate_observations(data, weights, eligible, min_coverage=.5)
        lai = streams['LAI']
        ice = jnp.asarray(glacier_columns, dtype=bool)
        if ice.shape != lai.valid.shape:
            raise ValueError('explicit LAI glacier column mask shape mismatch')
        lai_valid = lai.valid & ~ice
        streams['LAI'] = Target(jnp.where(lai_valid, lai.value, jnp.nan),
            lai_valid, lai.coverage, jnp.where(lai_valid, lai.weight, 0))
        biomass = CARBON_IN_DRY_MATTER * per_land_area(read('agb_yan') + read('bgb_yan'), eligible)
        streams['biomass'] = aggregate_observations(biomass, weights, eligible, min_coverage=.5)
        lwe, sigma = read('LWE_normalized'), read('LWE_uncertainty')
        common = np.isfinite(lwe) & np.isfinite(sigma) & (sigma > 0)
        lwe, sigma = np.where(common, lwe, np.nan), np.where(common, sigma, np.nan)
        grace = aggregate_observations(lwe, weights, eligible, min_coverage=.5)
        screen = jnp.asarray(groundwater_ok)
        if screen.shape != grace.valid.shape:
            raise ValueError('explicit GRACE groundwater screening shape mismatch')
        valid = grace.valid & screen
        streams['GRACE'] = Target(jnp.where(valid, grace.value, jnp.nan), valid,
                                  grace.coverage, jnp.where(valid, grace.weight, 0))
        sigma_mean = aggregate_observations(sigma, weights, eligible, min_coverage=.5).value
        area = jnp.asarray(weights.weights)
        known_land_area = jnp.sum(jnp.asarray(eligible)[weights.src_indices] * area, axis=-1)
        required_area = 0.5 * jnp.asarray(model_land_fraction) * jnp.sum(area, axis=-1)
        for name in streams.keys() - {'gpp_fluxnet', 'et_fluxnet'}:
            target = streams[name]
            valid = target.valid & (target.coverage * known_land_area >= required_area)
            streams[name] = Target(jnp.where(valid, target.value, jnp.nan), valid,
                                  target.coverage, jnp.where(valid, target.weight, 0))
        return streams, jnp.where(streams['GRACE'].valid, sigma_mean, jnp.nan)


def load_local_tower(path, *, latitude, longitude, require_forcing_valid):
    """Existing example GPP and LE_corr -> daily targets and containing column.

    Example files carry GPP in umolCO2/m2/s, from run_ec_site_evaluation.py;
    convert to gC/m2/day using constants.M_C. LE_corr stays W/m2. Coordinates
    are explicit because example output attrs do not retain them; read them
    from the existing corresponding example DRIVER, never guess site locations.
    No raw-LE fallback if closure-corrected LE is absent.
    ``require_forcing_valid`` is explicit: the example's valid flag describes
    local forcing, not flux QC. Proposal False uses already-QC-masked per-variable
    finite observations; True additionally requires the local forcing flag.
    """
    import xarray as xr
    with xr.open_dataset(path) as ds:
        times = ds.time.values
        raw_gpp = np.asarray(ds['gpp_obs'].values)
        raw_le = np.asarray(ds['le_obs_corr'].values)
        forcing_valid = np.asarray(ds['valid'].values) > 0
        qc = forcing_valid if require_forcing_valid else np.ones_like(forcing_valid)
    gpp = raw_gpp * constants.M_C * 1e-6 * SECONDS_PER_DAY
    days, gpp_target = daily_tower_targets(times, gpp, qc, min_valid_fraction=TOWER_MIN_VALID_FRACTION)
    le_days, le_target = daily_tower_targets(times, raw_le, qc, min_valid_fraction=TOWER_MIN_VALID_FRACTION)
    if not np.array_equal(days, le_days):
        raise ValueError('tower variable clocks differ')
    # Apply last RECORD year, not last year surviving the daily coverage filter.
    held_year = np.asarray(times, dtype='datetime64[Y]').max()
    held = days.astype('datetime64[Y]') == held_year
    return {'days': days, 'GPP': gpp_target, 'LE': le_target,
            'holdout': held, 'column': containing_column(latitude, longitude)}

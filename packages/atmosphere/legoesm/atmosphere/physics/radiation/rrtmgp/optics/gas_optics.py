# Copyright 2024 The swirl_jatmos Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility functions for computing optical properties of atmospheric gases."""

import collections
import copy
import math
from functools import partial
from typing import TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_gas_optics_base
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_gas_optics_longwave
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_gas_optics_shortwave
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_volume_mixing_ratio
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import optics_utils
from legoesm.core.smooth import positive_part_c1, smoothstep_cubic


Array: TypeAlias = jax.Array
Interpolant: TypeAlias = optics_utils.Interpolant
# pylint: disable=line-too-long
AbstractLookupGasOptics: TypeAlias = (
    lookup_gas_optics_base.AbstractLookupGasOptics
)
LookupGasOpticsLongwave: TypeAlias = (
    lookup_gas_optics_longwave.LookupGasOpticsLongwave
)
LookupGasOpticsShortwave: TypeAlias = (
    lookup_gas_optics_shortwave.LookupGasOpticsShortwave
)
LookupVolumeMixingRatio: TypeAlias = (
    lookup_volume_mixing_ratio.LookupVolumeMixingRatio
)
# pylint: enable=line-too-long

_PASCAL_TO_HPASCAL_FACTOR = 0.01
_M2_TO_CM2_FACTOR = 1e4
# Safe-division floor for the binary-species fraction eta = vmr_1 / (vmr_1 +
# r * vmr_2).  The upstream Fortran uses a Python-equivalent ``if mix > 2*tiny
# else 0.5`` branch; in JAX we use ``jnp.where`` plus a safe denominator so
# reverse-mode AD does not propagate NaN gradients through the dead branch.
_VMR_SAFE_DIV_EPS = 1.0e-30


def _clip_to_table_range(temperature: Array, t_ref: Array,
                         sharpness: float = math.inf) -> Array:
  """Clip temperature into the lookup-table reference range.

  RRTMGP tables (``kmajor``, ``kminor_*``, ``krayl_*``,
  ``planck_fraction``, ``totplnk``) are defined on
  ``[t_ref[0], t_ref[-1]]`` (typically 160 K–355 K).  ``floor_idx`` clips
  the integer index but ``create_linear_interpolant`` lets the weight
  exceed [0, 1], producing linear *extrapolation* outside the table.
  For the Planck source ``totplnk(T) ∝ T**4`` this is catastrophic at
  cold mesospheric or top-halo temperatures.

  Upstream Fortran (mo_gas_optics_rrtmgp.F90 lines 300/303/519) raises
  an error when any tlay/tlev/tsfc lies outside the range.  legoESM
  must remain differentiable, so we clamp the temperature into the
  table range before interpolation.  Halo cells produced by linear
  extrapolation (``2*T[-1]-T[-2]``) are the most common offender; they
  are stripped from the returned fluxes anyway.

  ``sharpness`` (static; ``math.inf`` = the hard clip, bitwise): a finite
  value smooths each end with a C1 band of width |bound|/sharpness on the
  INSIDE of the table (the interpolant mirrors below the first point and is
  flat above the last), exact for T in [t0 + t0/s, tN - tN/s].
  """
  if sharpness == math.inf:
    return jnp.clip(temperature, t_ref[0], t_ref[-1])
  lo, hi = t_ref[0], t_ref[-1]
  u = (temperature - lo) / lo                 # exactly T where u >= 1/s
  t = jnp.where(u * sharpness >= 1.0, temperature,
                lo + lo * positive_part_c1(u, sharpness))
  v = (hi - t) / hi
  return jnp.where(v * sharpness >= 1.0, t, hi - hi * positive_part_c1(v, sharpness))


def _pressure_interpolant(
    p: Array, p_ref: Array, troposphere_offset: Array | None = None
) -> Interpolant:
  """Pressure interpolant in ln p.

  Inside the table, including its end nodes, this is the generic linear
  interpolant, unchanged.  Outside ``[p_ref.min(), p_ref.max()]`` (1.005 Pa ..
  1096.6 hPa) it follows upstream RTE+RRTMGP with its value checks off
  (mo_gas_optics_rrtmgp_kernels.F90:115-117, ``jpress = min(npres-1, max(1,
  int(locpress)))``, ``fpress = locpress - jpress``): the end interval, with
  the weight not clamped, i.e. linear extrapolation.  The generic interpolant
  alone mirrors above the table (``abs`` weight) and reads flat below it.
  In/out is decided on the actual table ends, not on the floor index: ln p_ref
  is not exactly uniform, so a pressure just inside p_ref.min() can carry the
  last index (votes: author/codex/GLM).
  """
  log_p = jnp.log(p)
  log_p_ref = jnp.log(p_ref)
  size = log_p_ref.shape[0]
  delta = log_p_ref[1] - log_p_ref[0]
  below = log_p < log_p_ref[-1]           # p < p_ref.min(): beyond the low-pressure end
  outside = below | (log_p > log_p_ref[0])
  idx_low = jnp.where(below, size - 2, optics_utils.floor_idx(log_p, log_p_ref))
  idx_high = jnp.minimum(idx_low + 1, size - 1)
  weight2 = (log_p - (log_p_ref[0] + delta * idx_low.astype(log_p_ref.dtype))) / delta
  weight2 = jnp.where(outside, weight2, jnp.abs(weight2))
  if troposphere_offset is not None:
    idx_low = idx_low + troposphere_offset
    idx_high = idx_high + troposphere_offset
  return optics_utils.Interpolant(
      optics_utils.IndexAndWeight(idx_low, 1.0 - weight2),
      optics_utils.IndexAndWeight(idx_high, weight2))


def _branch_pressure_interpolant(p: Array, p_ref: Array, p_tropo, tropo: int) -> Interpolant:
  """Pressure interpolant of ONE side of the tropopause split, extended past it.

  As ``_pressure_interpolant`` with offset ``tropo`` (identical bits for cells on
  that side), but the interval is held to the side's own half of the table:
  the lower branch keeps its last interval ending at ``p_tropo`` for p < p_tropo,
  the upper branch its first interval starting there for p > p_tropo, and the
  weights of that extension are signed (linear extrapolation;
  ``create_linear_interpolant``'s ``abs`` would mirror).  Used only by the
  smoothed split (vote J1).
  """
  log_p, log_p_ref = jnp.log(p), jnp.log(p_ref)
  size = log_p_ref.shape[0]
  delta = log_p_ref[1] - log_p_ref[0]
  k_tropo = optics_utils.floor_idx(jnp.log(p_tropo) + 0.5 * delta, log_p_ref)
  # own-side index and out-of-table rule exactly as ``_pressure_interpolant``
  below = log_p < log_p_ref[-1]
  outside = below | (log_p > log_p_ref[0])
  own = jnp.where(below, size - 2, optics_utils.floor_idx(log_p, log_p_ref))
  if tropo == 0:
    idx_low = jnp.minimum(own, k_tropo - 1)
  else:
    idx_low = jnp.maximum(own, k_tropo)
  idx_high = jnp.minimum(idx_low + 1, size - 1)
  lower_reference_vals = log_p_ref[0] + delta * idx_low.astype(log_p_ref.dtype)
  weight2 = (log_p - lower_reference_vals) / delta
  # signed where the branch is extended past the tropopause or the cell is beyond
  # the table ends; elsewhere abs, so own-side cells are bit-identical to
  # ``_pressure_interpolant``.
  weight2 = jnp.where((idx_low == own) & ~outside, jnp.abs(weight2), weight2)
  return Interpolant(optics_utils.IndexAndWeight(idx_low + tropo, 1.0 - weight2),
                     optics_utils.IndexAndWeight(idx_high + tropo, weight2))


def _mixing_fraction_interpolant(
    f: Array, n_mixing_fraction: int
) -> Interpolant:
  """Create a mixing fraction interpolant based on desired number of points."""
  # Build the reference grid in the working dtype taken from ``f`` (the
  # relative-abundance field).  Using ``jnp.float_`` here forced float64 even
  # when ``f`` is float32 (``compute_fp32`` path): ``create_linear_interpolant``
  # mixes ``f_ref`` into the interpolation weights, so a float64 grid
  # re-promoted the whole optical-depth lookup to float64 and broke the fp32
  # scan-carry invariant downstream.  ``f.dtype`` is float64 on the default
  # path -> byte-identical there.
  return optics_utils.create_linear_interpolant(
      f, jnp.linspace(0.0, 1.0, n_mixing_fraction, dtype=f.dtype)
  )


def get_vmr(
    lookup_gas_optics: AbstractLookupGasOptics,
    vmr_lib: LookupVolumeMixingRatio,
    species_idx: Array,
    vmr_fields: dict[int, Array] | None = None,
) -> Array:
  """Get the volume mixing ratio, given major gas species index and pressure.

  Args:
    lookup_gas_optics: An `AbstractLookupGasOptics` object containing an index
      for the gas species.
    vmr_lib: A `LookupVolumeMixingRatio` object containing the volume mixing
      ratio of all relevant atmospheric gases.
    species_idx: An `Array` containing indices of gas species whose VMR will be
      computed.
    vmr_fields: An optional dictionary containing precomputed volume mixing
      ratio fields, keyed by gas index, that will overwrite the global means for
      those gases that have a vmr field already available.

  Returns:
    An `Array` of the same shape as `species_idx` or `pressure_idx` containing
    the pointwise volume mixing ratios of the corresponding gas species at that
    pressure level.
  """
  idx_gases = lookup_gas_optics.idx_gases
  # Indices of background gases for which a global mean VMR is available.
  vmr_gm = [0.0] * len(idx_gases)
  # Map the gas names in `vmr_lib.global_means` dict to indices consistent with
  # the RRTMGP `key_species` table.
  for k, v in vmr_lib.global_means.items():
    vmr_gm[idx_gases[k]] = v

  # Stack the global-mean VMRs in the optics tables' working dtype rather than
  # ``jnp.float_``.  ``vmr`` multiplies into the optical depth, so forcing
  # float64 here re-promoted the fp32 optics path back to float64 (and broke
  # the float32 scan carry in the RTE solve).  ``vmr_ref`` carries the table
  # dtype (float32 after ``_cast_optics_f64_to_f32``, float64 otherwise), so
  # the default path stays byte-identical.
  vmr = optics_utils.lookup_values(
      jnp.stack(vmr_gm, dtype=lookup_gas_optics.vmr_ref.dtype), (species_idx,)
  )

  # Overwrite with available precomputed vmr.
  if vmr_fields is not None:
    for gas_idx, vmr_field in vmr_fields.items():
      vmr = jnp.where(species_idx == gas_idx, vmr_field, vmr)

  # Note: Skipping these checks for now. Cannot have these boolean checks inside
  # of a traced function.
  # if jnp.any(vmr < 0.0):
  #   raise ValueError('At least one volume mixing ratio (VMR) is negative.')
  # if jnp.any(vmr > 1.0):
  #   raise ValueError('At least one volume mixing ratio (VMR) is above 1.')

  return vmr


def _compute_relative_abundance_interpolant(
    lookup_gas_optics: AbstractLookupGasOptics,
    vmr_lib: LookupVolumeMixingRatio,
    troposphere_idx: Array,
    temperature_idx: Array,
    ibnd: Array,
    scale_by_mixture: bool,
    vmr_fields: dict[int, Array] | None = None,
    major_vmr=None,
) -> Interpolant:
  """Create an `Interpolant` object for relative abundance of a major species.

  Args:
    lookup_gas_optics: An `AbstractLookupGasOptics` object containing a RRTMGP
      index for all relevant gas species.
    vmr_lib: A `LookupVolumeMixingRatio` object containing the volume mixing
      ratio of all relevant atmospheric gases.
    troposphere_idx: An `Array` that is 1 where the corresponding pressure level
      is below the troposphere limit and 0 otherwise. This informs whether an
      offset should be added to the reference pressure indices when indexing
      into the `kmajor` table.
    temperature_idx: An `Array` containing indices of reference temperature
      values.
    ibnd: The frequency band for which the relative abundance is computed.
    scale_by_mixture: Whether to scale the weights by the gas mixture.
    vmr_fields: An optional dictionary containing precomputed volume mixing
      ratio fields, keyed by gas index, that will overwrite the global means for
      those gases that have a vmr field already available.

    major_vmr: Optional precomputed (species index, actual VMR) pairs for this
      band and state, independent of temperature corner and mixture scaling.

  Returns:
    An `Interpolant` object for the relative abundance of the major gas species
      in a particular electromagnetic frequency band.
  """
  if major_vmr is None:
    major_vmr = []
    for i in range(2):
      species = optics_utils.lookup_values(
          lookup_gas_optics.key_species[ibnd, :, i], (troposphere_idx,))
      major_vmr.append((species, get_vmr(lookup_gas_optics, vmr_lib, species, vmr_fields)))
  vmr_for_interp = [vmr for _, vmr in major_vmr]
  vmr_ref = [optics_utils.lookup_values(
      lookup_gas_optics.vmr_ref, (temperature_idx, species, troposphere_idx))
      for species, _ in major_vmr]
  # Defensive safe-divide for ``vmr_ref[1]`` (the second major species's
  # reference VMR).  All shipped rte-rrtmgp gas-optics tables have positive
  # ``vmr_ref`` entries (verified: dry air = 1.0, all real gases ≥ 1e-10),
  # but a future table or a manually-constructed lookup might have a zero
  # entry that would otherwise produce ``inf/NaN`` in this ratio and
  # propagate through the reverse-mode AD path.  See iter-5 commit for the
  # analogous fix on ``combined_vmr``.
  # coeff-ok: floor never hit — shipped tables have vmr_ref >= 1e-10 >> eps.
  vmr_ref_ratio = vmr_ref[0] / jnp.maximum(vmr_ref[1], _VMR_SAFE_DIV_EPS)
  combined_vmr = vmr_for_interp[0] + vmr_ref_ratio * vmr_for_interp[1]
  # Consistent with how the RRTM absorption coefficient tables are designed, the
  # relative abundance defaults to 0.5 when the volume mixing ratio of both
  # dominant species is exactly 0.  Use a safe denominator (``jnp.maximum``
  # against ``_VMR_SAFE_DIV_EPS``) so reverse-mode AD does not propagate NaN
  # gradients through the dead ``where`` branch when ``combined_vmr == 0``.
  #
  # **Use the same eps for the where condition** (``combined_vmr > eps``,
  # not ``> 0``): if combined_vmr is in (0, eps] the division
  # ``vmr_for_interp[0] / max(combined_vmr, eps) == vmr / eps`` and its
  # gradient ``1/eps ~ 1e30`` blow up.  Selecting the 0.5 fallback in
  # that regime keeps both forward and backward bounded.  This matches
  # the upstream Fortran branch ``col_mix > 2 * tiny(col_mix)``.
  safe_combined = jnp.maximum(combined_vmr, _VMR_SAFE_DIV_EPS)
  relative_abundance = jnp.where(
      combined_vmr > _VMR_SAFE_DIV_EPS,
      vmr_for_interp[0] / safe_combined,
      0.5,
  )
  interpolant = _mixing_fraction_interpolant(
      relative_abundance, lookup_gas_optics.n_mixing_fraction
  )
  if scale_by_mixture:
    interpolant.interp_low.weight *= combined_vmr
    interpolant.interp_high.weight *= combined_vmr
  return interpolant


def compute_planck_sources(
    lookup: LookupGasOpticsLongwave,
    planck_fraction: Array,
    temperature: Array,
    igpt: Array,
    sharpness: float = math.inf,
) -> Array:
  """Computes the Planck source for the longwave problem.

  Args:
    lookup: An `LookupGasOpticsLongwave` object containing a RRTMGP index for
      all relevant gases and a lookup table for the Planck source.
    planck_fraction: The Planck fraction that scales the Planck source.
    temperature: The temperature [K] for which the Planck source will be
      computed.
    igpt: The absorption rank (g-point) index for which the optical depth will
      be computed.

  Returns:
    The planck source emanating from the points with given `temperature` [W/m²].
  """
  ibnd = lookup.g_point_to_bnd[igpt]

  # 1-D interpolation of the Planck source.  Clip temperature to the
  # ``t_planck`` table range — extrapolation here is **catastrophic**
  # because ``totplnk(T) ∝ T**4`` and the linear interpolant produces
  # ``weight1*table[0] + weight2*table[1]`` with ``weight1 = 1 -
  # weight2``; for cold halo/mesospheric temperatures ``weight2 ≫ 1``
  # and ``weight1 < 0`` gives nonsense.  Upstream errors out on
  # out-of-range T; we clamp instead to stay differentiable.
  t_for_planck = _clip_to_table_range(temperature, lookup.t_planck, sharpness)
  interpolant = optics_utils.create_linear_interpolant(
      t_for_planck, lookup.t_planck
  )
  return planck_fraction * optics_utils.interpolate(
      jax.lax.optimization_barrier(lookup.totplnk)[ibnd, :],
      collections.OrderedDict({'t': lambda: interpolant}),
  )


# Every g-point is evaluated in one pass: the g-point-independent interpolation
# runs once per cell and every table read is a row gather over the g-point axis,
# as in the RRTMGP GPU kernels and jax-rrtmgp 537d97e.  ``optimization_barrier``
# on a table keeps XLA from constant-folding its reads into the kernels, which
# overflows the CPU LLVM-JIT code region and makes compiles pathologically slow.
_SIDES = ('interp_high', 'interp_low')


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _fan_out(x, n: int) -> tuple:
  """``n`` references to ``x``; reverse mode adds their cotangents in one reduction.

  With plain reuse, reverse mode adds the contributions of all bands one after the
  other and XLA's CPU backend fuses that chain, some 6000 operations, into one kernel.
  Below 33 columns this took 5 of the 6 min of a compilation (#3041).
  """
  return (x,) * n


@_fan_out.defjvp
def _fan_out_jvp(n, primals, tangents):
  # The transpose is a concatenation along the last axis, which XLA does not fuse when
  # it has more than eight operands.  A sum over a stack would become a chain again.
  (x,), (dx,) = primals, tangents
  row = jnp.broadcast_to(dx[..., None, :], (*dx.shape[:-1], n, dx.shape[-1]))
  return (x,) * n, tuple(jnp.split(row.reshape(*dx.shape[:-1], -1), n, axis=-1))


class _Cells:
  """Per-cell interpolation state shared by every g-point."""

  def __init__(self, lookup, vmr_lib, temperature, p, vmr_fields,
               sharpness=math.inf, tropo=None):
    """``tropo`` (0 lower, 1 upper) forces one branch of the tropopause split
    everywhere; ``None`` takes p <= p_ref_tropo per cell (the oracle)."""
    self.lookup, self.vmr_lib, self.vmr_fields = lookup, vmr_lib, vmr_fields
    self.temperature, self.p = temperature, p
    if tropo is None:
      self.tropo_idx = jnp.where(p <= lookup.p_ref_tropo, 1, 0)
    else:
      assert tropo in (0, 1), tropo
      self.tropo_idx = jnp.full(p.shape, tropo, dtype=jnp.int32)
    self.t_interp = optics_utils.create_linear_interpolant(
        _clip_to_table_range(temperature, lookup.t_ref, sharpness), lookup.t_ref)
    if tropo is None:
      self.p_interp = _pressure_interpolant(p, lookup.p_ref, self.tropo_idx)
    else:
      self.p_interp = _branch_pressure_interpolant(p, lookup.p_ref, lookup.p_ref_tropo, tropo)
    self._mix = {}
    self._major_vmr = {}
    self._minor_vmr = {}
    self._corners = {}
    self._groups = None

  def groups(self) -> list['_Cells']:
    """This state once per entry of ``_band_groups``; see ``_fan_out``."""
    if self._groups is None:
      names = ('temperature', 'p', 'vmr_fields', 't_interp', 'p_interp')
      leaves, tree = jax.tree.flatten([getattr(self, name) for name in names])
      n = len(_band_groups(self.lookup))
      groups = [copy.copy(self) for _ in range(n)]
      for group, copies in zip(groups, zip(*(_fan_out(x, n) for x in leaves))):
        vars(group).update(zip(names, tree.unflatten(copies)), _mix={}, _major_vmr={}, _corners={})
      self._groups = groups
    return self._groups

  def mix(self, ibnd: int, scale_by_mixture: bool) -> dict[str, Interpolant]:
    """Relative-abundance interpolant at each temperature corner of band ``ibnd``."""
    species_key = tuple(np.asarray(self.lookup.key_species)[ibnd].ravel().tolist())
    key = (species_key, scale_by_mixture)
    if key not in self._mix:
      if species_key not in self._major_vmr:
        pairs = []
        for i in range(2):
          species = optics_utils.lookup_values(
              self.lookup.key_species[ibnd, :, i], (self.tropo_idx,))
          pairs.append((species, get_vmr(self.lookup, self.vmr_lib, species, self.vmr_fields)))
        self._major_vmr[species_key] = pairs
      self._mix[key] = {
          side: _compute_relative_abundance_interpolant(
              self.lookup, self.vmr_lib, self.tropo_idx,
              getattr(self.t_interp, side).idx, ibnd, scale_by_mixture,
              self.vmr_fields, self._major_vmr[species_key])
          for side in _SIDES
      }
    return self._mix[key]

  def minor_vmr(self, gas: int) -> Array:
    """One fixed-species VMR per state; dynamic major species use a separate cache."""
    # The band groups share the cache, except for gases that vary with the state.
    key = (gas, id(self)) if gas in (self.vmr_fields or ()) else gas
    if key not in self._minor_vmr:
      self._minor_vmr[key] = get_vmr(
          self.lookup, self.vmr_lib, gas * jnp.ones_like(self.tropo_idx),
          self.vmr_fields).astype(self.temperature.dtype)
    return self._minor_vmr[key]


def prepare_interpolation(lookup, vmr_lib, temperature, p, vmr_fields):
  """Local hard-branch state shared by absorption and Planck/Rayleigh tables.

  Do not retain this state on a solver: its arrays may be tracers. Finite
  sharpness needs separate branch states and continues through `_tropo_blend`.
  """
  return _Cells(lookup, vmr_lib, temperature, p, vmr_fields)


def _interpolation_corners(table, cells, mix):
  """Share corner index packing and original weight products, never table rows."""
  shape = table.shape[:-1]
  cache = getattr(cells, '_corners', None)
  index_dtype = np.int64 if any(n > np.iinfo(np.int32).max for n in table.shape) else np.int32
  key = (id(mix), shape, index_dtype)
  if cache is not None and key in cache:
    return cache[key][1]
  corners = []
  normalized = {}
  for ts in _SIDES:
    t = getattr(cells.t_interp, ts)
    pressure = _SIDES if len(shape) == 3 else (None,)
    for ps in pressure:
      p = getattr(cells.p_interp, ps) if ps is not None else None
      for ms in _SIDES:
        m = getattr(mix[ts], ms)
        idx = (t.idx, p.idx, m.idx) if p is not None else (t.idx, m.idx)
        weight = t.weight * p.weight * m.weight if p is not None else t.weight * m.weight
        # Preserve scalar dynamic-slice and custom-dtype indexing paths. The
        # packed path is for the signed-integer array indices used by _Cells.
        if (all(getattr(i, 'ndim', 0) == 0 for i in idx)
            or not all(np.issubdtype(getattr(i, 'dtype', None), np.signedinteger) for i in idx)):
          corners.append((idx, weight))
          continue
        packed = []
        for i, n in zip(idx, shape):
          token = (id(i), n)
          if token not in normalized:
            # Match advanced indexing: normalize in the axis index dtype,
            # then convert to the signed index dtype selected from table shape.
            normalized[token] = jnp.where(i < 0, i + n, i).astype(index_dtype)
          packed.append(normalized[token])
        start = jnp.stack(jnp.broadcast_arrays(*packed), axis=-1)
        corners.append((start, weight))
  if cache is not None:
    # Retain the mix dictionary: even a temporary caller's identity stays live.
    cache[key] = (mix, corners)
  return corners


def _rows(table, cells, mix):
  # Prepare mutable local metadata before the pure rematerialized evaluation.
  return _interpolate_rows(table, tuple(_interpolation_corners(table, cells, mix)))


@jax.checkpoint
def _interpolate_rows(table, corners):
  """Recompute coefficient rows in reverse mode instead of retaining each one."""
  total = 0.0
  axes = tuple(range(table.ndim - 1))
  for start, weight in corners:
    if isinstance(start, tuple):
      row = table[start]
    else:
      row = jax.lax.gather(
          table, start, jax.lax.GatherDimensionNumbers(
              offset_dims=(start.ndim - 1,), collapsed_slice_dims=axes,
              start_index_map=axes),
          slice_sizes=(1,) * len(axes) + (table.shape[-1],),
          mode='promise_in_bounds')  # same forward/transpose mode as advanced indexing
    total = total + row * weight[..., None]
  return total


def _rows_tpm(table: Array, cells: _Cells, mix: dict[str, Interpolant]) -> Array:
  """Eight-corner interpolation of a ``(t, p, eta, n)`` table, ``(*cells, n)``."""
  return _rows(table, cells, mix)


def _rows_te(table: Array, cells: _Cells, mix: dict[str, Interpolant]) -> Array:
  """Four-corner interpolation of a ``(t, eta, n)`` table, ``(*cells, n)``."""
  return _rows(table, cells, mix)


def _band_groups(lookup) -> list[tuple[list[int], np.ndarray]]:
  """Bands sharing a key-species pair, hence interpolants, with their g-points."""
  key_species = np.asarray(lookup.key_species)
  lims = np.asarray(lookup.bnd_lims_gpt)
  by_pair: dict[tuple[int, ...], list[int]] = {}
  for ibnd in range(key_species.shape[0]):
    by_pair.setdefault(tuple(key_species[ibnd].ravel().tolist()), []).append(ibnd)
  return [
      (bands, np.concatenate(
          [np.arange(lims[b, 0], lims[b, 1] + 1) for b in bands]))
      for bands in by_pair.values()
  ]


def _in_gpt_order(pieces: list[Array], groups) -> Array:
  """Per-group ``(*cells, n)`` pieces as one ``(n_gpt, *cells)`` array."""
  order = np.concatenate([gpts for _, gpts in groups])
  return jnp.moveaxis(jnp.concatenate(pieces, axis=-1), -1, 0)[np.argsort(order)]


def _minor_band(lookup, cells: _Cells, molecules, ibnd: int) -> Array | None:
  """Minor optical depth of band ``ibnd``'s g-points; ``None`` if it has none."""
  lims = np.asarray(lookup.bnd_lims_gpt)
  width = int(lims[ibnd, 1] - lims[ibnd, 0]) + 1
  wdtype = cells.temperature.dtype
  vmr_fields = cells.vmr_fields
  if vmr_fields is not None and lookup.idx_h2o in vmr_fields:
    dry_factor = 1.0 / (1.0 + vmr_fields[lookup.idx_h2o].astype(wdtype))
  else:
    dry_factor = 1.0
  mix = cells.mix(ibnd, False)
  total = None
  for lower, table, n_minor, start, end, gases, density, scaling_gases, complement, shift in (
      (True, lookup.kminor_lower, lookup.n_minor_absrb_lower,
       lookup.minor_lower_bnd_start, lookup.minor_lower_bnd_end,
       lookup.idx_minor_gases_lower, lookup.minor_lower_scales_with_density,
       lookup.idx_scaling_gases_lower, lookup.lower_scale_by_complement,
       lookup.minor_lower_gpt_shift),
      (False, lookup.kminor_upper, lookup.n_minor_absrb_upper,
       lookup.minor_upper_bnd_start, lookup.minor_upper_bnd_end,
       lookup.idx_minor_gases_upper, lookup.minor_upper_scales_with_density,
       lookup.idx_scaling_gases_upper, lookup.upper_scale_by_complement,
       lookup.minor_upper_gpt_shift),
  ):
    first, last = int(np.asarray(start)[ibnd]), int(np.asarray(end)[ibnd])
    if first == n_minor:  # the table's empty-band sentinel
      continue
    if first < 0 or first > n_minor or last >= n_minor:
      raise ValueError(
          'minor absorber band limits must lie in [0, n) with n as the '
          'empty-band sentinel')
    table = jax.lax.optimization_barrier(table)
    side = None
    for i in range(first, last + 1):
      gas = int(np.asarray(gases)[i])
      scaling = cells.minor_vmr(gas)
      scaling = scaling * molecules / _M2_TO_CM2_FACTOR
      if int(np.asarray(density)[i]) == 1:
        # The physical temperature, not the clipped one: density scaling is a
        # real-physics relation outside the table, so minor optical depth does
        # not fully saturate at the table boundary.
        scaling = scaling * (_PASCAL_TO_HPASCAL_FACTOR * cells.p / cells.temperature)
        sgas = int(np.asarray(scaling_gases)[i])
        if sgas > 0:
          vmr = cells.minor_vmr(sgas)
          scaling = scaling * (
              1.0 - vmr * dry_factor
              if int(np.asarray(complement)[i]) == 1 else vmr * dry_factor)
      k0 = int(np.asarray(shift)[i])
      term = _rows_te(table[..., k0:k0 + width], cells, mix).astype(wdtype) * scaling[..., None]
      side = term if side is None else side + term
    if side is not None:
      in_side = cells.tropo_idx == (0 if lower else 1)    # p > p_ref_tropo for lower
      side = jnp.where(in_side[..., None], side, 0.0)
      total = side if total is None else total + side
  return total


def major_optical_depth_all_gpts(lookup, vmr_lib, molecules, temperature, p, vmr_fields=None,
                                 cells=None):
  """Major-species optical depth of every g-point, ``(n_gpt, *cells)``."""
  cells = cells or _Cells(lookup, vmr_lib, temperature, p, vmr_fields)
  kmajor = jax.lax.optimization_barrier(lookup.kmajor)
  groups = _band_groups(lookup)
  return _in_gpt_order(
      [(mol / _M2_TO_CM2_FACTOR)[..., None]
       * _rows_tpm(kmajor[..., gpts], c, c.mix(bands[0], True))
       for (bands, gpts), c, mol in zip(
           groups, cells.groups(), _fan_out(molecules, len(groups)))], groups)


def minor_optical_depth_all_gpts(lookup, vmr_lib, molecules, temperature, p, vmr_fields=None,
                                 cells=None):
  """Minor-species optical depth of every g-point, ``(n_gpt, *cells)``."""
  cells = cells or _Cells(lookup, vmr_lib, temperature, p, vmr_fields)
  lims = np.asarray(lookup.bnd_lims_gpt)
  groups = _band_groups(lookup)
  pieces = []
  for (bands, _), c, mol in zip(groups, cells.groups(), _fan_out(molecules, len(groups))):
    minors = []
    for b in bands:
      minor = _minor_band(lookup, c, mol, b)
      width = int(lims[b, 1] - lims[b, 0]) + 1
      minors.append(jnp.zeros(molecules.shape + (width,), temperature.dtype)
                    if minor is None else minor)
    pieces.append(jnp.concatenate(minors, axis=-1))
  return _in_gpt_order(pieces, groups)


def _tropo_blend(lookup, p, sharpness, fn):
  """``fn(tropo)`` across the tropopause split p <= p_ref_tropo.

  ``sharpness = math.inf``: ``fn(None)``, the oracle's per-cell switch.  Finite:
  both branches evaluated everywhere and blended by a centred C1 cubic in ln p
  of width S/sharpness, S = one p_ref interval in ln p; exactly one branch
  outside the band (the split is a value jump, measured up to 100 % per
  g-point).
  """
  if sharpness == math.inf:
    return fn(None)
  log_p_ref = jnp.log(lookup.p_ref)
  scale = jnp.abs(log_p_ref[1] - log_p_ref[0])
  w = smoothstep_cubic((jnp.log(lookup.p_ref_tropo) - jnp.log(p)) * (sharpness / scale) + 0.5)
  up, lo = fn(1), fn(0)
  return jnp.where(w >= 1.0, up, jnp.where(w <= 0.0, lo, w * up + (1.0 - w) * lo))


def optical_depth_all_gpts(lookup, vmr_lib, molecules, temperature, p, vmr_fields=None,
                           sharpness=math.inf, *, shared_cells=None):
  """Major plus minor optical depth of every g-point, ``(n_gpt, *cells)``."""
  def fn(tropo):
    cells = (shared_cells if tropo is None else None) or _Cells(lookup, vmr_lib, temperature, p, vmr_fields, sharpness, tropo)
    args = (lookup, vmr_lib, molecules, temperature, p, vmr_fields, cells)
    return minor_optical_depth_all_gpts(*args) + major_optical_depth_all_gpts(*args)
  return _tropo_blend(lookup, p, sharpness, fn)


def planck_fraction_all_gpts(lookup, vmr_lib, p, temperature, vmr_fields=None,
                             sharpness=math.inf, *, shared_cells=None):
  """Planck fraction of every g-point, ``(n_gpt, *cells)``."""
  def fn(tropo):
    cells = (shared_cells if tropo is None else None) or _Cells(lookup, vmr_lib, temperature, p, vmr_fields, sharpness, tropo)
    table = jax.lax.optimization_barrier(lookup.planck_fraction)
    groups = _band_groups(lookup)
    return _in_gpt_order(
        [_rows_tpm(table[..., gpts], c, c.mix(bands[0], False))
         for (bands, gpts), c in zip(groups, cells.groups())], groups)
  return _tropo_blend(lookup, p, sharpness, fn)


def rayleigh_optical_depth_all_gpts(lkp, vmr_lib, molecules, temperature, p, vmr_fields=None,
                                    sharpness=math.inf, *, shared_cells=None):
  """Rayleigh optical depth of every g-point, ``(n_gpt, *cells)``."""
  lower = jax.lax.optimization_barrier(lkp.rayl_lower)
  upper = jax.lax.optimization_barrier(lkp.rayl_upper)
  factor = 1.0
  if vmr_fields is not None and lkp.idx_h2o in vmr_fields:
    factor = 1.0 + vmr_fields[lkp.idx_h2o]
  groups = _band_groups(lkp)

  def fn(tropo):
    cells = (shared_cells if tropo is None else None) or _Cells(lkp, vmr_lib, temperature, p, vmr_fields, sharpness, tropo)
    pieces = []
    for (bands, gpts), c, column in zip(
        groups, cells.groups(), _fan_out(factor * molecules / _M2_TO_CM2_FACTOR, len(groups))):
      mix = c.mix(bands[0], False)
      tau = jnp.where((c.tropo_idx == 1)[..., None],
                      _rows_te(upper[..., gpts], c, mix),
                      _rows_te(lower[..., gpts], c, mix))
      pieces.append(column[..., None] * tau)
    return _in_gpt_order(pieces, groups)
  return _tropo_blend(lkp, p, sharpness, fn)

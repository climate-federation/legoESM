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

"""Utility functions for computing the optical properties of clouds."""

import collections
from typing import Callable, NamedTuple, TypeAlias

import jax
import jax.numpy as jnp

def _tiny(x=None):
  """Smallest normal value for the working dtype (float32 or float64)."""
  dtype = x.dtype if x is not None else jnp.float_
  return float(jnp.finfo(dtype).tiny)

from legoesm import constants
from legoesm.atmosphere.physics._shared import safe_divide
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_cloud_optics
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import optics_utils

Array: TypeAlias = jax.Array
Interpolant: TypeAlias = optics_utils.Interpolant
IndexAndWeight: TypeAlias = optics_utils.IndexAndWeight

_EPSILON = 1e-6
_KG_TO_G_FACTOR = 1e3
_M_TO_MICRONS_FACTOR = 1e6

# --- CAM6 ice-optics particle size (CAM cam_cesm2_1_rel_60, micro_mg2_0.F90:2795;
# micro_mg_utils.F90:126,128) ---
# CAM passes the ice optics ``deffi = effi*rhoi/rhows*2``: the PSD effective
# radius of bulk-density ice (rhoi = 500 kg/m^3, the density the M2005/MG2 ice
# PSD assumes) converted to the effective DIAMETER of solid ice
# (rhows = 917 kg/m^3 = ``constants.rho_ice``), which is what the RRTMGP ice
# table is indexed by (rte-rrtmgp v1.9 relabels that axis as diameter).
RHO_ICE_BULK_CAM_MG2 = 500.0  # [kg/m^3] CAM micro_mg_utils.F90 ``rhoi``


class LiquidSize(NamedTuple):
  """Droplet size for the CAM6 gamma-distribution liquid optics, carried in
  the liquid effective-radius argument: ``radius`` [m] = (mu + 3) / (2 lambda)
  and the shape ``mu`` of MG2's droplet distribution (CAM pbuf ``MU``).  The
  slope CAM calls ``LAMBDAC`` is recovered as (mu + 3) / (2 radius)."""
  radius: jax.Array
  mu: jax.Array


class IceSize(NamedTuple):
  """Ice size for the CAM6 Mitchell ice optics, carried in the ice
  effective-radius argument: ``radius`` [m] and ``cap_weight``, the fraction
  weight already in the ice path (CAM6 cld/cldfprime when snow shares the
  subcolumn), which scales the LW absorption-depth cap as for snow."""
  radius: jax.Array
  cap_weight: jax.Array


def _particle_size_interpolant(
    f: Array, lower_bnd: float, upper_bnd: float, n_size: int
) -> dict[str, Callable[..., Interpolant]]:
  """Creates effective radius interpolant based on desired number of points."""
  # Reference grid in ``f``'s working dtype.  A bare ``jnp.linspace`` defaults
  # to float64 under ``jax_enable_x64`` and, via the interpolation weights in
  # ``create_linear_interpolant``, would re-promote the cloud optical
  # properties to float64 on the ``compute_fp32`` path.  ``f.dtype`` is float64
  # on the default path -> byte-identical there.
  interp = optics_utils.create_linear_interpolant(
      f, jnp.linspace(lower_bnd, upper_bnd, n_size, dtype=f.dtype)
  )
  return collections.OrderedDict({'r': lambda: interp})


def compute_optical_properties(
    lookup: lookup_cloud_optics.LookupCloudOptics,
    cloud_path_liq: Array,
    cloud_path_ice: Array,
    radius_eff_liq: Array,
    radius_eff_ice: Array,
    ibnd: Array,
    absorption_only: bool = False,
    cloud_snow=None,
    mitchell_ice=None,
    cam6_liquid=None,
    mitchell_lw_cap_width=0.0,
    forward_fraction=False,
) -> dict[str, Array]:
  """Computes the optical properties of clouds from lookup tables.

  The optical depth, single-scattering albedo, and asymmetry factor are computed
  taking into account both the liquid and ice phase. The final optical depth
  is a simple sum of the optical depths of both phases. The final ssa is a
  a weighted sum (weighted by optical depth) of the ssa of both phases. The
  final asymmetry factor is also a weighted sum (weighted by ssa) of the
  asymmetry factors of both phases.

  Args:
    lookup: A `LookupCloudOptics` instance containing lookup tables for the
      extinction coefficient, the single-scattering albedo, and the asymmetry
      factor of condensates indexed by spectral band and effective radius of
      cloud particles.
    cloud_path_liq: The cloud liquid water path in each atmospheric grid cell
      [kg/m²].
    cloud_path_ice: The cloud ice water path in each atmospheric grid cell
      [kg/m²].
    radius_eff_liq: The effective radius of cloud droplets in each atmospheric
      grid cell [m].
    radius_eff_ice: The effective radius of cloud ice particles in each
      atmospheric grid cell [m], bulk-density (500 kg/m^3) PSD convention; the
      table coordinate is CAM6's solid-ice diameter ``2 r 500/917``.
    ibnd: The spectral band index.
    cloud_snow: ``None`` or ``(path [kg/m2], effective diameter [micron],
      MitchellIceOptics, fraction weight)``: CAM6 snow, added as a third phase
      with the Mitchell table (its bands are in RRTMGP order, so ``ibnd``
      indexes it).  ``path`` already carries the weight; the LW cap is taken
      before it, as in CAM.
    absorption_only: If True, return the absorption-only (no-scattering)
      properties RTE-RRTMGP computes for a ``ty_optical_props_1scl`` target
      (mo_cloud_optics_rrtmgp.F90:527-541): optical depth
      ``(tau_liq - tau_ssa_liq) + (tau_ice - tau_ssa_ice)``, ssa = g = 0.  This
      is the longwave cloud treatment of the RRTMGP reference configuration
      (examples/all-sky/rrtmgp_allsky.F90) and of CAM6 RRTMG LW.
    mitchell_ice: None (the RRTMGP ice table above) or a
      ``mitchell_ice_optics.MitchellIceOptics``: CAM6's Mitchell ice table
      (``icecldoptics = mitchell``) replaces the ice phase only, at the same
      solid-ice diameter before the RRTMGP clip (values outside the Mitchell
      grid take its end values, CAM's ``extrap_method_bndry``) and the same
      cloud mask; SW gives tau, tau*ssa, tau*ssa*g (delta scaling downstream,
      as for the RRTMGP table); LW gives the absorption optical depth
      min(path*lw_abs, 50), CAM's cap (cloud_rad_props.F90:654), smoothed over
      ``mitchell_lw_cap_width`` (0 = hard; KNOWN DIFFERENCE in
      mitchell_ice_optics.cap_lw_abs_od).  Band mapping RRTMG -> RRTMGP as in
      ``mitchell_ice_optics`` (band-to-band, user decision 2026-10-16).
    cam6_liquid: None (the RRTMGP liquid table above) or a
      ``cam6_liquid_optics.Cam6LiquidOptics``: CAM6's gamma-distribution
      liquid table (``liqcldoptics = gammadist``) replaces the liquid phase
      only.  ``radius_eff_liq`` must then be a :class:`LiquidSize`; the slope
      is (mu + 3)/(2 radius), same cloud mask as the RRTMGP table.  SW gives
      tau, tau*ssa, tau*ssa*g; LW the absorption depth path*k_abs (no cap, as
      CAM).  KNOWN DIFFERENCE from CAM6: CAM zeroes the optics where MG2 hands
      it lambda <= 0 (in-cloud water below 1e-18 kg/kg); here those cells are
      off through the cloud mask (path below 1e-9 kg/m2) instead.

  Returns:
  A dictionary containing:
    'optical_depth': The combined optical depth contribution from condensates.
    'ssa': The combined single-scattering albedo contribution from condensates.
    'g': The combined asymmetry factor contribution from condensates.
  """
  # Convert effective radius from meter to microns to conform to the lookup
  # tables. Default to the lower bound to prevent an out-of-range error when
  # interpolating. These default values will later be eliminated by the cloud
  # mask constructed below.
  # Using the name `size` because the lookup tables for RRTMGP use radius for
  # cloud liquid and diameter for cloud ice.
  liq_mu = None
  if isinstance(radius_eff_liq, LiquidSize):
    radius_eff_liq, liq_mu = radius_eff_liq
  ice_cap_weight = 1.0
  if isinstance(radius_eff_ice, IceSize):
    radius_eff_ice, ice_cap_weight = radius_eff_ice
  particle_size = [
      jnp.clip(
          _M_TO_MICRONS_FACTOR * radius_eff_liq,
          lookup.radius_liq_lower,
          lookup.radius_liq_upper,
      ),
      jnp.clip(
          _M_TO_MICRONS_FACTOR * radius_eff_ice
          * RHO_ICE_BULK_CAM_MG2 / constants.rho_ice * 2.0,
          lookup.diameter_ice_lower,
          lookup.diameter_ice_upper,
      ),
  ]

  # Create interpolant for cloud droplet effective radius.
  size_lower = [lookup.radius_liq_lower, lookup.diameter_ice_lower]
  size_upper = [lookup.radius_liq_upper, lookup.diameter_ice_upper]
  n_size = [lookup.n_size_liq, lookup.n_size_ice]

  interpolants = jax.tree.map(
      _particle_size_interpolant, particle_size, size_lower, size_upper, n_size
  )

  roughness = lookup.ice_roughness.value
  # optimization_barrier: keep XLA from CONSTANT-FOLDING the per-band slices of
  # the (constant) cloud-optics lookup tables into the kernel — that fold is
  # what tips the rrtmgp executable over the XLA-CPU LLVM-JIT code-region limit
  # when clouds are active (clear-sky rrtmgp compiles; the cloud path overflows)
  # and bloats GPU/TPU compile.  Identity at runtime -> answer-preserving.
  _ob = jax.lax.optimization_barrier
  ext_tables = (_ob(lookup.ext_liq)[ibnd, :], _ob(lookup.ext_ice)[roughness, ibnd, :])
  ssa_tables = (_ob(lookup.ssa_liq)[ibnd, :], _ob(lookup.ssa_ice)[roughness, ibnd, :])
  asy_tables = (_ob(lookup.asy_liq)[ibnd, :], _ob(lookup.asy_ice)[roughness, ibnd, :])
  # Convert cloud path to g/m² to conform to the lookup tables.
  cloud_path = (
      cloud_path_liq * _KG_TO_G_FACTOR,
      cloud_path_ice * _KG_TO_G_FACTOR,
  )

  # Boolean threshold cast directly to the field dtype — avoids
  # materialising two ``ones_like`` / ``zeros_like`` buffers per band
  # per radiation step (`nbnd × 2 × ncol × nlev` extra writes).
  cld_mask_liq = (
      cloud_path_liq * _KG_TO_G_FACTOR >= _EPSILON
  ).astype(cloud_path_liq.dtype)
  cld_mask_ice = (
      cloud_path_ice * _KG_TO_G_FACTOR >= _EPSILON
  ).astype(cloud_path_ice.dtype)
  cld_mask = (cld_mask_liq, cld_mask_ice)

  optical_props = []
  for interp, ext, ssa, asy, cld_path, mask in zip(
      interpolants, ext_tables, ssa_tables, asy_tables, cloud_path, cld_mask
  ):
    props = {}
    props['tau'] = optics_utils.interpolate(ext, interp) * cld_path * mask
    # Weight the ssa by the optical depth.
    props['tau_ssa'] = optics_utils.interpolate(ssa, interp) * props['tau']
    # Weight the asymmetry factor by the single-scattering albedo.
    props['tau_ssa_g'] = (
        optics_utils.interpolate(asy, interp) * props['tau_ssa']
    )
    optical_props.append(props)

  if mitchell_ice is not None:
    # Ice phase from CAM6's Mitchell table, at the solid-ice diameter before
    # the RRTMGP clip (end values outside the grid, CAM's boundary rule) and
    # on the same cloud mask.  LW is capped at 50 per band as in CAM
    # (cloud_rad_props.F90:654), by the shared band function.
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics import (
        mitchell_ice_optics as mio)
    # the loader keeps numpy (cached across traces); the band index is traced
    mitchell_ice = mio.cast_table(mitchell_ice, cloud_path_ice.dtype)
    d_ice = (_M_TO_MICRONS_FACTOR * radius_eff_ice
             * RHO_ICE_BULK_CAM_MG2 / constants.rho_ice * 2.0)
    path_i = cloud_path_ice * cld_mask[1]
    dt = cloud_path_ice.dtype
    if absorption_only:
      tau_i = mio.mitchell_band_lw_abs_od(
          mitchell_ice, ibnd, path_i, d_ice, ice_cap_weight,
          cap_width=mitchell_lw_cap_width).astype(dt)
      optical_props[1] = {'tau': tau_i, 'tau_ssa': jnp.zeros_like(tau_i),
                          'tau_ssa_g': jnp.zeros_like(tau_i)}
    else:
      optical_props[1] = dict(zip(('tau', 'tau_ssa', 'tau_ssa_g'), (
          x.astype(dt) for x in mio.mitchell_band_sw(
              mitchell_ice, ibnd, path_i, d_ice))))

  if cam6_liquid is not None:
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics.cam6_liquid_optics import (
        cam6_liquid_band_optics)
    if liq_mu is None:
      raise ValueError(
          "CAM6 gamma-distribution liquid optics need the droplet shape mu: "
          "pass radius_eff_liq as a LiquidSize(radius, mu)")
    t = cam6_liquid
    tdt = t.g_mu.dtype
    mask_l = cld_mask[0]
    dt = cloud_path_liq.dtype
    mu = jnp.where(mask_l > 0, liq_mu, t.g_mu[0]).astype(tdt)
    # Off cells read a slope of 0 (CAM's own "no cloud" value): zero optics.
    r_safe = jnp.where(mask_l > 0, radius_eff_liq, 1.0).astype(tdt)  # off cells: finite divide
    lamc = jnp.where(mask_l > 0, (mu + 3.0) / (2.0 * r_safe), 0.0)
    path_l = (cloud_path_liq * mask_l).astype(tdt)
    if absorption_only:
      tau_l = cam6_liquid_band_optics(t, path_l, lamc, mu, ibnd, lw=True).astype(dt)
      optical_props[0] = {'tau': tau_l, 'tau_ssa': jnp.zeros_like(tau_l),
                          'tau_ssa_g': jnp.zeros_like(tau_l)}
    else:
      tau_l, tau_w_l, tau_w_g_l = cam6_liquid_band_optics(
          t, path_l, lamc, mu, ibnd, lw=False)
      optical_props[0] = {'tau': tau_l.astype(dt), 'tau_ssa': tau_w_l.astype(dt),
                          'tau_ssa_g': tau_w_g_l.astype(dt)}

  if cloud_snow is not None:
    # CAM6 snow (radiation.F90:969-993, 1057-1067): Mitchell optics at the
    # snow diameter, summed with the cloud's tau, tau*w and tau*w*g.  CAM
    # weights each part by its fraction over cldfprime; the caller has put
    # those weights into the paths, so the sum here is the same thing.  LW:
    # Mitchell's absorption optical depth, capped at 50 per band IN CLOUD
    # (:654) before the weight.
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics import (
        mitchell_ice_optics as mio)
    snow_path, snow_d_eff, snow_table, snow_weight = cloud_snow
    if absorption_only:
      snow_abs = mio.mitchell_band_lw_abs_od(
          snow_table, ibnd, snow_path, snow_d_eff, snow_weight)
    else:
      s_tau, s_tau_w, s_tau_w_g = mio.mitchell_band_sw(
          snow_table, ibnd, snow_path, snow_d_eff)
      optical_props.append(
          {'tau': s_tau, 'tau_ssa': s_tau_w, 'tau_ssa_g': s_tau_w_g})

  if absorption_only:
    liq, ice = optical_props
    tau_abs = (liq['tau'] - liq['tau_ssa']) + (ice['tau'] - ice['tau_ssa'])
    if cloud_snow is not None:
      tau_abs = tau_abs + snow_abs
    zero = jnp.zeros_like(tau_abs)
    return {'optical_depth': tau_abs, 'ssa': zero, 'asymmetry_factor': zero}

  combined_props = jax.tree.map(lambda *xs: sum(xs[1:], xs[0]), *optical_props)
  # AD-safe denominators (restored from commit 59407953 after AIMIP-#312
  # merge reverted it).  The previous ``safe_tau = jnp.maximum(tau, tiny)``
  # pattern is forward-safe but NOT backward-safe under fp64: the local
  # VJP ``-num/denom**2`` evaluates ``denom**2 = tiny**2 = 4.8e-616`` which
  # underflows to 0, so ``-num/0 = NaN`` propagates via JAX's where-
  # backward (both branches are differentiated; the inactive branch's NaN
  # cotangent multiplies a zero mask to give 0*inf = NaN).  ``safe_divide``
  # uses ``where(mask, denom, 1.0)`` so the inactive denom is exactly 1.0
  # (no underflow on square), keeping backward finite.  Pinpointed via
  # ``jax.checkify(nan_checks)`` on AMIP+RRTMG reverse-mode AD.
  out = {
      'optical_depth': combined_props['tau'],
      'ssa': safe_divide(
          combined_props['tau_ssa'], combined_props['tau'],
          eps=_EPSILON, fill=0.0,
      ),
      'asymmetry_factor': safe_divide(
          combined_props['tau_ssa_g'], combined_props['tau_ssa'],
          eps=_EPSILON, fill=0.0,
      ),
  }
  if forward_fraction:
    # CAM6 (cloud_rad_props.F90 tau_w_f): each phase's own g**2, weighted by its scattering
    peak = sum(p['tau_ssa_g'] * safe_divide(p['tau_ssa_g'], p['tau_ssa'], eps=_EPSILON, fill=0.0)
               for p in optical_props)
    out['forward_fraction'] = safe_divide(peak, combined_props['tau_ssa'], eps=_EPSILON, fill=0.0)
  return out


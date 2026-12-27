# Aerosol optics: approved B15 and B16

Production AMIP explicitly selects aerosol delta-scaling. The RRTMGP leaf
configuration defaults to on. The generic experiment default remains off because
non-RRTMGP schemes cannot consume it; the production YAML supplies the choice.
The AMIP/coupled CLI accepts both enabling and disabling overrides.

`amip_cam6_bulk_aerosol.yaml` reuses the campaign's bulk-optics implementation
(9a75839c7d, lane restriction from b539735ef4), not its other physics changes.
This is a bulk approximation to modal aerosol, not a MAM4 modal port. The
explicit selectors choose climatology, stratospheric serial/cyclic handling,
chemical tropopause cut, property tables, delta-scaling and smoothing widths.
It is available on the MPAS/column driver; other driver lanes refuse it.
It replaces the external aerosol in radiation only; the CCN proxy retains its
existing forcing. No aerosol prognostic mass or new tracer is introduced.

The shared readers provide vertical mass profiles; the optics supply per-band
SW extinction, scattering and asymmetry, plus LW absorption. In the campaign
source, the fourth SW moment sums each species' forward peak. The bulk helper
uses that moment before mixing; each call explicitly disables a second scaling
in the solver, including clear-sky and optical-field outputs.

The reference used by the existing fixtures is the CESM 2.2.2 translation at
`cesm-jax-28bac06-run/cesm_jax/cam/physics/aer_rad_props.py`: humidity index
23–29, species moments 49–75, SW accumulation 78–103, LW accumulation 106 onward.
This fixture comparison validates that translation, not a newly executed CAM
Fortran simulation. Existing smooth-cap per-case gaps and hard-limit checks are
retained. Negative humidity extrapolation and the difference from CAM's
Rayleigh-plus-aerosol mixture delta-scaling remain documented in the module.

Budget: prescribed optics do not update atmospheric mass, water or momentum.
Delta-scaling subtracts the identical forward moment from extinction and
scattering, preserving absorption and transport optical depths to round-off.
The independent optical-moment tests carry that conservation claim; the
TOA minus surface minus column-heating check additionally checks flux routing,
but is derived from the flux divergence and cannot independently prove optical
absorption conservation. Longwave aerosol is a pure absorption optical depth.

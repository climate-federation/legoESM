# Prescribed land boundary: approved B43–B57 contract

The native MPAS AMIP lane accepts `land_prescribed_channels: ts`, `ts_lh`,
or `ts_fluxes`; `off` retains the ordinary surface path. The file, land
fraction provenance and positive `land_prescribed_z0_m` must be explicit.
Temperature-only mode also requires explicit `land_beta` (including 1.0 if
saturated land is intended). Elsewhere an unspecified beta retains the
previous saturated behavior. Every mode needs a turbulence kernel accepting
surface fluxes, radiation, and an active SST forcing anchor. Multilayer/slab
land cannot run concurrently. `ts_lh` retains its refusal with the independent
`T_sfc_ocean` option. Ice-sheet sensible replacement requires explicit True;
None does not auto-enable it. The prescribed production deck selects True
explicitly and retains 0.0024 m snow roughness; the generic prescribed-land
MOST roughness is explicitly 0.1 m. These values are choices, not a skill claim.

## Exchanges and accounting

The shared land-tile MOST law sees the land skin and humidity, not the
cell-blended surface. The ocean/ice law sees the unlapsed non-land anchor.
Each stress/heat/water flux enters its area fraction exactly once. The glacier
sensible-heat law sees its own prescribed skin and saturation humidity. The
radiating boundary uses the shared emitted-energy blend. With scalar gray
emissivity, the same blend is represented by its fourth-power equivalent
surface temperature; other backends receive
the radiating pair: water and ice at `sfc_emissivity` and `emissivity_ice`, land
at `emissivity_land`, used also by the external account.
The account takes the land's share, in proportion to emissivity times T^4, of the
emission the radiation solver actually used, so tile net longwave sums to the
solver's net even where its Planck tables depart from sigma T^4 (up to 4e-4).
Land shortwave is one minus the land albedo times the downwelling flux; an
all-land cell books the solver's own net, and in mixed cells the prescribed sea
holds the remainder.
`ecrad_ifs` is refused: it updates surface fluxes between full radiation calls,
and the account has no land share of those updates.

Prescribed latent heat converts to water with `surface_latent_heat`: L_s on
frozen surfaces, L_v on liquid surfaces. **KNOWN DIFFERENCE:** frozen fraction
is inferred as `(1-tanh((T-T_freeze)/width))/2`, with a 1 K production width;
width zero recovers the hard freezing switch. The smooth convention preserves
differentiability and uses the same latent heat for water conversion and its
external source account. Fixture tests pin the per-case water difference and
check gradients. At [240 K, T_freeze-0.5 K, T_freeze+0.5 K, 300 K], the
relative water differences from the hard convention are [0, +0.03258642995,
-0.03476262006, 0] (synthetic fixtures); this is not an ERA5 snow-cover reconstruction.

There is no invented land store. Every step accumulates actual land E, P,
sensible heat, latent heat, net absorbed radiation and opposite stress impulses
in an explicit external-reservoir ledger. Positive reservoir gains are P-E,
R-SH-LH and minus the stresses applied to the atmosphere. Entries are kg/m²,
J/m² and Pa s per **grid** area; land fraction is already included. The saved
`external_prescribed_land_budget_{startstep}_{endstep}[_rankN].npz` includes owned-cell areas.
Multiply by these areas to integrate; do not include halo cells. Each run/link
records its own interval (the ledger is not a prognostic restart store).
Step-bounded filenames retain prior link accounts when a continuation starts
at a later step in the same output directory.
Turbulence exports its actual selected land exchanges through the common MPAS
surface-diagnostic contract, rather than the ledger inferring them from a
cell-mean latent heat. Radiation uses that step's land skin/albedo and the
exported downwelling fields (held between radiation calls).

## Forcing geometry and file compatibility

Regenerate old boundary files. A file must contain static `land_fraction`
[units `1`], `ts` [`K`], `hfss` and `hfls` [`W m-2`, `positive=up`], and
optionally `albedo` [`1`]. Existing exact units, [0,360) longitude, 2–12
ordered noleap-year records and finite/range checks remain in force.

The ERA5 files are on the reduced Gaussian N320 grid, which CDO `remapcon`
refuses. The builder first expands each row to the regular N320 grid with
`setgridtype,regularnn` (nearest point, so a value stays paired with its own
land fraction). This is a sampling step, not an exact remap: for 1979 the file
holds 0.020 % less land area than the native grid. It then multiplies by the
native lsm **before** CDO `remapcon`, carries the remapped land fraction, and writes per-land-area means.
Zero-land source pixels never enter a land numerator. Fields on fractional
source pixels are interpreted as values on their land portion; this does not
reconstruct unavailable subpixel ERA5 tile fluxes. Temperature/albedo use normalised
land-masked bilinear interpolation; gaps use nearest valid land samples.
Fluxes use shared source-area deposition weights: each source cell is split
8 x 8, and each part's land integral is assigned to its nearest target land
centre, then divided by target land area. Whole source cells are not enough on
the production mesh, whose spacing matches the 1-degree file: 5 % of interior
land cells received no flux, and a uniform field had 39 % rms error, against
1.8 % when split (both measured with a CLM land fraction standing in for the
ERA5 one). With the rebuilt 1979-1998 file itself, none of the 3688 interior
land cells is without flux in July; against bilinear sampling of the same file the rms
difference is 0.99 W/m2 (sensible) and 0.88 W/m2 (latent), at most 9.1 W/m2.
Cells with under 5 % land can receive per-land fluxes far outside the source
range (up to 2828 W/m2, because the land areas of file and mesh differ there);
weighted by land fraction this is at most 11 W/m2 of the cell.
`test_flux_remap_is_locally_uniform_when_spacings_match` guards the local error. This conserves signed integrals to arithmetic roundoff, independently
of mismatch between source and target land areas. It is a **first-order point
catchment approximation**, not exact polygon overlap or a constant-preserving
interpolant. Uncovered target land catchments receive zero flux. Do not infer
local coastal accuracy from global integral closure. Global remap and glacier
mask construction precede MPI slicing; owned land fractions are collected from
all ranks, including ocean-only ranks.

Daily forcing refresh remains before the first step of its own date, including
midnight restarts. The approved 5e-3 K state-remap and 1e-6 relative fp32 driver
fixture tolerances do not replace fp64 roundoff closure checks. Existing
sftlf>=99.9% and Antarctic/Greenland boxes label subset diagnostics only; they
exclude coasts and do not certify a global budget. No new climate skill or
ice-sheet mean-flux benefit is established by these changes.

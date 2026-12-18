# Research disposition of B59–B61 (owner-approved 2026-12-16)

PR #1698 remains research / do-not-merge. Production selectors and generic
parameter defaults are unchanged. No global or per-PFT tuned kphio is shipped.

## B59: explicit dry-site card, generic default debt remains open

`config/lmip/params_phydro_dry_sites.yaml` selects `gplant_mol=1e-3` and
`minlwp_mpa=-1`. It uses the existing registry-qualified params layer; it does
not itself activate the P-model or P-hydro. Reproduce the approved dry-site
arm through the existing driver (replace the input/output placeholders):

```bash
python scripts/run/run_ec_site.py \
  --driver-nc <gapfree-SITE-driver-v2.nc> --out <output-directory> \
  --mode prognostic --soil auto --select-best-year \
  --canopy-stomatal-model medlyn --canopy-capacity-scheme p_model \
  --canopy-g1-source p_model --transpiration-stress phydro \
  --params config/lmip/params_phydro_dry_sites.yaml
```

Scope is the previously screened US-SRM, US-Whs, US-Ton, US-Var and FR-Pue
panel, with its existing masks/objective/windows; this is a regime-specific
research card, not held-out global adoption evidence. The preregistration and
previous campaign results remain in `pmodel_kphio_beta_calibration_prereg.md`.
The generic hydraulic default's reported dry-site defect stays OPEN pending
wider evidence. B59 expressly chose to retain it rather than move production
or generic research defaults. The old recommendation at the end of that
preregistration is superseded by this owner decision.

## B60: light conventions before further degrees of freedom

Global kphio/beta scope and defaults are retained; per-PFT fitting is deferred.
The matched-leaf check is pre-registered in
`pmodel_light_convention_prereg_1698.md`. Its independent scalar oracle extends
`tests/land/unit/test_p_model_faithful.py`, reusing the existing host temperature
responses and the public gross-assimilation kernel. This is a mechanism test,
not another fit on the failed held-out panel.

Source audit, with active paths:

- rpmodel [083f1ebd, R/rpmodel.R:404–439](https://github.com/geco-bern/rpmodel/blob/083f1ebd999775a797b55fd954d312f1b593db1d/R/rpmodel.R#L404)
  multiplies fAPAR by PPFD, then scales Vcmax and Jmax by that absorbed light;
  its gross light-limited carbon rate uses a rectangular hyperbola.
- `land/multilayer_land.py`, the `state.pmodel_acclim is not None` branch,
  advances the daytime PPFD mean from the shared shortwave PAR split and
  `PAR_W_TO_UMOL`; it does not apply the canopy absorption integral there.
- `land/surface_scheme/two_leaf_canopy.py`, `capacity_scheme == 'p_model'`,
  replaces leaf-top capacities and the Jmax ratio; the selected radiation
  scheme subsequently supplies canopy-integrated absorbed PAR and capacity
  integrals to the host kernel. These have different area bases from the
  single-leaf check; field equivalence cannot be inferred from that check.
- `land/canopy/photosynthesis.py`, `c3_assimilation`, uses
  `I_PSII=0.5*0.85*APAR`, nonrectangular electron transport (theta=0.7),
  division by four, then two co-limitations. Its low-light carbon coefficient
  is therefore 0.10625 per absorbed photon before biochemical limitation.
  The P-model temperature-dependent phi0 has another coefficient. This is
  a structural difference, not evidence that a PPFD unit conversion is wrong.

Do not treat the documentation's incident-light effective-kphio convention as
proof that the coupled host assimilation reproduces rpmodel gross GPP.
No physics correction is authorized from an arithmetic ratio alone.

## B61: approved observations, access preflight

Use the established CRU-JRA v2.5 CLM streams and ILAMB FLUXCOM/GBAF sources.
The current `scripts/data/download_lmip_data.sh` now supports a public CESM
inputdata mirror when glade is absent: the old assertion that forcing staging
is glade-only is stale. Its c20241231 build differs from the default glade
c20260129 path; matching nominal v2.5 filenames does not prove byte-equivalent
forcing. Provenance must be checked before a controlled scoring comparison. A read-only HEAD request to the script's exact 2005
Solr URL succeeded on 2026-12-18 (HTTP 200); it does not certify full data
availability, integrity or a usable scoring run. No multi-GB download launched.

The local account's noninteractive Derecho SSH attempt failed authentication;
/glade is not mounted here. The documented ILAMB archive is unavailable.
The nearby local CRU-JRA v4 archive is a different dataset version and is not
substituted. Observational scoring remains BLOCKED until the approved archive
is accessible under an authorized account or staged with provenance and a
scoped run budget. No new observational/global skill claim is made.

## Budgets and review boundary

The card changes parameter values only when explicitly selected. The new
matched-leaf diagnostic predicts parameters and instantaneous carbon rates;
it advances no mass, energy or momentum inventory. Local integration of main
retains its soil-water conversion, layered snow, snow latent heat, thermal
node, canopy cache and surface-energy changes alongside the research state.
Existing closure and driver tests are the required merge checks. Claude and
GLM review is deferred to the campaign's next stage, as the unit brief directs.

## B60 registered synthetic result (2026-12-18; review pending)

All nine matched-leaf cases satisfy both capacity-oracle pins at relative
1e-9; the whole faithful module reports `19 passed`. Halving photon input in
the tested capacity implementation makes all nine new cases fail. This
refutes the preregistered narrow factor-of-two transcription hypothesis on
this matched leaf basis; it does not establish a ground/leaf-area equivalence.

The host/reference gross-rate ratios are 0.8223873541 (15 C), 0.8607819203
(25 C), and 0.8691839296 (35 C), at each of the three registered photon inputs.
The low-light coefficient ratios vary with temperature: 2.1455623183,
1.8841740156, and 1.8414429252, respectively. These are per-case law comparisons
with shared kinetics and the documented smooth guards, not outputs from an
executed R model. The reference is the Wang17 rectangular electron-transport
law; the host retains its nonrectangular law and two co-limitations. All
per-case values are printed by `test_light_convention_matched_leaf` and the
external campaign artifacts contain their CSV and plot. No observations enter
this check. Field bias attribution and ground/leaf light accounting remain
unresolved; these numbers authorize no global or per-PFT retuning.

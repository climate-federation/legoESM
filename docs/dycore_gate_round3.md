# PR 2750 round 3: registered checks (2026-12-22)

User-authorized votes: None-valued settings omitted (3-0); hail dry comparison
10x measured (3-0); 19 probe identities including NH cube (3-0); eight direct
pins with source causes (2-1); canonical Tier-2 re-freeze of 48 PASS cases (3-0).
No production physics edits, push, GitHub, rebase, amend, force or hook skipping.

## Before running

Merge of local origin/main d9e316a685 into round-2 631a221dca completed
without conflicts. Compare 50963910df (exact archive) against merged source
with the supplied env.sh, setpp and interpreter, fp64 CPU, identical probe
decks. Every pytest/model run uses sbatch account bb1596, partition compute,
exclusive, short time limits and printed legoesm.__path__.

Record each of 19 probes' raw sampled state arrays, diagnostic integrals,
max drifts and final variant. CONFIRM unchanged computations only on byte-equal
arrays and equal finite integrals; nonfinite ungated energy remains unmeasured.
REFUTE equality on any difference. Changed ocean values require named upstream
source attribution (#2993 fixer / #3021 default) and must remain within the
original mass/energy limits; no limit rises. NH cube retains its historical
stored numbers and limits regardless of historical last-bit differences.
Any direct wrapper/factory pin whose changed source touches dry dynamics is
held, not updated. Six config digests require a written source-change cause.

Check every atmosphere dycore, matrix runner and core/grid diff since
631a221dca, including shared callees and branch reachability. Reuse round-2
outputs only where no changed computation is reached; otherwise run affected
original quick cases. In particular merged MPAS-NH horizontal acoustic changes
are reached by all three icosahedral NH cases: rerun TC1/TC2/TC3 unchanged.
Do not repeat or re-freeze the failed icosahedral hydrostatic/amip/hybrid case.
Do not cancel Claude's ab_* jobs.

Use scripts.matrix.dycore_gate.build_grid_entry and freeze_identity (canonical generators) on PASS artifacts, and record every
old/new field in scratch round3/matrix_values.json. Canonical existing budget
rule remains 1.25x, upward two-significant-digit rounding, 1e-12 floor;
retain tighter limits where applicable. Latlon rest_state_topo energy stays
at 1e-12 and red; no model fix. Preserve every nonselected grid and failed
AMIP entry. Changed dry TC2 energy cannot erase its independent true-energy
gate. Final acceptance is the full tests/dycore_gate exact summary line;
list every remaining failure, never declare a red gate passing.

Artifacts and short final report live at
/scratch/b/b381103/issue_logs/campaign_2026-12-14/i2750/round3/.

## Registered ocean attribution control, before running

The old/merged comparison found raw differences in all four ocean probes.
To distinguish #3021 from the other merged ocean change (#2993), repeat only
these four probes in an exact merged-source archive with only vertical.py
and ocean_model_mpas.py restored to their pre-#3021 blobs (c49571421e^1).
All other model source remains merged, including #2993. CONFIRM #3021 as
sufficient for the observed differences only if this arm restores byte-equal
old-source raw arrays and finite integrals for each affected probe. Otherwise
REFUTE sole attribution and retain the combined #2993/#3021 attribution until
resolved; never raise a probe limit or patch the production model.

## Corrective precision registration, before repeated source runs

The full-suite run at abab690a0c exposed a harness defect: standalone
atmosphere probes only promote states, while their Voronoi meshes had been
constructed under the default fp32 policy. Only the ocean probes explicitly
enter their own fp64 context. Main #3029 makes pytest_configure set fp64 before
collection, so its ICON/MPAS atmosphere results differ from those standalone
runs. Do not bind a fingerprint to the mixed-policy measurement or change any
physical limit to hide this. The earlier standalone atmosphere comparison is
superseded as an fp64-oracle claim; its original artifacts remain for audit.

Repeat the same 19 old (50963910df archive) and merged probes, setting
PrecisionPolicy.fp64() BEFORE importing the probes, grid modules or model
classes. Print the actual policy as well as legoesm.__path__. Same supplied
interpreter/env, same decks and limits, same exclusive bb1596 compute jobs.
CONFIRM the context diagnosis if these merged arrays and finite integrals match
the already-running full-suite observations, including their initial integrals;
REFUTE it on any difference. For old-vs-merged source, re-apply the original
byte-equality/finite-drift criteria; name every responsible upstream PR and
retain every stored probe number/limit. Ocean #3021 attribution control remains
valid because those probes already forced fp64 internally. No atmosphere,
ocean or mesh production source is changed by this correction.

## Corrected FP64 result

The repeated 19-source-pair measurement compares 2,644 raw arrays: 14 cores
are byte-identical; only NH MPAS (#3028) and the four oceans (#3021) change.
All five changed-source drifts are within their unchanged limits. All 19
merged outputs and finite integrals match the first full-suite observer
exactly. Seven atmosphere identities are corrected to this construction policy.
All historical numbers, decks and limits remain untouched. The unchanged-source
SW MPAS probe now exposes energy drift 6.761155055200225e-12 against its original
3e-12 cap; rebinding its identity does not waive that failure. PE latlon, PE
MPAS, SW latlon and SW MPAS expose historical initial-integral mismatches.
The earlier mixed-policy atmosphere claim is superseded, not erased.

## Registered NH-MPAS attribution control

To strengthen the #3028 attribution after review, run only the NH-MPAS probe
in a merged-source archive with the compressible_euler_mpas.py changes from
1f6c8b3c79 and 02f1999564 reversed, retaining later option plumbing. Use the
same full-FP64-before-import launcher and deck. CONFIRM attribution only if
all 132 sampled state arrays and finite diagnostic integrals exactly restore
the old-source FP64 arm; otherwise withdraw sole attribution. No changed cap,
reference or production model source. This control does not repeat matrix or
AMIP jobs. Historical measured numbers are archival: checks.py compares live
drifts to the explicit caps, not to the stored measured drift or its notes.

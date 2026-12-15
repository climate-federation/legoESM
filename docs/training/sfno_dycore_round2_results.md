# SFNO round-2 results — provisional / unreviewed

Owner-authorized scope completed: V4, coverage CPU float64 control, paired
bootstrap on all five sets, q-axis scientific notation and comparison export.
No generation, medium training, PR, push or physics/default changes.

## Fixed saved-model comparison

A: no-shift epoch_0059.eqx (60 completed epochs). B: shifts epoch_0041.eqx
(42 completed epochs). Training sample mixture and normalization differ.
Both use the unchanged evaluator, single inference precision, Gaussian
384 × 768 grid, 3 h, identical finite input/target support and area weights.
The base set is A's exact 23 validation starts; each shifted set has 23 starts.
Sealed run copies contain exactly one pinned checkpoint. Sealed data views
use symlinks; CPU content hashes proved every source file unchanged before
and after scoring. Original run files were not edited.

Only fresh scores enter this figure and the bootstrap. This describes saved
models, not a causal augmentation ablation. Shifted sets measure robustness;
they are in-distribution for B and out-of-distribution for A. All scientific
interpretation still requires independent Claude + GLM review.

## Numbers

Whole-start paired bootstrap: 10,000 resamples, seed 20261215, pooled weighted
RMSE recomputed for each draw, central percentile 95% intervals. Differences
are B − A. These are pointwise intervals with no multiplicity correction.
All rows below have N=23; full 395-channel tables are in the artifact directory.

| Set | Channel [unit] | A RMSE | B RMSE | B − A | 95% paired interval |
|---|---|---:|---:|---:|---|
| new_validation | ps [Pa] | 70.4166126 | 71.2937517 | 0.87713907 | [-0.195339763, 1.91089216] |
| new_validation | z500 [m] | 5.82642659 | 5.9562371 | 0.129810511 | [0.0301719742, 0.223882097] |
| new_validation | t500 [K] | 0.446777142 | 0.457402742 | 0.0106256007 | [0.00900813056, 0.0122066638] |
| val_dTm4 | ps [Pa] | 125.784899 | 74.1548915 | -51.6300079 | [-53.809015, -49.5475734] |
| val_dTm4 | z500 [m] | 12.2979766 | 6.13760932 | -6.16036733 | [-6.39494426, -5.92344744] |
| val_dTm4 | t500 [K] | 0.454183732 | 0.454719529 | 0.00053579778 | [-0.00128220011, 0.00237834522] |
| val_dTm2 | ps [Pa] | 87.3239094 | 71.897578 | -15.4263315 | [-16.9603861, -13.9637921] |
| val_dTm2 | z500 [m] | 7.96005079 | 5.96642177 | -1.99362903 | [-2.15207757, -1.83893375] |
| val_dTm2 | t500 [K] | 0.446764477 | 0.454797122 | 0.0080326451 | [0.00640158968, 0.00969214582] |
| val_dTp2 | ps [Pa] | 90.4526917 | 72.4491755 | -18.0035162 | [-20.0551231, -15.9932614] |
| val_dTp2 | z500 [m] | 8.33757479 | 6.12351367 | -2.21406112 | [-2.38901426, -2.03245316] |
| val_dTp2 | t500 [K] | 0.456497418 | 0.463094719 | 0.00659730033 | [0.00476213854, 0.00845319569] |
| val_dTp4 | ps [Pa] | 132.494511 | 75.8749785 | -56.6195327 | [-59.6346241, -53.5348701] |
| val_dTp4 | z500 [m] | 13.2376843 | 6.51600694 | -6.72167733 | [-6.97477181, -6.45403646] |
| val_dTp4 | t500 [K] | 0.480540639 | 0.473570885 | -0.00696975332 | [-0.00963866306, -0.00416786581] |

For these saved models on the base set, B has higher z500 and t500 RMSE;
their pointwise paired intervals exclude zero. The surface-pressure interval
includes zero. B has lower z500/ps RMSE on all four shifted sets. This does
not establish general superiority or identify the cause of the z response.
No z-minus-ps diagnostic or error-map investigation was authorized here.

## Coverage and instrument checks

All five sets reproduce raw surface-pressure coverage 1.000079075495402
with the evaluator's float32 broadcast reduction accumulated in float64.
Changing only the latitude-weight dtype to float64 gives 1.0 in all five
sets. Every missing-cell control reduces coverage by the expected normalized
nonzero cell weight. This supports reduction precision as the source of the
coverage excess in this control. Original coverage and RMSE are retained;
no clamp, metric correction or evaluator change was made.

Captured per-start sums reconstruct every current aggregate score at
rtol=1e-12, atol=0; exact paired support/persistence and source-content checks
pass. The plotter accepts all five sets and exports 395 rows with no withheld
row. q axes use scientific notation in the original kg/kg units; PNG inspected.
Base z500 and t500 rows were spot-checked against the raw source JSON.

Historical replay is NOT fully reproduced. Of nine available strict
comparisons, four fail rtol=1e-12, atol=0: A/dTm4, B/dTm4, B/dTm2, A/dTp2.
All nine historical persistence comparisons are exact. Channel differences,
old/new values and hashes are preserved in checks.json. Largest of those
surface-pressure differences is 0.0002670809751634806 Pa (B/dTm2); cause is
UNEXPLAINED. B's legacy 31-start base result is excluded entirely.
The post-run change from stopping on legacy mismatch to separately retaining
its FAILED status is explicitly registered in the protocol, not a passed gate
or a relaxed tolerance. Round-2 reviewers must disposition this deviation.

## Receipts and artifacts

- Protocol and original observer committed before jobs: a65e0ea472.
- Final analysis source: 9d14d115d2; evaluator source unchanged from c59ab89cf9.
- CPU preparation 29753536: COMPLETED 0:0, 11:08; 7 tests passed in 22.17 s.
- ONE GPU job 29753546: COMPLETED 0:0, 13:38; ten 23-start evaluations.
- CPU 29753774: FAILED 1:0, 1:08; caught control's premature fp32 division.
  Fixed exact accumulation order in 86816d8677, with a planted 6/7 regression.
- CPU 29754030: FAILED 1:0, 2:31; 8 tests passed, then strict legacy replay failed.
- CPU 29754144: COMPLETED 0:0, 6:21; `8 passed in 10.15s`, 395 bootstrap rows,
  395 matched comparison rows, no withholding; both completion markers checked.
- No broader physics tests: evaluator, trainer and model code unchanged.
- No automated dual-review gate exists. Round-2 review request is manual;
  neither independent review nor detail votes are claimed for the new analysis.

Artifact root: `/scratch/b/b381103/duo_era5_pairs/handoff/round2/`.
Figure: `comparison/comparison.png`, PDF: `comparison/comparison.pdf`.
Exact raw RMSE/persistence: `comparison/rmse.csv`; bootstrap: `bootstrap.csv`.
Coverage: `coverage.json`; replay/controls: `checks.json`; content pins:
`manifest.json`; per-start captures and untouched evaluator scores:
`scores/{no_shift,shifts}/{set}/{per_start.npz,scores.json}`.
Launchers/logs: adjacent `round2_{prepare,gpu,finalize}.sbatch` and job logs.
Runtime outputs stay outside git under the repository's artifact rule.

Pinned checkpoint SHA256:
- no_shift, epoch_0059.eqx: `ba4a9dd2ca4479ef3aa726806a0c8f52b353f618d2b4b39c058b28427d535360`
- shifts, epoch_0041.eqx: `3544e41b58a6825e31508b7bf82e424d88b1ba89b83db246f427bb154d71de9e`

Artifact SHA256:
- manifest.json: `0a6d72927df171776f43c28f573b044eb89d980623938d522660807e1129e75f`
- checks.json: `9c4f478236afa3be9cacad28cc3bf7c353d79ddf80f9eaef577d2cd6a25aea0c`
- coverage.json: `aad13657e9bb77d8ac4a17220f0d5c3e659a53af5bf12c55b0175d77b4bafe47`
- bootstrap.csv: `d09b28c72e513be3ff424393682f3ca855c0d92270f49ff910102c9fbaaeb07c`
- comparison/rmse.csv: `50eaae206344425757653c0688d7d369c254472e12fe8df68a32dba3cb67d625`
- comparison/audit.json: `215bfe9260578112e44dfeea37a3f1dee4bbaafd8f68c8133babd58846864e96`
- comparison/comparison.png: `df38666f179deca78f0bb1085631fe0e160194a5da7772104a5db2ed12f8988a`
- comparison/comparison.pdf: `9a188300a0ff39c092c944d631f99991efecde9e9dccaa9ab94cc1761c261926`

# SFNO handoff round 3 — a–d delivered for review, 2026-12-15

**PROVISIONAL / ROUND-3 REVIEW PENDING.** Codex YES / Claude PENDING / GLM PENDING
on every new detail proposal. No majority or independent review is claimed.
Owner scope: handoff/brief.md final rulings and review_requests.md round 3.
Protocol: sfno_dycore_round3_protocol.md; pilots: sfno_dycore_round3_pilot_specs.md.
No generation/remap, medium training, benchmark, push, PR or reviewer launched.
All numerical work/tests/plots used SLURM; only tiny synthetic training ran on
CPU to test reload. No conservation formula, physics, loss or network changed.

Artifact root: `/scratch/b/b381103/duo_era5_pairs/handoff/round3/`.
**Final dates are in dates_final/**; root-level dates/figure remain the first
candidate, whose seasonal imbalance and empty v3 metadata maps are superseded.

## a. Same-GPU fresh-process RMSE repeat

GPU 29754416 COMPLETED 0:0, 3:30, two successive unchanged frozen evaluator
processes. Frozen evaluator AND trainer match commit08deb94d1d; B checkpoint
`epoch_0041.eqx`, val_dTm2 N=23, single precision, Gaussian384x768, 3 h,
all transform environment switches unset. A100-SXM4-80GB UUID
`GPU-184f8b97-c7b2-9c45-fc94-8e2f8006e225`, driver580.178.04.
No trace observer or new training/inference code ran on GPU.

All **79 aggregate RMSE entries are exactly equal** between fresh processes:
absolute/relative repeat differences zero; existing rtol=1e-12, atol=0 passes.
This observes no nonzero repeat floor here. It does NOT prove prediction-array
identity, determinism on other runs/hardware, or explain historical RMSE drift.
The legacy discrepancies remain FAILED in the unchanged round-2 audit.

| Channel | Repeat1 RMSE | Repeat2 RMSE | Repeat absolute difference | R2 vs historical absolute difference |
|---|---:|---:|---:|---:|
| ps (Pa) | 71.89757795272338 | 71.89757795272338 | 0 | 0.0002670809751634806 |
| z500 (m) | 5.9664217654354985 | 5.9664217654354985 | 0 | 0.000018118224094365587 |
| t500 (K) | 0.4547971220082926 | 0.4547971220082926 | 0 | 0.0000015003341631292244 |

Source: repeat_differences.csv (all79 channels), repeat_{1,2}/scores.json and
repeat_audit.json. ps/z500/t500 CSV entries checked against both raw score JSONs.
Figure: repeat_differences.png/.pdf, physical-unit variable panels, no mixed-unit
aggregate. It compares fresh-repeat differences with R2-vs-historical differences,
not model superiority or new skill estimates. No bootstrap intervals in this
repeat figure; round-2 comparisons retain their pointwise CI/unequal-epoch/
fresh-only qualifications.

CPU29755197 verified all selected store CONTENT hashes, grid and run files
against round-2 pins and frozen source against08deb94d1d. GPU code/checkpoint/
run/stat hashes match before/after. **Deviation:** fresh data-content hashes
were read only after the repeats, against R2 pre/post pins; a transient change
restored before the audit cannot be excluded. Review this limitation explicitly.

## b. Final candidate dates, no generation

Final producer commit79c5086397585ed8a140e0137e48cf7561a7b50f;
CPU29755320 COMPLETED0:0, 0:59, four instrument tests passed in5.55s.
Final dates.json/.csv contain **10,343 timestamp/shift/split entries**:
10,000 unshifted training +200 shifted training +143 existing held-out entries.
Duplicate legacy stores at the same timestamp/shift keep all source paths in
one entry. The existing year split and held-out stores are retained; field
chunks were not read for the held-out metadata inventory.

| Property | Final measured value |
|---|---|
| Eligible training years | 76; 131 or132 base starts per year |
| Base starts per season | 2500 each DJF/MAM/JJA/SON |
| Base starts per month | 833 or834 |
| Base starts per UTC hour | 417 for00–15;416 for16–23 |
| Shifted training | 50 each -4,-2,+2,+4 K;200 distinct base parents |
| Per-shift season/hour/year counts | 12/13 per season;2/3 per hour;50 distinct years |
| Unique-parent gap minimum / quartiles / maximum | 49 /[49,49,73] /1482 h |
| Cross-split start gap /3 h window clearance | 263 /260 h |
| Source inventory | 70,001 expected files;0 absent;1 UNMEASURED symlink target |

The unresolved invariant source is
`/pool/data/ERA5/E5/sf/an/IV/129/E5sf00_IV_INVARIANT_129.grb`.
Directory name/type presence is not source-content, hourly/level coverage or
readability validation. Source verification remains a launch blocker; no
source fetched. Minimum spacing does not establish statistical independence.

Candidate detail method: exact seasonal omissions within131/132-start years,
72 h monthly interior, rotating24 hours, feasible >=48 h placement; scipy
assignment for50 hour/season slots to50 distinct years per shift. All choices
remain pending votes. CSV/JSON first two dates checked against each other;
season/month/hour counts read directly from date_counts.csv. Planted split,
short-gap, duplicate, boundary, orphan-parent and changed-v3-hash checks fire.
Zarr v2/v3 group/array metadata hashes are nonempty; empty metadata refuses.
Source file/missing/link/unreadable controls keep unknown distinct from absent.

Figure: dates_final/date_manifest.png/.pdf, counts by year/month/hour and
unique-parent gap histograms with logarithmic gap bins. Rows separate10,000
base,200 shifted and143 existing held-out entries; units/counts/titles explicit.
Exact counts and metadata/source inventory: dates_final/date_counts.csv,
dates_final/dates.json/.csv, dates_final/era5_source_existence.csv.

## c. Atomic step checkpoints and exact CPU x64 reload

Reuse shared atomic checkpoint I/O and unchanged optimizer/schedule. Opt-in
`--checkpoint-every-steps N`;0 retains legacy epoch-only CLI behavior. The
production launcher now REQUIRES an explicit CHECKPOINT_EVERY_STEPS value,
so no unapproved production cadence is selected. Epoch payloads remain
(model,opt_state,epoch) for the existing evaluator and legacy resume.

Rolling partial.eqx contains full model/Adam/schedule state, epoch, next sample,
exact permutation, serialized PCG64 state, accumulated losses, global step,
format version and run identity. NumPy version participates in new-run identity.
Resume validates order/RNG/position/identity, selects consistent advanced state,
retains epoch-final validation replay and avoids duplicate metric rows. No
stochastic model RNG exists after initialization (dropout0). Stale partial
model/optimizer references are released. No cross-version/GPU parity claim.

CPU29754693 COMPLETED0:0, 1:36: **16 passed in81.60s** (trainer + evaluator).
Actual tiny SFNO double precision,3 training starts, batch2,2 epochs, short
final batch; interruptions after optimizer updates1,2,3 all resume exactly:
36 model/optimizer/epoch leaves differ by0; losses identical. Every floating
checkpoint leaf is fp64. A planted reset of nonempty Adam AND schedule changes
MODEL leaves; order/RNG/position/hash/loss violations are rejected. Existing
legacy resume, single precision, gradient gates and evaluator tests pass.
No broad physics/conservation suite: only host state I/O/order changed.

Figure: reload_parity.png/.pdf. Exact reports parity_step{1,2,3}.json; test log
round3_tests-29754693.out beside artifact root. Both epochs' train losses:
0.22794482859726256 and0.22150139748728934, identical on resumed trajectories.

## d. Pilot specifications only

Committed sfno_dycore_round3_pilot_specs.md specifies20 generation/remap outputs
(16 parents +4 shifted variants) and a288-entry medium subset/576-update pilot.
Resolved candidate configurations, timing/memory/storage/gradient/reload counts,
confirm/refute criteria, budget sources and missing instruments are explicit.
Neither pilot launched. Arbitrary manifest ingestion and native heat/torque
budget terms need reviewed implementation/instrumentation first; owner design,
live fp32 defaults, source verification, software/precision and storage checks
remain launch gates. No full medium step budget chosen from epoch scaling.

## Receipts, retained corrections and artifact pins

| SLURM job | State | Meaning |
|---|---|---|
| 29754379 | FAILED1:0,0:04 | metadata-only GPU attempt; venv lacks pip; no inference |
| 29754416 | COMPLETED0:0,3:30 | only GPU allocation performing inference; both fresh repeats |
| 29754407 | COMPLETED0:0,1:27 | initial16 trainer/evaluator tests, before stronger reset control |
| 29754570 | FAILED1:0,0:12 | allocator nearest-hour overflow caught before export |
| 29754693 | COMPLETED0:0,1:36 | final16 trainer/evaluator tests |
| 29754695 | FAILED1:0,0:12 | NumPy-int datetime constructor caught before export |
| 29754896 | CANCELLED,8:52 | tests2 passed; serial source stat audit cancelled before export |
| 29755197 | COMPLETED0:0,2:52 | tests3 passed, content/repeat audit and three first-candidate figures |
| 29755320 | COMPLETED0:0,0:59 | tests4 passed, final exact seasons/v3 hashes/date figure + artifact hashes |

The cancelled job's diagnostic strace step timed out deliberately (124); it
was not an inference/control result. No scientific bar relaxed. Protocol records
the allocation failure, rounding/type corrections, metadata/source audit changes,
post-candidate exact seasonal revision and data-hash timing deviation. First
candidate kept; its dates/empty metadata maps are not the final review target.

All PNGs visually inspected (including final dates); labels and gap bins readable.
Full artifact SHA256 list: artifact_sha256.txt, computed in final SLURM CPU job.

| Final artifact | SHA256 |
|---|---|
| dates_final/date_manifest.png | 0c7f42f8a8f4cc77748ba95ae3d8e1275f0c70cf553c933fd5615210f3726b61 |
| repeat_differences.png | 0189fb554b0a9f971e07bb2638911c626bae3898f782ac155b9fff65c4e096ec |
| reload_parity.png | 14e13c830cbd2647a814a5af3dcf9641e0d9a8a6166573ef32e8b2ab75d2a4dc |
| dates_final/dates.json | 0ff103aced856f44dcd5f5554940d1b0fcb4df05a087f3085efaf1a3139ce5dd |
| dates_final/dates.csv | 558b2dca33a65fb6dd3cabe3cc6be8be6db11eeb09b9f6180160fc502c78c944 |

STOP for Claude + GLM review and explicit dispositions/votes. No automated dual
review/launch gate exists; this is a manual request. Full inherited branch
review remains outstanding. New results/code are not approved for production.

# SFNO measured pilots — specifications only, round 3

**NOT LAUNCHED.** Owner fixes the design in handoff/brief.md; choices here are
review proposals (Codex YES / Claude PENDING / GLM PENDING), not adopted
production settings. Both reviewers must approve the code, manifest, resolved
configuration, instruments and resource request before either launch.

## Generation + remap pilot: exactly 20 outputs

Choose 16 distinct unshifted parents from the round-3 training manifest: four
per season, spanning the source interval's four chronological quartiles and
four UTC hour quartiles. Within each season select the earliest available
combination not already used; publish the exact 16-row selection and its hash
before submitting. Generate one additional variant for each of four parents,
one per season, assigning -4/-2/+2/+4 K in chronological parent order. Total:
16 unshifted + 4 shifted = 20 generation outputs and 20 remapped outputs;
16 distinct parent dates, each retaining its training split and >=48 h gaps.
Do not replace missing-source or failed dates; record failure and stop.

Resolved settings must explicitly reproduce the existing generator's
`c192_l64_3h_heat_exact/settings.json`: FV3 duo NH C192, 64 levels,
`eta=fv3_l64_gfs`, physics off, dt=150 s, 72 steps/3 h, k_split=1, n_split=8,
terrain_filter_iter=4, d_con=1 and d_con_nh_closure=energy. Fixed-RH uniform
temperature shifts leave ps fixed and reconstruct hydrostatic heights.
Pressure levels (hPa): 50,100,150,200,250,300,400,500,600,700,850,925,1000.
Candidate native arithmetic fp64; record resolved policy AND every state/grid
leaf dtype (JAX_ENABLE_X64 alone is insufficient). Stored fields remain fp32,
with native budget reductions fp64. Candidate remap: n_max=255, quadratic
Gaussian 384x768, unchanged conservative weights, missing-support threshold,
Cartesian wind remap and validity rules. Verify actual shape before launch.
Use existing generator/remapper and their tests, not alternative formulas.

One A100-80GB allocation, one GPU, <=4 h, bb1596_gpu/gpu; global shared cap
five running GPU jobs. No array yet. Keep native generation, remap, warmup,
ERA5 extraction/IO, host/device transfer and output-write timing separate;
synchronize all device work. Record per-sample seconds, peak device/host
memory, bytes (raw/remapped/temporary separately), filesystem free space,
source/content/config/code hashes, device/software, failures and cold/warm
classification. No time extrapolation from the first compilation-heavy sample.

Registered pilot decisions (threshold proposals for review):

| Number | CONFIRM measured capacity | REFUTE / stop |
|---|---|---|
| Completed outputs | exactly 20 raw + 20 remapped, correct dates/shifts/shapes, zero NONFINITE failures | any failure, missing/extra output, incompatible configuration or source |
| Warm generation time | median <=300 s/output, all warm times reported | median >300 s; the 210 s planning anchor is then insufficient |
| Warm remap time | median <=120 s/output | median >120 s; revise budget before campaign |
| Storage | 10,200 times measured maximum raw+remapped bytes + maximum temporary bytes <=80% free space on the intended filesystem | exceeds bound or storage location/quota not measured |
| Missing support | ps fully finite; each other channel has nonzero support; exact target grid/channel/mask contract passes existing tests | ps missing/nonfinite, unsupported channel, changed masks/shape |
| Reload/output identity | same pinned sample/config reuses validated deterministic state and recorded content identities | hash/provenance mismatch; do not overwrite existing user stores |

Use the native fp64 start/end dry mass, vapour mass, total energy + lid-pV,
and axial angular momentum from `bench_fv3_duo_era5_nh_3h.py:budgets`, not
13-pressure-level proxies. Report signed drift in kg, J and kg m2/s and
relative to start, per sample, plus the heat-return budget. Candidate dry and
vapour relative mass bars: 1e-10 over 3 h; candidate dissipation/heat-return
residual: <=1e-10 of max(abs(removed energy),abs(returned energy),1 J).
A planted disabled-return control must violate the latter on nonzero damping.
Raw total energy drift is separate from the heat-return closure residual;
report it without claiming roundoff energy conservation of the entire scheme.
AAM can change through topography/pressure torque and damping: report each
native source/torque and residual, not an unconditional AAM-invariance gate.
**Budget launch blocker:** the current generator's endpoint budgets alone do
not provide those per-process heat/torque terms. Review reuse of the existing
NH audit's instrument and numerical residual bars before a launch; missing
terms remain UNMEASURED and forbid a conservation-pass claim. This spec does
not implement a second budget formula or authorize relaxing an existing gate.

Additional launch blockers: generator currently accepts a uniform lattice,
not an arbitrary date manifest. Do not silently substitute dates or vary
`first/last` in a shared output directory (settings identity would conflict).
An explicit reviewed manifest-input change is needed before using this pilot
selection. Verify ERA5 file existence and hourly/level coverage, resolved
precision, live fp32 conservation fixes/defaults and storage quota. No source
fetch or production default change is authorized by this specification.

## Medium-model subset pilot: exactly 576 optimizer updates

Use existing pairs only, after generation/remap approval or from current
same-grid stores. Freeze a new explicit training view of 256 unshifted
training-year starts + 8 per shift (32) = 288 entries; four shifted groups
retain their parent-year split. Pick dates spread across available years,
seasons/hours; use no held-out date or statistics. Keep all existing held-out
sets separately, score the same pinned 23 base starts + four 23-start shifted
sets, without choosing a checkpoint based on those scores. Publish exact
lists/content hashes and the view construction for review before submission.
If the chosen view cannot supply these counts, stop; no silent substitution.

Architecture fixed by owner: deterministic SFNO width256, 8 blocks; Gaussian
384x768, 13 levels/79 state channels, unchanged features/normalization/loss.
Candidate settings reuse small-run AdamW: lr=5e-4, weight_decay=1e-5,
grad_clip_norm=1, spectral_weights=per_degree, seed=0, batch=1, single
precision (weights/transforms/loss), SH_GEMM=1, BF16 unset, chunk size unset.
Normalization uses only the 256 unshifted training samples. Two epochs =
576 optimizer steps, warmup=500, cosine ends at update576. This schedule is
for the pilot only; it sets no full-campaign epoch count or step budget.
Checkpoint every20 updates, retaining epoch files. Verify resolved optimizer
configuration and full schedule counters in the launch manifest.

One A100-80GB, <=4 h, same account/cap. Interrupt deliberately after published
partial update20, exit and resume in a fresh process in the same allocation,
then finish update576 (do not repeat or reset the schedule). CPU exact x64
reload-parity tests, including nonempty Adam state, must pass first; a GPU
reload must preserve every saved leaf/order/loss/step exactly at load. An
uninterrupted full second GPU arm is **not** authorized by this spec; the
CPU control establishes trajectory parity. Measure the restart overhead and
lost/repeated work explicitly; do not claim independent GPU trajectory parity.

| Registered number | CONFIRM | REFUTE / stop |
|---|---|---|
| Shape/memory | unchanged width256/8 blocks fits one 80GB GPU with peak <76 GiB | OOM or >=76 GiB; no architecture/batch fallback |
| Gradient/state validity | every active leaf finite and nonzero at step one, all 576 losses/states finite | inert/nonfinite leaf, skipped batch or nonfinite loss |
| Resume | update20 checkpoint loads exactly; observed batch positions and global schedule counter end at576, 2 complete metric rows | missing/reset optimizer, changed RNG/order/schedule, duplicate/repeated batch |
| Throughput | >=100 post-compile, non-checkpoint steps measured, median <=15 s/update; 576 updates + validation + restart finish <3.5 h | insufficient observations, median >15 s or wall bound exceeded; revise resource estimate |
| Validation | all 115 held-out scores/supports present, fresh-only labels, no training overlap | leakage, dropped failures, altered support or checkpoint selection |

Report full losses, native-unit RMSE + persistence separately per variable,
held-out N=23 per set, coverage warnings retained, peak memory, warm-step
quantiles, compile/IO/validation/checkpoint/restart overhead and exact bytes.
Provide Okabe–Ito loss/throughput/memory figures with run, sample counts and
units. This is a feasibility pilot; lower error is not an acceptance gate,
no learning-rate/architecture tuning or causal claim from this small subset.

Full generation/training remain blocked until both pilots are reviewed,
measured costs replace estimates, required budget instruments exist, manifest
and split controls pass, and the owner approves a final step-budget/resource
request. Benchmark implementation/launch remains outside round 3.

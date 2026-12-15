# SFNO round 4 — CPU launch-gate work only

Scope: round-4 authorization in handoff/review_requests.md. No GPU pilot,
training, generation, remap, data download, production-default change, push or
PR. Medium-model pilot specification remains byte-for-byte unchanged.

Pre-implementation search: generator start_times/settings/make_sample, ERA5
prep source resolver/time checker, round3 validate_dates/source inventory,
NH audit fv3_nh_column_energy, benchmark budgets/pre_remap_bundle, heating
kernel and existing conservation/heat controls. Reuse these paths.

Registered measurements (before jobs):

* Follow the unresolved invariant symlink on a CPU worker; record link chain,
  resolved path, stat, complete SHA256 and CDO metadata/read receipt. CONFIRM
  readable nonempty target and valid parameter129; REFUTE missing/unreadable/
  wrong parameter. Do not fetch a replacement.
* Add explicit arbitrary-date manifest ingestion, retaining legacy lattice
  behavior; pin content in settings identity. CPU tests must reject changed
  identity, duplicate/non-hour dates, wrong splits and orphan shifts, and
  prove sharding partitions exactly the requested dates. No dycore run at C192.
* Audit all 200 shifted training parents independently against ALL held-out
  starts, checking both forward 3 h windows and inherited split. CONFIRM
  >=263 h start distance and >=260 h window clearance, exact parent identity;
  REFUTE any smaller gap, wrong split, absent parent or overlap. Report each
  shift separately; do not infer independence from these gaps.
* Native budget instrument reuses benchmark full-state fp64 integrals and
  the active NH heat-return kernel. Report dry/vapour kg, energy and lid-pV J,
  axial angular momentum kg m2/s, signed changes and fractional changes.
  Separate measured operator increments from physical torque attribution;
  missing source terms MUST remain UNMEASURED and keep launch blocked.
  Validate using CPU synthetic native states and nonzero planted mass,
  heat-return and AAM violations. Heating closure bar remains 1e-10 of
  max(abs(requested),abs(returned),1 J); no new physical acceptance bars.
* Resolve the generator's fp64 policy explicitly, inspect state/grid dtypes
  in CPU controls, and record live remote main SHA/open fp32 conservation PRs
  with source/default evidence. Do not merge/cherry-pick fixes. Missing relevant
  fixes or unresolved defaults remain launch blockers, never waived by fp64.
* Measure existing matching raw/remapped stores: logical/allocated bytes,
  files, static overhead and filesystem/quota receipts. Report all available
  matched samples, not a compressed zero-field estimate. Existing-sample
  10,200*max(raw+remapped)+observed temporary bytes versus80% free space is
  provisional: future pilot must still measure its own maximum/temp/quota.
* Committed probes generate exact CSV/JSON and Okabe–Ito PNG/PDF figures with
  run/sample count/units. Controls must detect planted violations. All tests,
  field reads, archive scans, numerical work and plots run in SLURM CPU jobs.

Outcome: commit code/results, update handoff/status.md, append round-4 review
request with figures and unresolved gates, then STOP. Independent Claude and
GLM votes remain pending; this handoff explicitly requests later review.

## First native control rejected (CPU29755797)

The initial C12 L5,20 m/s solid-rotation one-step fixture passed exact native
state parity but FAILED the unchanged 1e-10 heat-application closure bar:
requested1.148676301405486e16 J, signed residual-7,288,204 J,
relative6.344871907305913e-10. Do not relax the bar or call this closed.
Actual heat is measured by subtracting reconstructed native temperatures;
the test must retain that measurement rather than substitute the kernel's
intended increment. Repeat the CPU control at80 m/s (only fixture wind
changes) to test whether a larger nonzero heat signal clears the same bar.
This fixture revision is registered before the repeat; the failed receipt
remains citable. No inference about C192 pilot closure follows from either.

## Storage instrument revision (before resubmission)

CPU29755827 completed the invariant read, all112 pilot file inventories and
both real ERA5 ingestion tests, then spent minutes in the serial byte census
without exporting any storage totals. Retain all source receipts; cancel only
this task's CPU job and resume ONLY storage. Replace Path.is_symlink + stat
(two metadata requests/file) with cached scandir entry types + one stat/file;
process eight independent stores concurrently. Counts/bytes/bars unchanged.
Reject directory symlinks too. No source decode repeated; no file is removed.

## Regression process split

CPU29755842's combined native suite accumulated ~8.7 GiB compiler memory and
ran >11 min with only nine progress marks and no final pytest summary. Cancel
only that process; do not call it a passing suite. Replace it with fresh
processes for the directly affected NH heat-return regression, remap-cycle
accumulation, shared budget analytic controls, and NH heat/gradient kernel
checks. Keep the CPU resource/time caps; no numerical bar changes. The
separate14-test generator/round3/new-instrument suite already passed. This
follows the repository rule to split large compiler-heavy suites.

## Storage scope correction, before any byte result is exported

The resumed all-store census reached only25/497 base pairs in49 s; a complete
multi-group census would risk the20 min CPU cap and exceeds the requested
bytes-per-sample check. Cancel only CPU29756155 (no storage summary exported).
Pre-register a20-pair storage sample instead: four existing TRAINING pairs
in each of base,-4,-2,+2,+4 K groups, at sorted matching-store indices
linspace(0,N-1,4,dtype=int). Require all five groups and exact20 count; no
replacement on failure. Keep file-accurate logical/allocated bytes, free/quota
receipts,10200 multiplier and80% bound. Label both the full archive maximum
and future pilot/temp maximum UNMEASURED; a subset maximum is not an archive
maximum. This supersedes the initial all-matched census proposal, not its
capacity bar. Detail vote Codex YES / Claude PENDING / GLM PENDING.

## Isolated legacy regression memory receipt

CPU29756320 was OOM-killed at4:35 (MaxRSS8268588 KiB) in the first existing
multi-arm heat regression, before a pytest verdict; remaining sequential
checks did not execute. The earlier pending resource reduction to8 GiB was
insufficient for this particular face-loop/Fortran/energy/control regression.
Repeat the same separated commands with32 GiB and4 CPUs, retaining the10 min
cap and every assertion. This changes memory allocation, not numerical bars,
not model design, not physics and not a timeout. The instrument14-test suite
used only~2.1 GiB; its results are independent. Retain the OOM receipt and
cancelled dependent finalization; do not describe them as passed tests.

## Legacy multi-arm test remains UNVERIFIED

CPU29756936 reached its unchanged10 min cap before the first existing
multi-arm test returned a pytest verdict (TIMEOUT, elapsed10:07). No failing
numerical assertion was observed and no passing verdict is inferred. Do not
raise the timeout or change that test's assertions. The selected cycle,
analytic-budget and gradient checks behind it did not execute; submit those
same already registered commands separately as CPU29757213. Current-code
instrument suite7 passed and figures completed independently in29756942.
The large Fortran/face-loop/w-heating multi-arm regression remains explicitly
UNVERIFIED and is a review limitation, not a withdrawn failure or a pass.

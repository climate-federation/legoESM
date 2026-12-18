# TOFD validation and review receipts

All numerical work/tests ran through `sbatch`, account bb1596, partition compute,
CPU, JAX_ENABLE_X64=1, with the requested worktree/PYTHONPATH and Python paths.
No forecast, tuning experiment, production deck change or push was performed.
The committed offline probe is `scripts/validate/atmosphere/tofd_offline.py`.
Full logs/scripts/NPZs/JSON were kept in the campaign working folder (not in
the repository).

## Passing gates

* Slurm 29171876: **134 passed**: 22 TOFD tests plus diagnostic-export and
  strict-config regressions. Covers independent CAM NumPy oracle, hard limit,
  three measured smoothing gaps, calm/weak `check_grads`, column/native KE and
  momentum storage, omitted heat/reversed stress/duplicate-drag failures,
  source/checksum/mesh/ID/remap controls, off parity against production head,
  full/held radiation+GWD N1/N2 sequencing, physics cadence, actual CLI/YAML,
  typed JSON/AMIP configuration and driver global-to-local SGH30 attachment.
* Slurm 29171942: **1 passed**: land canopy stress plus exactly one TOFD step;
  rejects doubled TOFD. The test adapts its legacy raw-array fixture to the
  production combined-physics Field-valued tracer contract.
* Slurm 29171731: **3 cases passed at each of 2 and 4 ranks** (18 per-rank
  passes). Corrupted input/tracer halo recovery, isolated native operator,
  prognostic CLUBB production MPI step on/off effects at macmic N1 and N2.
  Temperature effect gap zero; maximum wind effect gap 8.881784197e-16 m/s.
  The supplied MPI environment emits its existing stack compatibility warning;
  these are measured parity results on that prescribed stack, not a blanket
  version-support assertion.
* Slurm 29171683: **6,739 passed, 2 skipped** in constants/dispatch/strict
  coverage/contracts/private imports/coefficients/parameter reachability/bounds
  gates, with one unrelated pre-existing literal failure listed below.
* Same Slurm job: **123 passed** in the initial 126 macmic/cadence/export tests,
  and **136 passed** in the initial 140 CLUBB/land tests. These overlap other
  runs; do not add counts as unique tests. The two TOFD-related test fixture/
  export expectations from those initial runs were corrected and pass above.

## Existing failures retained without relaxing gates

Slurm 29171748 executes the original production-head combined physics source
and reproduces both existing macmic failures with identical values:
`test_n1_default_is_the_parallel_split` (stale numeric pins) and
`test_macmic_matches_the_sequential_reference_and_is_not_a_rescaling`
(the intended nonzero convection fixture is inactive).

Three further failures are in original, unmodified physics/test source:
`test_ke_heating_is_differentiable[False]` (zero on/off gradient difference),
`test_the_admissible_set_matches_the_hand_written_split` (old list omits IFS
VDF), and `test_land_stress_reaches_the_momentum_tendency[ifs_vdf]` (fixture
omits required q_c). Slurm 29172006 verifies exact equality to the production
head for their physics sources and original tests, then reruns these controls.
The original land tests remain byte-identical; only the new TOFD test is appended.

The sixth existing failure is the constants ratchet on the unmodified
`tests/unit/test_lake_freeze_switch.py` fixture's literal 273.15. No bar,
tolerance, original physical default or unrelated test was changed to hide any
of these failures.

## Offline consistency

Day30 January/day210 July, production s19_split_4342086877_1yr checkpoints;
instantaneous states, full 1800 s physics interval, not monthly means.
Area*landfraction means reuse the original report's masks; TOFD itself still
acts on all cells with grid-mean variance. Pa denotes surface-gain magnitude.

| Snapshot | Original CAM old-wind estimate | Port old-wind, width .1 | BE source | Applied native |
|---|---:|---:|---:|---:|
| Jan global land | 0.267606421239 | 0.267618109697 | 0.180403713077 | 0.177509117734 |
| Jul global land | 0.112925944587 | 0.112936670946 | 0.086853151888 | 0.0847658203551 |

The width-zero port reproduces the original saved old-wind stress fields at
rtol=1e-12/atol=1e-15. Lower applied stress is explained by implicit damping
and native projection; it is not a failed comparison of equal statistics.
Initial native global energy residual/heat: Jan 3.01899537532e-16 and Jul
1.29308331116e-15. Final committed-code `impl/offline_receipt.json` and
`impl/RESULT.txt` bind these values to source/checkpoint hashes and Slurm job.
Local native energy residual is conservative horizontal transfer, not claimed
zero per cell. Heating is energy-adjoint; all native KE work is returned.

Known differences are recorded beside the kernel and in CONFIG.md: smooth
wind width, isolated BE rather than CAM's full residual operator, mass-adjoint
native projection/spatial heat allocation, and remapping an FV SGH30 variance
product rather than generating native MPAS terrain. CLOUDSC's incompatible
prior-state split is refused. Production remains off.

## Independent review and decisions

Independent native and integration Codex reviewers: **PASS**, all findings
dispositioned. GLM r3: **PASS** (`impl/full_review_glm_r3.txt`). Its earlier
energy-gradient/quadratic-term/ustar claims were refuted by the native algebra,
executed CAM source and the native budget tests; its valid tautological
momentum-residual finding was fixed using independent finite storage change.
Both Codex reviewers caught the CLOUDSC split and downstream stale halos;
factory/strict refusal and retained intermediate halo refresh resolve them.

A separate Claude CLI review was attempted but unavailable due to its usage
limit (`impl/claude_review.txt`). Independent Codex + GLM reviews completed;
no Claude verdict is claimed.

User ballot: ASKED/authorized 1A,2C,3A,4B,5A,6A,7A,8A,9A.
Detail ballots D1–D5: author YES and independent Codex YES; GLM initially YES
on D1/D4/D5, NO on D2/D3, subsequently resolved in final PASS. D6–D8: author
YES, independent Codex reviewers YES, GLM final source review approves the
result (no separate numerical ballot claimed). Full choices and gates are in
PREREG.md. **UNASKED choices: none.**

Final metadata check, Slurm 29172062: **22 TOFD tests passed** again. The four
main tendency Fields now carry derivative units (m/s^2, K/s, Pa/s, m^2/s^3)
instead of inheriting state units. Independent review PASS; array expressions
unchanged. Committed-code offline Slurm 29172044 passed both final schema/land
controls and reproduced every value above with a clean tracked-tree stamp.
The final-HEAD rerun overwrites the same `impl/offline_receipt.json` so its
implementation commit identifies the final source, including this metadata fix.

## B27/B28 completion, 2026-12-18

Owner-approved B27=2 keeps production off pending review/budget dispositions
and production-context evaluation. B28=1 selects shared checksummed staging
and a reproducible source/build recipe. This unit changes distribution,
explicit config selection, documentation and test isolation; no physical
coefficient, operator, smoothing width or acceptance bar changes.

The PR branch merged main `9d3f5f8039e326289b2db97202524d1ab51615e5` in
`a8b5a89251`. Three combined-physics conflict hunks retain both TOFD and
main's gradient fields/imports plus sedimentation diagnostics. The off-parity
reference is now that merged main SHA. Detail picks D1-D9 and per-hunk choices
are in the requested campaign `i2828/choices.md` and `merge_resolution.md`.
They await the brief's subsequent Claude + GLM review; earlier historical
review verdicts above do not review this unit.

All following tests/builds ran in Slurm GPU-partition allocations, account
bb1596, one allocated GPU but JAX_PLATFORMS=cpu, four CPUs, x64 enabled.
The script also selects PrecisionPolicy.fp64() for asset identity. Receipts
are under `/scratch/b/b381103/issue_logs/campaign_2026-12-14/i2828/`:

* `stage.out`, job 29839625: source and asset sidecars both OK. The canonical
  shared file and a fresh build are byte-identical (`cmp`), with output hash
  `525f93a717ba618ed1f659f370b2e7b56eceab66ed0449cdc6d869e3a13be327`.
  The source, mesh and output hashes match the preregistration. Package/code
  hashes and the working-tree stamp are retained in `.staging.json`; this
  pre-commit validation honestly stamps `tracked_tree_dirty=true`.
* `check.out`, job 29839616: **18 failed, 1345 passed, 2 skipped** across
  TOFD, CLI, export, land, combined/macmic driver coverage and the five required
  CI ratchets. One failure was this PR's config smoke test assuming an absent
  terrain file; explicit synthetic checksummed CLI overrides fix it without
  disabling validation or changing the real deck's pin.
* `cli_recheck.out`, job 29839848: **484 passed, 2 skipped** across the full
  CLI and TOFD modules after the smoke-fixture fix. These overlap the first
  suite; counts are not additive.
* `controls.out`, job 29839726: native/column budgets **2 passed**; reverting
  asset-only support and explicit production off selection each causes the
  intended test failure; restoring them gives **2 passed**. Plot receipt
  validation gives **1 passed**. The first baseline wrapper later exited on
  a relative-path cleanup trap after changing directory; both tracked files
  had already been restored and compared. The saved submitted wrapper and
  corrected reusable wrapper are retained separately in the log directory.
* `mpi_retry.out`, job 29839948: **3 passed on each of 2 ranks**, covering
  corrupted-halo/native parity and actual prognostic-CLUBB model steps at
  macmic N=1 and N=2. The first launch could not load mpi4jax because the
  system C++ library lacked GLIBCXX_3.4.32; adding installed GCC 13.2 lib64
  beside the required Spack OpenMPI library resolves loading. No package or
  model change was needed.

All 17 other failures from the initial suite reproduce on pinned main:
10 old hydrostatic/spectral surface-forcing fixtures, the SI3 inline-coefficient
ratchet, three land-boundary checks, and three macmic checks. The held-radiation
case passes on isolated main with its default precision policy but fails with
identical values on branch and main under explicit fp64; `precision_probe.out`
(job 29840040) records both arms and the land parameter ID containing spaces
that the first wrapper truncated. The TOFD autouse fixture now restores its
previous policy instead of leaving later tests in fp64. No main tolerance or
physics was changed to conceal that policy-dependent failure.

Synthetic native budget: subdivision 1, five layers, one deterministic state,
1800 s, fp64. Returned heat is 137738054311699.72 W; native KE loss is
137738054311700.4 W. Their residual is -0.6875 W against the unchanged
roundoff bar of 3.935925745694407 W. Missing heat, duplicated drag and reversed
stress controls remain active. This certifies the isolated native operator,
not the unmeasured moist full-host budget. The direct-tested plotter consumes
the test's emitted receipt; `native_budget.png` shows these same values.

F821/F401 checks pass for this unit's edited Python files. Checking every
Python file in the PR additionally finds 10 pre-existing unused imports;
`ruff_branch.json` and `ruff_main.json` match exactly by file/code/message.
Unrelated main repairs remain on their separate CI branch.

Default-promotion debt is explicit in CONFIG.md: fixed-pressure intermediates
versus moist host masses, the N=1 radiation/GWD split, different CAM ordering,
and the unmeasured CAM coupled-versus-isolated solve. Original historical
checkpoint files are absent, so the old checkpoint-consistency mode was not
replayed; the new asset-only driver mode, actual CLI, native operator and
production MPI step were exercised. No new climate-skill result is claimed.

Final controls, `final_controls.out`, job 29840290: **24 passed** across the
complete TOFD module followed by the held-radiation case, with an explicit
before/after assertion that the caller's precision policy is unchanged.
Reverting the policy cleanup reproduces the leak (the underlying oracle test
still passes, then the policy assertion fails). CLI-fixture and plotter
reversions also fail their intended checks; restoring both gives **2 passed**.
F821/F401 passes for the edited Python files, restored source copies compare
exactly, and the final control job completes with exit 0. No physics bar is
relaxed; the separate main fp64 cache discrepancy remains recorded above.

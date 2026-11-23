# TOFD validation and review receipts

All numerical work/tests ran through `sbatch`, account bb1596, partition compute,
CPU, JAX_ENABLE_X64=1, with the requested worktree/PYTHONPATH and Python paths.
No forecast, tuning experiment, production deck change or push was performed.
The committed offline probe is `scripts/validate/atmosphere/tofd_offline.py`.
Full logs/scripts/NPZs/JSON live at:
`/work/bb1596/b309178/diffESM/amip_cam6bias_2026-11/tuning_strategy/virtual_T/tofd/impl/`.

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

## AGU-tree port (branch agu2026/snow-tv-tofd, 2026-11-23) — UNREVIEWED

Hand-port of the TOFD-only parts onto baseline 84e04070a1 with the end-of-step
placement recorded in CONFIG.md. No codex/GLM reviewer was reachable.

* Subdivision-5 SGH30 asset (Gentine's builder, same source and method; the
  subdivision-6 asset refuses this mesh with "mesh checksum mismatch"; the
  driver's res-6 mesh reproduces the pinned res-6 fingerprint):
  `/work/bb1596/b309178/diffESM/legoesm_ap/data/orography/cam6_mpas5/sgh30_cam_a03b84b7c4_7141bda5c0227c584c8027d1d5b1f1f52e99005a61ce522a02d6517a8b73a51a_bilinear_variance.nc`,
  SHA256 `764e9f87932312b59375af0e3d4f971a7ed3137e25f8ca15114027f288b42324`,
  mesh SHA256 `7141bda5c0227c584c8027d1d5b1f1f52e99005a61ce522a02d6517a8b73a51a`
  (`create_grid('mpas', 5, lloyd_iterations=50)`, fp64), provenance JSON beside
  it (Slurm 29208537). Written to a sibling directory because `cam6/` is not
  writable by this account.
* Tests (Slurm 29208531, CPU, x64): test_tofd 22 passed; test_mpas_land_boundary
  126 passed; test_mpas_cmor_flux_feed 108 passed; test_mpas_virtual_temperature
  6 passed; test_run_amip_cli 380 passed, 1 failed (Slurm 29209005). The
  failure (amip_ifs49r1.yaml strict validation, zm_* knobs with bechtold) is
  pre-existing: identical in wt-agu-snowtv (378 passed, 1 failed; the two extra
  passes here are the new TOFD deck). Adapted: the off-path bitwise reference (now 84e04070a1) and the
  order test (radiation/GWD see the start-of-step state here).
* Default-off identity: 1-day RES=5 runs of the campaign deck + baseline flags
  from this tree and from wt-agu-snowtv (same pinned deck copy): all 45
  checkpoint arrays bit-identical (Slurm 29208539/29208540, compare 29208926).
* TOFD on, same 1-day run (Slurm 29208585): runs to completion. Instantaneous
  TOFD diagnostics on its day-1 state (dt 1800 s, width 0.1 m/s): land-weighted
  (area x sftlf) applied surface stress 0.0831 Pa (CAM old-wind 0.104 Pa);
  global native energy residual/heat 1.33e-15.

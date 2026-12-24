# Issue 3031: caller audit and stop report

Date: 2026-12-24. Audited source: `82d235ac1b8624b1756704b7ae9765a8183c970d`.
Worktree: `/work/bb1596/b381103/diffESM/wt-i3031`.
Branch: `fix/cube-operators-refuse`.

## Result

STOP under task step 1, using the conservative reading of “live caller” that
includes implemented public core APIs exercised by existing tests. No production
driver outside the retired ocean solver was found calling the three operators.
This is a static dependency finding, not a measured runtime or physics result.

The requested three refusals would also make the existing public `gradient`,
`laplacian`, and `hyperdiffusion` APIs refuse cubed-sphere grids. These callers
remain implemented and have direct cube tests beyond the loose adjoint test named
in the task. They were not silently classified as dead or rewritten.

The ocean `barotropic_substeps` itself has only test callers in the searched
tree; the production cube ocean uses the FV3 duo solver. The stop is about the
other public core callers, not an alleged production use of the retired ocean
solver.

## Reproducible grep evidence

Searches covered `packages`, `scripts`, `tests`, `config`, and `docs`, with
`src` checked for additional imports/re-exports. This checkout has `config/`,
not `configs/`; the initial search mentioning `configs/` reported the missing
directory and was repeated with the actual directory. No model or JAX imports
were executed.

```sh
rg -n '\b(divergence|gradient_x|gradient_y|barotropic_substeps)\b' packages scripts tests config docs
rg -n 'core\.operators\b|\bbarotropic_substeps\b' packages scripts tests config src
rg -n '\b(gradient_x|gradient_y|gradient|divergence|laplacian|hyperdiffusion)\(' packages/core/legoesm/core/operators.py tests/unit/test_operators.py tests/unit/test_greens_function.py tests/unit/test_symmetry_invariance.py tests/unit/test_vector_calculus_identities.py tests/unit/test_convergence_rates.py
```

Complete outputs are saved under
`/scratch/b/b381103/issue_logs/campaign_2026-12-24/i3031/`:
`callers-grep.log`, `imports-and-substeps.log`, and `composed-callers.log`.
The following are decisive source lines, not test-run output:

```text
packages/core/legoesm/core/operators.py:83:def gradient(field: Field, grid: CubedSphereGrid) -> tuple[Field, Field]:
packages/core/legoesm/core/operators.py:88:    return gradient_x(field, grid), gradient_y(field, grid)
packages/core/legoesm/core/operators.py:179:def laplacian(field: Field, grid: CubedSphereGrid) -> Field:
packages/core/legoesm/core/operators.py:192:    gx = gradient_x(field, grid)
packages/core/legoesm/core/operators.py:193:    gy = gradient_y(field, grid)
packages/core/legoesm/core/operators.py:194:    lap = divergence(gx, gy, grid)
packages/core/legoesm/core/operators.py:243:def hyperdiffusion(field: Field, grid: CubedSphereGrid, coeff: float) -> Field:
packages/core/legoesm/core/operators.py:260:    lap2 = laplacian(lap1, grid)
tests/unit/test_operators.py:23:        gx, gy = gradient(f, small_grid)
tests/unit/test_operators.py:38:        lap = laplacian(f, small_grid)
tests/unit/test_greens_function.py:75:            tendency = hyperdiffusion(field, cs_grid, nu)
tests/unit/test_symmetry_invariance.py:132:                tendency = hyperdiffusion(field, grid, nu)
```

`tests/conftest.py:407-409` constructs `small_grid` with
`create_cubed_sphere(8)`; `tests/unit/test_greens_function.py:30-31` constructs
`cs_grid` the same way. The symmetry test constructs its cube at line 114.
These establish the argument grid from source rather than relying solely on type
annotations. There are no guards excluding the cube in the three core wrappers.

## Caller classification

* Public core callers: `gradient` directly calls both gradient components;
  `laplacian` directly calls both components and divergence; `hyperdiffusion`
  calls `laplacian`. All accept the cube by signature and implementation and
  are exercised on cubes in the tests cited above.
* Ocean callers: `dynamics/barotropic.py` imports the three operators at line
  33. Its `_divergence_raw`, `_gradient_x_raw`, and `_gradient_y_raw` call them
  at lines 136, 142, and 148. `barotropic_substeps` reaches these wrappers at
  lines 279, 295, and 296, and reaches the composed Laplacian through
  `_laplacian_raw` at lines 310, 316, and 321. All take `CubedSphereGrid`.
* Direct cube tests of the three operators occur in
  `tests/unit/test_operators.py`, `test_multi_gpu.py`,
  `test_vector_calculus_identities.py`, and `test_convergence_rates.py`.
  The cube fixture/construction is explicit in each file or `tests/conftest.py`.
  Composed cube tests additionally occur in `test_greens_function.py` and
  `test_symmetry_invariance.py`. These are test consumers, not production drivers.
* Direct calls to ocean `barotropic_substeps` occur at
  `tests/ocean/unit/test_barotropic_cgrid.py:132` and `test_ocean.py:909`;
  `test_ocean_compatibility.py:29` imports it and lines 251-264 inspect its raw
  wrappers. No production call or re-export of that exact symbol was found.
* `packages/ocean/legoesm/ocean/dynamics/ocean_model.py:44` imports the duo
  solver, lines 235-246 reject A/C-grid selections, and line 471 calls
  `barotropic_substeps_fv3duo`. Its live import of `fill_land_cells` is indirect
  through `ocean_pe_cdgrid.py:75`; that helper is distinct from the retired
  substep routine and must survive any eventual retirement.
* `scripts/bench/profile_mpas_ocean.py:408` is a label for its local
  `_barotropic_substeps` closure (line 243); line 238 calls
  `barotropic_substeps_mpas`, imported at line 90. It does not call the cube
  A-grid solver. ORCA support-gate occurrences are report dictionary keys.
* Lat-lon names imported from `core.operators_latlon`, C-grid suffixed names,
  and Veros imports belong to other implementations. Module imports in the
  multigrid tests only monkeypatch `is_distributed`. Documentation hits are
  prose/examples; configuration files supply no executable caller of the
  exact four symbols. No additional import/re-export was found in `src`.

## Changes and checks

Only this audit document was added to the repository. A copy is supplied at the
requested scratch report path. No code, tests, tolerances, defaults, smoothing,
configuration, sea-ice stress, or conserved-quantity updates were changed.
No numerical mismatch was remeasured; the issue's numerical premise is not
presented here as new evidence.

No SLURM jobs or Python/model tests were run: the step-1 stop precedes
implementation, and the evidence is source text. There are no new tests to
demonstrate failing without a fix. No pytest pass, bitwise lat-lon comparison,
adjoint result, JIT result, or conservation measurement is claimed.

The change is documentation only; the house rules explicitly exempt doc-only
edits from substantive-code review. No independent review verdict is claimed.
No GitHub access, push, git-config change, or other-worktree mutation occurred.

## Choices, alternatives, and limits

1. **Stop scope:** include implemented public core callers, rather than only
   production integration drivers. This is the conservative interpretation
   required by the user's instruction to take the safest reading when blocked;
   it is explicitly an interpretation, not a three-party vote. If “live” was
   intended to exclude these APIs because their external consumers are tests,
   this report does not establish a production-driver blocker.
2. **Search directory:** use existing `config/` in place of nonexistent
   `configs/`; alternative was to leave configuration unsearched. No directory
   or configuration was created or renamed.
3. **Audit filename:** `docs/dev-notes/issues/i3031_cube_operator_caller_audit.md`
   provides a locally committed result, while `i3031/report.md` is the requested
   delivery copy. Alternative was an uncommitted scratch-only report. Existing
   issue notes were searched first; no issue-3031 audit was found there.
4. **No runtime execution:** use grep plus source inspection for the requested
   caller audit; alternative was launching model tests before resolving the
   stop condition. This is not a runtime proof of reachability or correctness.
5. **No numerical/API choices:** no tolerance, refusal message, dispatch guard,
   edge-case policy, replacement operator, test expectation, or production name
   was chosen or changed. No detail votes were fabricated.

Steps 2-4 remain undone because of the conservative step-1 stop. In particular,
the retired ocean solver remains, the three operators still accept the cube,
and the loose cube adjoint test remains unchanged. Sea-ice stress remains open
and untouched as requested.

UNVERIFIED: runtime behavior and numerical properties were not tested. Static
grep cannot rule out arbitrary downstream/dynamic callers outside the searched
tree. The source dependency finding does not establish another production
integration driver using these three operators.

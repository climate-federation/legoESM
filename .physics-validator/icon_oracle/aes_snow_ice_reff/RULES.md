# ICON AES ice / snow effective radius (`mo_snow_ice_reff`) — ForTress rules (CLAUDE.md RULE 6)

Stage A (compiled oracle and fixtures), stage B (JAX port of `ice_reff_moss` and `ice_x`, bitwise against the
oracle with all smoothing widths at 0) and stage C (the smooth differentiable default) are done; stage D is
the final review by codex and GLM and the pull request. Read `## HANDOFF

State on 2026-12-24: stages A, B and C are done; stage D (final review by codex and GLM, pull request) is in its review
rounds. Nothing is wired; no existing default, deck, tolerance or test is changed. The reviewers' verdicts on the final
commit, with the job ids of the checks run on it, are in `verdicts.txt` in the log directory (they cannot be written into the
commit they judge); the pull request repeats them. After stage D: an independent audit (stage E), then the coordinator merges.

- Files of the branch: the harness and bank in this directory; `port/compare_port.py`, `port/smooth_gaps.py`;
  `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_aes_ice_reff.py` (the port); the two-line rename in
  `icon_aes_graupel.py` and one line in `packages/ml/legoesm/training/param_collector.py` (both under OPEN FOR
  COORDINATOR); `tests/atmosphere/microphysics/unit/test_icon_aes_ice_reff.py`, `test_icon_aes_ice_reff_smooth.py`,
  `icon_aes_ice_reff_smooth_gaps.json`; `docs/icon_port/schemes/aes_snow_ice_reff.json`;
  `scripts/cluster/icon_physics/build_run_snow_ice_reff_oracle.sbatch`.
- Commits: 947f15790c .. 479cad2e22 stage A; d537ad036d, 058a7a3a83, 10a38c38f9 stage B; 27aa8ae86a its review fixes;
  8c817107eb smooth default; 9b6441468d gap table and tests; 6aca766758, db2ba62369 records; 9015d74551 and later: stage D.
- Logs, prompts, answers and job ids: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_snow_ice_reff/`
  (`jobids.txt`; stage D: `D*`, `H_*`, `review_D*`, `verdicts.txt`).

| claim | job, commit | decisive line |
|---|---|---|
| oracle rebuilt, bank reproduced | 11932902, 9015d74551 | `RESULT compare fix_oracle vs fixtures: BITWISE; 68/68 input and output arrays equal, 92146 values` |
| hard form bitwise | 11932901, 9015d74551 | `22136 values compared, 142 exempt (subnormal chain): ALL BITWISE` |
| gap table | 11932187, 8c817107eb | `RESULT gap table: 6730 non-zero gaps` |
| both test files | 11932900, 9015d74551 | `25 passed in 48.17s` |
| the graupel port is unchanged by the rename | 11932903, 9015d74551 | `66 passed in 2143.91s` (all its test files) |
| each test fails when its subject is broken | 11932210, 11932326, 11933364 | table under Stage C |
| all ten rule-check files of the brief | 11932522, db2ba62369 | `1 failed, 15526 passed, 4 skipped`; the failure is `exner_potential_temperature`, known on main |
| reachability audit, parameter bounds | 11932212, 9b6441468d | only the three `test_param_collector.py` failures of main, item 6 above |

To rebuild the oracle: `sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<sha>
scripts/cluster/icon_physics/build_run_snow_ice_reff_oracle.sbatch` (9 s).

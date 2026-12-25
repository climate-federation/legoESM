# ICON hail growth model HAILCAST — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_hailcast`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/diagnostics/atmosphere/mo_diag_hailcast.f90` (1135 lines, sha256 04d9fc6b...7b13a5; Adams-Selin and Ziegler 2016, MWR 144, 4919-4939).
An output diagnostic: five hail embryos are followed through the updraught of one column and melted below the cloud; nothing feeds back
on the model state.

Status: stage A (compiled oracle, banked fixtures, controls, coverage) and stage B (hard-form port, bitwise) are done. Stage C (smooth default) has not started. `## HANDOFF

Branch `feat/icon2-nwp_hailcast`. Trees: `_icon2_nwp_hailcast_edit`, `_icon2_nwp_hailcast_job`. Logs, prompts, answers: `icon_port_jobs/scope2/nwp_hailcast/` (`push.sh` commits, pushes and moves the job tree;
job ids in `jobs.txt`).

Stage A done: harness, bank (job 11949791, `ORACLE_BANKING_RUN_DONE`, 53 of 53 planted changes, control builds bitwise), replay (job 11949796, `ORACLE_JOB_DONE`), votes H1 to H13, review rounds 1 to 4 (codex: SHIP on 776857bc2b; GLM: SHIP on d77395c721).

Stage B: the port, `port/compare_port.py` and `tests/atmosphere/test_icon_hailcast_oracle.py` are written; every banked array is bitwise (jobs under "Evidence of stage B").
Open in stage B: GLM's votes B and C (requests nwp_hailcast_voteB_1, voteC_1), the mutant run and the full test run of the last commit.

Next: stage C (smooth default). No review of the port's code by codex and GLM has taken place apart from the remarks asked for with the votes B and C; stage D does it.
Traced-state switches the port has now, for stage C: every `jnp.where`, comparison and `argmax` in the module but `jnp.arange(nlev) ...` level masks, `s.time`, and `updraught_time` against its threshold and cap. The time loop
already has a fixed length; `_landing` and `_rime_density` compute both sides of every `where`, so derivatives need safe arguments there (`log10(0)`, powers of negative numbers, division by a fall speed of 0).

OPEN FOR COORDINATOR: the list "Places that look wrong in ICON".

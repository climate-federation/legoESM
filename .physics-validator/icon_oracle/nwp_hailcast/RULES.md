# ICON hail growth model HAILCAST — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_hailcast`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/diagnostics/atmosphere/mo_diag_hailcast.f90` (1135 lines, sha256 04d9fc6b...7b13a5; Adams-Selin and Ziegler 2016, MWR 144).

Status: stage A in progress (harness written, first bank not made yet).

## HANDOFF
Branch `feat/icon2-nwp_hailcast`. Next: run `scripts/cluster/icon_physics/build_run_hailcast_oracle.sbatch` with FIRST_BANK=1, copy
`$OUT/bank/*` to `banked/`, commit, run it again without FIRST_BANK (must end in ORACLE_JOB_DONE), then votes and the codex + GLM check.

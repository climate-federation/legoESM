# PR 2750 round 3: registered checks (2026-12-22)

User-authorized votes: None-valued settings omitted (3-0); hail dry comparison
10x measured (3-0); 19 probe identities including NH cube (3-0); eight direct
pins with source causes (2-1); canonical Tier-2 re-freeze of 48 PASS cases (3-0).
No production physics edits, push, GitHub, rebase, amend, force or hook skipping.

## Before running

Merge of local origin/main d9e316a685 into round-2 631a221dca completed
without conflicts. Compare 50963910df (exact archive) against merged source
with the supplied env.sh, setpp and interpreter, fp64 CPU, identical probe
decks. Every pytest/model run uses sbatch account bb1596, partition compute,
exclusive, short time limits and printed legoesm.__path__.

Record each of 19 probes' raw sampled state arrays, diagnostic integrals,
max drifts and final variant. CONFIRM unchanged computations only on byte-equal
arrays and equal finite integrals; nonfinite ungated energy remains unmeasured.
REFUTE equality on any difference. Changed ocean values require named upstream
source attribution (#2993 fixer / #3021 default) and must remain within the
original mass/energy limits; no limit rises. NH cube retains its historical
stored numbers and limits regardless of historical last-bit differences.
Any direct wrapper/factory pin whose changed source touches dry dynamics is
held, not updated. Six config digests require a written source-change cause.

Check every atmosphere dycore, matrix runner and core/grid diff since
631a221dca, including shared callees and branch reachability. Reuse round-2
outputs only where no changed computation is reached; otherwise run affected
original quick cases. In particular merged MPAS-NH horizontal acoustic changes
are reached by all three icosahedral NH cases: rerun TC1/TC2/TC3 unchanged.
Do not repeat or re-freeze the failed icosahedral hydrostatic/amip/hybrid case.
Do not cancel Claude's ab_* jobs.

Use scripts.matrix.dycore_gate.make_grid_manifest (canonical generator;
verify actual function name in source) on PASS artifacts, and record every
old/new field in scratch round3/matrix_values.json. Canonical existing budget
rule remains 1.25x, upward two-significant-digit rounding, 1e-12 floor;
retain tighter limits where applicable. Latlon rest_state_topo energy stays
at 1e-12 and red; no model fix. Preserve every nonselected grid and failed
AMIP entry. Changed dry TC2 energy cannot erase its independent true-energy
gate. Final acceptance is the full tests/dycore_gate exact summary line;
list every remaining failure, never declare a red gate passing.

Artifacts and short final report live at
/scratch/b/b381103/issue_logs/campaign_2026-12-14/i2750/round3/.

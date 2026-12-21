# Remaining ICON two-moment setup, utilities, and wet growth

ICON release 2026.10 at `7de853356c97db40d9f57105c58e72c3bf822cb0`.
The [parent rules](../port/RULES.md) define the S1–S32 translation rules.
Stage audits: [setup](RULES_setup.md), [util](RULES_util.md),
[D_min wet growth](RULES_dmin.md).

The [shared SLURM recipe](../../../../scripts/cluster/icon_physics/build_run_sb2m_rem_b_oracle.sbatch)
builds the public and access libraries with the parent compiler flags, then
reproduces each available stage's banked fixtures. Each stage runner also
supports `compare <dirA> <dirB>`.

| Vote | Decision | Record |
|---|---|---|
| V1 | One new module per ICON source file | claude a / glm a / codex a |
| V2 | New shared harness and a rule audit, runner, wrappers and bank per stage | claude a / glm a / codex a |
| V3 | Public/composite routines use unmodified ICON. Private routines use the exact access copies | claude a / glm a / codex a |
| V4 | Host float64 setup in source order. Traced, differentiable state kernels | claude a / glm a / codex a |
| V5 | Record the stage's I/O, print-only and obsolete exclusions | claude a / glm a / codex a |
| V6 | Reuse Switches and the five config widths. Test the hard, gap and gradient paths per switch | claude a / glm a / codex a |
| V7 | No decision supplied | |
| V8 | Preserve ICON saturation expressions inside translated routines with ratchet escapes where required | claude a / glm a / codex a |
| V9 | Bank-only uint64 comparisons at x64. Plant a per-stage relative 2^-50 parameter mutant | claude a / glm a / codex a |
| V10 | No decision supplied | |

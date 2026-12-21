# Remaining ICON two-moment setup, utilities, and wet growth

ICON release 2026.10 at `7de853356c97db40d9f57105c58e72c3bf822cb0`.
The [parent rules](../port/RULES.md) define the S1–S32 translation rules.
Stage audits: [setup](RULES_setup.md), [util](RULES_util.md),
[D_min wet growth](RULES_dmin.md).

The [shared SLURM recipe](../../../../scripts/cluster/icon_physics/build_run_sb2m_rem_b_oracle.sbatch)
builds the public and access libraries with the parent compiler flags, then
reproduces each available stage's banked fixtures. Each stage runner also
supports `compare <dirA> <dirB>`.

## Votes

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

| Round 2 | Item | Adopted | Record |
|---|---|---|---|
| P1 | Setup smoothing scales | a | claude a / glm a / codex a |
| P2 | Setup fixture grid | a | claude a / glm a / codex a |
| P3 | Setup host API (mappings, explicit `wcb_min`, `ValueError`) | a | claude a / glm a / codex a |
| P4 | Gradient criteria | a | claude a / glm a / codex a |
| P5 | Util clamp/floor scales | a | claude a / glm a / codex a |
| P6 | `dmin_wetgrowth_fun` ratio gate design | a | claude a / glm a / codex a |
| P7 | `e_stick` colder-side blend | a | claude a / glm a / codex a |
| P8 | Util fixtures and legacy lookup fed the S2 table | a | claude a / glm a / codex a |
| P9 | `ValueError` and signed normalized per-case gaps | a | claude a / glm a / codex a |
| P10 | Dmin generator/filename API | a | claude a / glm a / codex a |
| P11 | `ValueError` on undefined neighbour index | a | claude a / glm a / codex a |
| P12 | Dmin helper sampling and release comparison | a | claude a / glm a / codex a |
| P13 | Resampled-table digest | b | claude b / glm b / codex a |
| P14 | Keep the 10-line additive edit to `_icon_2mom_tables.py` | a | claude a / glm a / codex a |
| P15 | Accept sibling private-attribute access as [open debt](#open-debt) | a | claude a / glm a / codex a |
| P16 | Use ICON's exact C1 rain shape switch at every width | b | claude b / glm b / codex b |

## Open debt

P15 accepts sibling private-attribute access in rem-b as open debt.

## Open review items (GLM, accepted, documentation)

- [Setup helper input domains](RULES_setup.md#open-review-items-glm-accepted-documentation)
- [Wet-growth fit flag blends, gradients, and callers](RULES_util.md#open-review-items-glm-accepted-documentation)

## ASKED (user, 2026-12-21)

Stream rem-a owns the option-only LWF routines and `qgl`/`qhl` state. Rem-b
provides the traced helpers `particle_lwf_idx`, `particle_normdiameter` and
`rat2do3`. Their signatures must stay stable.

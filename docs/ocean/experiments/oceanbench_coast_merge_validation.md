# OceanBench coast merge validation, registered 2026-12-31

The branch merges exactly main a53f75aaf5955605a91a4daf5fe2114aff9d8ab4
(PR 3575), with 23f05123f8 as its first-parent input. No production choices
are changed in this validation. Claude and GLM review the final commit.

Before submitting validation, register these outcomes:

- The five added `test_same_step_with_depth_limited_walls` cases must pass:
  advection, triads, their combination, KPP and AB2. A depth-filled land
  coordinate and a coordinate without water on land must give bit-identical
  wet T, S, eta, u and v after a step. Each test includes partial bottom cells
  and depth-limited u/v walls; more than 50 otherwise open face levels in
  each direction must actually close. This combination is absent from the
  previous 51 wall cases and the main coast cases. The source case was read
  at /scratch/b/b381103/issue_logs/campaign_2026-12-29/ice/rock/walls_case.py;
  it is adopted into tests/ocean/unit/test_land_is_rock.py.
- Disable only `land_is_rock` in memory (identity in the model's imported
  binding and vertical module); all FIVE new cases must fail during their
  test calls. A collection/setup error, fewer failures, or any pass does not
  establish sensitivity. No tracked code is mutated.
- Run walls, land-as-rock, trainer/report, forcing, KPP, trained knobs/friction,
  CLI/gates, polar filter and GM/Redi in independent CPU SLURM jobs. All must
  pass, with no tolerance changes. Scheduler success alone is insufficient.
- Reuse move_b/ab.py, options unset, against BASE exactly
  a53f75aaf5955605a91a4daf5fe2114aff9d8ab4. Require the complete expected
  five cases times five fields, finite on both sides and array-equal on
  both sides. A REFUSED case, missing output, NaN or any differing field
  fails; do not rely on the older wrapper's non-gating printed DIFF.

This test adoption changes no equation or flux. Conservation remains covered
by the existing per-basin wall volume/heat/salt and rock global-budget tests.
No new scientific score, gradient or run is inferred from this registration.
The two preliminary gradient dates retain their previously registered 5%
reverse-mode versus finite-difference rule for every trained parameter.
No GPU jobs or run-copy updates are authorized before those jobs have ended
and final review is clean.

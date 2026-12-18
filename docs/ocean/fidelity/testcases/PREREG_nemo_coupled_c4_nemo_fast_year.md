# Coupled ORCA2 + SI3 year preregistration — "fast NEMO + SI3" card

- **Branch**: `perf/nemo-fast-coupled-card`, stacked on the BL99 heat-loop
  early exit (PR #2727) and the salinity-drainage early exit (PR #2729)
- **Code under test**: the commit that adds this file
- **Author**: Claude; reviewers Gemini 4 Argon and Gemini 4 Carbon
- **Date**: 2026-11-28

## Objective and fixed configuration

Run the coupled ORCA2 + SI3 C4 year once under the run-wide `nemo_fast`
numerics mode (ocean and ice), selected by `c4_year_runner.py --math
nemo-fast`.  `coupled_math_scope("nemo-fast")` holds
`numerics_scope("nemo_fast")` over the recipe build, cold start, AOT compile,
every pair and every observer, and the card carries `numerics="nemo_fast"`.
Precision policy (fp64, native transcendentals), reference, forcing, timestep,
masks, scorer and envelope files are those of the verified round-344
fast-literal year (run `phase3/work/c4_gpu_e9d9`, `PASS_C4_12_OF_12`).

That year ran code at `e9d9b55d3`.  This run's code also carries the 836 later
main commits up to `dd4449c69d` (35 ocean and 11 coupler files changed; the
ocean state gained one
empty trailing field, so this tree's scorer refuses the e9d9 checkpoints by
treedef while `e9d9b55d3`'s scorer still scores them `PASS_C4_12_OF_12`) and
the two loop early exits, which were measured bit-identical.  The verdict is
therefore about this commit.  A `FAIL_C4` alone does not say whether
`nemo_fast` or a later change is responsible; separating them would need a
fast-literal year on this commit, which is not committed to here.

`nemo_fast` removes NEMO source rounding and makes the transcendentals native.
It keeps the `nemo_source_store` buffers, the uncontracted products, the IEEE
add in the barotropic solver, the TKE nextafter rounding and the cold-start
power, exactly as on main.  The run is therefore not expected to match NEMO bit
for bit; it is judged against NEMO's own one-bit twin spread.

## Run

One V100S proven idle, CPU cores 40-59:

```
c4_year_runner.py \
  --reference phase3/si3_rounds/round31/oracle_coupled_c_ladder/REF_C4 \
  --output-dir <run>/gpu_out --math nemo-fast --report <run>/gpu_report.json
```

then `c4_year_scorer.py` on `<run>/gpu_out` with the envelope files of the
fast-literal year:

- metrics `phase3/si3_rounds/round31/coupled_c4_perturbed_twin/round345_coupled_c4_ice_map_metrics.json`,
  sha256 `931123ee013e9195be0bb34d05da82dd0debdca29f0771575d7b931e654ea758`
- admission `.../round345_coupled_c4_ice_map_admission.json`,
  sha256 `6c1173f43de9c0d195aaebc2f6c300136af33e284c8ebf40b905e203331b05f0`

## Frozen pass rule

The coupled year scorer is used unchanged.  Its status is the only verdict:

- **CONFIRM**: `PASS_C4_12_OF_12`.
- **REFUTE**: `FAIL_C4` (the scorer's first failing month and quantity are
  reported as given).

A run that stops before month 12 or a scorer error gives no verdict; it is
rerun, never reinterpreted.  Candidate-to-twin ratios, mean pair wall seconds
and compile seconds are reported as diagnostics only, beside the fast-literal
year's 1.458 s/pair and 890 s compile; they cannot change the verdict, and
the timing difference mixes `nemo_fast` with the two early exits and the
later main changes.

## Why a GPU year

Only a full year shows NEMO's year-scale twin spread, which is what the bar
is built from; a CPU year takes many hours.  About 40 minutes on one V100S.

## Gates before the run

- Claim and plan reviewed twice before coding (round 1 HOLD/HOLD, round 2
  Argon LAND / Carbon HOLD, every finding fixed or answered); code diff
  reviewed LAND/LAND.
- New tests fail with their fix reverted: card stamp read by the coupled step,
  `nemo-fast` refused outside its scope, scope held only for `nemo-fast`,
  fp64/native policy per arm, cold-start card stamp, C0-C2 refusal, native
  transcendentals under `nemo_fast`.
- Exact (`libm-cpu`) and fast-literal arms unchanged: lowered fixture programs
  and REC_C2 cold-start state bit-identical before and after (both reviewers).
- Receipt citation map: 0 status changes over 4,618 entries.

## Result (measured 2026-11-28 and 2026-11-29)

- **Verdict: CONFIRM.** `PASS_C4_12_OF_12` under `--math nemo-fast` on
  `a37462a4bf`, one V100S (`phase3/work/c4_gpu_nemofast/score.json`, sha256
  prefix `d74678f2d888da98`).
- Closest quantity: December barotropic-streamfunction RMS difference
  0.190 Sv against its bar of 0.202 Sv (3x the twin's 0.067 Sv), 0.94 of the
  bar; September to November 0.82-0.83.  The error is still growing at year
  end (the remaining margin shrinks from 17% to 6%), so this verdict covers
  one year only.
- December SST RMS difference 0.022 K against the twin's 0.010 K (bar
  0.030 K); fast-literal on the same commit 0.0092 K.
- Attribution, run afterwards on request: the same commit with `--math
  fast-literal` scores `PASS_C4_12_OF_12`, and its score file is
  byte-identical to the verified e9d9 year's
  (`phase3/work/c4_gpu_e9d9/score_d238.json`: all 2,052 numeric month
  entries, 756 of which depend on the run), as are all 12 monthly saved
  model states; its closest quantity is at 0.47 of its bar (February SSS).
  The later main changes and the early exits therefore leave the
  fast-literal trajectory unchanged, and the wider gap comes from
  `nemo_fast` itself.  Fast-literal already uses native transcendentals, so
  the part of `nemo_fast` that differs between the two runs is the removal
  of the source-rounding guards.
- Diagnostics: mean pair wall 0.375 s (fast-literal on the same commit
  0.771 s; e9d9 fast-literal 1.458 s); compile 454 s (1,017 s; 890 s).

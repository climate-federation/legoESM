# MG2 / Morrison: gradient-only gate on absent hydrometeors

Evidence for the fix in `_warm_rain.py` (`div_gated_tangent`,
`mg2_absent_gradient_gate`), `morrison.py` (snow-number aggregation limiter)
and `integration.py` (gate at the Morrison entry of the hydrostatic
microphysics wrapper).  The forward model is bitwise unchanged; only the
reverse pass changes.

Setup of every run below: production AMIP deck (`config/amip/amip_production.yaml`:
MPAS hydrostatic L32, CAM6 suite, Morrison/MG2 with two-moment snow, CLUBB,
`cld_macmic_num_steps: 3`, dt 112.5 s, physics every 16 steps, radiation every
32) at `--resolution 3` (642 columns), ERA5 1979-01-01 IC, fp64 runtime,
RRTMGP in fp64 (diagnostic), A100 80 GB unless marked CPU.  Gradients are of a
fixed random projection of the end state (or of the physics-call output)
w.r.t. T and q_v (plus q_i / N_s where stated); FD is central along a fixed
random direction.  Instruments: `scripts/validate/production_ad_map.py`
(`--stage step|physics|components|eqns` with `--stash-grads`,
`--stash-modules`, `--load-state`, `--h-sweep`) on branch
`feat/pll-mpas-checkpointing`; they land with that branch's PR.

## 1. The defect

32-step window (one hour, two physics calls), GPU: AD -9.9e84 vs FD -8.0e6.
The per-step adjoint record (identity custom_vjp tap writing max|cotangent|
per state leaf into a `jax.ref`, `runs/mpas_seg_stash-0-28780080.txt`)
puts the whole amplification inside ONE call: the step-16 physics step
(x1.5e86, landing on cloud ice q_i).  Dynamics steps change the adjoint by
<= 10 % per step.

Same physics call, bit-identical inputs (state saved to .npz, sha256 digest
printed and matched), both backends (`runs/mpas_x_*`):

| state \ backend | GPU AD | CPU AD | FD (both) |
|---|---|---|---|
| advanced on GPU | 1.3e75 | 1.2e58 | 1.95e3 |
| advanced on CPU | 2.0e77 | 2.5e58 | 1.95e3 |

Model defect on both backends; the backend changes only its size.

Module taps inside the call (input and output of every module call;
CLUBB and Morrison alternate three times per call): the cotangent jumps
inside the 2nd and 3rd Morrison calls (x2e87, x2e31), on the snow number
N_s at cells where N_s == 0.  Per-equation reverse pass of each Morrison
call (`eqn_trace`: forward and reverse one jaxpr equation at a time; summed
per-equation gradient == `jax.grad` to roundoff on every leaf;
`runs/mpas_eqns_micro-0-28877034.txt`): the largest single-equation gains are
the MG2 conservation limiters, ratios (available/dt + sources) / sink, at
stocks and sinks of 1e-223 .. 1e-291 -- far below MG2_QSMALL = 1e-18:

| equation | gain | primal |
|---|---|---|
| snow-number aggregation limiter (`morrison.py`) | x1.2e28 | 2.6e-223 |
| q_i conservation ratio (`mg2_qi_conservation_ratio`) | x2.5e13 | 2.1e-291 |

MG2 switches its processes off below qsmall but keeps computing with the
sub-threshold amounts in these places; the derivative of an O(1) ratio of two
1e-250 amounts is ~1/amount.  Correct for the code, meaningless physically,
and it does not cancel in floating point.

## 2. The fix (gradient only)

1. `div_gated_tangent(x, y, live)`: `x / y` forward bitwise; tangent
   `(dx - (x/y) dy) / y` where `live`, exactly 0 elsewhere.  Used in the two
   limiters, `live` = stock (q_avail; snow mass q_s) >= MG2_QSMALL.
2. `mg2_absent_gradient_gate(x, mass)`: value unchanged, held constant for
   the gradient where `mass < MG2_QSMALL`.  Applied at the Morrison entry of
   `_make_hydrostatic_microphysics` to every hydrometeor mass and, keyed on
   its mass, to every number concentration.

| check (GPU, step-16 state / 32-step window) | before | limiters only | limiters + entry gate | FD |
|---|---|---|---|---|
| one physics call (full physics), AD | -1.9e70 | -1404.32 | -1404.32 | -1778.28 |
| one physics call (no radiation), AD | -2.2e70 | 2155.34 | 2155.34 | 1952.02 |
| 32-step window, AD | -9.9e84 | -4.7e72 | **-7.98028e6** | -7.98921e6 |
| 32-step adjoint jump at step 16 | 1.5e86 | 1.8e80 | 1.8e12 | |
| d/d N_s at Morrison call 2 / 3 input | 1.2e122 / 1.9e99 | same | 2.1e3 / 3.0e3 | |

The 32-step GPU gradient is FD-consistent to 1.1e-3 after the fix, and its
step-16 jump equals the CPU's pre-fix profile (1.820e12) to 4 digits.

The remaining 10-27 % one-call mismatch is not this defect: the entry gate
leaves that AD identical to 7 digits.  CLUBB alone showed AD/FD = 6.1 at the
default FD step; an FD step sweep (`runs/mpas_kink_*`) converges to AD to
5 digits (1.0000 at 1e-4 and 1e-5 of the default step), i.e. a kink in the
temperature direction, not an adjoint error.  The one-call mismatch was not
swept (PLAUSIBLE: the same FD artefact).

## 3. Known differences and limits

- Gradient only, forward bitwise (tested).  In gated cells the gradient is
  that of a function in which sub-qsmall hydrometeor amounts cannot influence
  anything; it is discontinuous at MG2_QSMALL.
- Holding an input constant moves rather than removes sensitivity: where the
  scheme deletes a sub-qsmall amount, d(q_new)/d(q_old) reads 1, not 0.
- Scope: the ENTRY gate acts on Morrison in the hydrostatic/MPAS wrapper only.
  The two LIMITER gates live inside `morrison_microphysics`, so every Morrison
  caller in MG2 mode (SCM, nonhydrostatic, training harnesses) gets the
  limiter change.  The gated q_i also changes the gradient of the wrapper's
  ice cloud fraction in absent-ice cells.
- `mg2_qi_conservation_ratio` keys its gate on its stock against the mass
  threshold.  At the ice-NUMBER limiter the stock is N_i (a number), so the
  gate practically never closes there -- deliberately: keying it on q_i was
  MEASURED to restore the 1e75 adjoint (section 5).  The deposition limiter's
  stock is a vapour excess, where the gate only bites at the max(., 0) kink.
- Gating a limiter's FACTOR (not the limited product) removes its half of the
  `sink * (stock / sink)` cancellation, so the limited sink keeps
  `factor * d(sink)`.  That is benign at the two gated limiters (measured) but
  is the mechanism of the regression above; a product-level rule would be the
  robust form (not done).
- Not covered: tiny intermediates created inside one Morrison call (only the
  two named limiters gate those), and N_s where q_s >= qsmall but N_s ~ 0:
  d/d N_s at Morrison call 1 is still 2.5e92 at such a cell
  (`runs/mpas_gate_phys16-0-28897363.txt`).  It did not affect the 32-step
  window (which differentiates T and q_v); a loss on N_s would see it.
- The q_i cotangent entering step 16 is still 9.7e15 (CPU had the same
  before any fix).

## 4. Tests

`tests/atmosphere/microphysics/unit/test_mg2_limiter_gated_tangent.py`,
`tests/atmosphere/microphysics/unit/test_mg2_absent_gradient_gate.py`:
forward bitwise vs the plain division / ungated wrapper; planted sub-qsmall
stock: pre-fix derivative > 1e25, post-fix 0; present cells: gradient equal
to the plain one (rtol 1e-12); non-finite cotangent in a gated cell does not
leak; `check_grads` on the gated division; non-vacuity: each gate removed ->
the absent-cell test fails.  Microphysics suite + hydrostatic microphysics
tests: 984 passed; the 6 failures fail identically on unmodified main
(5 fixture-input regenerations differing in the last bit on this node type,
1 segfault in `test_morrison_nr_consistency_limiter`).

## 5. Review (fresh-context Claude agent; codex and GLM unavailable here -> UNREVIEWED by the mandated pair)

Findings, all CONFIRMED by the reviewer with snippets, and what was done:

| finding | action |
|---|---|
| second-order (Hessian) NaN in gated cells: the tangent divided by the gated tiny y | tangent divides by `where(live, y, 1)`; Hessian test fp64 + fp32 |
| per-volume N_c/N_r gated before the density conversion: absent number reached T, p, q_v through rho | gate applied after the conversion as well |
| CAM6 prognostic-Nc activation read an ungated N_c | reads the gated per-mass N_c |
| wrapper test used one presence mask for all species: a mis-keyed number gate passed | own mask per species, N_s included; mis-keying N_c->q_r etc. now fails the test (checked) |
| ice-number limiter keyed its gate on N_i (a number) against a kg/kg threshold | tried keying on q_i: MEASURED regression, one physics call back to AD 1e70 vs FD 1.8e3 and the 32-step window to 4.4e87 (bisection: reverting only this change restores AD -1404.32 vs FD -1778.28). Reverted; recorded as a known difference |
| deposition limiter gate undocumented; limiter scope wider than the README said; gradient-shift effect undocumented | documented (section 3) |

Confirmed fine by the reviewer: forward bitwise in fp32/fp64, eager and jit;
first order under vmap/jit/scan/remat/jacfwd with a boolean `live`; no
non-finite leak from a gated cell; the species mapping; the limiter tests'
non-vacuity; no new constants or private imports.

## 6. Ice-number limiter: the factor gate replaced by a product rule (2026-12-14)

Section 3 noted that gating a limiter's FACTOR drops half of the
`sink * (stock / sink)` cancellation and that "a product-level rule would be
the robust form (not done)".  The ice-number limiter's gate keyed on the
stock `N_i`, said to "practically never close"; it closes at `N_i = 0`
exactly with `q_i > 0`, a state the classical WeatherBench lane produces
every step (number cleared by the post-step limiter or clipped at the
scheme input, mass brought back by transport).

Measured (T63 L32 ERA5 start, classical WB deck, forward mode, fp64; one
column, model step 6, Morrison call 3 of the macmic cycle, level 27,
`q_i = 1.04e-6`, `N_i = 0`; single-column replay reproducing the saved call
to 1e-11):

| d(dN_i/dt at level 27) / d(input at level 27) | central FD (converged over 6 decades of step) | AD, gated factor |
|---|---|---|
| q_i | -3.106e4 | -3.106e9 |
| cloud fraction | -0.2355 | -2.393e4 |
| q_c | 1.048e4 | 1.048e9 |
| T | 0.0277 | 2763 |
| N_i (one-sided) | 0.036 | 3763 |

AD was `1/(1 - omsm) = 1e5` too large in every entry: the limiter binds
(`r << 1`), the true post-process number is `(1 - omsm)(N_i + src dt)`, the
gated tangent kept `F d(sink)` alone.  That number sizes the ice fall speed
(`mg2_ice_sedimentation`), which multiplies the number arriving from the
level above, and 20 calls compounded to tangent/primal 1e13 within one model
step; the training gradient norm over 8 optimizer steps was 43, 30, 5.1e18,
4.5e15, 3.3e4, 5.8e4, 2.2e9, 4.6e5 (clip norm 1).

Fix: `mg2_limited_sink` (`_warm_rain.py`), the limited sink with the exact
derivative of the product, `d(s F(r)) = F ds + (s/snk) F'(r) (omsm dx - r
d snk)`; forward bitwise.  Used at the ice-number limiter only (votes: form
A product rule, scope A this limiter only; author A/A, codex A/A, GLM
unavailable, HTTP 429 twice).  The ice-mass and deposition limiters keep
their gates (measured benign, section 3).  Tests:
`tests/atmosphere/microphysics/unit/test_mg2_limited_sink_product_rule.py`
(the saved column is its fixture).

After the fix, same replay (single column, fp64): AD d(dN_i/dt at 27)/d(q_i,
cloud fraction, q_c, T at 27) = -31059.107, -0.2354762, 10482.378, 0.0277125
against the central differences -31059.112, -0.2354762, 10482.379, 0.0277126;
a second call of the same step (call 6) agrees likewise.

Open (measured, not changed): with respect to `N_i` ITSELF at `N_i = 0`
exactly, AD gives 1881.6 against a one-sided (upward) difference of 0.036.
The stock enters as `jnp.clip(N_i, 0.0)`, whose derivative at the tie is 0.5,
so the residue's derivative is `1 - 0.5 omsm = 0.5` instead of the right-hand
`1 - omsm = 1e-5` (the left-hand one is 1).  In the saved call the incoming
`N_i` tangent at that level was exactly 0, so this path carried nothing.
Whole field, all 27 saved calls of that (pre-fix) step
(`probes/ni_tie_census.py`, `runs/ni_tie_census_29738503.txt`): 18515 to
169943 cells per call hold ice mass with `N_i = 0` exactly, none with
`N_i < 0`; at most 38930 of them receive a nonzero `N_i` tangent, and the
largest such tangent is 6.1e-5 while the field maximum is 3.5e14.  At 1881.6
per unit that is 0.1 against an ice-number-tendency tangent of 5.9e4 after
the fix, so the tie is not an amplifier on this state.

Scope check (same saved state, all 589824 cells of call 7, forward replay
with a spy on `div_gated_tangent`; `runs/gate_census_*`): cells where a gate
is CLOSED while its limiter ACTS (ratio < 1.2, a real sink), and the largest
sink in such a cell.

| limiter | cells | largest sink |
|---|---|---|
| ice number (before the fix) | 32073 | 6.9e-2 #/kg/s |
| ice deposition | 27 | 1.6e-25 kg/kg/s |
| snow number | 208 | 3.1e-28 #/kg/s |
| ice mass | 0 | - |

Only the ice-number gate closed on live sinks; the other three close on
absent hydrometeors, as designed, and keep their gates.  Whole-field replay
of calls 1, 4, 7 with the fix (`runs/ni_limiter_field_replay-*`): primal
unchanged (replay against the GPU dump to 1e-8), largest ice-number-tendency
tangent of call 7 1.41e6 (the onset column) -> 5.9e4 (another column, same
before and after).  Probes: `probes/` (dump: `probe_wb_jvp_module_taps.py`
with `DUMP_K`, `DUMP_DIR`, `DUMP_NLON=0`; replays: `replay_morrison_*.py`,
`replay_gate_census.py`).

Launch check on the real trainer (T63 L32, 16 GPUs, 8 rehearsal optimizer
steps, same deck and data; `runs/launch_check_before_29718630.txt`,
`runs/launch_check_after_29731794.txt`): global gradient norm per step

| step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| before | 43.0 | 29.5 | 5.1e18 | 4.5e15 | 3.3e4 | 5.8e4 | 2.2e9 | 4.6e5 |
| after | 42.8 | 29.5 | 34.4 | 59.4 | 72.7 | 37.9 | 66.8 | 45.6 |

The gate still fails, on one leaf of 115: `snow_collect_eff` (zero gradient
behind a hard threshold; handling is the user's call).

## 7. Why `snow_collect_eff` carries no gradient (14 Dec, measured)

Not the Rutledge-Hobbs threshold.  On this lane (MG2 snow, graupel on) the
parameter is read only by `snow_to_graupel_pgsacw`, in the `rate` operand of
`min(riming, rate)`.  Forward replay of the saved global state
(`probes/rh_gate_census.py`, `probes/replay_pgsacw_census.py`,
`probes/replay_pgsacw_reach.py`; `runs/rh_gate_census.txt`,
`runs/pgsacw_census_29740686.txt`, `runs/pgsacw_reach_29740996.txt`):

- the threshold (`q_s >= 1e-4` and `q_c >= 5e-4`) is met in 8 to 38 of 589824
  cells per call (638 over the 27 calls);
- in every one of them `rate` exceeds the riming it is capped by (112 cells
  with riming, smallest ratio 69; 526 with no riming), so the minimum returns
  the riming and the derivative with respect to the efficiency is exactly 0;
- below the threshold, cells where `rate < riming` exist (about 3500 of 7400
  riming cells per call), but the nearest is 1.09 decades (12x) below it and
  none lies within one decade (3 calls).

So smoothing the threshold over any width short of a decade gives the
parameter no gradient.  codex claim review: single consumer CONFIRMED; the
`rate` formula matches the WRF/SAM source including its `dt` (its units do not
reduce to 1/s, inherited); it asked for the below-threshold measurement in
the last bullet.  GLM unavailable (HTTP 429).

## 8. Freeze of snow_collect_eff (owner decision 2026-12-14)

Commit 82b15406c4 pins `snow_collect_eff` at 0.7 in the v9 classical deck.

- Tests (job 29746034): `tests/unit/test_aimip_lane_inactive_fields.py` 32 passed;
  with the pin line removed, `test_the_wb_cam6_deck_freezes_the_gate_dead_knobs`
  fails (`runs/freeze_tests_29746034.txt`).
- Correction to the commit message ("forward model unchanged"): as a trainable
  leaf the value went through a float32 logit/sigmoid round trip and was
  0.699999988; pinned it is exactly 0.7 (codex).  The difference is 1.2e-8 and
  the parameter has no effect where the riming cap wins, which is every
  measured cell.
- Reviews: codex CLEAN apart from that wording (`runs/freeze_codex_review.txt`);
  GLM no flaw found, notes that with AdamW a zero-gradient trainable leaf would
  still decay, so the freeze is the cleaner behaviour, and that the plateau can
  move as other parameters train (re-check at the end of the run; the trainer's
  post-training reachability report does this).
- Votes (author / codex / GLM): freeze as a deck pin, not in the shared rule
  a/a/a; first job is the real training job, its start-of-run gate is the
  check, a/a/a.
- Pre-existing, not from this work (`runs/snow_number_tests_before_after_29746124.txt`):
  `tests/unit/test_wb_snow_number.py::test_the_spectral_bridge_reads_and_writes_the_snow_number`
  fails identically at 97dae5f3a6 and at 82b15406c4: column water tendency plus
  surface precipitation leaves 3.46e-12 kg m-2 s-1, 7e-9 of the snow tendency
  scale (tolerance 1e-12 relative).  Open; reported to the owner.
- Launch: job 29746247, snapshot `wbsurface_frozen/cls_82b15406c4`, 6-step
  adjoint window, output `wb_v9/runs/cam6_classical_snow`.

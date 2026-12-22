# ICON COSMO turbulence port: decisions and ForTress rules

Scope: ICON release-2026.10-public (7de853356c), `inwp_turb=icosmo`: `turbtran`,
`turbdiff`, `vertdiff` and the `turb_utilities` they call. Oracle = the compiled
Fortran (`oracle_wrapper.f90`, `build_run_turb_oracle.sbatch`), float64, byte-exact.

## Votes (author / GLM / codex; majority of three wins)

| id | decision | votes | result |
|---|---|---|---|
| V1 | port only default-config arms; non-default static switches raise | a/a/a | a |
| V2 | replay the full NWP sequence turbtran -> turbdiff -> vertdiff | a/a/a | a |
| V3 | port the cold-start init path (turbtran iini=1, turbdiff iini=1) | a/a/a | a |
| V4 | ~6 synthetic regime columns, ~40 levels, init + 5 feedback steps | a/a/a | a |
| V5 | oracle flags = ICON's (`-O0 -ffp-contract=off`), `-fdefault-real-8` build kept as byte-identical control | a/a/UNAVAILABLE | a |
| V6 | gfortran 10.2 for this oracle only (8.5 rejects turb_utilities) | a/a/UNAVAILABLE | a |
| V7 | INTENT(OUT) args filled with a payload-NaN sentinel; sentinel left = ICON-undefined, don't-care | a/a/a | a |
| V8 | byte-exact compare, file/key/manifest checks, hard failure on non-finite | a/a/a | a |
| V9 | INTENT(IN) of turbtran's two LOGICAL temporaries rests on the compiler | a/a/a | a |
| V10 | exit codes 10 = mismatch, 11 = incomplete or non-finite bank | a/a/a | a |
| V11 | stage-2a helper bank uses points from the V4 test columns (no extra T sweep) | a/a/a | a |
| V12 | GLM optional hardening (version asserts, pure.npz sha256, libm-path anchors) left unbuilt, open | a/b/a | a |
| V13 | ICON rd, p0ref in shared constants as `R_d_icon`, `p0ref_icon` | a/a/a | a |
| V14 | turbtran: port ICON's operational lsrflux=lnsfdia=T path as banked; flux/2 m outputs not consumed by the model (D1) | a/a/a | a |
| V15 | end-to-end turbtran compare vs the 6 banked calls; per-routine oracle entries only if localisation needs them | a/a/a | a |
| V16 | config = NamedTuple of the float fields read, defaults checked against an oracle tdc dump; PARAM_SPEC_TODO until wiring | a/a/a | a |
| V17 | it_start/it_end: module constants at ICON defaults (it_end = 1) | a/a/a | a |
| V18 | tke keeps the ntim axis with static time-level indices | a/a/a | a |
| V19 | diag_level_gpu (OpenACC only) not ported | a/a/a | a |
| V20 | modules mirror ICON files: icon_turb_utilities.py, icon_turb_transfer.py, ... | a/a/a | a |
| V21 | array layout (ncol, level[, comp]) as banked | a/a/a | a |
| V22 | port only the branches ICON's default selectors take; selectors are not config fields; others NOT PORTED | a/a/a | a |
| V23 | diag_level DO WHILE as a fixed-count fori_loop of masked passes | a/a/a | a |
| V24 | gfortran MIN/MAX via icon_switches.fmax/fmin; NINT round-half-away helper | a/a/a | a |
| V25 | ICON g, alv, con_h, rcpl in legoesm.constants (g_icon, L_v_icon, kappa_h_icon, rcpl_icon); con_m = nu_air; graupel local copies untouched | a/a/a | a |
| V26 | IconTurbConfig ships `__param_spec__` with all 27 fields excluded ("tiers/bounds pending, voted at wiring"), graupel precedent; PARAM_SPEC_TODO (shrink-only) untouched. Supersedes the PARAM_SPEC_TODO part of V16 | a/a/a | a |
| F1 | compare_port exits 11 (invalid, not a verdict) on a non-finite or non-float64 reference, turbtran calls not covering iini 1/0/-1, or a port dtype/shape != reference | a/a/a | a |
| F2 | fixed selectors move to icon_turb_transfer.FIXED_SELECTORS; compare_port exits 11 when calls.json cfg.turb disagrees | a/a/a | a |
| F3 | turbtran nprv/ntur required keywords (non-OPTIONAL in ICON); dt_tke/tketens/l_pat/z0_waves accepted, unused on the ported path | a/a/a | a |
| F4 | 3 fixture columns: 7 = column 0 on a lake, 8 = column 4 as a glacier (z0 5e-4 m, 263 K), 9 = column 0 with a 40 m lowest layer (h_atm 20 m); rebank everything | a/a/a | a |
| F5 | NaN reverse-mode gradients fixed in the RULE 5 stage; __physics_contract__ differentiable False until then | a/a/a | a |
| S1 | RULE 5 width fields on IconTurbConfig: limiter_rel_width, positive_part_rel_width, comparison_rel_width, default 0.01 | a/a/a | a |
| S2 | static selections exact: water, nint(fr_land), l_lake, l_sice, k_2d/diag_level, min/max of config+geometry (l_scal, fc_min, len_s, z0d) | a/a/a | a |
| S3 | sign test x>0 without second operand: scale = sum of |terms| x is built from | a/a/a | a |
| S4 | two-formula selections on traced state blended with Switches weights (and_), singular unselected branch through Switches.safe | a/a/a | a |
| S5 | fac==1 equality selects: not a switch, kept exact, gradient-safe double where | a/a/a | a |
| S6 | abs in rcld kept exact (Lipschitz kink, no relative smoothing exists) | a/a/a | a |
| S7 | nested MIN/MAX pairwise in Fortran operand order (limiter), MAX(0,x) under positive_part | a/a/a | a |
| S8 | tests mirror the AES graupel smooth tests: hard limit = oracle, per-field + all_default per call/output/column gaps JSON, check_grads order 2 per field at default, eager-vs-jit parity | a/a/a | a |
| G1 | smooth-gradient tests for limiter and comparison on the init call (00) and a time-step call (07), all 10 columns, relative perturbation of u, v, t, qv, qc, tke, tkvm, tkvh, t_g, qv_s, ps; check_grads order 2, eps 1e-7, atol 1e-6, rtol 1e-3 (AES graupel values) + VJP differs from that field hard | a/a/a | a |
| G2 | no positive part sits in its band on the bank, so that field's gradient test is on alpha0_char at u10 = 17.6 m/s (inside MAX(0, u10-17.5)'s band) and 17.4 / 30 m/s (outside) | a/a/a | a |
| G3 | the 5.9e-17 positive_part gap on 13_turbtran is kept as measured (deterministic, inside the 1e-12 floor), not investigated | a/a/a | a |
| R1 | turb_cloud sign test sig <= 0 scaled by |rsig_max*qs| (sig's own cap), not S3's |rsig_max*qs| + |rcld|: with rcld >> 0.05 qs the S3 band exceeded sig and blended cloudy states toward sig = 0 (clwc 3.4e-5 vs hard 8.3e-5, probe_smooth_r2.py) | a/a/a | a |
| R2 | ">=" tests (q >= zq_max, neutral frh >= (1-rim) frm, fh2 >= 0) as 1 - step(b - a): exactly 1 on the tie, band on the false side (step_rel's "ties go to the hard side") | a/a/a | a |
| R3 | wind norms SQRT(u**2+v**2) double-where: gradient 0 at exact calm, values unchanged | a/a/a | a |
| R4 | masked 10 m surface-layer logs and val2 made safe where k_2d < ke (static mask) | a/a/a | a |
| R5 | td_2m where patm = 0 is t_2m (ICON's MIN(NaN, t_2m)), log argument made safe | a/a/a | a |
| R6 | smooth gaps stored and asserted per field, call, output and column (S8's wording), normalised by the output's max |hard| on the call | a/a/a | a |
| R7 | "VJP differs from that field hard" requires max|g - g_hard| > 1e-6 max|g| | a/a/a | a |
| R8 | alpha0_char positive-part points 17.4, 17.6, 19.0 m/s (30 m/s was pinned by alpha0_max) | a/a/a | a |
| R9 | time-step comparison gradient test: call 07 with column 8 gz0 = 0.00995 m2/s2 (in the glacier band), gz0 also perturbed; after R1/R2 no comparison switch is in band on time-step calls | a/a/a | a |
| R10 | _norm returns s off the sqrt branch: exact 0, NaN propagates (codex r3) | a/a/a | a |
| R11 | edge-state test differentiates every floating-point input of the call | a/a/a | a |
| R12 | the R7 gradient test also asserts the hard-limit VJP finite | a/a/a | a |
| R13 | turb_cloud claim = exact outside the three 1 % bands; dew-point patm > 0 named as the one hard traced IF | a/a/a | a |
| R14 | KNOWN DIFFERENCE numbers labelled as measured at 00861af6a7, the JSON is the record | a/a/a | a |
| R15 | probe (a) evidence qualified (in-band fh2 not swept), no new sweep | a/a/b | a |
| R16 | bitwise claims scoped: six calls x 10 columns, glibc hooks, SSE4_2 no algsimp, -O0 -ffp-contract=off | a/a/a | a |

Review round 2 evidence (probe_smooth_r2.py, compute node): (a) solve_turb_budgets_sfc over 15150
(fm2, fh2, tls) points: 0 non-finite outputs at the default and at the hard limit (GLM's
in-band negative discriminant not observed; the fh2 >= 0 test itself was never in its band,
fh2_scale = 2|fh2|, so in-band fh2 is not swept: in-band fh2 < 0 only adds to v1^2, by
analysis, vote R15); (b) turb_cloud: after R1/R2 the swept points match
the hard form outside the 1 % bands of sig <= 0, dq <= 0 and q >= zq_max; inside them the
branches blend (including dq < 0 at small sig, codex round 3), the recorded smoothing gap
(corrected by vote R13); (c) reverse gradients w.r.t. rcld finite on all six calls.  GLM's claims
that Switches.safe blends denominators toward 1 inside the band and that zero sign-test scales
leave undefined gradients are refuted by the code (safe replaces only where the weight is exactly
0; _unit_ramp's double where).  Non-vacuity of test_edge_states_have_finite_gradients: fails at
af5c791717 (forward NaN, R5); with R5 only, u/v gradients NaN (R3); with R3+R5 but not R4, u/v
gradients NaN on the 4.5 m column; passes with all three (throwaway worktree).
Review round 3 evidence: codex's "R4 still divides by zero with a 5 m lowest layer and rat_m = 0.5"
is refuted by measurement (job 11790495): call 07 edge columns with a 4.5 m and a 5.0 m lowest
layer (tkvm forcing rat_m = 0.5) give finite reverse gradients w.r.t. all 30 floating-point
inputs, hhl and tkvm included; the edge test now covers every such input (R11).


Retroactive votes on choices first made without asking (coordinator 2026-12-16;
(a) keep, (b) alternative). Codex's (b) reasons: U4 keeps prescribed drag from
dominating the wind evolution; U7 each reported range then holds only uncovered lines.
Majority keeps all eight; nothing reverted:

| id | choice kept | (b) | votes | result |
|---|---|---|---|---|
| U1 | timestep 180 s | 360 s | a/a/a | a |
| U2 | grid length 40 km | 13 km | a/a/a | a |
| U3 | land SSO std. dev. 100 / 30 / 400 m | 200 / 100 / 600 m | a/a/a | a |
| U4 | SSO wind tendency -2e-4 u/\|U\| m/s^2 below 1500 m, land | -5e-5 | a/a/b | a |
| U5 | convective TKE source 1e-4 m^2/s^3 below 2 km, tropical column | zero | a/a/a | a |
| U6 | dynamics-input noise (w, hdef2, hdiv, dwdx, dwdy), seeded | zero | a/a/a | a |
| U7 | coverage report merges uncovered lines <= 3 apart | no merging | a/a/b | a |
| U8 | debug flags `-g -fbacktrace -fcheck=all -finit-real=snan -ffpe-trap=invalid,zero,overflow` | add integer/logical init | a/a/a | a |

## Design decisions (user, relayed by the coordinator 2026-12-16)

- D1 (Q2, option 1): when wired, surface sensible/latent/momentum fluxes come from the
  repo's existing surface/land code.  turbtran supplies only in-column pieces (transfer
  coefficients and surface-layer profile quantities turbdiff needs) and must not compute
  its own surface fluxes in the model.  Deformation, divergence and w-gradients come
  from the dycore.  The scheme is a selectable option; defaults and production configs
  unchanged (any change there = ask the user).
- W1 (vote 2026-12-16, coordinator/GLM/codex a/a/a; follows from D1, so a vote): turbtran
  receives the repo surface state (T_sfc, q_sfc, roughness) as input; vertdiff uses the
  repo's surface fluxes as an explicit lower-boundary flux; turbtran's lowest-level
  coefficients are used only in the column (TKE lower boundary, 2 m diagnostics) and
  never to compute a surface flux; the mismatch between turbtran's implied flux and the
  repo flux is measured on the 10 banked columns and recorded as a KNOWN DIFFERENCE.
  Rejected (b): drop turbtran from the wired model and diagnose the ke1 TKE boundary from
  the repo's u* and buoyancy flux (leaves the port test-only, changes ICON's TKE boundary).

- D2 (user decision 2026-12-16, relayed by the coordinator): ICON cloud cover
  (cldcov_koe / cover_cosmo, ported bitwise on PR #2960, branch
  feat/icon-physics-small-schemes, both reviewers SHIP) is wired TOGETHER with ICON
  turbulence.  At the wiring stage: merge that branch's cloud-cover commits into this one
  and make cloud cover selectable only with the ICON turbulence option; it takes the
  moisture variance and the other turbulence outputs from turbdiff.  The new sub-grid
  cloud-water field is allocated only when that option is selected, so every other config
  keeps the same state.  No default or production change; detail choices go to a vote.
  turbdiff and vertdiff come first.  (Relevant open review point: GLM stage-3a finding 4,
  return turbdiff's SDSS separately from the cloud cover it replaces in rcld, so the
  wiring cannot feed one as the other; to be voted at wiring.)

## Stage 3 votes: turbdiff (2026-12-16, author/GLM/codex)

- T1 a/a/a: port exactly the banked path (icon_turb_diffusion module docstring); every
  other selector or switch raises ValueError (`check_path`, `PORTED_PATH`).
- T2 a/a/a: the oracle cfg dump grows the turbdiff_config fields turbdiff reads;
  `compare_port --routine turbdiff` refuses (exit 11) a bank whose dumped values differ
  from IconTurbConfig/PORTED_PATH; a c_diff +1 ULP mutant must exit 10.
- T3 a/a/a: new `icon_turb_diffusion.py`; shared routines generalised in
  `icon_turb_utilities.py`, one function per Fortran routine (adjust_satur_equil,
  solve_turb_budgets, bound_level_interp, prep/calc_impl_vert_diff); turbtran re-verified
  bitwise after the generalisation.
- T4 a/a/a: in-body ICON literals become named module constants; turbdiff_config scalars
  and selectors become IconTurbConfig fields at ICON defaults, excluded in __param_spec__
  (tiers voted at wiring, V26).
- T5 a/a/a, corrected by T5b a/a/a (T5's premise was wrong: the wrapper passed edr and
  tur_len_scale as NULL, i.e. ldiagnose_tke = F): re-bank with both associated (the
  ldiagnose_tke = T path) as extra outputs; every array of the old bank must be
  byte-identical in the new one (`run_oracle.py --superset`), proving no feedback; port and
  compare edr and len_scale too.
- T6 a/a/a: stage 3a = turbdiff hard form, bitwise; 3b = RULE 5 smoothing with the three
  tests per switch; then vertdiff; then wiring (W1).

Stage 3a review round 1 (GLM SHIP; codex FIX, 6 findings) -> fix votes X1-X6, a/a/a on
all (author/GLM/codex):
- X1: turbdiff raises unless nprv = ntur = 0 with one tke time level (ICON's only callers,
  mo_nwp_turbdiff_interface.f90:595 and mo_nwp_phy_init.f90:1672/1819, pass nprv = nzprv,
  ntur = 1, ntim = 1); the init call's ntim copy loop is gone.
- X2: check_path covers the turbdiff selectors that are IconTurbConfig fields; the
  turbtran-fixed selectors are hard-coded and checked against the bank by compare_port;
  STIC outputs (loutbms/loutsso/loutnst) not ported, imode_frcsmot dormant at frcsmot = 0.
- X3: compare_turbdiff fails closed: every non-width IconTurbConfig field, PORTED_PATH and
  FIXED_SELECTORS key must be in the dump (deletion test).
- X4: banked outputs = port outputs + explicit passthrough allowlist (u, v, t, epr, rhoh,
  tfm, tfh, tfv, u/v/t_tens, tprn; tket_hshr on init), both ways; tprn left the port.
- X5: each banked call also runs with edr = len_scale = None; every other output must be
  byte-identical and both must come back None.
- X6: the module docstring states the bitwise claim holds at ICON_TURB_HARD_LIMIT.

Stage 3a review round 2 (GLM SHIP with F1; codex FIX, 2 findings) -> votes Y1-Y3 (author/GLM/codex):
Y1 a/a/a, Y2 a/a/a, Y3 a/a/b (codex: "would reject the cited ICON calls"; refuted: Fortran
nprv = ntur = 1 is 0-based index 0 here, which the guard accepts, as the bitwise test shows).
- Y1: the X5 check requires presence, dtype, shape and bytes of every non-diagnostic output.
- Y2: turbdiff raises if a step-only input (tkred_sfc*, hdef2, hdiv, ut_sso, vt_sso,
  tket_hshr) is passed on iini = 1; ICON's init call does not pass them.
- Y3: turbtran gets the X1 guard (ICON's turbtran callers, mo_nwp_turbtrans_interface.f90
  :562/:891, pass nprv = nzprv, ntur = 1, ntim = 1).

Stage 3b smoothing votes (2026-12-16, author/GLM/codex). Every other traced MIN/MAX/
MAX(0,x)/comparison follows S1-S8 (limiter pairwise in Fortran order, positive part with
the S3 scale, geometry/config MIN/MAX exact, ABS exact):
- U1 a/a/a: SQRT at a zero argument (tketens' SQRT(2 MAX(upd,0)), the circulation term's
  SQRT(fakt tls l_hori) at rcld 0 or 1, the shear SQRT(w**2 + hdef2)) is the double-where
  sqrt (core.profile_metrics.safe_sqrt): same value, derivative 0 at 0, finite at order 2.
- U2 a/a/a: dissipation MIN(tke(nvor), tke(ntur), vel_max) is MIN(tke, vel_max) on the
  ported layout (one array), one limiter MIN.
- U3 a/a/b: circulation term SIGN(1,f)*MIN(|f|,1) = copysign(1,f) * limiter MIN(|f|,1)
  (codex b: where(f < 0, -m, m) for the -0.0 abs derivative; both forms have derivative 0
  at exactly f = 0, so the forms agree there).
- U4 a/a/a: tkvmini's gz0 < 0.01 smoothed with the comparison width (scale |gz0| + 0.01),
  l_pat > 0 static exact, blended with if_.
- U5 a/a/a: tests mirror turbtran's (test_icon_turb_diffusion_smooth.py, gaps JSON from
  `smooth_gaps.py --routine turbdiff`).
Measured on the bank, then (probe of every Switches.pos site, positive-part width only):
- Z1 a/a/a: the post-diffusion MAX(sav + upd - cur, 0) takes scale |sav| + |upd - cur|
  (the increment as one S3 term). With S3's |sav| + |upd| + |cur| (large cancelling
  cumulative terms) 95-111 of 390 levels sat in the band on every step call and the
  tketens gap was 6-28 % of max|hard|; after Z1 it is 3e-3 on one call, 0 on the rest.
- Z2 a/a/a: the init call's rcld gap 0.56 (turb_cloud over the full column with rcld = 0:
  cover jumps 0 -> 1 as qv crosses qs, the voted comparison band spans 100-102 % RH) is
  recorded as a KNOWN DIFFERENCE under the existing rule, not narrowed.
- Z3 a/a/a: eager-vs-jit parity at rtol 1e-9, atol 1e-12 * max|output| per array
  (tketens cancellation differs by 2.5e-17 on values ~1e-9).
- Z4 a/a/a: check_grads runs on the un-jitted function.  jaxlib 0.9.1's CPU backend
  segfaults (read of address 0x1 inside XLA-generated code) running the jitted
  reverse-over-forward program of a time-step call at the default XLA optimisation;
  eager and --xla_backend_optimization_level=0 pass; eigen single-thread,
  parallel_codegen_split_count=1 and max_isa=SSE4_2 still crash; each derivative program
  alone runs.  KNOWN ISSUE for jitted second-order (HVP) use on CPU.  Bisected further:
  first order too: jax.vjp(jax.jit(turbdiff)) evaluated outside jit segfaults on time-step
  call 02 when rcld carries cotangent (any level range; tke, tkvm, tkvh, tketens, edr,
  len_scale, zvari, rhon, tket_hshr alone and the sum of all outputs run); level 0 passes;
  turb_cloud, adjust_satur_equil and the rcld smoothing alone pass; turbtran's 13 outputs
  pass.  jit of the VJP (the tests' R7 form, and the training pattern) runs.  Recorded in
  the module docstring.
- Z5 a/a/a: gradient cases are the init call 01 and the first step 02 for every
  field; a gap counts only above 1e-12 (round-off satisfied the old "> 0" guard);
  comparison on 02 puts column 8's gz0 at 0.00995 inside the tkvmini gz0 < 0.01 band (as
  R9); positive_part on 01 is skipped (no positive-part band reached on the bank's init
  call).
- Z6 a/a/a (revises Z5's comparison override): with gz0 = 0.00995 in any of the four
  l_pat > 0 columns of call 02 the comparison width changes no derivative (5.4e-17: the
  tkvmini floor does not bind where the blend acts), so comparison on 02 is skipped and
  the inline tkvmini block became ``tkv_minimum`` (hard limit still bitwise) with its own
  gradient test at gz0 below / inside / above the band, floors binding.

### Stage 3b review fixes (codex review of 2c85b8df2f..8f288cdf38, votes author/GLM/codex)
- AA1 a/a/a: the SSO positive-part scale is |ut_sso*u| + |vt_sso*v| (S3: the |terms| of
  hs), not |hs|, which collapsed the band to zero width where hs crosses zero.
- AA2 a/a/a: tketens takes ``sqrt_rel`` (C1 root of the positive part, core.smooth)
  instead of sqrt of a smoothed positive part, which kept a kink at the TKE cutoff.
- AA3 a/b/a: gradient tests stay per field (the width field is shared by all its sites);
  no per-site hard overrides. Limitation recorded: a site whose band the bank never
  reaches is covered only by its own unit test.
- AA4 a/a/a: the gap mask drops only ICON-undefined elements that are non-finite.
- AA5 a/a/a: a dedicated test forces circulation_term's sqrt argument to 0 (rcld 0 and
  1, l_pat 0) and asserts finite gradients.
- AA6 a/a/a: every new sqrt site goes through Switches (width 0 gives literal jnp.sqrt).
- Checks at d70926129c: pinned job 11797763 turbdiff + turbtran BITWISE_EQUAL at the hard
  limit, gaps re-measured (cb5ede33cf), 83 passed / 2 skipped; non-vacuity job 11797764:
  AA5's test passes clean (2 passed) and fails with circulation_term's sw.sqrt reverted to
  jnp.sqrt (2 failed).
- GLM review of 2c85b8df2f..d70926129c: FIX with 8 findings, then SHIP after rebuttal
  (all withdrawn: safe_sqrt has no eps clamp; ABS, scale kinks and the U2 layout are
  settled by S6, S3 and the nprv = ntur = 0 guard; l_pat is external data (S2 class);
  sqrt(1 + 4 q2/q1) is unchanged ICON code).  Ledger notes it asked for: the shear
  SQRT(w**2 + hdef2) - w is |w| - w at hdef2 = 0, a Lipschitz kink of ICON's own
  expression, cited under S6 (no construct of the port); U1's safe_sqrt maps a NaN
  argument to 0 (NaN > 0 is false), a property of the voted form.

## Stage 4: vertdiff (2026-12-17)
- Scope by V22: only ICON's default call (itndcon 0, lentire, lsfluse = lsflcnd = T,
  ldoexpcor = ldocirflx = F, ndtr 0, kcm = ke1, ldynimp = lprecnd = lfreeslip = F,
  ilow_def_cond 2); the selectors are not arguments (compare_port.py refuses a bank that
  leaves the path).  vert_grad_diff is inlined for that path; prep/calc_impl_vert_diff
  (shared with turbdiff's TKE diffusion) gain static k_tp and lsflucond (RULE 4: extended,
  not copied), turbdiff's call unchanged.  qc reuses the scalar factorisation computed for
  the whole column at k_tp = kstart_cloud - 1, as ICON (linisetup = lnewvtype = F).
- No branch of this path depends on traced state, so no RULE 5 width; tests: bitwise,
  impl_s +1 ULP mutant, kstart_cloud bounds, check_grads order 2 (G1 tolerances), eager vs
  jit parity.
- K1 a/a/a: kstart_cloud outside 1..ke raises ValueError (ICON's array bounds; JAX would
  clamp the static slices silently).
- Job 11797790 at 8053de6677: RESULT vertdiff BITWISE_EQUAL (5 calls), turbdiff and
  turbtran BITWISE_EQUAL after the solver change, mutant exit 10, vertdiff tests 6
  passed.  Pre-existing, not this branch: test_no_inline_physics_coeffs fails on
  packages/ice/legoesm/ice/si3_orca2_state.py (_bisect_tol), a file this branch does not
  touch.

## Harness rules (audit record)

- H1 `init_satpres_coeffs(1)` before any call, as `mo_atmo_nonhydrostatic.f90:331`.
  Evidence: without it the coefficients are zero module variables (non-Cray build);
  found by the sNaN debug build, fluxes 4000 W/m2 before the fix.
- H2 undefined elements (measured, jobs 11785023/11785082): `rhon` top level,
  `zvari(:,1,0)`, `tket_hshr` outside 2:ke, all of `tket_hshr` in the init call.
  Failure condition: a new fixture or arm writing more or fewer elements; the
  sentinel-plant controls (tcm, zvari top level component 1) guard the mask.
- H3 certificate scope: each routine call for its banked inputs, not an ICON
  trajectory; vertdiff reads turbtran's surface fluxes (ICON over land: TERRA's).

## Port stage 2a review (zbnd_val, zexner, zpsat_w)

Round 1 on 3516176e4d: GLM FIX, codex FIX.
- GLM 1-2 (symmetric/shallow inputs could hide crossed-weight or 1-ULP constant mutants):
  REFUTED by measurement. Every +1-ULP constant (B1, B2W, B4W, TMELT, RDOCP, P0REF) and
  every association mutant (crossed zbnd weights, reassociated zbnd, log-split zexner,
  reassociated zpsat_w) changes 19-280 banked points; p spans 644-101688 Pa.
- GLM 3 / codex 3 (scope): bitwise is against this gfortran -O0 -ffp-contract=off build
  with glibc exp/log, not production ICON at -O2; the default jnp path differs by 1 ULP.
  Recorded in the module docstring.  No tolerance is asserted on the default path.
- GLM 5 anchors zexner(p0ref)=1 and zpsat_w(tmelt)=b1: hold (measured); not added as tests.
- codex: test literal 273.15 -> constants.T_freeze; port output shape/dtype now checked;
  banked helper outputs must be finite; a missing reference pure.npz now fails --compare;
  zbnd pairs were wrapping bottom level to top within each column -> adjacent pairs only
  (oracle_pure takes separate lengths).  codex "610.78 violates a ratchet": REFUTED, the
  hardcoded-constants ratchet passes on the module.  codex "zqvap/zdqsdt are public":
  CONFIRMED (no default PRIVATE in the module); docstring corrected.

Round 2 on the fix commit: GLM FIX (accepted the refutation; asked for versions in the
bank, committed port mutants, anchors as asserts, default-path numbers labelled as
observations), codex FIX (pure.npz compare must require the expected keys and compare
dtype/shape; compare_port must not subtract mismatched shapes; regenerated bank not shown
in the diff -> pinned job 11787958 reproduces it byte-for-byte).  All fixed: versions in
banked/PROVENANCE; tests run compare_port --mutant c4les and --mutant zbnd_cross and
require exit 10; exact anchors zexner(p0ref)=1, zpsat_w(tmelt)=b1 asserted.  No bank-size
invariant asserted (GLM 2, second half): the expected-key/shape check plus the mutant
tests already fail on a trimmed bank only if it loses sensitivity -- recorded, not built.

Round 3: GLM SHIP (optional hardening, NOT built: assert jax/glibc versions in pytest,
sha256 of pure.npz, anchors on the --libm path too -- open items, each a side decision).
codex FIX: mutant tests accepted any DIFFER; now each requires exactly
DIFFER ['zpsat_w'] (c4les) / DIFFER ['zbnd_val'] (zbnd_cross).
- Stage-4 review: GLM SHIP (its note: the qc factorisation reuse is inside the bitwise net,
  banked kstart_cloud = 6, and the impl_s mutant moves qc_tens on every call).  codex FIX,
  6 findings, fixed by votes BB1-BB6 (author/GLM/codex, codex's finding = its vote):
  - BB1 a/a/a: the test asserts the bank holds exactly the five vertdiff calls.
  - BB2 a/a/a: ilow_def_cond must be 2 in both cfg and cfg.turb.
  - BB3 a/a/a: the gradient and parity tests keep the raw sentinels (asserted to be the
    only non-finite inputs), mask those output slots, perturb only sentinel-free inputs.
  - BB4 a/a/a: prep_impl_vert_diff with lsflucond raises for k_tp > ke - 2 (ICON reads an
    unset inverse there); unreachable from vertdiff (k_tp = 0); unit-tested.
  - BB5 a/a/a: prep docstring read ranges per boundary condition.
  - BB6 a/a/a: vertdiff docstring: reads no width field; bitwise measured at the banked
    configuration (no claim for every IconTurbConfig).
- codex re-review of cfffa36c13..f27a356ef8: FIX, 2 findings, both taken (author a, codex
  a: majority): CC1 the five-call assertion reads the manifest's call sequence, not the
  filename-keyed dict (duplicates fail); CC2 prep docstring separates the weighted range
  (p = t+1..ke+1-m) from the reduced range (p = t+1..ke-1).
- Final head 9f97bc5bec: codex SHIP, GLM SHIP (stage 3b + stage 4); job 11798454
  test_icon_turb_vertdiff.py 8 passed; library code unchanged since job 11797868
  (vertdiff/turbdiff/turbtran BITWISE_EQUAL, mutant exit 10).

## Stage 5 (wiring) — authorship and merges (2026-12-17)

- AUTHORSHIP: every commit up to and including 1e62106239 (stages 1-4) is
  Claude-authored and was reviewed by codex + GLM (records above).  From 2026-12-17
  (user directive "Use codex as lead - glm and Claude review") codex authors the code,
  tests and harness; Claude orchestrates, runs jobs, commits and reviews; reviewers on
  the final head are GLM + Claude.  Votes stay three-way (codex / GLM / Claude).
- Merges (Claude, no conflicts, git auto-merge only): 8be51bcef6 = origin/
  feat/icon-physics-small-schemes @ 2076c8a764 (PR #2960, ICON cloud cover + effective
  radius; f344149b98 + one RULES.md-only commit); 15ee689387 = origin/main @ 65a8e07705
  (ICON GWD/SSO).  Files changed on both sides, auto-merged: icon_inventory.json (parses),
  driver/config.py, model_driver.py, param_collector.py, run_amip.py (all compile).  These
  merges are in the final-head review scope.
- USER DECISION 2026-12-17 (relayed): carried state = option 1, one new option-only
  physics-state field (full size only under ICON turbulence, minimal placeholder
  otherwise; CLUBB-moments precedent) carrying tke, tkvm, tkvh, rcld on nlev+1 levels and
  tcm, tch, tvm, tvh, tfm, tfh, tfv, tkr.  Other configs bitwise unchanged (test); old
  checkpoints load with a default (test); every SegmentCarry/state constructor updated.
- USER DECISION 2026-12-17: hdef2/hdiv from the dycore via ONE shared grid-generic helper
  from each grid's existing operators (also for ICON AES TMX later).

## Stage 5 votes (Claude / GLM / codex; majority wins)

- H1 a/a/a: move ice/rheology.py `strain_rates` + its per-grid privates into a shared
  grids module; ice imports from there (call sites updated, no wrapper); new
  `horizontal_deformation_divergence(u, v, grid)` built on it, over levels.
- H2 a/a/a: all grids whose lanes have operators (Voronoi, cubed sphere, lat-lon,
  Gaussian, ICON triangles); unknown grid raises.
- H3 a/b/b -> b: half levels in ICON's order: smooth sqrt of hdef2, interpolate the
  magnitude in height, square (hdiv interpolated directly).
- H4 a/a/a: each grid's existing metric treatment reused unchanged, recorded per grid.
- H5 a/a/a: lanes whose mesh has no operators (fv3_duo_column, latlon_cgrid_column,
  spectral_column, icon_nh_column): the host dycore computes hdef2/hdiv with the helper
  and passes them under one turbulence forcing key; missing key under ICON turbulence
  raises.
- H6 a/a/a: per grid, solid-body rotation gives hdef2, hdiv ~ 0, and an analytic field
  converges at the grid's expected order over 2-3 resolutions.
- M1 a/a/a: ICON turbulence returns turbdiff's saturation-deficit std-dev (SDSS, ICON
  rcld after turbdiff) as its own named output; ICON cloud cover reads it; never written
  to the generic cloud_fraction slot.
- C1 a/a/a: placeholder (ncol, 1, 1) zeros.
- C2 a/a/c -> a: one array (ncol, 5, nlev+1): rows 0-3 tke, tkvm, tkvh, rcld; row 4
  slots 0-7 tcm, tch, tvm, tvh, tfm, tfh, tfv, tkr, rest zero; raise if nlev+1 < 8;
  pack/unpack helpers with a NamedTuple view.
- C3 a/a/a: initial values from ICON's cold start (turbtran iini=1 then turbdiff iini=1)
  on the initial atmospheric state at state-initialisation time.
- C4 a/a/a: a checkpoint without the leaf loads the placeholder; ICON turbulence with a
  missing or placeholder-shaped leaf raises (no silent cold start on restart).
- C5 a/b/a -> a: sub-grid cloud water qc_sgs is its own option-gated field, same
  placeholder/loader rules.
- H7 a/a/a (codex's pick = the fix its first 5a pass proposed): codex reports (unverified)
  that the cubed-sphere and Voronoi strain_rates omit spherical connection terms.  The
  helper first MEASURES solid-body hdef2 per grid with the existing formulas; where it
  does not converge to 0 the shared helper adds the missing metric terms for its own
  output only; the moved strain_rates stays bitwise unchanged for ice; the ice gap is a
  one-line finding (no ice change without the user).
- USER DECISION 2026-12-17 Q1: ut_sso/vt_sso = the orographic-drag (SSO) tendency of
  the PREVIOUS physics step, carried as 2 extra rows of the option-only ICON turbulence
  field; zero when the SSO scheme is off; other configs bitwise unchanged.
- USER DECISION 2026-12-17 Q2: ICON cloud-cover convective inputs mapped from the repo's
  Bechtold/Tiedtke where an equivalent exists (type, updraft water, detrainment), else
  ICON's no-convection values; each mapping and each missing equivalent recorded as a
  KNOWN DIFFERENCE; per-field mapping voted.
- Stage-5b wiring votes (Claude / GLM / codex; full option text with file:line evidence
  in codex's enumeration, copied to _codex_icon_review/turbwire/enum5b_2.final.txt):
  W1 a/a/a repo SH and evaporation enter vertdiff as the bottom flux of the implicit solve;
  W2 a/a/a momentum: zero-flux matrix with the repo stress as bottom RHS (replaces
  ICON's rho_s*tvm no-slip; KNOWN DIFFERENCE per D1); W3 a/a/a host layer mass,
  Exner-weighted face heat fluxes, explicit KE-work accounting; W4 a/a/a t_g = T_sfc,
  qv_s from the lane's solved surface humidity; W5 a/a/a gz0 = g*z0 (z0m_land on land,
  SurfaceLayerConfig.z0 elsewhere); W6 a/a/a repo land fraction, l_lake False, ice from
  sea_ice_frac; W7 a/a/a z0_waves 0; W8 a/a/a native heights, dp0 = diff(p_half), epr =
  zexner(p_full); W9 a/a/a k1500m ICON rule on static reference interfaces; W10 a/a/a
  kstart_cloud = ICON kstart_moist rule (first reference midpoint below 22500 m), also
  KOE's start; W11 a/a/a l_hori = sqrt(global mean cell area); W12 a/a/a one physics-call
  interval for the three kernels and KOE; W13 a/a/a tkred_sfc* = 1; W14 b/b/a -> b
  turbtran AFTER turbdiff/vertdiff each step (ICON's certified order; coefficients for
  the next call); W15 a/a/a forcing key "icon_turb_kinematics" = (hdef2, hdiv), full
  levels; W16 a/a/a SSO tendency captured before GWD summation, carried; W17 a/a/a Km/Kh
  adjacent-interface averages, repo SH/LH/evap/ustar, diagnose_pbl_height, cloud_fraction
  None, SDSS separate, dq_c_dt = qc_tens; W18 a/a/a q_v, q_c required, optional species
  zero when absent; W19 b/a/a -> a QC solve refactored at kstart_cloud-1 with a closed
  upper flux; W20 a/a/a ktype from Bechtold/Tiedtke gated by ldcum, smooth class weights;
  W21 a/a/a pmfude_rate/plu from the existing plume quantities; W22 a/a/a rhoc_tend =
  rho*dq_c_conv_dt (zero for other convection); W23 a/a/a kcinv = nlev, peis 0, fac_ccqc
  1, cloud_num from lowest-level N_c (else 150e6 m^-3), qni = N_i or 0; W24 a/a/a ICON
  quadratic tfac, smooth endpoints 0.1 K, ice ramp 0.01; W25 a/a/a ttend_clcov diagnostic
  only (KNOWN DIFFERENCE: ICON applies it; GLM flags as user-visible); W26 a/a/a KOE once
  per step, current cc_tot/qc_tot/qi_tot to radiation optics; W27 a/a/a names
  "icon_turb" / "icon_koe" on --turbulence / --clouds, icon_koe requires icon_turb;
  W28 a/a/a all four carry-aware factories + column adapters, stateless loops raise;
  W29 a/a/a deck amip_icon_turb.yaml from amip_sundqvist_l36.yaml, smoke BOMEX L64 60 s.
- Stage 5a (codex-authored, uncommitted run job 11805617): `grids/horizontal_kinematics.py`
  holds the moved `strain_rates` (ice bitwise unchanged on cubed sphere, lat-lon, Voronoi;
  29 ice tests pass) and `horizontal_deformation_divergence`.  Measurement (H7): with the
  legacy stencils, solid-body hdef2 does NOT converge to 0 on cubed sphere / Voronoi
  (3.1e-15 -> 3.4e-15 s^-2 at C8-C32; 3.0e-14 -> 3.3e-14 at subdivisions 1-3, 1 m/s);
  lat-lon converges.  So per H7 the helper differentiates Earth-fixed Cartesian winds with
  each grid's existing scalar operator and projects onto east/north (connection terms
  included); lat-lon keeps strain_rates.  Observed orders hdef2/hdiv: cubed 1.97/1.99,
  lat-lon 1.95/1.99 (tilted axis 1.45/1.25), Voronoi 1.28-1.59/1.03-1.53, ICON
  0.82-0.95/1.10-1.35, Gaussian spectral.  13 helper tests pass (codex's run).
  ICE FINDING (not changed, user's call): the sea-ice cubed-sphere and Voronoi strain
  stencils show spurious deformation under solid-body rotation.
  Known edge: a one-cell regional cubed-sphere panel gives NaN (as the existing scalar
  gradients do).
- P1 a/a/a: cubed-sphere oblique-to-tangent Jacobian from the same halo + differences
  applied to the cell-centre position vector.  P2 a/a/a: Voronoi gradient G(f) -
  f_centre*G(1) (constants annihilated).
- USER DECISION 2026-12-17 ("Carry it"): the TKE tendency (ICON ddt_tke, nlev+1 levels)
  is row 7 of the option-only ICON turbulence field: zero at cold start, then what
  turbdiff returns.  Any further carried quantity = a new user question.
- Stage 5b first pass (codex-authored, job 11805660): carry field (8 rows incl. ddt_tke) +
  qc_sgs field, `turbulence/icon_turb.py` column kernel (turbdiff -> vertdiff ->
  turbtran, repo fluxes/stress as vertdiff bottom flux, restricted QC solve), dispatch,
  carry-aware factories and column-lane hosts, SSO capture, checkpoint default, default
  bitwise test, BOMEX L64 SCM smoke (3 steps).  Codex's targeted runs: all listed files
  pass (e.g. test_icon_turb.py 9 passed; turbtran/turbdiff/vertdiff oracle tests 18 + 21
  passed).  Remaining: direct PhysicsPipeline/compiled segment, KOE coupling, deck,
  W1(12-16) ten-column flux mismatch.
  Votes on its VOTE-PENDING (Claude / GLM / codex): V1 a/a/a H3 smooth-sqrt width scaled
  by ICON's shear floor (default effect -3.3e-14 s^-2 on the manufactured case); V2 b/b/a
  -> b interior stress-work heating split mass-weighted between adjacent layers; V3 a/a/a
  hosts without land inputs: bare-land SAI and host roughness; V4 a/a/a missing geography
  or cold-start inputs raise; V5 a/a/a icon_turb raises on paths not yet wired (direct
  pipeline, partitioned MPAS without global area); V6 a/a/a no ICON clip/floor after
  vertdiff (conservative increments; KNOWN DIFFERENCE).  GLM follow-ups recorded: global
  mean area at grid build so V5 can lift; check surface stress work is credited to the
  host surface energy budget; document column-total (not per-layer) energy closure.
- Stage 5c pass (codex-authored, job 11806852): V2 mass-weighted split (equal-split
  mutant fails the new test), direct PhysicsPipeline + compiled segments carry the ICON
  field, global-mean l_hori for partitioned MPAS, spectral checkpoint round trip.  KOE,
  deck, flux mismatch still open.  Ratchets: test_no_hardcoded_constants 4 failed,
  test_no_inline_physics_coeffs 1 failed (codex: files unchanged since 617c1afd39; to be
  checked against 015e78f294 in the verification job).
  Votes (Claude / GLM; codex's pick requested in the next task -- majority already set):
  X1 a/a: surface stress work tau.u_lowest heats the lowest atmospheric layer (closes
  within the column, CAM convention); X2 a/a: KOE ice-presence switch gets relative width
  0.01 x threshold, tfac endpoints 0.1 K; X3 a/a: icon_koe requires the fused physics
  path and raises on the unfused (cadenced) radiation path (carrying cc_tot/qc_tot/qi_tot
  would be new state = user question, raised).
- Claude review round 1 on 617c1afd39: FIX, 11 findings (ice tests import the removed
  private _strain_rates_latlon; V2; silent sea-ice/sso-stddev/cold-start fallbacks;
  lat-lon land fraction source; NH build-time refusal; pipeline refusal; stale
  VOTE-PENDING comments; unfilled SegmentCarry fields; default test vs pre-change
  commit).  Sent to codex.
- USER DECISION 2026-12-17 ("Carry 3 profiles"), overrides X3: ICON cloud cover's
  cc_tot, qc_tot, qi_tot are carried in the option-only cloud-cover field (allocated only
  under icon_koe) so cadenced radiation reads the most recent ones; other configs bitwise
  unchanged; checkpoint default; tests on both radiation paths (fused, cadenced).
- Stage 5d pass (codex-authored, job 11807110; codex X1-X3 picks a/a/a): Claude r1
  findings A1-A11 resolved (A11: 66 default arrays banked from 015e78f294, byte-equal,
  wind-tendency mutant fails); X1, X2; fused icon_koe on hydrostatic + MPAS combined
  paths with Bechtold/Tiedtke plume mappings; deck config/amip/amip_icon_turb.yaml (5
  scheme-only overrides removed); probe_host_surface_fluxes.py.  BOMEX L64 3x60 s with
  icon_turb + icon_koe: finite, column water residual 9.1e-13 rel, energy 8.0e-13 W/m2,
  max qc_sgs 4.2e-5 kg/kg.  Ratchet failures (4 constants, 1 coeffs) reproduce at
  015e78f294 (pre-existing).
  KNOWN DIFFERENCE (W1 2026-12-16), ICON turbtran vs host surface law on the 10 banked
  columns, same surface inputs: max |gap| SH 181.8 W/m2, LH 540.8 W/m2 (column 3: ICON
  203/604 vs host 21/63), tau_x 0.878 Pa, tau_y 0.263 Pa (column 5); typical columns
  within 10-40 %.  Table in the probe output / PR body.
  NOT ACCEPTED: the deck's rad_update_steps 32 -> 1 (a cadence change made to satisfy X3,
  superseded by the user's "carry 3 profiles"); reverted in 5e.
- Layout votes for the user's "carry 3 profiles" (Claude / GLM; codex's pick in 5e):
  L1 a/a: the cloud-cover field becomes (ncol, 4, nlev): qc_sgs, cc_tot, qc_tot, qi_tot;
  L2 a/a: zeros at cold start; L3 a/a: fused radiation uses the current step's KOE output
  and carries it; cadenced radiation reads the carried profiles.
- Stage 5e pass (codex-authored, job 11808737; codex L1-L3 picks a/a/a): 4-profile KOE
  carry (qc_sgs, cc_tot, qc_tot, qi_tot), X3 raise removed, deck rad_update_steps back to
  32; GLM r1 findings G1-G38 resolved or answered with evidence (fixes: G9, G14, G23-G25,
  G29, G33, G35-G38; others already fixed or false).  BOMEX L64 3x60 s icon_turb+icon_koe:
  fused water 9.1e-13 rel / energy 8.0e-13 W/m2; cadenced (every 2 steps) 1.1e-12 /
  7.4e-13; zero-optics mutant fails on both paths.  Default path byte-equal to the
  015e78f294 fixture (66 arrays).
- Votes on 5e VOTE-PENDING (Claude / GLM / codex=as implemented): Y1 b/b/a -> b sea-ice
  tile: smooth weight of sea_ice_frac around ICON's 0.5 threshold (relative width 0.01)
  blending ice and water branches; Y2 a/a/a linear z0 blend by land fraction; Y3 a/a/a
  surface saturation humidity at p_s on every host.  OPEN (scope, not choices): KOE on
  the remaining combined hosts / direct-pipeline ordering, KOE with held physics,
  subcycled micro/macrophysics or CLOUDSC, offline clt sampling of the KOE carry -- these
  paths must raise for icon_koe until wired.
- Claude review round 2 on b6799ad8e8: FIX, 10 findings (3 unvoted side decisions,
  offline clt silent drop instead of raise, Tiedtke pad thickness, partial no-change tests
  for convection adapters, compiled hold without raise, stale deck/marker comments).
  Side-decision votes (Claude / GLM / codex = as implemented b): Z1 a/a/b -> a radiation
  stays on the input state under icon_koe (KOE alone uses the advanced state); Z2 a/a/b
  -> a no ICON-only surface-temperature override in the direct pipeline; Z3 a/a/b -> a
  deck restores every removed line that still validates, removes only rejected ones
  (listed).
- Stage 5f (codex-authored, job 11808869): Y1 smooth sea-ice tile (stored per-call gaps
  at sea-ice fraction 0.505: up to 0.088 normalized on the init call, <= 9e-4 on steps),
  Y3 p_s for surface saturation, explicit raises for every unwired icon_koe path (incl.
  offline clt), deck comments.  Planted Y1/Y3 regressions fail their tests.
- Stage 5g (codex-authored, job 11809039): Claude r2 findings fixed (Z1 radiation on
  input state, Z2 ICON-only surface override removed, Z3 deck restores 3 lines, CLUBB 2
  rejected by validation; module-order assert; Tiedtke dp/(g rho) thickness; full-tree
  no-change tests Tiedtke/Bechtold; compiled raise on missing carry update); findings 3, 8,
  10 already fixed in 5f.  Regressions for Z1/Z2/Tiedtke/compiled fail on the old code.
- GLM review round 2 on b6799ad8e8: FIX (chunks 1, 4, 6; 2, 3, 5 SHIP; 7-12 not sent).
  Stage 5h (codex-authored, job 11870366): fixed M5 (zero-weight KOE classes use
  no-convection inputs), L4 (raise when Bechtold/Tiedtke omit plume), L5 (compiled qc_sgs
  update required), L6 (no hard != 0 on traced Tiedtke detrainment); others answered with
  evidence (ICON kcinv = nlev at mo_nwp_cldcov_interface.f90:301, SDSS half levels at
  mo_cldcov_koe.f90:379, type numbering, X1 booked once).
  OPEN (not voted, not implemented): SSO wake across macmic substeps; named optics
  payload for profile order; smooth routing for type-sensitive KOE settings on the
  Tiedtke integer ktype (RULE 5 question); Bechtold dt > 0 check raises on a traced
  timestep in the direct compiled path.
- Coordinator rulings 2026-12-20 (rules/oracle, not user questions): KOE type-sensitive
  switch on traced state -> RULE 5 smooth + width field + three tests; ttend_clcov is
  APPLIED under icon_koe (ICON applies it; W25 superseded), energy closure rechecked;
  ice strain 3e-15..3e-14 s^-2 under solid-body rotation = fp64 roundoff, recorded, no
  fix; cloud cover extended to every lane running icon_turb (same physics every grid) or
  a concrete reason per lane.
- Votes on the open items (Claude / GLM; codex pick in 5i): O1 a/a same carried
  ut_sso/vt_sso on every macmic substep; O2 a/a NamedTuple for the 3 KOE radiation
  profiles; O3 a/a Bechtold dt > 0 check only when dt is concrete; O4 a/a relative width
  0.01 on the continuous quantity Tiedtke thresholds for ktype, KOE blended per type by
  the weights, hard limit at width 0.
- Stage 5i (codex-authored, job 11870593; codex O1-O4 = a/a/a/a): O4 smooth KOE type
  routing (width 0.01 rel; gap 0 at default KOE settings, 0.093 on a type-sensitive
  control, column 18); ttend_clcov applied (mo_nh_interface_nwp.f90:2577; removing it
  breaks BOMEX energy by 267 W/m2); O1-O3; icon_koe on spectral column, lat-lon C-grid,
  FV3-duo, direct fused/cadenced/unfused.  Lanes that cannot take it (raise kept):
  ICON-NH column refuses icon_turb itself (needs interface water fluxes, vertdiff gives
  layer tendencies); spectral PE KOE (no held heating; its Tiedtke bridge lacks omega/
  moisture inputs); direct fused with Bechtold radiation-dependent closures or Jarvis
  evaporation.  BOMEX residuals (water rel, energy W/m2): turb-only 7.9e-13/5.4e-13,
  fused 1.1e-12/2.7e-12, cadenced 6.7e-13/2.5e-12.
- Round 3 on d0fa18b00a: Claude FIX (4, Tiedtke smooth routing); GLM FIX (carry-key
  tuples miss physstate_qc_sgs, Gaussian start, IFS hard mask, spectral guards, host
  denylist, misc).  Votes (Claude / GLM; codex pick in 5j): R1 a/a unused midlevel share
  -> class 0; R2 a/a band width 0.01*|threshold| (plain threshold scale); R3 a/a IFS
  CUMASTRN -> KOE gets the same O4 smooth routing + three tests.
- Stage 5j (codex-authored, job 11870896; codex R1-R3 = a/a/a): R1-R3 implemented with
  hard-limit, per-column gap, one-hot and check_grads tests (Tiedtke and IFS CUMASTRN);
  GLM r3 G1/G2/G5-G8 + LOW fixed; G4 Tiedtke-plume unreachable (spectral factory rejects
  Tiedtke, convection/integration.py:1823).  BOMEX water 1.15e-12 rel, energy 2.7e-12 W/m2.
- Votes on 5j VOTE-PENDING (Claude / GLM; codex pick in 5k): P1 a/a KOE heating in the
  spectral ledger as on the hydrostatic path; P2 a/a spectral PE passes the same KOE
  config; P3 a/a direct SingleColumnGrid icon_turb raises unless the caller supplies
  area; zero horizontal gradients there = KNOWN DIFFERENCE.
- Stage 5k (codex-authored, job 11871178; codex P1-P3 = a/a/a): P1-P3 implemented, one mutant-failing test each.  KNOWN DIFFERENCE: direct SingleColumnGrid icon_turb uses zero horizontal wind gradients (hdef2 = hdiv = 0).
- Claude final review on 3aa0230c4b: SHIP.  OPEN (LOW): R2 band width is 0 when the
  surface moisture flux threshold is 0 (hard step there; docstring note missing); IFS
  per-column KOE gap and one-hot test not mirrored from Tiedtke; spectral driver never
  passes budget_ledger to make_physics (pre-existing; ledger silently absent there).
- GLM final review on 3aa0230c4b: FIX.  Stage 5l (codex-authored, job 11871469): F3
  restores KOE fractional midlevel accumulation (WRF module_cu_tiedtke.F:2661; measured
  WRF midlevel cloud-cover gap 0.139), F4 IFS KOE requires explicit config, F5 width
  validated at kernel entry, F7 step-zero restarts require the carry, F8/F9 gating and
  grid-area checks, spectral budget_ledger raises; F2 false (the one-sided ramp is
  zero at and below the strict oracle threshold, cubasmcn.F90:146); F6 already validated.
  Vote F1 (Claude / GLM; codex had no pick, flagged pending): a/a -> the convection
  scheme's own active-plume mask (ldcum) stays as delivered; KNOWN DIFFERENCE.
  Verification job 11871425 on 3aa0230c4b: one NEW ratchet failure,
  test_no_hardcoded_constants[test_icon_koe_lanes.py]; the other 5 also fail at 015e78f294.
- Reviews on 35b199ade9: Claude FIX (WRF midlevel weight double counted over both
  ascents; IFS keeps last level; stale VOTE-PENDING; F2 wording inverted: the ramp is zero
  AT and below the strict threshold and rises above it); GLM FIX (restart checks disagree,
  empty carry -> {}, spectral KOE bypasses radiation pairing, pipeline builds a default
  KOE config per call, rrtmg message, vacuous seed-test loop, widths accept NaN/inf).
  Votes (Claude / GLM; codex pick in 5n): M1 a/a both ports w = 1 - prod_k(1 - w_k) over
  the FINAL ascent only; M2 a/a spectral budget_ledger + icon_koe raises at config
  validation; M3 a/a same radiation pairing check on the spectral lane at config build.
- Stage 5n (codex M1–M3 = a/a/a): a single midpoint launch gives 0.5 in both ports.
  The earlier WRF two-ascent accumulation gives 0.75 on that control. Two eligible
  IFS launch weights of 0.5 and 0.15625 combine to 0.578125; keeping only the last
  gives 0.15625. The banked WRF midlevel cloud-cover gap is 0.277751, replacing
  the 5l result. The IFS midlevel gap is 0.277751 at both tested lifetimes.
- Stages 5m/5n/5o (codex-authored; codex M1-M3 = a/a/a): constants ratchet fixed in the
  lanes test; F1 KNOWN DIFFERENCE note; M1 both ports w = 1 - prod(1 - w_k) over the final
  ascent (single midpoint launch 0.5 both ports; WRF midlevel KOE gap 0.278, IFS 0.278);
  M2/M3; restart checks unified; KOE config resolved once per pipeline; NaN/inf widths
  rejected.  5o: production convection bitwise equal to main 65a8e07705 in x64 (IFS-
  faithful Bechtold with the deck's settings, Sundqvist-deck Bechtold, default Tiedtke,
  MPAS Zhang-McFarlane); fixture tests/unit/fixtures/production_convection_65a8e07705.npz.
- Merge aa748f5d85 reviews: Claude FIX (no tests on the two joint-path raises; ICON-
  Bechtold+KOE raises at trace time; main's learned-physics/ICON-Kessler guard moved);
  GLM FIX (spectral checkpoint save filter narrowed -> COSMO/KOE carries maybe not saved;
  MPAS load validator outside the column-lane gate; Gaussian restore not option-gated;
  compiled fused-KOE+Kessler test may never enable KOE; legacy-checkpoint test fails at the
  wrong leaf; unrecorded level count 8).  Votes (Claude / GLM; codex in 5q): K1 a/a refuse
  ICON-Bechtold+KOE at physics construction + test; K2 b/b restore main's
  validate()/learned-physics code exactly here; its NameError defect is reported to the
  coordinator for a separate PR against main.
- Stage 5q (codex-authored, job 11902846; codex K1/K2 = a/b): merge-review findings fixed (ICON-Bechtold+KOE refused at construction; joint-path refusal tests with planted-guard failures; Gaussian restore clears stale carry; spectral options-on round trip; FV3-duo kinematics forcing); K2 main's validate() restored verbatim (issue #3013).  MPAS TOFD+KOE stays refused (ordering not wired; OPEN scope).
- Final reviews on 4240800af9: Claude SHIP, GLM SHIP.  OPEN (LOW, recorded, not fixed):
  restore now clears the physics carry on every spectral/Gaussian reload (only affects
  in-process reloads); GLM's use_ifs_ascent note is refuted by bechtold.py:2206 (kernel
  already requires the IFS ascent for the ICON variant); unguarded update() on restored
  ICON turbulence carry if None; three test-strength suggestions in
  test_physics_state_carry.py (zeroed decoy, per-leaf gate reload, Kessler instead of
  injected q_c).  OPEN: 4 jitted turbtran gradient cases (job 11903695 measuring).
- Jitted turbtran gradient cases (job 11904093, pinned aa748f5d85, CPU x64): 4/4 PASS
  under jit; 901 s, 879 s, 308 s, 197 s per case; peak RSS 63 GB.  Not a hang: very slow
  and memory-heavy order-2 check_grads.  Cause NOT yet measured (compile vs execute split
  and jaxpr size pending) -> OPEN performance defect.

## Remaining turbdiff routines (2026-12-21)

- Forcing smoother vote (Claude / GLM / lead author = a/b/a): port. ICON's
  `mo_turbdiff_config.f90:133-136` defaults are `frcsmot=0` and `imode_frcsmot=2`.
  Both `run/exp.exclaim_uncoupled_R02B06L120:306-307` and
  `run/exp.mch_opr_r04b07:397-398` select 0.2 and mode 2. This supersedes
  the forcing-smoothing restriction in T1/X2.
- Follow `turb_diffusion.f90:1687-1705`: only positive factors activate the
  smoother. Mode 1 is global, mode 2 uses the geographic mask at runtime,
  and initialization smooths globally in both modes. Mode 2 skips the entire
  stencil when no column has a positive mask. Other selector values follow
  ICON's equality test against 2. The namelist defines no additional numeric
  bounds. The factor remains a static configuration parameter outside training.
- `mo_nwp_phy_init.f90:424-430` derives the mask from absolute cell latitude
  alone, and `mo_nwp_turbdiff_interface.f90:638` passes that field. Neither the
  mask decision nor the config dispatch introduces a traced-state switch
  under RULE 5. The existing S3 scale for the thermal sign test sums the
  magnitudes of the stenciled terms using the absolute stencil weights.
- The discretized-momentum-weighted forcing sum is conserved by the stencil
  over two or more interior levels. The exact weighted-sum test uses the
  dyadic routine fixture. With one interior level, ICON executes both endpoint
  updates on that level and the weighted sum can change. The routine fixture
  records this behavior directly.
- Inventory votes: retain V19 for `diag_level_gpu` (CPU selects `diag_level`,
  `turb_transfer.f90:1747-1753,1990-1996`). `turb_stat` is SCLM-only and
  its source spells the declaration `INTiEGER`
  (`turb_utilities.f90:1692-1702,1859-1863`). `zqvap_old` and `zdqsdt_old`
  have no ICON callers (`turb_utilities.f90:3394-3402,3417-3425`; inlib.mk.in
  only lists the symbol names). All four stay unported.
- Use the existing ForTress x64 bitwise comparison and the existing order-2
  gradient settings. See `banked/smoothing/PROVENANCE` for the fixture cases
  and coverage scope.

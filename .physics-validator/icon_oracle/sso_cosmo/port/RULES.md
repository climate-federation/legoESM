# ICON NWP sub-grid orography drag (mo_sso_cosmo) port — ForTress rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `src/atm_phy_schemes/mo_sso_cosmo.f90`
(`sso`, `sso_setup`, `gw_stress`, `gw_profil`), gfortran 8.5.0 `-O0 -ffp-contract=off`
(no `-fdefault-real-8`: every literal is `_wp`, wp = dp), plus a `--coverage` build; both
bitwise equal on every banked output. `oracle_wrapper.f90` calls `sso` once per column
(`ie = 1`, `ldebug = .FALSE.`, all optional outputs present) and returns ICON's in-place
floored `psso_gamma`; shims for `mo_exception` / `mo_fortran_tools` only.
Port: `packages/atmosphere/legoesm/atmosphere/physics/gravity_wave_drag/icon_sso.py`
(standalone, vote S1: no driver wiring, no dispatch entry, no config/CLI/deck change).
Bitwise configuration: x64, glibc `atan` / `sin` / `cos` via the `_atan` / `_sin` / `_cos`
hooks, `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`, ICON's
constants (grav, rd, cpd from `mo_physical_constants`) passed as `g`, `R_d`, `c_pd`.

## Rules

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| S1 | `x**2` (integer literal exponent) | real(8), -O0 | `x * x` (gfortran lowers it so) |
| S2 | `ATAN`, `SIN`, `COS` | real(8) | `_atan` / `_sin` / `_cos` hooks; glibc host callbacks in the bitwise run, `jnp` otherwise |
| S3 | `SQRT`, `+ - * /`, `MAX`, `MIN`, `ABS` | IEEE fp64, no FMA | `jnp` equivalents in Fortran's left-to-right order (`a/b/c` kept as `(a/b)/c`) |
| S4 | `DO j3 = ke, mi3h, -1 ... IF (lo1(j3) .NEQV. lo1(j3+1)) k = j3` (last write wins) | `lo1(ke1) = .FALSE.` | `min(where(toggle & J >= ke/3, J, ke))` |
| S5 | `mi3h = MIN(ke-2, MINVAL(kknu))` (CPU build) | oracle at nproma = 1 | per column `min(ke-2, kknu)` (vote D2; KNOWN DIFFERENCE 2) |
| S6 | sequential sums over levels (blocked-flow wind, blocked-layer N^2 and rho, Froude integrals, `gw_profil` recursion, surface-stress flux) | order matters bitwise | `lax.scan` in the Fortran loop direction (`reverse=True` for upward loops) |
| S7 | `IF (llo) ZU = x + 2 Gvsec` with `llo = x < Gvsec .AND. x >= -Gvsec` | traced x | `where(window, x + 2 Gvsec, x)`; soft: `x + 2 Gvsec * w` |
| S8 | integer level index `k` (kkenvh, kkcrith, kcrit) used as `IF (j3 >= k)` and `a(k)` | width 0 | boolean masks and direct gathers (literal); width > 0: monotone soft masks of the crossing quantity, lookups = sums with one-hot weights (mask differences) (vote D4, H1, H2) |
| S9 | `SIGN(MIN(ABS(x), 20/3600), x)` on `j3 < 4` | width 0 | `copysign(minimum(abs(x), cap), x)`; soft `_cap`: two one-sided positive-part bands (vote HH1) |
| S10 | `MERGE(.TRUE., .FALSE., c)` / `IF (lo_sso)` on fixed fields | state-independent | exact `where` (vote D3: geopot_agl is a fixed metric) |
| S11 | `ztau2 + (ztau3 - ztau2) * zdelp / zdelpt` | interval empty when zdelpt = 0 | double-`where` guard (vote E3); never binds in the hard form |
| S12 | INTENT(INOUT) `psso_gamma = MAX(psso_gamma, Gtsec)` | in place | floored copy; the oracle's in-place value checked by the compare (vote D8) |

## Evidence (job 11797791, worktree 15b22df172, `banked/manifest.txt`)

- Oracle vs coverage build: 29/29 output arrays bitwise (4 fixtures x 7 outputs + lat mask).
- Hard form (every width 0) vs oracle: 21/21 port outputs BITWISE (`dudt`, `dvdt`, `taux_sfc`,
  `tauy_sfc`, `k_envelope` per fixture, and the latitude mask), plus 8 oracle-side checks
  (ICON's in-place gamma equals MAX(gamma, 1e-7); `pvdis` identically 0): `compare_port.py`
  prints "21/21 port outputs bitwise; oracle-side checks 8/8". The bitwise claim holds under the configuration above (x64,
  SSE4_2 without algsimp, glibc hooks, ICON constants).
- Mutant controls (vote H4): Phillips B coefficient 0.18 -> 0.19: 5/21 port outputs bitwise, exit 4;
  breaking-top threshold 1.5 -> 1.4: 19/21 port outputs bitwise, exit 4. The compare can fail.
- Fixtures (`run_oracle.py`, vote D9, E4): `l90_default` (14 columns, ICON namelist defaults,
  dt 1200 s), `l60_enhanced` (7 columns, latitude-enhanced drag, minsso_gwd ramp, dt 360 s),
  `l90_strong` (`_COLS_A` with gkdrag 0.75, gkwake 3, gfrcrit 0.8, blockred 2: the top-level
  tendency cap binds), `l90_bands` (9 band-landing columns: 8 placed by a NumPy replica of the
  hard level search, vote F3, and `cap_band`, vote KK1, placed with the hard port (top-level
  tendencies linear in sigma, hard top abs(dudt) = 0.99500025 cap); placement aids only, checked
  by the bitwise compare and the per-family gaps).
- Coverage (gcov -b -c, `banked/coverage.txt`): every line executed except the `ldebug` print
  block (mo_sso_cosmo.f90:500-523, print-only). UNCOVERED branch arms (no fixture takes them;
  the bitwise result does not cover them): :784 / :785 (MIN with Nktopg = ke: kknu, mknub
  <= ke always, unreachable), :1012 / :1043 (compound `.AND. (k .EQ. ke)` arm: a second
  crossing after the first), :1087-:1089 (MAX(.., 1) floors on geopotential above ground and
  stdh*g: never below 1 m2/s2 at those levels), :1184 (one MIN/MAX arm of the minsso_gwd
  ramp), :1304 (MAX(stdh, 1 m): stdh <= 1 m never has lo_sso). Lines :112-115, :542-546,
  :1110-1111, :1209-1212, :443, :481 are gfortran argument-descriptor / PRESENT branches.

## RULE 5 — width families and measured gaps

Five fields of `IconSSOConfig` (default 0.01 each; vote D5): `floor_rel_width`,
`positive_part_rel_width`, `speed_width_m_s`, `crossing_rel_width`, `tendency_cap_rel_width`.
Per column, per output array |smooth - hard| / max|hard| (vote E7), max over arrays and
levels, default XLA path (vote E8); stored in `tests/atmosphere/physics/unit/icon_sso_smooth_gaps.json`,
asserted at rtol 1e-6 / atol 1e-12 with the pattern `gap > 1e-12` (vote F1: one-ulp
artifacts of the one-sided min are ~1e-15, real gaps >= 3.4e-8; keep three decades on each
side when fixtures change).

| field | max gap, ICON-default / L60 / strong columns | band-landing columns (l90_bands) |
|---|---|---|
| floor_rel_width | 3.3e-16 / 2.8e-17 / 1.2e-15 (rounding) | Ri shear floor 1.4e-4 |
| positive_part_rel_width | 0 / 0 / 0 | Phillips ratio 0.36, zeff 0.44 |
| speed_width_m_s | 0 / 0 / 0 | calm window 0.88 and 0.067, critical level 3.4e-8 |
| crossing_rel_width | 0 / 0 / 9.2e-16 (rounding) | envelope top 0.86, Ri shear floor column 1.5e-5 |
| tendency_cap_rel_width | 0 / 0 / 0 (exact inside band, vote HH1) | cap_band 4.5e-4 (vote KK1) |
| all default (production) | 3.3e-16 / 6.6e-21 / 1.2e-15 | 0.88 |

Before vote E1 the symmetric `min_rel` on MIN(tau, tau_below) shrank the stress ~0.25 % per
non-breaking level (tau equals tau_below there) and gave 0.36 on ICON-default columns; the
one-sided form is exact for tau >= tau_below.

Coverage notes (votes F2, H5): the critical-level indicator binds only weakly (3.4e-8): at a
critical level the hard stress is already ~pvph^3-small. A first critical column gave 0
because the projected shear next to it drives Ri to the Rcrit floor, where the breaking
amplitude zalpha is exactly 0 and the stress below the critical level is already 0. The
breaking-top column (Froude integral 1.005 x 1.5 at kkcrith) gives 0: in uniform wind the
stress is constant above the envelope top, so the linear segment between kkenvh and kkcrith
is flat and a shift of kkcrith changes nothing (hard dudt exactly 0 above the envelope except
the model top). The crossing family stays non-vacuous through the envelope-top column.

Tests: `tests/atmosphere/physics/unit/test_icon_sso.py` (bitwise subprocess, mutants, defaults,
momentum budget, jit parity, flat column, nlev guard) and `test_icon_sso_smooth.py` (gap per
column per field, `check_grads` order 1 rev eps 1e-6 at all-default widths on each field's
largest-gap column, VJP default vs that field hard differs, finite gradients on every column
and on degenerate inputs: stdh = 0, u = v = 0, p_half[0] = 0, soft and hard).

## KNOWN DIFFERENCES

1. Smoothing at the default widths: table above; every width 0 recovers the oracle bitwise.
2. `mi3h` per column; ICON CPU with nproma > 1 takes the block minimum of kknu, which can
   differ in columns whose kknu is not the block minimum and whose kknu2 / mknub lie below the
   block's mi3h. ICON's OpenACC build keeps ke/3.
3. `pvdis_sso` not returned: `zvidis` is never accumulated in the source, ICON's is 0 (checked).
4. `psso_gamma` floored on a copy (ICON floors its input in place; checked).
5. Not in this module (interface, vote D7): `mo_nwp_gw_interface`'s x0.125 on the top-level tendency
   and its height-dependent `ssolim` cap; since 2026-12-24 `icon_slowphys_interface.icon_sso_interface_post`
   ports them. Not ported: the producer of `sfcfric_fac` (DA increments).

## Votes (2026-12-16; author / GLM glm-5.4 / codex low effort)

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| S1 | standalone module from origin/main, repo helpers, no wiring/dispatch/config | A | A | A | A |
| D1 | module name/path; constants as arguments defaulting to legoesm.constants | A | A | A | A |
| D2 | per-column mi3h (CPU build at nproma 1), recorded | A | A | A | A |
| D3 | level searches / lo_sso / ramp / fixed-field floors exact (fixed metric) | A | A | A | A |
| D4 | soft monotone index masks + one-hot lookups; width 0 = literal integer code | A | A | A | A |
| D5 | five width families, default 0.01 | A | A | A | A |
| D6 | `icon_sso_lat_mask` helper ported; `sfcfric_fac` an input | A | A | A | A |
| D7 | interface x0.125 + ssolim not ported, recorded | A | A | A | A |
| D8 | outputs (dudt, dvdt, ustr, vstr, mkenvh); pvdis / gamma checked, not returned | A | A | B | A |
| D9 | synthetic columns, gcov UNCOVERED list | A | A | A | A |
| D10 | check_grads order 1 rev, finite grads, VJP default vs hard | A | A | A | A |
| E1 | one-sided MIN(tau, tau_below) | A | A | A | A |
| E2 | sqrt_c1 of the blocking depth with positive_part_rel_width | A | A | A | A |
| E3 | double-where guard on zdelpt | A | A | A | A |
| E4 | band-landing oracle columns | A | A | A | A |
| E5 | nine ICON tunables `excluded` ("tiers/bounds pending wiring", icon_graupel precedent) | A | A | A | A |
| E6 | gradient test design | A | A | A | A |
| E7 | gap per column per array / max|hard| | A | A | A | A |
| E8 | gaps on the default XLA path vs the port at width 0 | A | A | A | A |
| F1 | pattern threshold gap > 1e-12 | A | A | A | A |
| F2 | gradual-shear critical column, coverage note if zero | A | A | A | A |
| F3 | NumPy placement replica, no own test | A | A | A | A |
| F4 | VJP-difference check: exact inequality | A | A | B | A |
| H1 | soft kcrit = 1 - prod(1 - c) (superseded by I1) | A | A | A | A |
| H2 | soft kkcrith mask G = (1 - c) anyc (superseded by I2) | A | A | A | A |
| H3 | one speed width for all calm/critical tests | A | A | A | A |
| H4 | two mutants (Phillips 0.19, Froude 1.4) | A | A | A | A |
| H5 | breaking-top zero gap recorded, not iterated | A | A | B | A |
| H6 | check_grads eps 1e-6 x64, seeded weighted loss | A | A | A | A |

| I1 | critical-level survival applied once (codex review: K compounded per level) | A | A | A | A |
| I2 | kkcrith mask G = anyc - c (codex review: weight on level 1) | A | A | A | A |
| I3 | soft linear-segment fraction kept in [0, 1] by one-sided positive parts | A | A | A | A |
| I4 | forward-identical NaN-gradient guards (stdh 0, calm wind, p_half[0] 0) + tests | A | A | A | A |
| I5 | blocking-depth sqrt switched by positive_part_rel_width | A | A | A | A |
| I6 | calm-window ZU crossing 0 in the soft band: no change, recorded | A | A | B | A |
| J1 | I3 refined: f_c = 1 - pp(1 - pp(f)) (in [0, 1], exact on [w, 1 - w]; codex round 2) | A | A | A | A |
| J2 | comparator iterates meta.json fixtures, fails on a missing file, reports port and oracle-side counts | A | A | A | A |
| J3 | oracle build fails if the compiled ICON / support sources differ from their pinned commits | A | A | A | A |
| K1 | oracle build checks support checkouts' HEAD equals ICON's gitlinks (codex round 3) | A | A | A | A |
| K2 | comparator requires meta.json fixture set == run_oracle.FIXTURES | A | A | A | A |
| K3 | soft fraction clamp factored as `_clamp01`, unit-tested (bounded, exact inside, C1) | A | A | A | A |
| L1 | K3 test slope bound corrected 1 -> 4/3 (analytic peak of 4t - 3t^2) + join continuity (codex round 4; the K3 bound was the test's error, not the code's) | A | A | A | A |
| L2 | oracle-vs-coverage compare requires the full expected file set and equal non-empty output keys | A | A | A | A |
| M1 | compare requires the exact expected output keys per archive (codex round 5) | A | A | A | A |
| M2 | fixture `lat_mask` inputs from the Fortran oracle, not the port's helper | A | A | A | A |
| M3 | oracle job fails without a gcov report for mo_sso_cosmo | A | A | A | A |
| N1 | rebank after M2: refuted by measurement (job 11795167 fixtures byte-identical to the banked ones); manifest provenance updated only (codex round 6) | A | A | A | A |
| N2 | oracle job requires gcov to succeed and the report to hold executed-line counts | A | A | A | A |
| N3 | k_envelope compared without a dtype cast (port returns int32 like the oracle) | A | A | A | A |
| O1 | `--gaps` refuses non-finite gaps (writes nothing, exit 4); test asserts the stored table is finite (codex round 7) | A | A | A | A |
| P1 | gap generation runs with XLA_FLAGS cleared (codex round 8) | A | A | A | A |
| P2 | derivative-change test requires both gradients finite | A | A | A | A |
| P3 | pvdis check requires one value per column | A | A | A | A |
| Q1 | gradient-test column must have a gap above the 1e-12 floor (codex round 9; smallest field max today 1.4e-4; tendency cap gap 0 since HH1, its gradient tested on the helper) | A | A | A | A |
| R1 | gradient tests also differentiate w.r.t. stdh (argument of the zeff switch; codex round 10) | A | A | A | A |
| V1 | inputs cast to one working dtype, jnp.result_type of all float inputs (codex round 11: float32 state + float64 mask broke a scan) | A | A | A | A |
| V2 | dedicated stdh-only gradient test through the zeff switch | A | A | A | A |
| T1 | working dtype also promotes over dt, g, R_d, c_pd and config floats (codex round 12: float64 g with float32 columns) | A | A | A | A |
| T2 | stop_gradient(zeff) control: the stdh-only test must fail with zeff detached (measured, no code change) | A | A | A | A |
| U1 | typed (NumPy/JAX) scalars and tunables cast to the working dtype before coefficients are formed; Python numbers untouched (codex round 13) | A | A | A | A |
| W1 | mixed-gravity test compares with the harness's bitwise `same` (codex round 14) | A | A | A | A |
| X1 | every mixed-dtype case requires float64 for all four outputs (codex round 15) | A | A | A | A |
| X2 | oracle-vs-coverage compare also requires equal meta.json and bitwise-equal inputs | A | A | A | A |
| Y1 | every mixed-dtype case compared bitwise with a fully pre-promoted float64 run; tunable value that rounds in float32 (codex round 16) | A | A | A | A |
| Y2 | compare requires the exact expected in_* keys per archive | A | A | A | A |
| Z1 | float32 JAX gkwake (1.3, product with dt rounds in float32) with float64 columns, bitwise vs pre-promoted (codex round 17) | A | A | A | A |
| AA1 | comparator requires lat_mask.npz to hold the full LAT_SWEEP_DEG sweep (codex round 18) | A | A | A | A |
| BB1 | both comparators check every fixture's column list and array shapes against the generator (codex round 19) | A | A | A | A |
| BB2 | oracle-vs-coverage compare applies the full-sweep latitude check to both archives | A | A | A | A |
| CC1 | banked inputs regenerated by the generator and matched (rtol 1e-12, atol 0; lat_mask excluded, oracle-made) in both comparators; row-swap control raises (codex round 20) | A | A | A | A |
| DD1 | each fixture's parameters and dt checked exactly against the generator in both comparators (codex round 21) | A | A | A | A |
| EE1 | every fixture latitude added to the oracle mask sweep; each column's banked mask checked against it in both comparators (codex round 22) | A | A | A | A |
| FF1 | banked lat_mask inputs must equal the oracle sweep lookup bitwise (codex round 23) | A | A | A | A |
| GG1 | ICON constants pinned (g 9.80665, R_d 287.04, c_pd 1004.64); oracle build and bank meta must equal them (codex round 24) | A | A | A | A |
| GG2 | `_clamp01` band min(w, 0.5): exact endpoints at every accepted crossing width; no-op for w <= 0.5 | A | A | A | A |
| HH1 | soft top-level cap = two one-sided positive-part bands, band min(w, 1) (exact 0, bounded); replaces smooth_clamp (codex round 25) | A | A | A | A |
| HH2 | `_cap` identity branch strict `<`: saturated slope 0 at +-C even when 1 - w rounds to 1; helper test adds w = 1e-18 with exact-0 gradient at +-C, +-3C (codex round 26) | A | A | A | A |
| HH3 | production-dispatch tests on l90_strong: top levels = jit(_cap)(hard) at rtol 1e-12 (w = 0.5, 10), lower levels bitwise, band hit; check_grads at cap width 0.5 (others default) on a column with top-level tendency in (C/2, C), gradient differs from cap-hard (codex round 26) | A | A | A | A |
| HH4 | HH3 width 0.5 never hits the band on l90_strong (unsaturated top-level tendencies <= 0.386 C, job 11796933): both strong-column tests use cap width 0.9, gradient column from (C/10, C), non-empty asserted | A | A | A | A |
| II1 | strong-column gradient test picks its band column from a run at the differentiated widths with only the cap hard (codex round 27) | A | A | A | A |
| II2 | both gradients (cap soft, cap hard) asserted finite before the difference check (codex round 27) | A | A | A | A |
| II3 | lower-level check of the dispatch test uses cp.same (shape, dtype, bytes) (codex round 27) | A | A | A | A |
| JJ1 | helper test compares both cap bands to a closed form written in the test (t (2 - t), band min(w, 1)) at rtol 1e-12 (codex round 28) | A | A | A | A |
| JJ2 | dispatch test requires finite hard and soft tendencies and a change at a top-level entry strictly inside the band (codex round 28) | A | A | A | A |
| KK1 | default-width cap fixture: `cap_band` appended to `l90_bands` = strong_wind inputs with sigma 0.0897481 (hard top abs(dudt) 0.995 cap, mid-band); B new fixture, C target 0.999 (coordinator decision on codex 29) | A | A | A | A |
| KK2 | tests: compare covers it, gaps re-banked, cap field back in test_gradients_at_the_default, dispatch case (l90_bands, 0.01), non-vacuity with the cap forced hard | A | A | A | A |

I6 note: atan(v/ZU) feeds only pi-periodic factors (sin^2, sin cos, cos^2); its derivative
-v/(ZU^2 + v^2) is finite for v != 0; at exactly ZU = 0 autodiff of v/ZU is not finite (codex),
a measure-zero point inside the soft calm-window band only (the hard form never has |ZU| < 0.1).

Registration in `param_collector.SPEC_MODULES` is required by the existing drift test, not a choice.

## Review record

Review loop stopped by the coordinator after codex round 29 (2026-12-17). Logs in
`/burg/glab/users/pg2328/_icon_oracle_build/sso_votes/` (`codex_review<N>.txt`,
`glm_review<N>.txt`, `vote_*.txt`, `codex_vote_*.txt`).

- GLM glm-5.4, last review on a571e2bbc0 (tests-only since b97ab54e7d; code since
  80ce1e06f2): SHIP.
- codex, round 29 on a571e2bbc0: FIX, one MEDIUM finding (open, below). Every earlier codex
  finding was fixed through a recorded vote (I1 .. JJ2).
- cap_band fix (votes KK1, KK2; coordinator decision closing codex 29), diff 76c40b9bde..3bfaed1c69
  reviewed once each: codex SHIP (`codex_review_kk.txt`), GLM SHIP (`glm_review_kk.txt`).

Open findings (not fixed; no wrong number, vacuous test or broken contract shown):

| reviewer, round | finding | status |
|---|---|---|
| codex 29 (MEDIUM) | no fixture column has an unsaturated top-level tendency inside the DEFAULT cap band (0.01: (0.99 C, C)), so production dispatch of the soft cap is tested at widths 0.9 and 10 only | CLOSED (coordinator decision, votes KK1, KK2): `cap_band` column in `l90_bands` (gap 4.5e-4), dispatch test at (l90_bands, 0.01), check_grads at the default on it; oracle job 11797791 |
| GLM 29 (LOW) | JJ1 band mask not asserted non-empty | open: non-empty today (band >= c/100, grid step c/1000) |
| GLM 28 (MEDIUM) | soft-form evidence is port-internal (no Fortran soft form exists); the cap width plumbing is checked only against `_cap` | open: JJ1 closed form pins `_cap` independently |
| GLM 28 (LOW) | check_grads tolerance is norm-relative over the whole column loss | open |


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

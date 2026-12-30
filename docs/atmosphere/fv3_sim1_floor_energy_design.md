# SIM1 pressure-floor work (#2769): voted global-fixer design

2026-12-29: the model no longer has the floor (`FV3DuoConfig.p_fac = 0`), so there is no
floor work to return. What follows describes a run at FV3's 0.05.

2026-12-18, round 2. G won 2–1 (Codex R; Claude G; GLM G).
No new prognostic state, second correction, or production-default change.

## Routing, sign, and scope

For SIM1 mass dm=delp/g, pressure-power potential temperature theta,
and negative thickness dz, the existing dry EOS is
p=(-dm*R*theta/dz)**(1/(1-kappa)), T=theta*p**kappa.
Compare the unlimited reconstruction U at p1+pm with the limited L at
max(p_fac*pm,p1+pm), at identical solved winds, theta, mass, terrain and lid:

    W = H(L)-H(U)                                      [J/m2 per solve]
    H = sum(dm*(cv*T+Phi_mid+KE)) + ptop*Phi_top/g

Positive W is a gain by the resolved atmosphere; negative W is a loss.
The diagnostic uses the existing fv3_nh_column_energy quadrature and includes
the entire overlying column and lid displacement. Absolute work means |W|
per column, summed separately from signed work. It is not |sum(W)|.

The existing global fixer saves H at step entry BEFORE theta conversion
(fv3_dynamics.py:749-774), hence BEFORE either C or D stage. After all acoustic
substeps and the final remap it measures the final H (:1064-1095). Its heating
uses cv at fixed geometry (:1098-1126), so consv_te=1 returns the entire net
step error, including both stages' consequences, to the existing temperature
field. There is no separate W debit. C-stage geometry is scratch and affects
later pressure-gradient work; sums of C and D projection diagnostics are NOT
an attribution of the accepted step's energy error.

Full H closure requires consv_te=1, consv_te_adiabatic=True for the dry NH arm,
consv_te_include_lid=True, fp64, and remapping. The optional False setting
closes literal e only; it omits the lid contribution to H and must not be
reported as H closure. Partial consv_te corrects only that fraction. Moist and negative-strength fixer paths
remain refused. Fixer-off runs retain the floor's unreturned energy error,
including C-stage effects; diagnostics alone do not repair it. Global closure
does not certify local conservation or a physically accurate solution.
The existing fixer has no thermal-positivity guarantee: a column unable to pay
locally can be heated/cooled by the global redistribution. No new clipping,
borrowing, feasibility rule, EOS iteration, or default is introduced here.

## Diagnostic and failure path

Extend the existing census rather than adding state or hot-loop callbacks to
production. A paired unlimited SIM1 evaluation (p_fac=0) diagnoses W without
changing the actual solver outputs. Report signed and absolute per-step
column-sample means in J/m2, plus raw sums/sample counts, separately by stage;
these are instrument statistics, not area-weighted global work. Both stages
include ring/compute windows as called. Stage means must not be added as a
physical budget. The inactive-floor outputs must remain bit-identical.

W is undefined when any unlimited pressure is nonpositive. The existing
ModelDriver snapshot/blowup path checks nonfinite state fields
(model_driver.py, _fv3_duo_snapshot and _fv3_duo_snapshot_fields_and_blowup).
Propagate an invalid unlimited reconstruction as nonfinite dz in SIM1, so it
reaches that existing path instead of being silently hidden by the floor.
The census already raises on nonfinite ratios; extend that check to W.
No epsilon-pressure reference, callback exception, or retry policy is added.
Direct model/segment users still own their existing finite-state checks;
there is no new transactional rejection guarantee at those boundaries.

## Alternatives rejected by the vote

* R, signed reservoir: adds prognostic state and only relabels the defect;
  resolved atmospheric energy still jumps by W. No reservoir is implemented.
* T, local thermal payment: needs a coupled EOS/geometry treatment and a
  feasibility policy when the column cannot pay; would duplicate the existing
  fixer when it is on. No local correction is implemented.

## Pre-registered verification (before round-2 runs)

Reuse the existing NH fixer and SIM1 census fixtures. Force a binding floor,
for both signs of local W; require lid-inclusive global energy closure with
fixer=1 using the existing _gate fp64 roundoff envelope. Fixer-off and planted
omitted/reversed heating must fail that SAME gate. Check C-only, D-only and
both-stage binding through actual full steps; require nonzero binding counts.
Compare a same-input unforced off-fixer step: the forced off-fixer energy
must differ beyond the same roundoff gate, so ordinary drift is not the
only energy error being tested. Report both residuals and their difference.
Check finite nonzero diagnostic gradients away from the floor boundary, JIT
parity, fixed mass and momentum under fixer application, and bitwise identity
of every solver output when diagnostics are enabled on an inactive floor.
A planted zero/sign-reversed W diagnostic must fail the diagnostic assertions;
an omitted invalid-pressure propagation must fail the nonfinite control.

Cheap census extension: synthetic dry flow over the shared Gaussian mountain,
height 3000 m, width 500 km, centre (90 E,30 N); C12 L10 analytic, 12 steps
of 60 s, n_split=8, fixer off, fp64 CPU. Terrain is unfiltered and fully
recorded; this deliberately excites a transient mountain wave rather than a
balanced standard DCMIP testcase. Count all bindings and minimum p_eff/pm.
Confirm the instrument with a forced p_fac=1.05 positive control. Report the
terrain actually sampled, not only its analytic peak. No climatological or
long-run stability claim; CPU compute allocation capped below one node-hour.

Production-config audit and measured results are appended after verification;
measurements not explicitly covered above are labelled post-hoc.

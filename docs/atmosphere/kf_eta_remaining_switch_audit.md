# Remaining hard switch list — issue #2280

Source snapshot: `c3732e4065446a600a0ebe3341ba4191f53df2d0` on
`fix/kf-eta-smooth-remaining`, 2026-12-25. The two inventory files are identical
to local `main` (`20e33182ee5f3fff3b9c419bddd348fcb55d46b6`), checked with
`git diff main --` on those paths; no fetch or checkout was made.

This is the requested stop-and-list deliverable, not a completed smoothing
group. Step 7 remains incomplete. Its time-integration/LCL representation
needs a design choice; the alternatives and their costs follow the list.

`K` below means
`packages/atmosphere/legoesm/atmosphere/physics/convection/_kf_eta.py`.
Counts are the exact `hard` rows in
`tests/atmosphere/test_kf_eta_switch_inventory.py:65` (`BASELINE`), cross-read
against `K:101` (`KF_SWITCHES`) and the attached `# kfsw:` statements.
There are **40 registry-hard rows**. This is not a count of physical switches
still hard at the smooth default: retained oracle branches keep their hard IDs.

Every row below depends on traced state, directly or through carried flags or
levels. None is wholly outside RULE 5 on state-independence grounds. A diagnostic
may be discrete without affecting a tendency, but that is a different reason.

Fixture evidence legend (deliberately distinguishes execution from coverage):

- **F**: fixture assertions demonstrate the relevant broad physical regime
  (firing, deep/shallow, elevated source, downdraft, freezing or feedback),
  `test_kain_fritsch_oracle.py:186`. They do not prove both sides of this ID.
- **P**: the site lies on the column/candidate/postprocessing path used by
  fixture tests; read off the call graph, not measured per-switch coverage.
- **O**: the hard-limit oracle tests select this retained hard branch; the
  corresponding default physical operation is already smooth.
- **U**: whether a fixture reaches the particular decision outcome/threshold
  is **unmeasured**. The fixture has no per-ID branch counters. In particular,
  `P/U` must not be interpreted as positive coverage of both sides.
- **R**: a binding outcome is recorded as unreachable on the stated support;
  see the qualifications below. This is not a state-independent exemption.

| Hard ID (count) | What it decides; current default status | Traced? | Fixture evidence | Campaign step; code evidence |
|---|---|---|---|---|
| A0 (44) | Fired-column output fills, divisor guards, NaN routing; still hard | Yes, carried firing/error flags | F fired/unfired; U each guard | 8 wrapper/assembly; K:1933, 2744–2771 |
| A1 (7) | Candidate trigger `TLCL+DTLCL+DTRH < TENV`; hard | Yes, T/q/w | P/U trigger outcomes per candidate | 8 candidate assembly; K:1541 |
| A2 (2) | Insufficient mixed-layer depth returns; hard | Yes, integrated pressure thickness | P/U return branch | 8 mixed layer/candidate; K:1496 |
| A3 (2) | LCL above model lid returns; hard | Yes, T/q/geometry | P/U return branch | 8 candidate/LCL assembly; K:1512 |
| A4 (5) | Convecting cloud extent relative to KLCL/KPBL; hard rejection remains even with expected top/LET | Yes, plume and levels | F deep/shallow/no convection; U predicates individually | 5 extent partly converted, 8 remaining acceptance; K:1773–1790 |
| A5 (3) | Closure cancellation; A5s weights are default; hard return arm retained, `deep` comparison remains | Yes, FABE/AINC/ISHALL | O; F deep/shallow; U individual cancellations | 7 already converted; K:2577, 2622, 2638 |
| A6 (10) | Overflow, lowest-level negative vapour, top mass-balance failure; fail-loud hard validation | Yes, transport/budgets | P/U each fault; fixture tests reject fatal oracle outputs | 7 validation, not a physical blend; K:2442, 2472, 2489, 2582, 2744 |
| B1 (18) | Deep/shallow and ISHALL readers, time scale and feedback; still hard | Yes, cloud depth/ABE | F both regimes | 8 branch assembly; K:1783, 1933, 2387–2396, 2695–2696 |
| B2 (29) | Ordered source candidates, first deep success, shallow restart at maximum cloud depth; hard | Yes, candidate outcomes | F elevated source and shallow re-pass | 8 candidate assembly; K:1481, 1808–1837 |
| B3 (74) | Downdraft acceptance/cap branches mostly retained oracle code; default B3s mixture; hard KLCL gather persists | Yes, plume/depth/evaporation | O; F downdraft; U every acceptance arm | 6 converted; 8 KLCL dependency remains; K:1969, 2180–2336 |
| B4 (33) | Closure transitions mostly retained hard trajectory; default B4s weights, hard zero/validation predicates persist | Yes, closure trajectory | O; P/U individual transitions; R qualified below | 7 iteration converted, residual conditions below; K:2577–2670 |
| B5 (4) | Melting `LC < ML`; default uses warm-level mixture, hard branch retained | Yes, temperature/levels | O; F freezing; U melting comparison sides | 6 converted; K:2360–2362 |
| C-KCHECK (41) | 15 hPa candidate enumeration and LC gathers/masks; hard | Yes, pressure and candidate flags | F elevated source; U spacing boundaries | 8 candidates; K:1448–1457, 1481, 2024–2047 |
| C-KLCL (73) | First LCL index, ascent start, masks and flux gathers; hard, despite smoothed C-KLCLg interpolation | Yes, T/q/geometry | P/U crossings of level boundaries | 7 first LCL / 8 assembly and extraction; K:1509–1515, 1593–1622, 2023–2049 |
| C-KLCL2 (34) | Adjusted-sounding LCL, interpolation, insertion and re-ascent start, carried borrow donor; hard | Yes, adjusted T/q | P/U level crossings during closure | 7 remaining; K:2453, 2479, 2531–2566, 2603 |
| C-KPBL (67) | Mixed-layer top, averaging, extraction and downdraft start; hard | Yes, pressure thickness | F sources; U mixed-layer boundary crossings | 8 mixed layer + extraction profile; K:1483–1500, 2023–2050, 2115, 2500–2508 |
| C-L5 (6) | Half-surface-pressure L5 and 300 hPa LLFC; L5 wind gather smooth, LLFC candidate bound still hard | Yes, pressure | P/U pressure boundary crossings | 3 gather converted; 8 candidate limit; K:1436–1438, 1450, 2083–2087 |
| C-LDB (32) | Downdraft base, masks and detrainment; default C-LDBs survival, retained hard branch/diagnostic | Yes, downdraft buoyancy | O; F downdraft; U stop outcomes | 6 converted; K:2235–2336, 2374 |
| C-LET (35) | Equilibrium level and top detrainment; physical default C-LETs, hard scan state/diagnostics retained | Yes, plume temperature | O plus P/U hard scan outcomes | 5 converted readers; K:1653–1664, 1952, 1976–2012 |
| C-LFS (37) | Sink search, source cap and downdraft limits; default C-LFSs mixture, retained oracle and diagnostic/support uses | Yes, pressure/LET | O; F downdraft; U search outcomes | 6 converted readers; K:2116–2132, 2350–2379 |
| C-LTOP (102) | Stop1/stop2, hard top state, cloud masks; physical default survival readers, hard scan/diagnostics and LCL dependencies remain | Yes, plume flux/WTW | O; P/U each hard exit; separate smooth band fixture exists | 5 converted readers; 8 residual assembly; K:1593–1711, 1786, 2056–2070, 2491 |
| C-ML (6) | Highest warm level and freezing correction; default C-MLs, hard diagnostic/branch retained | Yes, T | O; F freezing; U hard temperature crossing | 6 converted; K:2016–2017, 2713 |
| C-NIC (7) | Round convective time to NINT(TIMEC/DT), and NCA; hard | Yes, wind-derived TIMEC | P/U rounding boundaries | 7 remaining (NCA wrapper diagnostic in 8); K:2096–2097, 2694–2695 |
| C-NSTEP (4) | Integer number of Euler substeps and step mask; hard | Yes, state-derived DTT | P/U rounding boundaries | 7 remaining; K:2400–2408, 2439–2440 |
| D2 (5) | Trigger-3 RH three-way split; hard | Yes, T/q | P in trigger-3 fixtures; U each RH interval | 8 trigger/candidate assembly (left from 4); K:1529–1538 |
| D5 (2) | Sign of top-minus-base wind-speed difference; hard | Yes, u/v | P/U sign crossing | 7 local closure coefficient debt; K:2098–2104 |
| D6 (4) | Cloud-base-height polynomial/constant splices at 3 and 25 kft; hard | Yes, LCL height | P/U splice crossings | 7 local closure coefficient debt; K:2107–2110 |
| D7c (2) | CONDLOAD mean-speed zero guard; still hard | Yes, WTW/G1 | P; R zero guard on supported plume, qualified below | 2 recorded unreachable; K:1197–1208 |
| D7f (8) | Exact PROF5 endpoint overrides; still hard, not declared unreachable | Yes, eqf | P/U exact endpoints | 4 remaining entrainment-local debt; K:1645–1648 |
| D7h (6) | RH adjustment low/adj; low is smooth by default, adj remains hard | Yes, q and height | O low; P adj; R false adj for positive layers | 6 low converted, adj qualified below; K:2257–2268 |
| D7i (15) | Negative-vapour three-cell borrowing and donor choice; hard | Yes, QG/levels | P/U actual borrow events; generator claims sweep coverage but stores no event counter | 7 remaining; K:2455–2486 |
| D7j (4) | Mixed-layer supersaturation branch; default D7js blend, hard arm retained | Yes, qmix/T | O; U individual supersaturated cases | 7 converted; K:2507–2530 |
| D7k (3) | Positive precipitation support of FRC2; hard, used in feedback and wrapper rain | Yes, CPR | F precipitation/feedback; U support edge | 7 feedback / 8 wrapper assembly; K:2682–2685; wrapper:234–238 |
| E11 (12) | GDT, wind-speed and shear square-root kinks; partly shielded, wind/shear roots remain hard | Yes, T/q/u/v | P/U zero arguments; no blanket unreachable exemption | 4 updraft root, 7 time/efficiency roots; K:948, 1711, 2074, 2103 |
| E12 (5) | Positive VCONV and TIMEC min/max; hard, followed by C-NIC | Yes, winds | P/U clipping/zero-wind boundaries | 7 remaining; K:2090–2094 |
| E15 (9) | Inflow support mask, min fold, AINC cap; fold/cap smooth default E15s, support mask hard | Yes, fluxes/pressure/time | O min/cap; P/U support boundary | 7 mostly converted; K:2377–2389 |
| E16 (10) | Per-face CFL timestep limit, abs/min/masks; hard even with smooth upwind split | Yes, OMG/pressure/time | P/U active face limits | 7 remaining; K:1848–1879, 2435 |
| E17 (1) | Closure non-negative qmix floor; default E17s, hard arm retained | Yes, qmix | O | 7 converted; K:2512–2515 |
| E18 (1) | DABE lower bound; default E18s, hard arm retained | Yes, ABE/ABEG | O | 7 converted; K:2571–2574 |
| E19 (1) | New AINC upper cap; default E19s, hard arm retained | Yes, AINC/AINCMX | O | 7 converted; K:2585, 2632 |

## Exclusions, unreachable outcomes and coverage limits

Only `S` (309 counted nodes) and `H` (17) are registry-static. `S` includes
fixed scan indices/padding, Python option/width dispatch and level-independent
array bookkeeping. `H` is attribution inside the masking/rounding helpers;
their calls are counted under physical IDs. It is not a waiver for every use
of `_w`, `_sd`, `_nint`, `_put` or `_safe_sqrt`. In particular traced pressure
level picks are in scope even when pressure is not varied by a particular test.

Recorded unreachable/inactive binding outcomes, checked against current code:

1. **D7c:** the docstring at K:1197 says supported updraft levels exit before
   WTW drops below 1e-3, so their mean speed cannot vanish. The scan still
   evaluates discarded levels, and the survival path evaluates a continuing
   plume. The broad docstring claim is not a measured proof for every
   survival-path call; do not promote it to universal unreachability.
2. **D7h `adj`:** the descent runs below KSTART, with positive layer depths,
   `rhh = 1 - 0.2*(Z0[KSTART]-Z0[ND])/1000 < 1` (K:2248–2268).
   Thus the false `adj` branch is unreachable on that support; it is not the
   true branch that is unreachable. The explicit test is
   `test_kf_eta_rule5_local.py:1186`; equality makes both formulas coincide.
3. **B4:** the default closure's lower convergence edge FABE >= 0 is true
   by construction; `cyc2` needs DABE < 1e-4 although deep ABE > 1 and
   DABE >= 0.1*ABE; the FABE == 0 rescale branch has no weight because the
   convergence window exits first (K:1321–1327, 1354–1358). These are branch
   qualifications, not proof that the entire B4 ID is unreachable.
4. **E15 support:** K:419 records that just across UER-DER=1e-3 the inflow
   limit is far above the 1000 cap. K:2377–2389 indeed retains the support
   mask and caps its downstream limit; no universal numeric bound or
   per-fixture threshold receipt was produced in this audit.

`D7f` is explicitly **not** classified unreachable: the smooth eqf clip feeds
the exact-equality overrides at K:1647–1648. The recorded small endpoint jump
in the KFSmoothing docstring is a known difference, not an exemption.

The oracle instrumentation (`scripts/validate/oracle/kain_fritsch/
instrument_kfeta.py:31–47`) dumps end state when a column fires. It does not
record per-ID branch events or the history of closure iterations. The gap
coverage gate (`test_kf_eta_rule5_local.py:219`) detects output changes from
each **existing width**, not coverage of unsmoothed hard IDs. Accordingly,
individual fixture branch coverage marked U above remains open; it would be
false to convert generator descriptions into measured branch receipts.

The registry gate scans `K`, not the separate wrapper. Step 8 also has hard
wrapper seams in `kain_fritsch_wrf.py`: `ems > 0` and guarded precipitation
division (235–237), fired-column rain routing (238), clipped LCL and its mass-
flux gather (241–243), and the fired-mask cast (249). These have no independent
KF_SWITCHES IDs and are not extra baseline rows. Their inputs are traced;
positive physical layer mass makes the first guard constant only on that
restricted support. Their individual boundary coverage is U. The Python
configuration validation, missing-wind error and top-down/bottom-up reversal
are state-independent seams, outside RULE 5's smoothing requirement.

## Why the selected remainder of step 7 stops here

The selected unit is the remaining **clock, LCL re-ascent and shared substep
trajectory**, not an unrelated second group of local coefficients.
The user's explicit stop option applies: finishing this unit requires choosing
a representation not supplied by the existing helpers. This is not a claim
that smoothing is mathematically impossible, or that every individual residual
coefficient needs a new design.

The dependencies are read off code, not inferred from issue comments:

- **Time rounding cannot be fixed by smoothing E12 alone.** K:2096–2097
  overwrites the clamped TIMEC with integer NIC*dt. That time is used in
  inflow limits, shallow mass normalization, integration and final tendency
  denominators (K:2378, 2390, 2439–2450, 2696–2730). NCA alone is diagnostic
  to this wrapper; the TIMEC rounding is not.
- **The schedule is shared by six transports.** K:2400–2408 runs exactly
  NSTEP Euler updates, each of duration TIMEC/NSTEP. Theta and vapour use
  it inside closure (K:2449–2450), then cloud liquid/ice and rain/snow use
  the last accepted schedule (K:2686–2689). Simply replacing `s < nstep`
  by a smooth weight generally makes the sum of applied source durations
  differ from TIMEC. Using one schedule for vapour and a different one for
  condensate loses the existing cancellation of column source budgets.
- **The second LCL is a trajectory origin, not just a gather.** K:2531–2566
  chooses the first partial layer, inserts THETEU, starts a recursive ascent
  and computes ABEG. The level is carried at K:2603 and used for the next
  moisture-borrow wrap donor at K:2479. `_gather_at_height` (K:1003) smooths
  interpolated values only; using it for tenv/qenv leaves those consumers hard.
- **Borrowing is a coupled transfer.** K:2455–2467 adjusts the receiver and
  two donors. Its water-transfer algebra can be blended as one correction,
  but zero donors, the bottom-level fatal path and the LCL donor identity
  still need explicit treatment. An isolated q floor is not conservative.
  No energy-closure proof follows merely from the three-cell water algebra.

Search-before-build: searched the module and its tests for `substep`, `borrow`,
`round`, `budget`, `_gather_at_height` and closure helpers. Existing reusable
tools are C1 min/max/positive parts, C2 branch weights, the conservative
upwind split, first-crossing/survival weights and mean-field closure weights.
None supplies a smooth normalized Euler-time schedule or a closure ascent
mixture over LCL origins. No duplicate helper was written.

## Representation options and costs — no option selected

These are static operation-count arguments, not runtime measurements.

| Option | Conservation and oracle contract | Cost and unresolved choice |
|---|---|---|
| Blend complete integer-schedule and LCL-origin solutions | Apply identical mixture weights to every transported field, rain, heat and closure feedback; each member must close its own budgets. Width zero can retain the untouched oracle arm. | A full set of schedules 1..256 entails 1+...+256 = 32896 Euler updates per transport if each member runs its own length, versus today's 256 masked scan slots. An implementation scanning 256 slots for every member instead uses 65536 slots. These are counts, not forward/gradient ratios. LCL-origin ascent mixtures add roughly quadratic level work. Carrying joint histories through nonlinear closure can cost more; a mean-field approximation needs explicit approval. |
| Blend adjacent integer schedules and LCL origins | Whole-solution blends can preserve linear budgets; every consumer must share the same member schedule. Compact C2 weights could join at integers. | Roughly two transport trajectories near a count boundary for widths narrow enough that neighboring bands do not overlap, plus LCL work; no whole-column runtime ratio is known. Local support, tie/end handling, width bounds and whether to blend whole closure trajectories or mean states are choices. This is not an implemented helper. |
| One continuous positive schedule, normalized to sum exactly to TIMEC, plus weighted LCL-origin state | Could keep one shared conservative integration for all six fields. Needs a CFL/positivity proof, exact source-time normalization and width-zero/oracle-limit tests. | Potentially near the present fixed scan cost, but changes the time discretization and nonlinear closure state representation. No measured forward/gradient cost; no proof that an arbitrary normalization preserves the per-face limit. |
| Fixed 256 equal steps whenever smoothing is on | Shared schedule can conserve linear source budgets. | Changes discretization throughout the domain; does not approach the oracle's NSTEP trajectory as a positive width tends to zero. A hard zero-width arm alone does not cure that discontinuity. Reject as a RULE 5 port under the current contract. |
| Defer the clock/LCL unit and take D5/D6 as an alternative implementation scope | Existing C2 coefficient blends may suffice; all paired precipitation/evaporation readers must remain consistent and energy/water still need tests. | Smaller prospective diff, but leaves step 7 incomplete. The user permits a coherent subgroup; this audit chose the remainder7 unit and reached its allowed design stop. No width or benchmark is chosen here. D7i activation alone is also a possible separate subgroup, with donor/energy questions above. |

No numerical width, tolerance, bound or tier was chosen. The design decision
should settle the representation before widths are proposed and the three
per-switch tests, per-case gap records and non-vacuity mutations are added.

## Changes, validation and limits

Only this audit document is changed. No physics, config, default, fixture,
test or baseline row is edited. In particular `KainFritschConfig.variant`
remains `"smooth"` (`config.py:1034`); this work selects no WRF lane.
An existing opt-in example already sets `wrf_kfeta` in
`config/amip/amip_kain_fritsch_wrf_c12.yaml:15` and labels itself non-production.
That file is untouched; this audit does not establish which external jobs run it.

Validation uses the user-supplied clean SLURM harness, CPU, x64, one file at a
time (`NPAR=1`), with at most one submitted node job. Its initially inherited
90-minute limit was reduced to 10 minutes while queued, since the selected
tests only audit source/fixture metadata and do not integrate the model.
The task file and results are in
`/scratch/b/b381103/issue_logs/campaign_2026-12-25/i2280/` and the shared
`logs/` directory. No model/JAX import was run on the login node.

SLURM job **30219611** completed on compute node **l30094**. All three logs
stamp `WT /scratch/b/b381103/wt_i2280 c3732e4065 x64=1` and `FOREIGN []`.
The decisive lines are:

| Existing check | Decisive log lines | Log under `/scratch/b/b381103/issue_logs/campaign_2026-12-25/logs/` |
|---|---|---|
| Inventory, including planted violations | `23 passed in 8.46s`; `EXIT 0 tests/atmosphere/test_kf_eta_switch_inventory.py` | `i2280-inventory.tests_atmosphere_test_kf_eta_switch_inventory.py.log` |
| Broad fixture regimes | `1 passed in 5.01s`; `EXIT 0 tests/atmosphere/test_kain_fritsch_oracle.py::test_fixture_exercises_the_scheme` | `i2280-fixture.tests_atmosphere_test_kain_fritsch_oracle.py::test_fixture_exercises_the_scheme.log` |
| D7h adj support qualification | `1 passed in 5.67s`; `EXIT 0 tests/atmosphere/test_kf_eta_rule5_local.py::test_dd_rh_adjustment_adj_branch_is_unreachable_for_positive_layers` | `i2280-unreachable.tests_atmosphere_test_kf_eta_rule5_local.py::test_dd_rh_adjustment_adj_branch_is_unreachable_for_positive_layers.log` |

The batch log `i2280/audit.slurm.log` contains `PACKDONE` and the node/time
summary (41 seconds elapsed, 10-minute limit). It is not used as a substitute
for the pytest lines above. Waiting used a `sleep 20` loop on `squeue`.
An additional source-only check reused the existing AST inventory functions,
compared the table's IDs/counts with `BASELINE`, and printed
`STATIC_AUDIT_OK: all 40 hard rows, attached tags and exact baseline agree; no model/JAX imports`
(`i2280/static_audit.log`).

These checks validate the inventory machinery and those limited fixture claims,
not a numerical conversion or all 40 rows' branch coverage. No new test exists,
so a fix-reversion failure demonstration is not applicable. No test tolerance
is changed. The default-hard classifications were also checked against the
positive width defaults in `config.py:1038–1078`, `_survival_on` (K:502),
`_soft_downdraft_on` (K:509) and `_closure_soft_on` (K:1293).

Not done under the stop option: no group conversion, no baseline reduction,
no new per-case gaps, no new water/energy/momentum closure result, no full RULE 5
run, and no 32-column forward/gradient benchmark versus hard/previous defaults.
There is no candidate default to benchmark. The existing oracle suite asserts
column water closure (`test_kain_fritsch_oracle.py:256`) but supplies no
corresponding complete column-energy closure test; do not infer energy closure
from its passing water test. MPI cannot run in the prescribed environment
(no mpi4py/mpi4jax/fesom_jax) and is not claimed.

Two independent read-only peer audits checked scope and inventory. Both
identified the clock/LCL representation choice; both warned against claiming
that all residual local coefficients are blocked. Both are Codex agents,
not Claude or GLM; the repository's named Claude+GLM physics-review requirement
has not been discharged, and no physics implementation is shipped. The GLM
tool is unavailable in this session. Documentation-only changes are exempt
from the substantive-code review loop in CLAUDE.md.

## Explicit choices and alternatives

The user's instruction to list choices and take the safest reading without
questions governs this run. No representation choice has been implemented.

| Choice | Selected action and reason | Alternative; disposition |
|---|---|---|
| Scope | Audit selected remainder-of-step-7 clock/LCL/substeps; invoke explicit stop option at its representation decision | Convert local D5/D6 instead; recorded as possible, not started as another group |
| Inventory meaning | List every registry-hard row, distinguish retained oracle branches and default-active dependencies | Treat 40 rows as 40 unsmoothed physical decisions; contradicted by default width dispatch |
| Fixture coverage | Mark uninstrumented outcomes U, distinguish broad regime assertions and static path evidence | Infer both-side coverage from generator prose or gap movement; unsupported |
| Error paths | Preserve A6 fail-loud behavior and qualify D7c support claim | Smooth fatal faults or universally declare them unreachable; no authorization/evidence |
| New widths/tolerances/edge behavior | None; preserve current values exactly | Choose provisional values now; deferred with representation |
| Report name/location | Required external `i2280/report.md`; committed copy is `docs/atmosphere/kf_eta_remaining_switch_audit.md` | External-only report would leave no locally committed reviewable deliverable |
| Validation size | Existing narrow audit checks, fp64 CPU, NPAR=1 | Full ~200 GB RULE 5 file or performance campaign without a candidate; unnecessary for this stopped unit |
| Scheduler walltime | Reduce inherited 90 minutes to 10 minutes for the metadata-only audit job, to allow backfill | Retain 90 minutes; no scientific timestep or simulation duration is changed |
| Review | Two read-only agents as required by repository review instructions; report their actual identity | Claim Claude/GLM votes or formal physics approval; not done |

No unasked numerical/configuration decision was applied. Documentation labels,
scope interpretation and validation selection above are disclosed for review;
they do not imply a three-model vote. No GitHub writes, pushes, git-config
changes or edits to other worktrees were made.

UNVERIFIED: individual branch outcomes marked U; universal D7c survival-path
unreachability; whole-column energy closure; all prospective representation
performance/gradient/positivity claims. No numerical API was newly used.

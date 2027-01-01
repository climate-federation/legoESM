# Dycore acceptance gate

No dycore is accepted unless it passes the atmosphere test matrix and its
mass, energy and momentum budgets in fp64 and fp32. The gate has three tiers.

| tier | what | where | when |
|---|---|---|---|
| 1 | registry exhaustiveness, conservation probes vs budgets (fp64 and fp32), dycore swap through the driver, STRICT moist-buoyancy probes, factory products, budget ratchet vs base, gate self-tests | `tests/dycore_gate/` | every PR, merge queue, main, nightly (`dycore-gate`, the verdict over parallel parts; the longest takes 17 min on a GitHub runner) |
| 2 | full `--quick` atmosphere matrix per grid, strictly validated | `scripts/matrix/dycore_gate.py` | nightly, manual, every merge group and push to main, PRs unless only docs prose/images changed |
| 3 | protection | `.github/CODEOWNERS` | always |

## Tier 1

- **Registry** (`tests/dycore_gate/registry.py`). Every public class with a callable
  `step()` under `legoesm.atmosphere.dynamics.gcm` or `legoesm.ocean.dynamics` needs
  an entry. So does every solver in the driver's supported table, the solver
  catalogue (`legoesm.supported_matrix`), and every `*Model(` the driver builds.
  Every symbol those sources import from the atmosphere or ocean packages
  also needs one, so aliases are resolved. Each entry is one of:
  - `GATED`: lists its probes and its matrix grid. A core the matrix does not
    run needs a `no_matrix` reason; the set of these is frozen.
  - `EXEMPT`: one of `tracer_only`, `ml_emulator`, `wrapper` (whose step goes
    through an already-GATED core) or `external_adapter`, with a reason. The
    set of exemptions is frozen (`FROZEN_EXEMPT`).
  - `RETIRED_ATMOSPHERE`: a retired atmosphere solver.
    - The cube atmosphere is FV3 duo only (decision of 2026-12-01).
      `CDGridShallowWaterModel`, `FV3FBShallowWaterModel` and
      `FV3EdgeShallowWaterModel` are retired.
    - They may remain only as cube-ocean barotropic internals.
    - `test_retired.py` fails if any driver row, solver catalogue, factory,
      driver source or atmosphere-matrix source can build them.
    - The tier-2 shim fails any case that steps them.
- **Probes** (`scripts/matrix/conservation_probes.py`, CLI
  `scripts/matrix/check_conservation_all.py`).
  - Each probe runs a short integration with every fixer off, in fp64 and
    in fp32 (`run_probe(name, "fp32")`, CLI `--precision fp32`). x64 stays
    on in both: the budgets are summed in fp64.
  - It reports the solver class and variant it actually stepped. The harness
    calls that class's own `step`. A function core, such as the cube
    shallow-water lane, must hand the harness a `count_calls` counter on
    the registered function. Every step must call that function exactly
    once.
  - It reports the MAX |relative drift| of mass and energy over all steps,
    and the MAX momentum drift as the equivalent uniform wind change [m/s]:
    axial absolute angular momentum on the sphere, linear x and y momentum on
    the plane. (A relative drift would be hidden by the planet's rotation.)
  - Every returned state must be finite and in the run's precision: a core
    that hands back fp64 fields in an fp32 run fails. A NaN latches.
  - `momentum_budgets.json` holds the momentum limits, the fp32 limits and
    the limits of the decks with wind (`FLOW_DECKS`, CLI `--ic flow`), under
    the same ratchet as `budgets.json`. `test_momentum_precision.py` makes
    these runs and refuses one with another solver, grid, time step, step
    count, start mass, start energy or start fields (mean,
    one projection and rms of each prognostic one).
    An fp32 run also reports the part of a step's arithmetic done in fp64
    (`fp64_share`, from the traces of the first and second step: a core may
    widen its fp32 state and round the result back; copies do not count, and
    a `while` loop in fp64 counts as all of it, since the trace does not know
    its length).  It is under 0.04 (mass and energy sums) in every core but two
    oceans that solve in fp64 by design, the cube (0.90, the barotropic FV3
    solver) and lat-lon (0.14, flux divergences), and the two spectral
    hydrostatic cores, which transform their state in fp64 for those sums
    (SPEEDY 0.35, T21 with wind 0.12: with fp32 transforms the energy noise is
    4 times larger); their limits may only shrink.
    An ocean's total energy (heat included), its energy of flow and position,
    and its salt have a limit each.
  - The cube, ICON and MPAS cores return the momentum their truncation loses.
    `momentum_unreturned_max` bounds what one run loses BEFORE that return, in
    fp64: a scheme that got worse cannot hide behind it.
  - `test_dycore_swap.py` picks every core by name in one deck, steps it
    directly, then through the driver's own time loop (`ModelDriver.run`),
    in fp64 and fp32: the loop must step the named core for the asked time,
    return every field, change each as the core does on its own (within 20 %:
    the driver adds surface physics), and keep the precision, units and
    staggering.  The cores the driver refuses (NH spectral, NH MPAS, bare ICON,
    plane) and the shallow-water ones swap by name in `run_probe(name,
    precision)`, which the budget and momentum tests call for each of them.
  - The declared prognostic set is complete per core: for the ocean, eta,
    velocities, T and S, with a salinity anomaly in the initial condition;
    for FV3, delp, pt, u, v and the tracer, plus w and delz for NH.
  - In fp64 a field "moves" only if its RMS change exceeds 64 ulps of its scale;
    round-off alone does not count. In fp32 one changed bit counts instead, and
    some field must move in every step and every field once per run: a slow field
    moves less than one fp32 ulp per step.  An ocean's T and S count together
    with the remainder their rounding left: salt may move by less than its last
    digit in a whole run.
  - Matrix products: an fp32 step may not hold a matrix product that does not
    ask for full precision (`precision="highest"`).  NVIDIA GPUs from Ampere on
    compute it in TF32 (10-bit mantissa); one such product cost the MPAS core
    1.8 % of a tracer's mass in 3 h (#3190).  Seen while tracing, so CPU runs find it.
  - Measured rounding: an fp32 step may not narrow an fp64 number with a plain
    cast, keep it, and widen it again.  A GPU skips that rounding for the wide
    copy, so what the step measures as dropped is zero: the lat-lon, cube and MPAS
    oceans drifted 1.5e-6 to 2.6e-6 of their energy in 20 steps on a GPU, against
    4e-12 on a CPU.  `legoesm.core.precision.round_to` rounds for certain.  Seen
    while tracing as well.
  - Liveness: the first step must move some prognostic. Every later step
    must move every declared prognostic. A field driven from rest may start
    on step 2. A core that stalls, entirely or in one field, fails. An exact
    return to the initial state is allowed.
  - The budget's `deck` freezes the step count (at least 2), the time step, and the
    initial mass and energy integrals, which fingerprint the grid and the
    initial condition.
  - The stepped core must expose its config: the model's `config`, or for
    the cube shallow-water function lane, the adapter's SW config. That
    config must show no conservation fixer switched on. The scan covers
    NamedTuples, dataclasses, dicts, namespaces, plain objects, NumPy
    bool/int switches and function default arguments.
  - The variant ends with `cfg=<digest>`. It digests a field-complete
    canonical serialization of the stepped config, the code that defines
    the step, and the default arguments and literal constants of the
    project's own delegates the step can reach.
    - The delegates are found through `self.<method>`, module helpers
      (plain or module-qualified), closures, `functools.partial` and the
      counted function core.
    - The walk is bounded (depth 4, at most 400 functions), so it is a
      bounded candidate set, not a proof of completeness.
    - A changed hard-coded literal in a delegate body therefore changes
      the variant. Its legacy allowance must then be re-frozen through a
      reviewed gate edit.
  - The same delegates are scanned for fixer switches in defaults,
    closures and globals. A fixer keyword passed as a truthy literal at a
    call site inside them also fails the probe.
    - The arguments bound in a `functools.partial` and the plain module
      values a delegate reads (`REMAP_ORDER`, `mod.REMAP_ORDER`) enter the
      digest, and a fixer bound in a partial fails the probe.
    - Call sites are scanned by parameter name: a fixer passed as a
      literal, by position, or as a module/closure switch
      (`fix_mass=options.FIX_MASS`) fails the probe, and so does one bound
      positionally in a `partial`.
    - The digest does NOT hash the code's operations (an inverted branch
      between two existing remappers keeps the digest). Hashing all
      reachable code would turn every edit of a legacy dycore into a loss
      of its legacy allowance. That is a policy choice left to the
      maintainers; code-owner review covers it today.
- A NEW target probe needs a deck at least as long as the reviewed
  `TARGET_MIN_DECK` for its family (`checks.py`), so a candidate cannot
  qualify on a shortened run. Fields hidden from `repr` are included,
    and arrays are hashed by their values. (In an fp32 run arrays enter by
    their shape and dtype alone: a grid metric computed in 32 bit differs in
    the last bit between NumPy versions. `test_momentum_precision.py` compares
    their values with those of the fp64 run, whose digest binds them.)
    Flipping any scheme switch under an unchanged probe label makes a
    new variant, and that variant loses the frozen legacy allowance.
  - Where the matrix has an energy diagnostic for that core, the probe reuses it.
  - Ocean probes start from rest plus a 0.1 m sea-surface bump, so the flow
    moves. Their energy has three components, each with its own limit:
    E, the sum of M and the heat; M, the energy of flow and position
    (Boussinesq, Young 2010: `rho_0 (|u|^2/2 + h_dagger) dV + rho_0 g eta^2/2
    dA`, `h_dagger` the dynamic enthalpy of the core's own EOS;
    `legoesm.ocean.budgets.compute_boussinesq_total_energy`); and the salt.
    E is conserved, M is not: mixing lifts water at the expense of the heat and
    friction gives the heat back.
  - NH probes gate the exact dry total energy: spectral
    `compute_nh_energy` in its exact form (`T = theta (exner_ref + pi')`,
    pi' from the core's own `compute_exner_perturbation`; staggered-w KE
    `0.25 (w_lo^2 + w_hi^2)`); MPAS the matrix's own
    `_mpas_nh_dry_energy_fn` (main #3040: EOS temperature, physical height,
    TRiSK KE) with the same staggered-w KE (`w_ke="mean_of_squares"`; the
    matrix rows keep their default); FV3 duo NH FV3's own NH
    `compute_total_energy` (main #2978 `total_energy_2d_nonhydrostatic_jax`,
    fv_mapz.F90:1154-1183), te and the lid-work H (`include_lid`).
  - Each probe labels its energy diagnostic:
    - `exact`: gated as a conservation claim;
    - `proxy`: gated only as a regression tripwire;
    - `content`: ocean heat and salt content, not total energy;
    - `none`: not gated.
- **Budgets** (`tests/dycore_gate/budgets.json`).
  - `legacy`: a core that existed on 2026-12-01. The limit is the measured max
    × 1.25, rounded up to 2 significant digits, with a 1e-13 round-off floor.
    The limits are frozen in `test_budget_freeze.py`, together with the
    solver and variant they were measured on, and may only decrease. A probe
    that now steps a different core loses the legacy allowance.
  - `target`: every new core. Mass ≤ 1e-12. Energy uses a scheme-specific
    limit ≤ 1e-8 with an `exact` diagnostic and needs a `source_sink`
    statement accounting for any dissipation or forcing.
  - `target` + `pending_improvement: true`: a new core whose scheme cannot
    reach those values, admitted by a decision per core with a measured
    attribution.  One is left, the cube ocean: its total energy is round-off,
    the part of flow and position moves by the mixing it pays for in heat.
    SPEEDY (5.0e-10) and ICON-NH (2.1e-6) left the list on 2026-12-27: both
    close their energy to 1e-15.  Exempt from the target
    values and the exact-diagnostic rule ONLY while listed in the frozen
    `FROZEN_PENDING_TARGET` (`test_budget_freeze.py`), bound to its
    solver and variant, limits measured x1.25 and shrink-only, with a
    `source_sink` attribution. Removing the flag (the core then meets the
    plain target) is a tightening; re-adding it is refused.
  - A budget may also bound each component of a multi-component energy
    (`energy_component_rel_max`, in the order of the deck's `energy0`):
    the oceans' (E, M, salt), each with its own frozen limit.
  - No budget may exceed 1e-5.
  - **Ratchet:** in CI, no limit in `budgets.json` or the manifest may loosen
    against the base commit. It catches:
    - a raised limit or a removed case;
    - a new SKIP, or a new or widened range waiver;
    - a dropped artifact, or a loosened artifact schema;
    - a changed frozen identity, schedule or deck, or a legacy allowance
      moved to another solver or variant;
    - a weaker or different energy diagnostic (only an upgrade to `exact`
      is a tightening); an upgrade from `proxy`/`content`/`none` to `exact`
      measures another quantity, so its energy limits and deck `energy0`
      re-freeze ONLY as listed in the reviewed `FROZEN_ENERGY_UPGRADES`
      (`test_budget_freeze.py`: exact `energy0`, limits at or under the
      reviewed ones; every other leaf keeps ratcheting);
    - a new grid's or a new case's first conservation budget without a
      reviewed `FROZEN_NEW_CASE_LIMITS` entry;
    - a re-introduced `pending_improvement`.
    Tightening is allowed: legacy to target, a SKIP that becomes a registered
    PASS, a waiver that is dropped, or an ungated limit that becomes gated.
- **Tracer-only exemptions** are bound to their reviewed step path: the
  class's own methods plus every function its step reaches in its module,
  frozen by source hash in `FROZEN_TRACER_SOURCE` (`test_registry.py`).
  Adding flow feedback is a reviewed change, and needs a GATED entry if
  the flow then evolves.
- **Single-column drivers** (atmosphere, ocean, land and ice SCMs, and the
  gray-RCE column) are EXEMPT under the `single_column` category: they have
  no horizontal grid and no dycore.
- **Classification votes** (author + codex, 2026-12-01, all AGREE), for the
  classes the whole-namespace discovery found:
  - `SpectralPlaneCompressibleEulerModel` is GATED with its own probe,
    `nh_plane_spectral`. It adds dealiasing and spectral hyperdiffusion to
    the plane core, so it is not an unchanged wrapper. It pre-dates the
    gate, so it is frozen as legacy debt at mass 3.7e-6, the plane core's
    debt. (2026-12-26: mass is round-off and the exact energy is gated, for
    both plane cores.)
  - The five single-column drivers are EXEMPT under the new frozen,
    shrink-only `single_column` category.
  - Discovery skips `typing.Protocol` contracts and classes whose `step` is
    abstract (they define interfaces). Concrete subclasses are still
    discovered.
- **Captured adapter objects**: the delegate walk follows methods of
  objects a step closure captures (a probe trampoline
  `lambda s, dt: duo.step(s, dt)` scans `duo.step`).
- **Shared configs passed by reference** (`config=options.DEFAULT_CONFIG`)
  are resolved, scanned for fixers, and enter the variant digest. This
  covers project classes, `dict`, `SimpleNamespace`, NamedTuples and
  dataclasses.
- A method reached through a captured object keeps that object as its
  receiver, so `duo.step` -> `self._advance` is followed. A method shared
  by two receivers (split-step `pre.step` / `post.step`) is walked once
  per receiver.
- A class-level shared config read through `self`
  (`config=self.remap_config`) is scanned and fingerprinted like a module
  one. Only `self.config`, which is already scanned, is skipped.
- Scalar selectors cached on a receiver (`self.remap_order = 3`) and read by
  a reached method enter the variant digest.
- **A config built at a call site** (`config=OceanConfig()`) from a
  project class with literal arguments is constructed and scanned. A
  fixer-ON default fails the probe, and its canonical value enters the variant digest.
- **Module switches** read as `module.attr` (`if options.fix_mass:`) are
  scanned.
- **Target budgets** are bound to their reviewed full identity (solver and
  `cfg=` variant): a scheme switch under the same label needs the budget's
  `measured` identity updated in review.
- **Driver fixer defaults**: the production defaults of `DycoreConfig`'s
  fixer inputs are frozen (`FROZEN_DYCORECONFIG_FIXER_DEFAULTS`), because
  the product checks pass them explicitly.
- **Frozen routing code**: the scheme-selection path of
  `create_atmosphere_dycore` (the function and the helpers it reaches in its
  module) and each column wrapper's own methods are frozen by source hash
  (`test_retired.py`, `test_registry.py`). An edit there is a reviewed gate
  change.
- **A case's first conservation budget** (a new case, SKIP to PASS, or
  `no_conservation` to a budget) needs a reviewed entry in
  `FROZEN_NEW_CASE_LIMITS` (`test_budget_freeze.py`). The entry gives the
  mass and energy limits, the drift `mode` (rel/abs) of each, `min_samples`,
  `min_days` (model time) and `nonfinite_ok`. The ratchet rejects a limit
  above the reviewed one, another drift mode, a run with fewer samples or
  less model time, and unapproved baseline non-finite artifact values.
- Delegates are resolved on the probe INSTANCE first (static lookup), so a
  constructor-cached `partial` binding a fixer is seen. The walk follows
  `__wrapped__` on callable wrappers (`jax.jit`), binds static methods
  without an implicit `self`, fingerprints values captured from an
  enclosing factory, and scans scalar switches cached on the instance
  (`self._fix_mass`).
- The first-budget duration check uses the sampled span (last minus first
  sample time), not the end timestamp.
- Reached delegates (beyond the step's own layers) are scanned for scalar
  fixer defaults and for every value they read from closures and modules.
  A config-object default such as `config: OceanConfig = OceanConfig()` is
  the caller's to override. A reached call that OMITS such an argument
  while its default has fixers on fails the probe.
- Scalar switches cached on the instance are scanned, NumPy and JAX 0-d
  arrays included.
- `_GUARDED_FIXER_CALLS` (`conservation_probes.py`) is the reviewed list of
  call sites that pass a fixer on inside a branch the probe keeps dead.
  Each entry names its guard parameter and the ONE callee whose fixer call
  is exempt. The guard is enforced: its default must be 0, and no reached
  call or constructor-cached `partial` may bind it non-zero. Today it
  holds one entry: FV3 `fv_dynamics_step`'s `close_out_pt(fixer_on=True)`,
  guarded by `consv_te`.
- **Instance-level steps**: the probe refuses a model carrying an
  instance-level `step`. The matrix shim records such a receiver under an
  unregistered `#instance-step` key, which the validator rejects.
- **Factory products** (`test_factory_products.py`): every driver-supported
  row is built through the production factory. The class and variant it
  returns must be the ones the registry row names. The product must not carry an instance-level `step` (the probes run
  the class step). The routing code of `create_dycore` and
  `get_solver_class` is frozen by source hash in `test_retired.py`. The product's config
  digest must match the reviewed `FROZEN_FACTORY_CONFIGS`, so a factory
  change that selects another scheme under the same class is a gate change.

### STRICT moist-buoyancy rule

User rule (2026-12-01): *"We should have virtual temperature or water in
buoyancy as strict rules."* Every GATED atmosphere core with thermodynamics
must let moisture enter its dynamics: virtual or density temperature (or a
moist theta_m / moist EOS) in the pressure gradient, buoyancy, geopotential
or EOS, plus condensate loading. A core on which moisture is passive fails
tier 1.

- **Scope** (`registry.py`). Every GATED entry either lists, per
  conservation-probe variant, its moist probes (`moist`) or carries a
  `moist_exempt` category from `MOIST_SCOPE_EXEMPT`: `no_thermodynamics`
  (shallow-water cores, probed only as `sw_*`) or `ocean` (keys under
  `legoesm.ocean`). The exemptions are frozen (`FROZEN_MOIST_EXEMPT`). A
  new in-scope core without a passing moist probe fails
  `test_moist_buoyancy.py`.
- **Probes** (`scripts/matrix/moist_buoyancy_probes.py`). Behavioural, not
  a source grep. From a dry resting or balanced state that carries the
  core's moisture slots at zero:
  - legs: `vapour` (q_v); one `condensate:<species>` leg per production
    condensate species (the bulk set q_c/q_r/q_i/q_s/q_g for the PE dicts
    and the plane slots, the Kessler q_c/q_r for FV3 duo and the global NH
    cores), so a skipped or mis-indexed species fails its leg; and `mixed`
    (q_v plus condensate on a different spatial shape, `0.5 * 2 g/kg *
    pattern^2`, species at distinct weights 1:2:...:n), so a branch that drops loading
    when vapour is present, or mixes the two up, fails. The plane anomaly
    varies in x and y. Each leg puts a
    localized, non-negative 2 g/kg anomaly into the moisture slots, all dry
    prognostics bit-unchanged (checked), and takes ONE step, then a SECOND
    step from the first one's output; every step's dry prognostics must be
    finite, fp64 and of the reference keys and shapes (else a hard probe
    error);
  - the moisture each of the two steps RETURNS (`_moisture_checked`): the
    same slots and shapes as the leg's input, fp64, finite, non-negative
    (no value more than `MOIST_NEG_TOL` = 1 % of the 2 g/kg anomaly below
    the input's own minimum or 0) and not zeroed or dropped (each non-zero
    slot's RMS change over the step at most a fraction of its input RMS; a
    zeroed slot reads 1, a sign flip 2): `MOIST_RETAIN_TOL_FIRST` = 0.5
    for the first step against the leg's grid-space input (the spectral
    cores project it onto their dealiased band once: 0.152 spectral NH,
    0.094 spectral plane, mass unchanged), `MOIST_RETAIN_TOL` = 0.1 for
    the second step against the first one's output (measured <= 0.029,
    FV3 duo C12 dt 1800 s; spectral <= 8.4e-5). A violation is a hard
    probe error, never pending-able: a core with the right buoyancy that
    then loses, zeroes or corrupts its moisture fails. Minimum measured
    -7.3e-11 (FV3 duo);
  - one step from the dry-equivalent state (same pressure and total
    density): the temperature-like prognostic raised by the
    density-temperature increment `dT/T = (1/eps - 1) q_v - sum q_cond`.
    The core's `convention` says how its prognostics read when moisture is
    added: `hydrostatic` (T, total p_s fixed), `total_density` (theta,
    total rho fixed), `dry_density` (theta, dry rho fixed: the dry
    equivalent also gets the moist mass, MPAS-A theta_m form) or
    `anelastic_buoyancy` (SAM buoyancy relative to the level mean: the dry
    equivalent heats by the level-mean-removed increment at fixed
    pressure);
  - per directly excited response field (frozen per probe and leg,
    `FROZEN_MOIST_FIELDS`) project the moist response on the
    dry-equivalent one: `ratio` and `cos`. Pass: `0.9 <= ratio <= 1.1` and
    `cos >= 0.98`. Passive moisture reads ratio 0, a sign error -1,
    `R_v/R_d` in place of `R_v/R_d - 1` reads 2.65, a core loading only
    cloud water 1/n;
  - the dry-equivalent response must be resolvable: above round-off, and
    scaling with the anomaly (half the anomaly: full residual within 10 %
    of half the response; round-off reads about 2.2; measured at most
    0.007, except FV3 NH w 0.27, a weak 4e-6 m/s response, the one
    reviewed exception at 50 %);
  - the same comparison after TWO steps (`ratio2`, `cos2`: cumulative
    response, minus the zero-moisture state stepped twice) and of the
    SECOND TRANSITION itself (`ratio_t`, `cos_t`: step two minus step one,
    less the zero-moisture transition), same bounds. The dry equivalent's
    second transition must be resolvable, so a core that stalls after one
    step in every branch (the cumulative comparison would then repeat the
    first step's) fails. Planted: a moist-only stall, a common stall;
    a core that creates water in an empty slot errors. Measured on the
    passing cores: 0.995 to 1.008 for all three ratios;
  - water budget: each of the two steps keeps the core's global
    MASS-WEIGHTED total water (every slot, the core's own conserved tracer
    mass: sigma cores `compute_global_moisture`, SPEEDY
    `speedy_tracer_mass`, FV3 `q delp area`, NH spectral
    `compute_tracer_mass`, NH MPAS `J rho_d q dz` with
    `global_integral_voronoi`, ICON `tracer_mass`, plane
    `compute_total_water_mass_plane`) to `MOIST_WATER_TOL` = 1e-9 of the
    leg's input after each of the two steps (cumulative); measured at most 4.8e-11 (plane spectral, mixed leg),
    round-off elsewhere. Planted: a uniform 3 % gain in every slot (which
    the per-slot retention check passes) errors;
  - `dry_bitwise`: the moist-capable step with zero moisture equals the
    core's dry configuration (no moisture slots; moisture switch off where
    the core has one) byte for byte, and finite, on every dry prognostic,
    after one step and after two (a step-two mismatch is keyed
    `<field>@2`).  MPAS NH (`moist_nh_mpas`, since main #3040 put theta'
    in the RK tracer-mass blend) checks this parity EAGERLY
    (`jax.disable_jit`, the scheme's arithmetic op by op): jitted, XLA
    rounds the differently shaped q = 0 and dry step graphs differently
    (<= 3e-15 in w), while eager and `--xla_backend_optimization_level=0`
    steps are bit-identical.  The COMPILED steps stay bounded too: per
    field, max|diff| <= `DRY_PARITY_COMPILED_REL[probe][field]` x the dry
    field's max|.| (about 100x the measured worst: w 3e-6, rho' 3e-8,
    theta' 1e-6, u 1e-14; an unlisted field must be bitwise).  The eager
    scope is frozen (`FROZEN_EAGER_DRY_PARITY`).
  - A run resets a core's run-anchored state at its first step, as a
    production run starts: a first-step mass-fixer target snapshot (MPAS
    `anchor_mass_to_initial`) and a leapfrog core's previous level
    (SPEEDY `reset()`).
  - The probe steps `type(model).step` and reports `solver_id(model)` and a
    variant built from the stepped config (plus its digest), which must
    match the registry entry.
- **MOIST_PENDING** (`moist_pending.json`). Open violations, being fixed on
  `work/moist-buoyancy`. Each entry names the failure classes it holds
  open (its legs, `dry_bitwise`), a reason, and the failure signatures:
  `held_ratio` per held leg (0.0 = passive: moisture leaves the gated
  fields bit-unchanged, after one and two steps; else `[ratio, cos,
  ratio2, cos2, ratio_t, cos_t]` per field, each kept within 0.02,
  so a perpendicular spurious response also fails) and, for a held
  `dry_bitwise`, `held_dry` (`[max, rms]` |diff| per field: no new field,
  no growth beyond 2x; tier 1 runs on CPU, where the step is
  deterministic).
  - The list may only shrink: a frozen copy in the test, and a ratchet
    against `DYCORE_GATE_BASE_REF` in CI that also refuses a re-baselined
    `held_ratio` of a retained leg and a raised or added `held_dry` value.
    A partial fix that changes a held signature merges only once that leg
    passes.
  - Pending probes still run, `xfail(strict=True)` only on the held
    failures with their recorded signature. A fix makes the probe XPASS,
    which fails until the entry is removed; a partly fixed core fails until
    the fixed class is removed; a held leg whose response changes in any
    other way (sign flip, half a fix) fails hard. A probe error, an
    identity mismatch or a failure outside the entry is a hard failure.
- **Measured 2026-12-13** on the merged tree (main 967e59df9f, #2756):
  ratio = moist response / predicted density-temperature response, first
  gated field, after one step / after two steps:

  | probe | vapour | each condensate species | mixed | q=0 bitwise | status |
  |---|---|---|---|---|---|
  | `moist_pe_spectral` | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | yes | PASS |
  | `moist_pe_latlon` | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | yes | PASS |
  | `moist_pe_mpas` | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | yes | PASS |
  | `moist_pe_cubed_sphere` (FV3 duo, moist=True) | 0.9999 / 0.9999 | 0 / 0 | 1.88 / 1.97 (vapour only) | yes | PENDING (condensate, mixed) |
  | `moist_nh_cubed_sphere` (FV3 duo, moist=True) | 0.9999 / 0.9999 | 0 / 0 | 1.88 / 1.97 (vapour only) | yes | PENDING (condensate, mixed) |
  | `moist_nh_spectral` | 1.0009 / 1.0018 | 1.001 / 1.0023 | 1.0023 / 1.0041 | yes | PASS |
  | `moist_nh_mpas` | 1.0002 / 1.0003 | 0.9978 / 0.9973 | 1.0002 / 1.0003 | yes | PASS |
  | `moist_nh_plane` | 1.0032 / 1.0038 | 1.0032 / 1.0038 | 1.0037 / 1.0043 | yes | PASS |
  | `moist_nh_plane_spectral` | 1.0032 / 1.0038 | 1.0032 / 1.0038 | 1.0037 / 1.0045 | yes | PASS |

  Tier-1 cost: see the commit message (FV3 duo C12 dominates).
- **Driver route** (`test_driver_route_selects_the_moist_arm`). Every
  driver-supported row of an in-scope core is built through the production
  factory (`create_atmosphere_dycore`, smallest grids) twice: a dry deck
  and a moist deck (Kessler microphysics).
  - The moist product must be the registered class and select the moist
    arm: the reviewed `DRIVER_MOIST_ROUTES` `(dry, moist)` values hold in
    both decks (FV3 duo `moist` False/True, the plane `moist_buoyancy`
    True/True), and the two configs differ in no other field.
  - The moist and dry factory configs then run the FULL direct probe on its
    deck (every leg, zero moisture against the dry factory config) and must
    get the direct probe's verdict: pass, or xfail on the same held failure
    signatures.
  - The plane route runs the probe in the driver's Kessler layout (three
    slots), not the direct probe's six bulk slots.
  - The probes' tracer layouts must equal the driver's tracer registries
    (`moisture_registry_for`: Kessler `q_v, q_c, q_r`; Morrison/Thompson
    `q_v, q_c, q_r, q_i, q_s, q_g, ...`).
  - Found by the driver route: the production MPAS PE and spectral PE
    configs broke the zero-moisture parity at round-off through the mass
    fixer (`fix_mass=True`). Spectral PE is bit-identical on float64-built
    grids. MPAS PE is machine dependent: local fp64 was bit-identical, while
    Ubuntu CI measured p_s 2.91e-11 Pa on step one, 5.82e-11 Pa on step two
    and u 4.74e-15 m/s on step two. Its driver route (including the hail
    option) bounds each field/step at 10x its measured maximum; all other
    fields and routes remain bitwise. These are parity bounds, with the
    conservation budgets unchanged. The holds were removed 2026-12-22. KNOWN
    DIFFERENCE, not gated: on float32-built grids (the default policy) the
    mismatch remains (MPAS p_s 1.7e-10 Pa after two steps, spectral
    lnps_hat 7.1e-15 after one). FV3 duo's factory deck (km=5) holds its
    own mixed-leg signature.
  - **Driver-initialized state**
    (`test_driver_initialized_state_carries_and_keeps_moisture`): for every
    route row, `ModelDriver(<Kessler deck>).setup()` must hold the factory
    product (same class, variant and config digest), and the DRIVER'S OWN
    initialized dycore state (FV3 duo: `_fv3_duo_fresh_ic()`) must carry
    the driver's tracer layout `moisture_registry_for("kessler")`
    (`q_v, q_c, q_r`) with non-zero vapour. The product's class step,
    driven twice from that state, keeps every leaf finite and returns the
    moisture through `_moisture_checked`. Measured 2026-12-02 on main:
    - spectral PE, MPAS PE and FV3 duo: pass.
    - the three lat-lon PE rows (`DRIVER_PRODUCTION_STEP_ROWS`): fixed
      2026-12-14. A moist single-device lat-lon run (microphysics,
      convection or turbulence on) now carries its moisture in the C-grid
      dycore state on both the compiled lane
      (`_rebuild_state(advect_moisture=True)`) and the per-step loop: the
      step advects it flux-form and loads it into T_rho. Dry runs keep the
      column-locked path (bit-identical final states, compiled and
      per-step, latlon_cgrid and finite_volume, 4 steps). These rows are
      checked through the full production timestep
      (`test_latlon_production_step_moisture_in_buoyancy`:
      `ModelDriver.run()` for two steps on the Kessler deck, the compiled
      lane on all three rows and the per-step lane on the C-grid row; the
      same run with the dycore's tracer transport off must leave a
      different q_v, and with its T_rho forced dry must change the face
      winds; the moisture comes back finite, non-negative, q_v kept).
      Without the driver fix both controls are identical (rms change 0)
      on all four lanes. The lat-band
      SPMD operator-split lane (`enable_latlon_spmd`) carries it the same
      way (`advect_moisture` in `make_sharded_operator_split_step/_segment`:
      the band step advects it with its halo-aware flux-form transport;
      the dry-mass fixer and the physics act on the post-advection
      moisture), as the serial lane does; checked by
      tests/parallel/test_latlon_spmd_moisture.py (2 devices, Kessler:
      transport-off and dry-T_rho controls, serial agreement; fails with
      the band step's moisture wiring reverted; on every run each kernel
      execution is recorded: all steps advanced on 2 devices, every
      prognostic output (T, u, v, p_s, and q_v on the moist kernel) present
      and split into equal latitude bands, each step's input the previous
      step's output, and the driver's final native state and q_v
      byte-identical (dtype, shape, bytes) to the last kernel output). Dry default: pinned by
      tests/parallel/test_latlon_dry_default_digests.py -- every native
      final array of a dry Held-Suarez and a dry gray-radiation deck
      (4 steps) on latlon_cgrid x {compiled, per-step, lat-band SPMD} and
      finite_volume x {compiled, per-step}, compared with stored arrays to
      1e-10 of each field maximum (raw-byte hashes differ between CPU
      types). Each run's loop is asserted, and on the SPMD lane every
      step's kernel output is checked latitude-banded over 2 devices and threaded
      into the next step (stateless lane for Held-Suarez, operator-split
      lane for gray radiation). Forcing the moist path on a dry run
      changes 9 of the 10 digests. Two 2-device parity tests
      (driver vs serial; surface-field export) fail identically on main
      before this change (a face-wind state attribute error and an
      all-zero precipitation window); they are not caused by it.
    - ICON-NH (`nonhydrostatic, icon, mpas`): the driver runs it only on
      its column lane, and `setup()` refuses the bare core
      (`DRIVER_SETUP_REFUSED`). The column lane is checked through
      production `ModelDriver.run()` (`test_icon_column_lane_moisture_in_buoyancy`:
      two Kessler steps; with the shared density temperature behind the
      lane's `tv_factor` forced dry, vn and w change).
    - NH spectral, NH MPAS and plane: `setup()` refuses them too, because the
      driver initializes a hydrostatic global state. If one starts working,
      its test fails until the row is checked like the others.
  - Rows the driver refuses to run moist are listed with the refusal text
    (`DRIVER_MOIST_REFUSED`: FV3 duo NH, "Kessler is hydrostatic-only"); if
    the driver starts accepting one, the test fails until a route is added.
    The spectral plane core has no driver row.
  - Planted: a moist deck that stops flipping the switch, a dry deck that
    already runs moist, or one flipping another field, fails; a
    driver-route verdict that disagrees with the direct probe (either
    way) fails.
- **Votes** (author + codex, 2026-12-01; codex round-1 votes):
  - pass band `0.9 <= ratio <= 1.1`, `cos >= 0.98`: author A, codex AGREE.
  - 2 g/kg, `sin^2` level profile, 15-degree sphere bump: AGREE; plane
    anomaly: codex asked for a non-negative bump with the buoyancy
    centred by level (adopted; author agrees).
  - condensate required for every in-scope core: AGREE; codex asked to
    cover every production species and a mixed case (adopted).
  - FV3 NH q=0 not bitwise held as pending `dry_bitwise`, byte equality
    kept: AGREE (released 2026-12-13: bitwise after #2756).
  - MPAS NH `dry_density` convention: AGREE.
  - plane `anelastic_buoyancy`, compare w: AGREE with an exact isobaric
    density adjustment (adopted).
  - gated fields: codex asked for the directly excited fields per leg
    (adopted: spectral PE divergence only; MPAS NH condensate w only).
  - partial fix = hard fail, full fix = strict XPASS: AGREE.
  - frozen copy + base ratchet (skip when the base ref is unset): AGREE.
  - round 2 (codex findings adopted, author agrees): per-species condensate
    legs and distinct mixed weights; failure signatures (ratio and cosine,
    held dry mismatch, 10x growth bound); finiteness of every step;
    linearity on the full residual. Linearity tolerance 0.5 (author; FV3
    NH w measured 0.27): to vote in round 3.
  - round 3: linearity 0.1 by default, 0.5 for FV3 NH w only (codex,
    author agree); held dry growth bound 2x on [max, rms] (codex: no to
    10x, "set from CI variation"; author: 2x, deterministic CPU); held
    ratio/cos tolerance 0.02 (AGREE); x-y plane anomaly, distinct mixed
    shapes, schema checks and the signature ratchet adopted.
  - round 4: a max-only `held_dry` base value is read as `[max, inf]`
    (no TypeError); the ratchet's base is the PR base
    (`DYCORE_GATE_BASE_REF`), where the file is new, so the signatures
    re-measured between this branch's own commits need no migration.
  - two scope categories, frozen, `sw_*`-only for `no_thermodynamics`:
    AGREE.

## Tier 2

`dycore_gate.py` runs the quick matrix through `_gate_matrix_shim.py`.
- The shim wraps the `step` of every class in the atmosphere and ocean
  dynamics packages, registered or not, plus the FV3 duo stepper function.
- Each case records the step calls per solver and variant
  (`solver_steps`). Every identity check reads that map.
- The run goes into a new directory.

The gate fails on any of these:
- a timeout, a nonzero exit, or a stale summary;
- a case that is not PASS, unless it is an allow-listed SKIP whose note
  (truncated by the runner to 120 characters) matches exactly. An
  allow-listed case that starts passing must be registered;
- a missing, extra or duplicate case, or a changed resolution;
- any case, SKIPs included, that steps an unregistered or retired core;
- a PASS case that steps a core registered for another grid, or a core
  outside its reviewed solver family (`CASE_FAMILIES` in `registry.py`);
- a PASS case whose step-call map differs from the frozen `identity` in the
  manifest, or that has no frozen identity;
- a GATED variant of this grid that no PASS case stepped;
- an artifact schema change:
  - a lost or unexpected array, or a lost column. The gate's scope is the
    four per-case files the matrix writes: both snapshot npz files, the
    mean CSV and the conservation CSV. Other files are outside its contract;
  - a changed shape, dtype or row count, or ragged rows;
  - a non-finite value at a location (array mask or CSV row) where the
    baseline was finite;
  - an unreadable file;
  - more non-finite values than the baseline;
- a physical-range FAIL (more than 1e-4 of finite values outside the gate's
  own frozen bounds) with no field waiver, or a waived field worse than its
  waiver allows (1.25× the baseline excursion and out-of-range fraction);
- a conservation series whose sample times or initial integrals differ
  from the baseline;
- snapshots whose saved schedule or initial-frame mean and std differ from
  the baseline, or a field that stops changing between saved frames where
  the baseline changed. A frame-to-frame RMS change below 64 storage-dtype
  ulps of the field's scale does not count as a change;
- a PASS case with neither budgets nor a recorded `no_conservation`
  exception;
- mass or energy drift above the per-case budget in
  `tests/dycore_gate/matrix_manifest.json`;
- on the cube rows, FV3's own total energy (`te0_2d`, no lid work: the
  `total_energy_fv3_te` column of `mean_timeseries.csv`) drifting above its
  own frozen budget (`fv3_te` per case: same drift definition, legacy rule,
  evolution floor, initial integral and sample times as the energy budget). It is gated IN
  ADDITION to the energy budget on `H = te + p_top Phi_top`; a series with
  the column but no budget, or a budgeted one without it, fails. Frozen with
  `--freeze-fv3-te`; shrink-only against the base manifest and against
  `FROZEN_FV3_TE` (test_budget_freeze: exactly the ten cube entries, each
  at or under its first-freeze limit, x0 unchanged);
- drift below half the baseline drift, where the baseline drift is above
  1e-10. This catches a run that did not integrate. The floor is not
  ratchet-protected: lowering it after a genuine conservation improvement
  needs a reviewed baseline measurement.

- a reference error of the evolved fields above its frozen limit, a
  frozen one no longer reported, or a new unregistered one
  (`reference_errors` per case in the manifest):
  - the gate's OWN norms, re-computed from the saved fields
    (`recomputed_errors`, mode `recomputed`, `RECOMPUTED_REFERENCE`): the
    last frame of the regridded lat/lon snapshot against its analytic
    reference, with cos(lat) area weights and the runner's own norm
    functions (relative area-weighted L1/L2, max-normalised Linf).
    Williamson 2 `height` and DCMIP 1-2 `q1_3d` against the first saved
    frame (steady state; flow reversal); both cosine bells against
    `cosine_bell_exact` at the last saved time with the case's rotation
    angle. Each such case must report all three; a missing or non-finite
    array, or saved coordinates that are not the runner's canonical canvas,
    reads NaN and fails. On the 1-degree canvas
    these include the regridding error, so they are not equal to the
    runner's native-grid note norms (up to ~2x on the spectral bell); a
    corrupted saved field fails even when the runner's note is unchanged
    (`test_planted_corrupted_bell_fails_with_the_note_unchanged`);
  - the analytic error norms the runner records in the case notes
    (`note_errors`), kept as a cross-check: Williamson 2 `L2`/`Linf`, the
    cosine bells' `L1`/`L2`/`Linf`, DCMIP 1-2 `q1 L1/L2/Linf`, DCMIP
    1-1/1-3 `IC-projection qN L2`. The name is the norm with up to two
    words before it in its comma-separated segment (`q1 L2`);
  - for the exact steady solutions (`STEADY_CASES`: `baroclinic_steady`,
    `rotated_steady`, `rest_state_topo`), whose analytic reference is the
    initial state, the RMS departure of the last saved frame from the
    first, per saved field, in the field's units (`steady_errors`).
  - the analytic cases must report their evolved-field norms
    (`EXPECTED_REFERENCE_NOTES`: Williamson 2 `L2`/`Linf`, both cosine
    bells `L1`/`L2`/`Linf`, DCMIP 1-2 `q1 L1/L2/Linf`); a run or a freeze
    missing one fails. DCMIP 1-1 and 1-3 report only an IC-projection norm
    on the quick deck (no evolved-tracer reference): frozen, not required.
  - Limits follow the legacy rule (measured x1.25, 2 significant digits up,
    1e-12 floor), frozen from the reviewed run with
    `--freeze-reference-errors`; the ratchet lets them only shrink (a
    raised limit, a dropped metric or a changed mode fails). A distortion
    that keeps the global integrals and the initial frame (a zero-mean
    pattern on the last frame) fails here
    (`test_planted_corrupted_steady_field_fails`).

`build_grid_entry` refuses a PASS case with no snapshot evolution coverage,
such as CSV-only output or a single saved frame.

Every per-case exception (SKIP allowance, range waiver, `no_conservation`) is
listed in `FROZEN_CASE_EXCEPTIONS`, so the builder cannot grant a new case an
exception silently.

The per-case budgets apply the same legacy rule, floored at 1e-12, which is the
resolution of the matrix CSV. Energy rows of forced or dissipative cases
(Held-Suarez, W5, modons, AMIP) freeze the run's energy change and are not
conservation claims.

The cube has 4 allow-listed SKIPs, because the matrix has no FV3 duo adapter
for them:
- AMIP;
- nonhydrostatic DCMIP 2025 TC1, TC2 and TC3.

## Adding a new dycore

1. Add a probe to `conservation_probes.py`. Use fp64, all fixers off, the
   core's own mass and total-energy integrals, and report `solver_id(model)`.
2. Register it as `GATED` in `registry.py`, listing the probe, the variant and
   the matrix grid.
3. Add a `kind: "target"` budget to `budgets.json`, with
   `energy_diagnostic: "exact"` and a `source_sink` note.
4. Atmosphere core with thermodynamics (STRICT moist-buoyancy rule): add a
   moist probe to `moist_buoyancy_probes.py` (vapour and condensate legs,
   zero moisture bitwise the dry configuration) and list it under the
   entry's `moist`, one per conservation-probe variant. It must pass; a new
   core cannot enter `MOIST_PENDING`. A shallow-water or ocean core instead
   carries `moist_exempt` (a frozen, code-owner-reviewed list).
5. Atmosphere: wire the core into `run_atmosphere_test_matrix.py` for its
   grid. Run tier 2, then commit its cases and budgets to the manifest using
   `dycore_gate.build_grid_entry`.
6. Open the PR. Code owners review every gate file.

## Run locally

Tier 1 also runs the moisture and dry-default driver regressions in a fresh
process with two host CPU devices and fp64. Its JUnit report must contain tests
and no skips: changing JAX versions or losing the second device cannot silently
disable this coverage. Local runs retain the tests' version/backend skip policy.
`tests/dycore_gate/test_workflow.py` exercises the configured shell step with
passing, skipped, empty, missing-report and failed-pytest controls. This workflow
code does not enable Actions or change repository settings.

Variant identities read literal constants and expression structure from source
AST, excluding docstrings and annotations. Unavailable, ambiguous or stale
source is refused. Compiled code validates the source against the running
function; bytecode constants never enter the digest. Computed floating values
use eight significant digits at each scalar or array maximum; shape, dtype, integer
values and nonfinite positions/payloads remain distinct. This resolves finite
array changes relative to the field maximum, including uniform rescaling;
tiny elements are resolved against that maximum. Source literals stay exact.
Construction still uses the explicit fp64 precision policy. Identity migrations
require byte-identical raw arrays and unchanged physical configuration before
rebinding; they do not establish conservation or oracle fidelity.

This is a tripwire against accidental change, not a proof; exotic aliasing is not detected.
Unfingerprintable defaults/partial arguments and unsupported plain selector values
retain the `("unfingerprintable", type name)` fallback; properties, slot objects,
dynamic imports and higher-order callable state have no additional attestation.
Round 6 preregistration: compare every probe's raw state arrays on Python 3.11
against 05092a66f0 before rebinding once; all must be byte-identical.
Then require identical identities on 3.11/3.14/Ubuntu and retain the 1e-6 plants.
Pinned fp64 Voronoi levels 3/4 use the production saved-mesh format; level 3 also
feeds ICON's dual builder. The file SHA-256 enters conservation identities.
Fresh-build area differences must be at most 1e-2 of the maximum; mass0 stays 1e-9.
The matrix shim builds every level-5 mesh (icosahedral and ICON rows, any radius or
rotation) from the committed relaxed cell centres `voronoi5_centres.npy`: one ulp on
the seed points moves relaxed centres by 5e-6, but on the committed centres it moves
areas by 3e-13 of the maximum. Any other mesh is refused.

CI installs the workspace as the repository documents
(`docs/user-guide/getting_started.md`): `uv sync --extra dev`, then runs
`.venv/bin/python` (a bare `pip install -e ".[dev]"` cannot resolve the
unpublished workspace members).

```bash
export PYTHONPATH=$PWD:$(ls -d $PWD/packages/*/ | tr '\n' ':') JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -m pytest tests/dycore_gate/ -q                       # tier 1
python scripts/matrix/check_conservation_all.py              # probe table
python -m scripts.matrix.dycore_gate --grid latlon --output /tmp/gate_latlon   # tier 2 (1-3 h)
# first run per grid: it fails with "no frozen identity" until you record it:
python -m scripts.matrix.dycore_gate --grid latlon --validate-only /tmp/gate_latlon --freeze-identity
# record the reviewed analytic/reference errors the same way:
python -m scripts.matrix.dycore_gate --grid latlon --validate-only /tmp/gate_latlon --freeze-reference-errors
# then commit the manifest and re-validate strictly:
python -m scripts.matrix.dycore_gate --grid latlon --validate-only /tmp/gate_latlon
# outputs written without the shim (the committed baselines): add --legacy-output
```

## Runner capacity (NOT verified)

The quick matrix takes 1–3 h per grid on a 16-core workstation. GitHub-hosted
public runners have 4 vCPU, 16 GB and a 6 h job limit. Tier 2 therefore runs on
`vars.DYCORE_GATE_RUNNER`, which defaults to `ubuntu-latest`. Point that
variable at a larger or self-hosted runner before making the tier-2 jobs
required.

## Recommended branch protection (not applied by this change)

On `main`:
- Required status checks: `dycore-gate` and `dycore-gate-matrix-verdict`.
  These depend on the per-grid jobs `dycore-gate-matrix (<grid>)`.
- Require review from Code Owners.
- Include administrators.
- No bypass list.

Make `dycore-gate-matrix-verdict` the required tier-2 check, not the
per-grid jobs: GitHub counts a skipped job as passing. The verdict fails if
the classifier fails, or if tier 2 was needed and any grid did not succeed. The classifier that decides whether a PR's tier 2 runs is the BASE
revision's, never the candidate's, so a PR cannot weaken that rule for itself.

## Threat model and limits

**Scope: honest mistakes.** The gate is built to catch what a careful
contributor can still get wrong:
- a new core that was never registered or probed. Discovery walks the
  whole `legoesm` namespace for classes with a callable `step`;
  `typing.Protocol` contracts and abstract bases are skipped.
- a conservation fixer left on, by default or by wiring;
- a scheme change slipped in under an unchanged label;
- drift, NaNs, or a skipped or shortened matrix case.

**The static scan is a bounded tripwire, not a proof.** The fixer and
identity scan of the step's reachable code is bounded: depth 4, at most 400
functions, project code only. It reads defaults, call sites, closures,
module values and instance switches. Code written to hide a fixer or a
scheme change from it is out of scope.

**Adversarial defense: CODEOWNERS.** Every gate file, the registry, the
freezes, the matrix runner and the adapters are code-owned. A deliberate
evasion must pass that review.

**Known scan gaps** (accepted; a finding that needs one of these is MEDIUM
at most):
- Operations are not hashed. An inverted branch between two existing
  schemes keeps the digest (a policy choice; see Tier 1).
- `_GUARDED_FIXER_CALLS` checks the guard parameter's value and the callee
  name. It does not check that the guarded branch actually encloses the
  exempt call, so hoisting that call out of its `if consv_te` branch is not
  caught. (Open, round-21 finding #2.)
- A config built at a call site is scanned only when it is a project class
  called with literal arguments. Configs built from variables are not
  evaluated.
- Arguments the scan cannot resolve statically (computed values, `*args`,
  `**kwargs`) are not checked.
- Dynamic dispatch through registries, `getattr` strings, or `eval`/`exec`
  is not followed.
- The target-deck family is read from the probe name.
- **Stage-object `self.config` aliasing** (round 26, open). When the walk
  reaches a method through a captured stage object, a call passing
  `config=self.config` is skipped as if it were the model's own config,
  which the probe already scans. That stage's class-level config is then
  neither scanned nor fingerprinted.
  - Proposed fix: skip only the exact config object that `integrate`
    scans and fingerprints (the root model's config, or the explicit
    function-core config), not each receiver's `config`.
  - Rationale: a digest-fidelity refinement beyond the tier-1
    honest-mistake floor.
- **Pre/post binding missing from cached-setting digest keys** (round 26,
  open). Scalar settings cached on receivers are keyed by class and
  attribute name, then sorted. Swapping two instances' settings (pre=3,
  post=5 to pre=5, post=3) therefore keeps the digest.
  - Proposed fix: key each cached setting by its binding path from the
    step (e.g. `step_fn.pre.remap_order`), not by class name.
  - Rationale: a digest-fidelity refinement beyond the tier-1
    honest-mistake floor.

**Residuals** (need a full matrix run, repository settings, or new model
diagnostics; see "Known debt"):
- Repository settings: required checks, CODEOWNERS enforcement, runner
  capacity. GitHub Actions is DISABLED for this repository
  (`GET /repos/climate-federation/legoESM/actions/permissions` ->
  `"enabled": false`, 2026-12-13), so neither tier runs on any PR until an
  admin enables Actions and marks `dycore-gate` and
  `dycore-gate-matrix-verdict` required. Until then the gate is run
  locally with the commands under "Run locally".
- Tier-2 identities and reference errors are frozen from full shim runs on
  one workstation; a fresh freeze is needed whenever a merge changes a
  dycore's matrix output beyond the frozen limits.
- The tier-2 shim records only FV3's hydrostatic switch as a variant.
- Executed-transition counting inside compiled loops.
- Ocean tier 2; the cube NH matrix
  adapter.
- No identity migration path for a replacement solver.

## Known debt (open)

- DECLARED, shallow-water cores: they have no temperature, so the energy that
  hyperdiffusion, divergence damping and upwinding take from the flow leaves the
  budget.  Mass is exact (1e-13).  Energy lost over the probe run, relative: cube
  7.1e-7, spectral 3.9e-7 (Rossby-Haurwitz wave), lat-lon 2.4e-10, MPAS 2.2e-13 (`budgets.json`); the gate
  refuses a gain.
- STRICT moist-buoyancy rule: since #2756 (merged 2026-12-13) the
  spectral, lat-lon and MPAS PE and the spectral and MPAS NH direct probes
  pass and left `MOIST_PENDING`. Still held:
  - FV3 duo (both arms): virtual temperature but no condensate loading
    (its NH arm's zero-moisture parity with the dry arm passes since
    #2756).
  The driver-route holds of the spectral and MPAS PE were removed
  2026-12-22 (MPAS driver parity bounded at measured round-off as detailed
  above; spectral bit-identical on float64-built grids until 2026-12-26, when
  a merge of main changed how the compiler fuses the mass fixer's sum: its
  global-mean ln p_s may differ by round-off, `DRIVER_DRY_ROUNDOFF`; every
  other coefficient must be bitwise).
  An entry may now hold no direct class (`fails: []`) only while it
  holds a driver-route class or a driver-state gap.
- The retired cube shallow-water classes, measured as the cube-ocean
  barotropic core, with fixers off over 20 steps:
  - CDGrid loses 3.2e-7 of its mass;
  - Edge loses 4.3e-8.
  Both have 25 C-D corner metrics stuck at fp32. They are not probed by the
  gate, and are recorded here for the ocean.
- The spectral ocean is probed as an aquaplanet. With land it drifts about 4e-5
  (Gibbs ringing, issue #99), which is above the ceiling.
- FV3 duo probes (`pe_cubed_sphere`, `nh_cubed_sphere`) run `d_con = 0`
  (FV3DuoConfig's default, the driver factory's product). #2748 made the
  matrix's hydrostatic cube rows run FV3's dissipative heating
  (`d_con = 1`, hydrostatic arm only) and report H = te + p_top*Phi_top.
  The probes gate H, the energy a constant-p_top column conserves; FV3's own
  `te0_2d` (what its `consv_te` closes) still moves by the work on the lid. The
  `d_con = 1` deck is gated by tier 2 (cube matrix rows).
  Since 2026-12-26 `conserve_energy=True` (FV3DuoConfig's default; FV3 has
  none, the oracle deck pins it off) closes H to round-off, C36 L32, 12 steps
  of 1920 s: hydrostatic 2.50e-8 -> 2.2e-16, NH 2.64e-8 -> 0. Each column
  ends with its own energy plus what the shared mass fluxes carried in; what
  the wind equations, the damping and the remap lost or made comes back as
  heat in that column (at most 0.014 K, rms 0.0006 K, in the 12 steps). FV3's
  own te0_2d still moves by the work on the lid.
- NH total energy (exact since 2026-12-23), spectral (T21L20) and MPAS
  (ico4L20) DCMIP25 TC1: drift 6.3e-13 / 1.7e-11.  Until 2026-12-26 it was
  3.71e-6 / 3.12e-6, and momentum 1.1e-1 / 8.3e-2 m/s, because the top sponge
  relaxed the horizontal wind and theta' to zero.  The sponge now damps the
  vertical wind only (`sponge_w_only=True`; as MPAS-A, WRF `damp_opt=3`, ICON
  and SAM), in the plane core too, and returns the kinetic energy it takes as
  heat, which those models drop.  It acts once after the RK step, as an exact
  exponential decay whose heat is the kinetic energy that decay took, so the
  column energy closes to round-off at any time step (`tests/core/
  test_sponge.py`); what the spectral core cuts of the heating at its band
  comes back as a uniform warming of the level, and the ground wind, a
  boundary condition, is not damped; in the cores, with 1 m/s of `w` in the sponge, the energy
  lost to it goes from 1.4e-11 to under 1e-14 (relative, 0.2 s;
  `test_sponge_energy.py`).
- Spectral and MPAS NH, balanced 20 m/s wind (deck `flow`, since 2026-12-28).  The
  TC1 start puts a 20 m/s wind on a resting atmosphere whose columns begin in
  balance, so little moves vertically and it HID two leaks: from the balanced
  start the MPAS core made 0.033 W/m2, hour after hour (its global fixer, on in
  production, took that out again as uniform cooling), and the spectral core 14
  J/m2 in its first step and 36 in 2 minutes (vertical sound waves: no heat
  transport at the end levels, an upwind wind transport that makes energy).
  Now heat moves in flux form on the air's own mass flux, the spectral core's
  wind on that flux too, and each cell keeps its total energy budget in flux
  form (`conserve_energy=True`, as ICON's): what the wind equation, damping,
  truncation and time stepping do not pay back becomes heat in that cell.  Both
  close to 2e-16 (MPAS) and 2e-15 (spectral) in 20 steps, with terrain,
  water, sponge and physics too; over 12 h the spectral core drifts by 2e-9
  W/m2.  Part of the returned heat is the reference column's own imbalance on
  the grid, second order in the level spacing (0.1 % of the stratification at 20
  levels).  MPAS-A does none of this; `conserve_energy=False` with
  `energy_fixer=True` is the former uniform heating.  The closure is part of the
  scheme, so `energy_fixer=False` alone does not switch it off.
  - The spectral core keeps each level's total to round-off; within a level the
    heat is cut to the active band, and what `J rho T` moves back into the band is
    misplaced: 2e-9 of the returned heat on flat ground, 4e-5 over a 1 km and 1.5e-2
    over a 4 km mountain (T10, 12 levels, 10 s, with water).
  - The MPAS core's angular momentum return leaves out the torque of physics that
    runs inside its step; until 2026-12-28 it gave part of the surface friction back
    as a uniform rotation (0.7 % of the wind per step at every level in the test).
- Spectral NH: the default split steps the horizontal pressure force in the sound
  loop since main's #3329 (`substep_horizontal_acoustic=True`); held over a stage it
  amplified a resting atmosphere (#2823).  What the new split loses of the axial
  angular momentum comes back as a uniform rotation (`conserve_momentum`, Momentum item below).
- The FESOM adapter has no probe: it needs `fesom_jax`, which is not
  installed (EXEMPT `external_adapter`).
- The gradient through one plane NH step compiles badly on the CPU: XLA's
  instruction fusion pass takes 13 min and 15 GB (main) or over 22 GB (here) on
  the backward slow tendency, at any grid size.  With
  `XLA_FLAGS=--xla_disable_hlo_passes=fusion` it takes 18 s and 1.5 GB.  Barriers
  or rematerialisation around the stages do not help.  Not tried on a GPU.
- The plane NH cores conserve mass to round-off and the exact energy to 3e-15
  (10 s, warm bubble at rest) and 1.4e-12 with wind; the spectral one to 1.5e-10.
  Until 2026-12-26 it was 2.5e-8 / 2.8e-7, and the
  defaults were the all-field sponge (mass 2.9e-6) and a split that steps the
  horizontal acoustic terms at the long step, which is linearly unstable
  (#3060); `substep_horizontal_acoustic=True` is now the default, as in every
  plane driver.
- Momentum: the cube, ICON, MPAS (hydrostatic and non-hydrostatic) and SPEEDY
  cores close axial angular momentum since 2026-12-26, the spectral
  non-hydrostatic core since 2026-12-29: a uniform rotation of
  each step returns what the step lost beyond the mountain torque, and its
  kinetic energy comes out of the heat of the same cells (FV3's `consv_am`
  idea made grid-agnostic; off in the reference decks).  Before, ICON lost
  5.4e-3 m/s in 5 h (its spatial truncation) and SPEEDY 4.0e-3 m/s in 13 h
  (its leapfrog).  Where the lost rotation is returned is a choice: globally
  uniform, not where the truncation lost it.  Each core conserves the momentum of
  its own kinetic energy norm, the one the probes sum: 1.9e-13 to 1.4e-12 m/s in
  fp64 (cube, MPAS).  Lost before the return, per probe run: 1.3e-5 m/s (MPAS
  non-hydrostatic), 2.7e-5 (MPAS hydrostatic, with wind), 2.5e-5 (spectral
  non-hydrostatic, with wind), 8.3e-4 (cube), 2.4e-3 (ICON).  The spectral one
  lost nothing with its old split, which held the horizontal pressure force over a
  stage and so amplified a resting atmosphere (#2823); in the split that replaced
  it the wind turns with the planet at the stage's velocity and the air moves at
  the substeps'.  Its float32 state stores one wind coefficient per level, whose
  last digit is larger than the rotation of a step: each level hands what its
  storage drops to the next one (3.1e-6 to 1.5e-9 m/s in 20 steps); lost is what the
  thin top layer drops, at most 3e-9 m/s a step on 20 levels.  The gate holds these too, with the return switched off
  (`momentum_unreturned_max`, `test_momentum_before_the_return`), so a scheme that
  gets worse cannot hide behind the return.  An atmosphere at rest over a mountain, 30 K warmer than the reference
  profile, gains 1.5e-9 m/s per step from the return; its own truncation drives
  winds of 3e-3 m/s there.
- fp32 heat and salt of the oceans, FIXED 2026-12-27.  Slow mixing warms a thick
  deep layer by less than half the last digit of its temperature in one step:
  `T + dT` dropped that and kept the cooling of the thin layer above.  With `K_v`
  = 1e-4 m2/s and 600 s every core lost 0.16 to 0.26 W/m2 of heat and gained 1e-3
  to 4e-3 psu a year, and deep mixing did not act at all.  An fp32 state now
  carries `T_lo` and `S_lo`, what each rounding dropped, cell by cell
  (`legoesm.ocean.tracer_remainder`); an fp64 state has none.  In a day (160
  steps) E drifts by 1.0e-10 to 1.3e-10 of |E0| (before: 2.2e-5 to 6.7e-4) and salt
  by 8e-15 to 7e-14 (before: 1.1e-10 to 4.8e-6); heat and salt follow the fp64 run, on one device and
  on four.  A state built
  without the slots warns.  Lanes that reproduce another model's tracer step
  (RK3, AB2, leapfrog, SOM, the NEMO vertical solve) still round.
- fp32 energy of the atmospheres, 160 steps, fixers off, measured 2026-12-27.  Mass
  is the noise of the last digit in every core (1e-13 to 3e-8, no trend).  Two cores
  had a trend in energy, both FIXED: ICON 4.4e-6 (0.08 W/m2) to 1.9e-8, by a heat
  formula without bias and the slot `heat_lo` for heat that theta_v and exner cannot
  hold; the cube's non-hydrostatic core 1.7e-7 (1.4 mW/m2) to below 1e-9, by taking
  the starting energy from the stored temperature.  The others: 7e-11 to 1.3e-8, but
  for the two spectral hydrostatic cores, FIXED 2026-12-29: each level rounded its mean
  temperature and its rotation on its own; now each hands what its storage drops to the
  next, from the ground up, and only the top level's rest is lost.  160 steps with wind:

  | core | energy before | after | momentum before | after |
  |---|---|---|---|---|
  | SPEEDY | 3.6e-7 | 1.1e-8 | 2.1e-6 m/s | 7.1e-8 m/s |
  | spectral hydrostatic | 3.2e-7 | 3.4e-8 | 3.4e-6 m/s | 4.0e-7 m/s |

  Their mass still rounds with the one coefficient that holds it (1e-7 and 2e-7).
- fp32 and fp64 on a GPU (RTX 5090 laptop, all 56 runs of the gate, fixers off),
  measured 2026-12-28 against the limits, which come from the CPU.  All fp64 runs
  pass.  In fp32 three numbers of two cores exceed their limit; the limits stay.
  - Hydrostatic MPAS, mass: 4.52e-9 against 4.5e-9.  The drift is -4.5e-9 at step 20
    and 4e-10 at step 160 (CPU: 1.0e-9 and -6.0e-9), the same in every GPU run.
    Storing the surface pressure in fp32 can account for it: 2000 random walks with
    one rounding per cell and step (2562 cells) reach 2.1e-9 in 20 steps (median;
    2.0e-9 rms at step 20, 5.6e-9 at step 160), and 3 % of them exceed 4.5e-9.
    Only a remainder field in the state, as the oceans have for T and S, would
    remove it; at 2e-9 of the air mass it is not carried.
    Measured again 2027-01-01 over 300 steps: largest 7.2e-9, 1.1e-10 at the end;
    the mean change per step (3.6e-13) is zero within its error (3.6e-11).
  - SPEEDY, angular momentum: 2.1e-8 and 7.0e-8 m/s in 20 steps (two compilations of
    one program) against 4.4e-8, and 2.3e-11 against 1.6e-11 from rest; 9.6e-8 after
    160 steps, no trend.  From rest over 300 steps (2027-01-01) the largest stays
    2.3e-11 and the last is 4.5e-12.  Before 2026-12-29, when each level rounded its rotation on
    its own, 1.5e-6 in 20 steps and up to 5.2e-6 in 160.
  The same runs in fp64 drift by at most 2e-16 and 1e-12 m/s: it is fp32 rounding.
  Accepted as rounding noise (2027-01-01): no code change, and these fp32 runs
  still fail their limits on this GPU.
- FV3 duo: two states that differ by 2e-16 can end one step 2e-5 K apart.  Found
  2027-01-01 on the Kessler day (C24, 5 levels, step 182), on the line between two
  nearby states: 64 equal pieces of it differ by 7.6e-10 K after the step, and one
  point jumps by 2.0e-5 K.
  - Cause: FV3's transport order 6, which is the duo deck's.  A cell counts as
    smooth when `3|b0| < |bl - br|`, and a face next to a smooth cell gets the whole
    high-order correction, else none.  Here the measure goes from 1.5e-11 to
    -1.5e-11 and the temperature the face carries moves by 1.0e-3.
  - The NumPy reference (`fv3_native_d_sw.xppm`, tp_core.F90:513) makes the same
    jump, bit for bit.  Order 8 has no such test and no jump on the same states.
  - It conserves: the flux leaves one cell and enters the next.
  - Kept (owner's decision, 2027-01-01): the core follows FV3 duo, so order 6 and its
    test stay as they are.
- Total water in fp32 on a GPU (RTX 5090 laptop, 2026-12-28; moist deck of each
  atmosphere core, no microphysics, no fixer).  The gate steps moist decks in fp64
  only; these runs found a leak the CPU does not have.  A GPU's fp32 division is
  3e-9 too large on average, and two cores divide each layer's tracer mass by the
  layer mass at every step.  `core.precision.divide` has no such bias.
  Relative change per step, mean +- standard error, 640 steps:

  | core | before | after |
  |---|---|---|
  | lat-lon PE, dt 30 s | +1.4e-8 +- 1e-10, every step up | 3e-11 +- 1e-10 |
  | FV3 cube PE, dt 1800 s | +2.5e-8 +- 1e-9 | -1e-10 +- 1e-9 |
  | FV3 cube NH, dt 1800 s | +3.2e-8 +- 2e-9 (320 steps) | 1.4e-9 +- 1e-9 |
  | MPAS PE, 5000 steps | -1.5e-11 +- 5e-11 | unchanged code |
  | spectral PE | -2e-11 +- 5e-11 | unchanged code |
  | SPEEDY | 6e-13 +- 5e-11 | unchanged code |
  | ICON | -8e-11 +- 5e-11 | unchanged code |
  | MPAS NH | 1e-11 +- 3e-11 | unchanged code |
  | spectral NH | 6e-12 +- 3e-10 | unchanged code |
  | plane NH | 5e-11 +- 7e-11 | unchanged code |
  | spectral plane NH | 2e-12 +- 2e-12 | unchanged code |

  In fp64 no core but the spectral ones moves by more than 3e-15 in 160 steps
  (spectral PE 4e-12, spectral plane 3e-11).
- fp32 with `JAX_ENABLE_X64=0`, no double-precision sum anywhere, 40 steps, measured
  2026-12-27 (`run_omip_core2.py --fp32` runs so).  Lat-lon and MPAS oceans: energy
  1.4e-6 (0.06 W/m2) to 1e-11 and salt 9e-9 to 1.4e-14, by taking the change of a layer
  from the change of the sea level instead of from two rounded thicknesses.  ICON 2.4e-8
  after 160 steps; MPAS, lat-lon, plane and hydrostatic cube atmospheres 1e-10 to 7e-9;
  non-hydrostatic cube 4e-8 (1 mW/m2).  NOT conserving in this mode, declared: the cube
  ocean (volume 3e-7, 1.7 W/m2; its constructor warns), SPEEDY and the spectral
  hydrostatic core (mass moves by whole digits of the mean ln p_s, 1e-6 each).  The
  spectral ocean refuses it.
- The column wrappers step their core through its internal operator-split
  implementation plus physics. The lane's own conservation is not probed.
- Ocean total energy: since 2026-12-27 the probes hold the sum of flow, position and
  heat, against the energy of flow and position, |E0| ~3.5e23 J.  It drifts by 2.2e-12 (lat-lon), 1.0e-12 (MPAS), 8.5e-13
  (spectral) and 1.7e-12 (cube) of |E0| in 20 steps of 600 s.  Without the heat the
  same runs show 4.4e-8 (1.6e16 J, 2.5 mW/m2; 5e-11 with `K_v` = 0): the water that the `K_v` = 1e-4
  background diffusion lifts, which the heat pays for.  The start states are 4000 m
  deep since 2026-12-27, as their coordinate, not 5500 m: |E0| fell from 8.4e23 J and
  the same lift was 1.9e-8 of it; the cube's momentum drift, per unit of its smaller
  mass, rose from 2.7e-7 to 3.8e-7 m/s.  Until 2026-12-29 the drift was 1.3e-11 to
  1.6e-11 on all four grids (1 uW/m2): the density change at half the pressure stood for
  its mean over the water above and over the layer, and the layers were taken at their
  resting depth (2 uW/m2 more per metre of sea level).  Now two Gauss points for each
  mean, at the depth the water has; a resting ocean holds its energy to 3e-13.  KE is each core's native norm
  (C-grid C2 mean of squared face velocities, MPAS TRiSK, collocated 0.5|u|^2); the
  dynamic enthalpy is integrated exactly over each moving layer.  The 0.1 m bump's surface energy is 2.9e14 J, 8e-10 of |E0|: the limits of
  fp64 see its loss, those of fp32 (2e-9 in 20 steps) see a loss of a few times it.
- Ocean energy EXCHANGE (`tests/ocean/validation/test_baroclinic_energy_exchange.py`):
  a 3 K wave adjusting for 4 h, budget held against the energy exchanged
  (this closes the adiabatic companion check left open above).  Cube, lat-lon
  and MPAS (with `tracer_advection="tvd"`) close to 0.04-1.2 % of it on a flat
  floor (background vertical diffusion off).  That rest is
  truncation of the exchange (split step, limited transport), not exact
  closure; mass, salt and heat are exact.  Found and fixed 2026-12-26:
  - the start-state builders defaulted to 5500 m whatever the vertical
    coordinate said, so the pressure force and the transport saw different
    layers (20-35 % lost in every core; the probe decks ran like that);
  - the cube's heat and salt were moved by an operator that conserved neither
    (3.5e-6 of the heat in 20 steps, ~50 W/m2); now flux form with the
    free-surface solver's own volumes;
  - lat-lon and MPAS diffused the free surface by default
    (`barotropic_diffusion_alpha=0.01`): water moved against the total
    pressure and CREATED 2 % (36x72) to 7 % (ico3) of the exchanged energy;
    a half-year wind-driven basin at ico4 kept half its sea-surface signal.
    Off by default now; the option stays;
  - constant, Richardson, KPP, enhanced-diffusion mixing and the plume leaked
    heat into the rock below cut bottom cells (0.8 W/m2; plume 1100 W/m2).
  Found and fixed 2026-12-27:
  - on plain z* columns shallower than the coordinate the pressure force used
    the coordinate's layer thickness (twice too large at half the depth) and
    had no slope term: energy creation as large as the exchange itself, and
    0.05-0.07 m/s from rest in 4 h over a 1200-2800 m floor, on the cube,
    lat-lon and MPAS oceans.  Now 0.7-1.8 % of a six times smaller exchange
    and 6e-4 m/s.  Cut-cell runs
    are bit-identical, flat floors at the coordinate's depth change by
    round-off;
  - the spectral ocean lacked the slope term, its first-order upwind vertical
    fluxes created 40 % of the exchanged energy (inviscid energy now closes by
    construction: 3e-11 of the exchange on a flat floor, 2e-6 over a 40 %
    slope), and its
    free-surface damping and hyperdiffusion moved water without its heat
    (1 W/m2; now 5e-14 of the content).
- The lat-lon ocean's Coriolis force did net work, FIXED 2026-12-27. The 3-D
  rotation and the barotropic solvers averaged the other component to four points
  and multiplied by f at the face; for random flow that is 1.5 % of the work it
  exchanges, and at the equator the zonal flow was driven with no reaction. A
  resting ocean with an 8 K front across the equator gained 100 times the energy
  it released, independent of the time step (3.9 m/s after 4 days, NaN after 12).
  Both now use equal and opposite pairs (`coriolis_baroclinic_operator` and
  `barotropic_coriolis` = `energy_conserving`, the defaults; work 1e-17, also
  across the tripolar fold and latitude bands): bounded at 0.54 m/s for 20 days.
  What is left is a loss of 6 % of the kinetic energy in 4 days at 1.4 m/s
  (0.6 % at a tenth of that front): the upwind vertical momentum transport,
  which now warms the water (next item).
- Ocean friction is returned as heat, 2026-12-27, in all four oceans: lateral,
  biharmonic and vertical viscosity, bottom drag, the drag and mixing schemes, and
  the part of the vertical momentum transport that upwind adds to centred.  The
  kinetic energy each column loses to them, `-sum h du_friction (u_old + u_new)/2`,
  warms that column evenly (`ocean/frictional_heat.py`); what single precision
  cannot store in the temperature waits in `heat_residual`.  Heat gained over
  energy lost, minus one, after 4 steps: MPAS 3e-8 (drag 3e-6), lat-lon 2e-8 to
  7e-7, cube 1e-8 (drag 3e-6), spectral 5e-7 over whole steps.  Wind, mixing and
  heat close to 2e-9 of the wind's work on MPAS.  The cube's velocity ceiling (off
  by default) gives the momentum it cuts to the slower layers of the column and its
  energy to the heat since 2026-12-29; a column whose depth mean is above the
  ceiling moves at that mean.
- KNOWN, options of the lat-lon ocean that are off by default and leave energy out.
  Change of heat plus mechanical energy of an uneven 48x96 ocean with a 0.5 m/s jet
  over 6 h, which exchanges 5e-2 W/m2 between flow and water
  (`.physics-validator/ocean_polar_filter/optional_settings.py`):

  | setting | W/m2 | the model warns |
  |---|---|---|
  | default (the same without background mixing) | 5.4e-5 | |
  | `momentum_advection="flux_form"` (upwind) | -7.8e-5 | no |
  | `"weno5"`, `"weno7"`, `"weno9"` | 8.0e-5, 8.6e-5, 9.2e-5 | no |
  | `adaptive_implicit_vertadv` | 5.7e-5 | no |
  | the same with `vertical_momentum_scheme="nemo_advective"` | 4.2e-3 | yes |
  | `frictional_heating=False` | 4.1e-3 | no, asked for |
  | `pgf_quadrature="cell_integral"` | -5.9e-3 | yes |
  | `pgf_quadrature="nemo_trapezoid"` | 5.1e-3 | yes |
  | Veros stepper (`veros_faithful_v1`) | 8e-4, of an exchange of 7e-3 | yes |
  | MITgcm stepper (`mitgcm_v1`) | -2.2, all of it heat | yes |

  The NEMO stepper (its UP3 momentum transport included) runs only in NEMO's GYRE
  setup, with layers that do not follow the sea level: 6 h without forcing lose
  9 W/m2 of heat and 8e-2 W/m2 of mechanical energy
  (`.physics-validator/ocean_polar_filter/nemo_gyre_budget.py`).  These steppers
  exist to match the other model step by step and are not for climate runs.  With
  `prescribed_flow` the flow is held by hand and has no energy budget.
- The polar filter of the lat-lon ocean made heat, FIXED 2026-12-29.  `run_omip.py`
  switches it on for the global lat-lon ocean.  It restored the plain mean of each
  row's wet cells, but over an uneven floor or surface the cells of a row hold
  different amounts of water: 3.8 W/m2 of heat made and 1.5e-4 of the salt lost per
  year in the first 8 hours of a 48x96 ocean that starts out of balance (20 minute
  steps).  Since main's #3477 it filters the currents only, so water, heat and salt are
  not touched; in rows too narrow for the explicit lateral mixing the tracers mix along
  the row implicitly, in flux form.  The kinetic energy the filter takes is heat of
  the row: the filter at the end of the step alone changes heat plus mechanical energy
  by 5e-10 W/m2 in the same run (`.physics-validator/ocean_polar_filter/budget.py`).
  What it changes within the step counts as friction, and the implicit mixing pays for
  the water it lifts (`tests/ocean/unit/test_polar_filter_ocean.py`).  Over an uneven floor the filter keeps
  the mean velocity of a row, not its transport, as a drag of the floor would.
  The lat-lon atmosphere's filter
  was conservative already (mass 3e-15, energy 1.5e-13 with waves cut at 120 s).
- The free-surface solvers damp the waves they carry (time filter, off-centring):
  7 % a day of a global wave at 1200 s substepped, 4.5 % implicit, half that at
  600 s.  Returned as heat since 2026-12-27 on lat-lon and MPAS, where it is lost:
  energy plus heat stays within 2e-7 (MPAS) and 3e-6 (lat-lon) over the day, also
  in single precision (1e-6, 3e-6).  The cube solver returned its loss before
  (closes to 1e-3; 40 % a day at C12).  With an open boundary the loss is not
  returned: it cannot be told from energy leaving the domain.
- The cube ocean's forward step turned the sheared flow by an explicit Coriolis
  step, which multiplies its energy by `1 + (f dt)^2`: 0.5 % in 40 minutes at
  600 s.  FIXED 2026-12-27: rotated at the cell centre and centred in time (4e-7).
- The MPAS ocean had the same defect, FIXED 2026-12-27: TRiSK's tangential
  velocity times f at the edge. The same front had 13 times the kinetic energy of
  the potential energy it released after 4 days. The 3-D rotation and both
  barotropic solvers now average f over each edge pair with one pair thickness
  (`coriolis_pair_weights`), and the 3-D rotation is centred on the whole step
  (`centred_coriolis`, 8 passes): 1.14 times, with either solver and with 600 or
  1800 s steps. The excess is stratification mixed by the tracer limiter; with
  centred tracers both cores only lose energy, 1-5 % of the kinetic energy.
  Cost: about 2 ms on a 7-8 ms bare step (122880 edges, 40 levels, laptop GPU).
- Ocean pressure force over an uneven floor (lat-lon, MPAS): the pressure anomaly
  is integrated by the trapezoid rule between the centres of the actual cells and
  the slope term `-g rho' grad(depth)` uses the two-cell mean density, on z* and on
  cut cells (`pgf_quadrature="trapezoid"`, `pgf_scheme="adcroft"`, both defaults).
  Its work equals the potential energy that centred tracer fluxes release to 1e-3
  (before: 0.4-1.3 %) for a wave as deep as the ocean, and a density linear in depth
  is at rest to round-off on cut cells (before: 1e-4 m/s after one minute).  The energy diagnostic counts kinetic
  energy with the thickness that carries the flow; with the cell thickness it read
  20-30 % of false creation over steps.  Over a floor of random steps (half the
  depth, cells down to 0.3 of a layer) with centred tracers the energy stays within
  -7 to +3 % of the kinetic energy for 4 days, the same at half the time step: the
  momentum transport does not conserve energy exactly beside steps.
- FIXED 2026-12-29: that pressure force made energy out of a front near the surface,
  3-4 % of what the front releases on 10 uneven layers (lat-lon and MPAS; the cube
  lost 0.5-1 %, two errors of opposite sign).  The tests above did not see it: their
  wave is as deep as the ocean, and most use a linear density.  Two causes:
  - The force that leaves water at rest over a slope has another column-mean
    pressure than the layers whose energy is counted, and the depth-mean flow works
    on it when it moves the sea level.  Changing the force instead moved water at
    rest (0.15 m/s beside a cut-cell ridge with 700 m layers), so the force stays
    and the column's heat pays for that work (`column_pressure_excess`).  The error
    is second order in the layer thickness, whatever the time step.  With it the work
    on any volumes that two columns exchange is the energy they release, to 1e-12
    over any floor (`tests/ocean/unit/test_column_pressure_excess.py`), taken at the
    resting sea level: 0.02 Pa off where the surface stands 1 m high.
  - The equation of state took the true pressure.  The potential energy of a
    Boussinesq ocean exists only for `rho_0 g` times the depth (Young 2010); the
    0.5-1 % more made 1-2 % of the exchange, in the spectral ocean 0.3 %.

  Left: 1.5e-3 to 1.9e-3 of the release over three hours on the cube, lat-lon and
  MPAS, and 3e-4 to 4.5e-4 in the spectral ocean's tendencies
  (`test_energy_exchange_of_a_front_near_the_surface`,
  `test_spectral_ocean_exchange_with_sea_water`).  Part of it is the density share
  of the surface force: `rho_0 g eta`, not `rho g eta`.  The cube counts the whole
  exchange face by face now (`energy_released_by_volumes`).  Configurations that
  reproduce NEMO, Veros or MITgcm keep their own pressure and are unchanged.
- The time stepping of the cube, lat-lon and MPAS oceans is first order in the
  exchange between potential and kinetic energy: the tracers release it at the new
  velocity, the flow gains it at the mean one.  1.2 to 1.9 % of what a 3 K wave
  exchanges was lost at 600 s, half of that at 300 s.  And the vertical mixing of
  the tracer limiter lifted water at no cost (1.1 %; 17 % with first-order upwind).
  Since 2026-12-27 the first returns as heat and the second is taken from it, per
  column (`potential_energy_of_mixing`).  Left after 4 hours, with the sideways
  blending below: 3e-4 of the exchange on lat-lon and MPAS over a flat floor.  Over a
  floor of 1200-2800 m 2.2e-3 is lost on 8 layers and 5e-4 on 16, whatever the tracer
  scheme and the time step: the slope term of the pressure force that keeps water at
  rest, second order in the layer thickness.  The cube loses 1.8e-3 (floor: 3e-4).
  The exchange itself stays first order in time.
  - FIXED 2026-12-28, water blended SIDEWAYS by the tracer limiter: two waters make a
    denser one, and the potential energy that drops was lost; only the vertical part
    was charged.  Cube, lat-lon and MPAS oceans lost 80 to 99 % of it, now 0.1 to
    0.5 % (`test_water_blended_by_the_advection_scheme_pays_for_its_density`).  In
    grid-scale noise (0.05 m/s, 0.5 K, 0.1 psu) the MPAS ocean lost 7e-5 W/m2.
  - What is left in that noise swings by up to 3e15 J (6 J/m2) on three layers.  The
    lat-lon ocean has no trend (1.7e14 J after 8 days).  The MPAS ocean drifts by
    1.2e-5 W/m2 (8.6e-6 since the fix of 2026-12-29 above, over four days), fading to 4e-6 after 12 days, on layers of 16, 167 and 317 m;
    2.4e-6 on three even layers, below 2e-7 on 6 and 12, and none with a linear
    density: a truncation error of thick layers with a nonlinear density.  The swing
    turns its sign with a depth-mean flow and does not depend on the time step.
    Hypothesis, not proven: the density share of the surface force, which the model
    and its energy both leave out.  `test_energy_of_a_noisy_ocean_has_no_trend`
    bounds the trend over four days to 2e-5 W/m2.
  - Heat alone is not conserved by an ocean step (friction warms it, mixing cools
    it); the budget of a data assimilation window counts energy (`ocean_inventory`).
- Vertical mixing of heat and salt (`K_v`, KPP, TKE, convection) lifts water, and
  convection drops it.  Since 2026-12-27 that energy is taken from, or given to, the
  column's heat, and the heat capacity counts the expansion of the warmed column
  (`column_heat_capacity`, 1e-3 of the energy at 4 km).  Mixing in water at rest
  closes to 7e-8 (1e-12 spectral).
- Lateral mixing changes potential energy too: eddies flatten fronts, and any
  exchange along levels that follow the floor, or between waters of different
  expansion, lifts or lowers water.  Since 2026-12-27 each column pays the lift of
  its own water for the whole exchange, on all four ocean cores: `K_h`, `K_bih`, the
  cube's lateral schemes, GM/Redi (`nemo_iso_lap` included) and mixed-layer eddies
  close to 6e-5 of the energy over two steps, over flat and sloping floors.  Not
  returned: GM or MLE transports that are added to the tracer advection (the model
  warns), and the part of the lift that the spectral truncation drops: 1e-7 of it over a
  smooth floor, 6e-4 and 1e-2 over grid-scale noise of 20 and 50 % (1e-8 W/m2 at
  1000 m2/s; heat itself is kept to round-off).
- KNOWN, spectral ocean over a floor it does not resolve: products with the layer
  thickness lose their truncated part, so pressure work and the water it lifts
  differ by 0.5 to 1 % (3e-6 and 1.4e-5 W/m2 over the same noise at T21).  A floor
  limited to half the truncation closes to 1e-12, with 50 % noise too.  No start
  state of the package sets another one (they are flat); a state built by hand must
  limit its `H_bathy_hat` itself.
- FIXED 2026-12-27, lateral mixing leaked heat and salt.  Every scheme now exchanges
  layer contents through one flux per face (`content_diffusion_3d`,
  `content_divergence_cgrid`; the thinner side's thickness), closed at coasts and
  rock; test limit 1e-13 of the gross exchange.  Before: 46 W/m2 global mean in the
  lat-lon GM/Redi over a random 2000-4000 m floor on z*, 0.3 W/m2 on cut cells;
  0.6 W/m2 across the coast in the cube's `harmonic`, `biharmonic` and `gm_redi`;
  0.05 W/m2 in the MPAS `K_h` on cut cells and 57-67 % of the exchange in the
  lat-lon `K_h` / `K_bih` there (both 0 by default); 1 % of the exchange in the
  lat-lon `nemo_iso_lap` there.  On even layers the fluxes are
  the old ones to round-off, except at the cube's panel seams.  The cube's `harmonic`
  differences the two cells of a face since: averaged gradients made new extremes on
  uneven layers.  Its time-step limit is `K_h dt / dx^2 < 1/4`.
- FIXED 2026-12-27, cut cells: the lat-lon and cube GM/Redi and the cube's
  `biharmonic` read the temperature and salinity stored inside rock.  Nothing leaked,
  but 5 K more in the rock changed the exchange by its own size (`centered`, cube) or
  0.4 % (`triads`, the default).  The deepest water of the column fills the rock now,
  as on MPAS.
- KNOWN, declared: the lat-lon, MPAS and cube oceans evaluate the baroclinic
  pressure and the levels' slope at the resting sea level, and the free surface feels
  `rho_0`.  The force `-g rho'/rho_0 grad(eta)` of surface water that is not `rho_0`
  is absent, so that share of the surface energy exchange (0.2 % for water of
  35 psu at 0 degC) is missing in the full potential energy.  The energy with the
  levels at their resting height is the one the scheme keeps (1.6e-6 in 24 hours).  It returns with the
  wave: 2.5e14 J, 0.5 J/m2, in a 0.5 m global wave that turned 1.2e17 J into motion.
- The MPAS barotropic substep turned the flow by Heun's method, which adds
  `(f dt)^4 / 4` of the depth-mean kinetic energy per substep (4e-10 measured at
  60 s).  FIXED 2026-12-27: off-centred by `(f dt)^2 / 8`, it adds none and loses
  2e-10 (`coriolis_predictor_corrector`; same cost and stencil).
- The spectral ocean's free-surface damping, which its unsplit RK3 needs beyond
  T21 at 3600 s, takes 2.3 % of the energy a 2 K wave exchanges in 10 days, as heat.
  Without it and without friction the stepped budget closes to 4e-5 over 24 steps
  of 600 s.
- Start states over an uneven floor (all grids) and observed start / restoring
  fields on z*: temperature is taken at the cells' real depth since 2026-12-27.  The
  profile of the reference levels on squeezed columns is a tilted ocean, which the
  old pressure force, blind to the levels' slope, held at rest.  Water linear in
  depth now rests over a 3000 m step to 6e-19 m/s2 (7e-6 m/s after a day); an
  exponential profile on five levels leaves 0.17 m/s there of truncation error,
  6e-3 m/s over a smooth floor.
- The matrix baselines did not stamp a commit SHA.
- Tier-2 identities were first frozen from full shim runs of the four GCM
  grids (2026-12-01, efea1ade4d).  Reference errors are frozen for all five
  grids from full shim runs on the merged tree (2026-12-13); strict
  re-validation passes on every grid (speedy 3, spectral 26, lat-lon 23,
  icosahedral 26, cubed-sphere 26 cases).
- DCMIP TC3 (`nonhydrostatic/dcmip_tc3/height`) "energy" is the matrix's
  proxy, the unweighted domain-mean theta' (not a conserved quantity).
  #2756 coupled the squall line's moisture into the EOS / PGF / buoyancy
  and the proxy's max relative drift grew; re-frozen 2026-12-13 by the
  legacy rule.  Spectral 1.0358 -> 2.5436 (limit 1.3 -> 3.2), icosahedral
  1.2041 -> 3.0643 (1.6 -> 3.9); the pre-#2756 tree reproduces the old
  values exactly, and the head tree with the core's water slots made
  passive gives 1.0362 / 1.2048.
- Icosahedral DCMIP TC1 (`nonhydrostatic/dcmip_tc1/height`), re-frozen
  2026-12-23 by the legacy rule after main #3040: the default-on energy
  fixer returns the sponge and del-4 dissipation as uniform heating (mean
  theta' rises; with only the fixer off it is back at 3.2e-5).  Mean rho'
  jumps at #3040 too and stays there with the fixer off (0.1% change), so
  it is not the heating; the flux-form theta transport is the likely cause
  but no transport-only revert isolates it.  The anchored mass fixer holds
  the true dry mass to 8e-16 (a corrected, not an uncorrected, figure).  Energy proxy (mean theta', abs)
  3.35e-5 -> 6.777e-4 (limit 4.2e-5 -> 8.5e-4, floor 3.39e-4); mass proxy
  (mean rho', abs) 2.77e-10 -> 6.284e-10 (3.5e-10 -> 7.9e-10, floor
  3.14e-10).  Measured in the gate CI run on 33ca35548c.
- Icosahedral DCMIP TC2: with #3040's default-on energy fixer the dry
  total energy closed to ~4e-10, below the evolution floor (the fixer
  closes the budget the row gates).  The row now runs the MPAS NH core
  ENERGY-fixer-off (`energy_fixer=False`; codex vote over a closure
  bound).  The anchored MASS fixer stays on, as in every matrix MPAS NH
  row: with it off as well the total-energy series is identical at the
  CSV's precision (13 digits) and the drift is the same, so it does not
  move the reading.  The exact dry
  total energy is re-frozen on the energy-fixer-off run:
  1.589e-6 -> 1.2479e-6 rel (max 1.25 x = 1.56e-6, floor 6.24e-7;
  2026-12-23, fp64 CPU).  The mean-theta' detector and the mass proxy,
  the snapshot checks and reference errors pass unchanged.
- Icosahedral DCMIP TC3, re-frozen 2026-12-23 by the legacy rule from
  measured runs (fp64 CPU, the gate's own TC3 row): the mass proxy (mean
  rho', rel) is consistent with round-off: on the SAME MPAS code the gate
  CI and the energy-fixer-off run give 2.1384048547e-12 and the local head
  run 1.0692024274e-12 (an absolute drift of ~9e-17 on x0 = 8.4e-5; the
  old frozen value was the 1.07e-12 reading), and pre-#3040 gives
  2.02e-12.  Re-frozen
  on the worst observed, 2.14e-12 (limit 1.4e-12 -> 2.7e-12; no floor:
  below the 1e-10 evolution threshold).  The energy proxy (mean theta',
  rel) DECREASED: head 2.79433 (CI and local agree to 12 digits) vs 3.0715
  energy-fixer-off and 3.0652 pre-#3040, i.e. the default-on energy fixer's
  uniform heating (#3040) offsets part of the squall line's theta' change.
  Limit 3.9 -> 3.5, floor 1.53 -> 1.40.
- Nonhydrostatic rows re-measured 2026-12-26 (fp64 CPU), because the top
  sponge now damps the vertical wind only and returns its energy as heat, and
  the TC3 start is balanced with its water vapour:
  - icosahedral TC2, dry total energy: drift 1.248e-6 -> 3.95e-8.  Since
    2026-12-28 the core closes it cell by cell and the row counts the vertical
    kinetic energy as the scheme does (mean of the half levels' w^2; the square of
    the mean w left 4.5e-10): constant to the 13 digits of the series, limit 1e-12.
    `dcmip2025_gap_flow` joined the table the same day;
  - icosahedral and spectral TC3: the mean theta' drift falls from 2.79 and
    2.54 to 1.4e-3 and 1.1e-3 of its start value;
  - spectral TC1 and TC2 were already stale (main now starts them from a
    terrain-balanced state, so their drifts are relative to a start that is no
    longer zero).  In absolute terms: TC1 mean rho' 3.1e-12 -> 3.2e-12, mean
    theta' 4.0e-5 -> 3.9e-5 K; TC2 mean rho' 3.9e-6 -> 3.5e-6, mean theta'
    2.3e-3 -> 5.6e-3 K, now that of the icosahedral row (5.5e-3 K), where the
    old sponge pulled theta' back to the reference.
- Cube hydrostatic energy column: main #2748 made it H = te +
  p_top*Phi_top (te moved to `total_energy_fv3_te`).  The ten affected
  cases were re-frozen on H (initial te identical to the old baseline);
  nine limits tightened, `rest_state_topo` 2.5e-6 -> 2.8e-6.
- The moisture probe bounds each slot's returned water by retention (RMS
  change), empty slots by a creation bound, and the mass-weighted total water of
  each core by 1e-9 over two fp64 steps (`MOIST_WATER_TOL`; planted gains of 3 %
  at once and of 0.7e-9 a step fail).  It cannot see what only a GPU does in
  fp32: the biased division, 1.4e-8 to 2.5e-8 of the water per step, was found by
  running the gate on a GPU, which no CI runner does.
  `test_divide_has_no_fp32_bias_on_any_device` fails on a GPU without the fix;
  on a CPU it only guards the bits.
- Evolving cases without an analytic
  reference (Held-Suarez, the baroclinic waves, the DCMIP 3-x waves) have
  no spatial error bound; only their conservation, range, schedule and
  evolution are gated.
- Step counts are Python `step` calls. A step traced once inside a
  compiled loop counts once, and a discarded result is invisible to the
  shim. The frozen sample times and the drift floor are a guard, not a
  loop-level proof.
- The factory-product test covers the built-in driver rows. For the public
  `create_dycore` names, it checks only that no registry override shadows a
  built-in name and that each name resolves to a plain class. Plugin
  factories are not exercised.
- The shim records an uninstrumented receiver (a subclass outside the
  discovery roots inheriting a registered `step`) under its own key, which
  the validator rejects as unregistered.
- RESIDUAL: the matrix shim records only the FV3 hydrostatic switch as a
  variant. A changed scheme inside an unchanged class is caught by tier 1's
  config/code digest, but not by tier 2's frozen identity. Closing this
  needs the effective scheme recorded at matrix step entry, and reviewed
  per-case identities from a full run.
- The FV3 duo NH arm has no matrix coverage (it is SKIPped).
- Ocean cores have no tier-2 matrix. The ocean matrix is not gated.
- The spectral-ocean probe is an aquaplanet with the same SSH bump and
  salinity anomaly as the other ocean probes, applied in spectral space.
- `check_conservation_all.py` lost its `--with-fixers` mode, and its probe
  names changed (old row labels such as `sw_spectral_w2` became
  `sw_spectral`). The probes hard-code every fixer off.
- New matrix cases take their budgets from their own first run (the legacy
  rule). A new conservation claim needs a reviewed limit.
- Tier 2 does not attest the stepped state's precision beyond the
  launcher's `JAX_ENABLE_X64=1` and the snapshot dtypes.
- Initial-condition fingerprints are global integrals and field mean/std;
  a spatial permutation that preserves them is not detected.

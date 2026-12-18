# SIM1 pressure-floor energy: design and stop boundary (#2769)

2026-12-18. **DESIGN ONLY — implementation stopped because the recommended
signed reservoir adds prognostic state.** B66 option 1 approves the design
direction, not that state addition. No physics, defaults, tests, or production
configurations are changed. Claude and GLM review this design afterwards,
as specified by the unit brief. This document does not claim their approval.

## Authority and source audit

Brief: `/scratch/b/b381103/issue_logs/campaign_2026-12-14/i2769/unit_brief.md`.
Approved direction: campaign 2026-12-16 `ballots.md`, B66 option 1, unanimous
in `votes.md`. Detail picks below are recorded for the later votes, under the
brief's explicit override; none is silently implemented.

The existing `fix/i2769` worktree was clean and was fast-forwarded from
`f5b5c09167` to fetched `origin/main`,
`32c9d46149a27ff12ff1c08c517919ed9f1c1601`. There were no conflict hunks.
All repository writes for this unit are in `wt-i2769`.

Source-based facts, not new measurements:

- `packages/core/legoesm/core/fv3_nh_core.py:170-319`: SIM1 first computes
  velocity and interface pressure perturbations, then reconstructs thickness
  using `max(p_fac*pm, p1+pm)`. The bottom-up recurrence carries **unfloored**
  `p1`; substituting the limited pressure in that carry changes other layers.
- The C-stage caller at `fv3_nh_core.py:416-429` discards the solved velocity
  and returns scratch geopotential/pressure. The D-stage caller at
  `:526-561` commits velocity, thickness, and reconstructed height. They are
  not two independent physical columns whose energy changes can be added.
- Actual integration call sites are `fv3_cgrid_phase_3d.py:800` and
  `fv3_dsw_tail_3d.py:1249` (and their batched paths). The JAX callers refuse
  `a_imp <= 0.999`, so their supported dispatch reaches SIM1.
- Local reference is
  `/scratch/b/b381103/fv3_zenodo_8327578/src/atmos_cubed_sphere-symmetryclean/model/`.
  `nh_utils.F90:1293-1319` shows the same operation order;
  `:390-401` and `nh_core.F90:138-154` dispatch to SIM1 for `a_imp=1`.
  These are source inspections, not a new binary/preprocessor validation.
- Reuse already exists: `fv3_dynamics.py:282-322` provides the dry NH energy
  integral including lid work. `:1064-1119` provides a deferred global thermal
  fixer. Neither is a persistent signed reservoir. The global fixer is gated
  by existing opt-ins; changing those defaults is outside this unit.

Searches before design: `rg -n 'floor|def sim1|return'` on `fv3_nh_core.py`,
`rg -n 'riem_solver3|riem_solver_c'` on core FV3 modules, and
`rg -n 'energy|reservoir|consv_te'` on the dynamics modules and FV3 tests.
The existing census and NH energy tests should be extended, not duplicated.
The older issue's moist-floor measurements are not a certification of this
dry source revision. No fresh binding census or energy measurement was run.

## Budget and sign

Layer index increases downward; z is positive upward, `dz < 0`, and
`dm = delp/g > 0`. In SIM1, `pt2` is dry potential temperature in the
oracle's pressure-power convention, not temperature in kelvin. Write it as
theta below. The dry EOS used by this solver is

```
p = (-dm * R * theta / dz) ** (1/(1-kappa))
T = theta * p**kappa
dz(p) = -dm * R * theta * p**(kappa-1)
cv = R * (1-kappa)/kappa
```

All constants must be supplied from the existing FV3/run constants; no new
literal constants or independent moist EOS are proposed.

For fixed terrain, top pressure, mass, theta, and solved winds, let U be the
unlimited reconstruction at `p_U = p1+pm`, and L the actual reconstruction
at `p_L = max(p_fac*pm, p_U)`. This comparison is defined only for strictly
positive p_U in every layer. Rebuild the **entire** column for both states:
a thickness change raises or lowers all interfaces above that layer.

Use the existing lid-inclusive budget, expressed per unit horizontal area:

```
H = sum_k dm_k * (cv*T_k + Phi_mid,k + K_horizontal,k + w_k**2/2)
    + ptop * Phi_top/g                                  [J/m2]
W_floor = H_L - H_U                                     [J/m2]
R_new = R_old - W_floor                                 [J/m2]
(H_L + R_new) - (H_U + R_old) = 0
```

Phi is geopotential [J/kg]. The lid term follows
`total_energy_2d_nonhydrostatic_jax`; its returned delp-weighted quantity
must be divided by g before adding this reservoir. For a global budget,
multiply H and R by the same cell areas. Kinetic terms cancel in the local
projection but must remain in integration budgets.

Positive W_floor means the resolved atmosphere **gains** energy: subtract
that value from R. Negative W_floor means it loses energy: add its magnitude
to R. Never replace W_floor by an absolute value or retain only dissipation.
The creation of internal energy and the reduction of gravitational energy
can oppose one another; the sign cannot be inferred from thickness alone.
These are algebraic signs, not measured error estimates.

## Recommended routing and feasibility

PICK: retain the existing limited mechanical and thermodynamic state and
route the signed projection work into a massless column reservoir R. It
has no EOS, momentum, or water content. In particular, do not add it to
temperature while holding the floor pressure and thickness fixed: those
already fix theta through the EOS. Do not call it physical thermal energy.
A negative R explicitly records unresolved numerical energy debt; it is not
an unlimited physical heat source or evidence of physically closed dynamics.
Report resolved H, R, H+R, and accumulated absolute work separately.

This recommendation **requires a new prognostic field**, including restart,
segment/pytree, horizontal transport, distributed ownership, and diagnostic
contracts. A counter reset each step, a callback accumulator, or a discarded
extra return does not conserve accumulated energy. The field's eventual
transport and any conversion back to heat need a separate approved design;
neither is chosen or implemented here.

The alternative thermal payment has the exact fixed-geometry response
`sum(dm*cv*dT) = -W_floor`. Energy removal is feasible only while every
updated temperature remains physically admissible. Clipping a negative
temperature loses the unpaid remainder; borrowing from another column is
an additional exchange requiring a matching debit. A thermal correction
also changes EOS pressure and must recheck the floor. A coupled theta/dz
solve can preserve a selected limited pressure, but changes the solver's
geometry and pressure-work response and requires its own feasibility proof.
It is a real alternative, not proved impossible by this document.

The reservoir option avoids thermal overdraft because no heat is removed.
Its signed debt remains explicit even when the column cannot pay; it does
not assert that such a column is a healthy physical solution.

There is a second, independent design limit: if any p_U <= 0, the unlimited
EOS reconstruction is undefined. **A reservoir does not repair that missing
reference.** Do not evaluate its logarithm in a masked JAX branch or invent
an epsilon-pressure baseline. PICK: treat that state as outside this
projection definition, requiring transactional rejection/retry without
committing the candidate. A conservative stage-work discretization would
be another possible design. Rejection/retry changes accepted behavior and
is only a proposed choice here; no runtime guard has been introduced.

## Alternatives and integration boundaries

| Alternative | Benefit | Limitation / disposition |
| --- | --- | --- |
| Local signed reservoir (recommended) | Preserves current limited EOS, mass and momentum; handles either work sign without thermal overdraft | New state and unresolved debt; stop for authorization |
| Local thermal payment | Uses existing thermal prognostic; no persistent numerical debt if feasible | Must solve EOS/floor coupling, enforce feasibility, and account for unpaid work |
| Existing global energy fixer | Reuses the existing budget and reduction | Repairs the whole step rather than identifying floor work; existing default/opt-in changes require a stop; can hide local debt |
| Remove floor or retain diagnostics alone | Simple oracle comparison / observation | Invalid pressures or known unresolved energy defect; does not satisfy B66 option 1 |

The reservoir must be charged at an accepted physical state transition,
not once per census call. A C-stage predictor is scratch; adding its
diagnostic jump to a D-stage ledger would double-count an uncommitted state.
For D-stage projection use the same solved winds in U and L. C-stage floor
effects on later winds are **not** covered by that local identity; end-to-end
pressure-work accounting must establish their contribution separately before
claiming a complete solver energy correction. Do not attribute ordinary
unlimited-SIM1 drift to W_floor by subtracting the whole pre/post-step energy.

The global fixer must eventually target H+R, otherwise it may restore the
same energy already debited to R. No existing fixer default is changed in
this unit. Hydrostatic runs must not acquire a meaningless reservoir update.

## Gradients and inactive behavior

For strictly positive p_U away from an existing hard-floor crossing, both
reconstructions and W_floor are differentiable algebraic functions of traced
inputs. Retain all derivatives, including the derivative of R; no
`stop_gradient`, host callback, Python branch on traced values, or mutable
side ledger. Existing dry hard-floor kinks are not made smooth by this
proposal, and finite one-sided derivatives do not certify smoothness there.
Any smooth-floor path must retain its approved smoothing policy; no width or
default changes are authorized here.

When no pressure is changed, return the original solver results and the
original R unchanged, rather than recomputing a nominally equivalent state
or subtracting two large equal energies. A future implementation needs a
pure JAX conditional with safe operands, and bitwise tests of the complete
returned state. For a smooth limiter the accounting trigger is actual
pressure modification, not only the hard inequality p_U < p_fac*pm.

## Acceptance plan after state/design approval (not executed)

1. Extend the existing SIM1 fixture/census tests with actual binding columns
   of each W_floor sign, verified positive unlimited pressures, nonzero work,
   and independent EOS/height reconstruction. Use fp64 round-off envelopes
   derived from operation count and absolute summands, not a relaxed relative
   tolerance on a cancelling residual. Report all budget terms in J/m2.
2. With the floor bound, assert local H+R closure, accumulated closure over
   several steps, unchanged delp and all momentum components relative to the
   limited baseline, and unchanged limited EOS. A mutant omitting the debit
   and another reversing its sign must fail **the same** closure tests for
   both gain and loss; print the nonzero baseline work.
3. Check eager/JIT parity and finite, nonzero AD through work and R on both
   binding sides, with finite-difference checks away from kinks. Test no
   binding as bit-identical state and reservoir. Exercise thermal-overdraft
   and nonpositive-reference proposals without accepting a corrupted state.
4. Exercise both integration paths, batched and sequential face execution,
   through `tests/grids/test_fv3_cgrid_phase_3d.py`,
   `test_fv3_dsw_tail_3d.py`, `test_fv3_dynamics.py`, and
   `tests/atmosphere/hydrostatic/unit/test_fv3_duo_dynamics.py`; extend
   `tests/grids/test_fv3_nh_consv_te.py` for coexistence with the global fixer.
   Include restart/segment retention and C-stage accounting controls.
5. Run required CI ratchets and F821/F401 on touched Python files. Use
   `sbatch -A bb1596 -p compute`, CPU JAX/fp64, disjoint core pinning, and the
   required Spack OpenMPI library path. No GPU is needed for these checks.

No numerical acceptance verdict, measured budget numbers, new tests, or
revert-control results exist for this design-only unit. There are no edited
Python functions to lint or integration-test. There is no numerical figure
because no experiment was performed. The brief's state-addition stop is the
scope gate; implementation, compute, and dual review remain unperformed.

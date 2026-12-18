# July MPAS thermal runaway: investigated, open

## Approved disposition

Issue [#1354](https://github.com/climate-federation/legoESM/issues/1354)
remains **investigated/open**, with diagnosis deferred. No July-configuration
rerun is authorized and no closure is supported by the different-configuration
five-year chain. This implements B18 option 3, approved by the owner on
2026-12-16 (Codex 3 / Claude 3 / GLM 2; majority 3).

This supersedes PR #2909's pending question and recommendation to close.
The PR body is not edited here: this work unit prohibits pushes and GitHub
comments. A later authorized publication should replace that question with
this disposition, rather than asking the already-decided question again.

## Evidence boundary

The [December report](https://github.com/climate-federation/legoESM/issues/1354#issuecomment-7704563104)
describes one main-based chain with additional branches. Its completed daily
diagnostics establish stability only for that configuration and sampling.
They do not identify the July mechanism, establish sub-day stability, or
show that the original configuration is fixed on current code.

| Setting | July runaway | December chain |
|---|---|---|
| Vertical grid | L30 sigma | CAM L32 hybrid |
| Convection | Bechtold | Zhang–McFarlane |
| Turbulence | Louis | CLUBB |
| Timestep | 75 s | 225 s |

Multiple settings and code versions differ; no individual change is credited
with curing the runaway. The July control and twin are historical context,
not an otherwise identical baseline. Any future reproduction needs separate
authorization and a committed preregistration before launch.

## PR review disposition

The [2026-12-14 review](https://github.com/climate-federation/legoESM/pull/2909#issuecomment-7702753739)
identified the following tooling defects, addressed in the status plotter:

- **Missing provenance:** stdout and PNG Description now contain plotting-code
  SHA/dirty state, resolved input paths and SHA256 hashes, effective arguments,
  and July reference URLs. The visible footer identifies plotting code. It
  does not claim to reconstruct simulation-code provenance from daily lines.
- **Assumed configuration:** the default label is neutral. Explicit labels
  are marked user-supplied and unverified, never inferred from logs.
- **Missing expected coverage:** both inclusive endpoints must be declared.
  Missing logs, wrong endpoints, gaps, and repeated days are fatal.
- **Incorrect mean label:** the serial MPAS driver computes `sum(T*dp)/sum(dp)`
  with equal cell weights (`model_driver.py`, serial diagnostic block), so
  the axis now names dp weighting and equal cell weights.
- **Pressure NaN hidden:** raw Day lines must also carry a finite pressure.
  Malformed/non-finite day counters cannot disappear from the raw-line count.

The documented module invocation is:

```bash
python -m scripts.plot.plot_mpas_thermal_runaway_status YEAR1 LINKS OUT.png \
  --expected-start-day 1 --expected-end-day 1825
```

Budget/closure: not applicable. This changes log validation, labeling, and
provenance only; no mass, energy, momentum, state updates, production defaults,
AD, JIT, or pytree behavior is changed. No new integration is launched.

Detail choices are recorded in the unit's external `choices.md` for the
subsequent Claude + GLM review required by the lead brief. Those reviews are
pending; this document does not claim approval or scientific closure.

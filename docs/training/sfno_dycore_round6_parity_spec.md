# Round 6 CPU/GPU parity specification — SPEC ONLY, NO LAUNCH

This is the requested future parity experiment, not authorization to run it.
Independent Claude + GLM review and the existing pilot HOLDs remain required.
No generation, training, benchmark or medium-model launch is requested.

## Matched inputs and execution

Reuse the two exact native initial states selected by the completed round-6
C192 closure audit, including complete state/grid/coordinate/configuration
hashes. If closure has not completed, these identities remain UNMEASURED;
do not substitute a C12 synthetic state as C192 evidence. Physics stays off.
Resolve every FV3DuoConfig field from the production generation settings
`c192_l64_3h_heat_exact/settings.json`, with the current-main merge SHA and
output-only audit switches recorded separately. Record the complete resolved
configuration, not just the settings subset. Both devices use the same source,
software versions, explicit precision policy and native storage dtype, the
same 64-level table, face ordering, initial bytes and time step of 150 s.
Run CPU and ONE GPU separately from the identical pinned checkpoint, never
advance one device's result to initialize the other. All execution via SLURM.
Record CPU model/core/thread settings, GPU model/driver, JAX/jaxlib/XLA flags,
actual device placement, compilation/runtime receipts and floating leaf dtypes.

## Measurements

Save every native prognostic and passenger tracer after one step (150 s) and
at each step of a proposed four-step short rollout (600 s). Four steps is a
Codex detail proposal awaiting Claude + GLM votes; no rollout is launched here.
Compare matched-time arrays in their original staggering, interior and halos
separately, using the existing package operators for physical diagnostics.
Report maximum absolute difference, location and signed value on both devices,
area/mass-weighted RMS difference and each field's scale, units and dtype.
Include delp, pt, u, v, w, delz, q and pressure/NH carries; no rounded-log or
independent-max comparison. Refuse nonfinite or missing records. The CPU
reference is the actual production CPU path, not a second GPU result.

Reuse round-6 native mass/energy/lid-pV/AAM and per-process diagnostics without
re-deriving them. Compare endpoint changes and accumulated source/sink terms,
including heat actually applied, removed KE and transport-filter loss. Compare
the measured dycore energy increment; do not require it to be physically zero
or impose zero drift in an emulator projection while its origin is unresolved.
Native closure and device parity are separate questions.

First compare fp64 CPU with fp64 GPU, with explicit fp64 policies on both.
Repeat fp32 CPU with fp32 GPU only after source/default and resolved-policy
review, using one identical fp32 initial checkpoint. Export fp32-vs-fp64
within-device differences separately; this is not CPU/GPU parity. Do not mix
stored-fp32 targets with a native-fp64 reference and call the difference device
noise. No fresh ERA5 extraction, temperature-shift experiment or pair archive.

## Controls, figures and acceptance

Require all floating state/grid leaves to have the intended dtype and prove
the gate rejects one wrong-dtype leaf. Exact input/config/time/hash equality
must reject a nonzero mutation. A planted nonzero prognostic perturbation
(e.g. one interior delp cell) must change the reported array and mass metrics;
a wind perturbation must change KE/AAM. The disabled heat-return control must
fail the same application gate used in the audit. Retain every failed control.

Export exact CSV/JSON and Okabe–Ito PNG/PDF profiles/time series with run,
resolution, native levels, precision, sample count, matched time and units.
Pre-register the numerical parity bounds after reviewing the completed CPU
closure scales and before executing either device. No threshold is adopted
in this spec, and no provisional CPU/GPU agreement is claimed. Independent
Claude + GLM must approve the input pins, four-step proposal, reduction/scale
choices and explicit thresholds before any GPU submission. Preserve raw
arrays and complete provenance so a reviewer can recompute every metric.

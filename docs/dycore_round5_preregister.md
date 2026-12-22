# Round 5 gate portability preregistration

Scope: PR 2750, starting 05092a66f0; no production mesh/dycore changes.
Artifacts: /scratch/b/b381103/issue_logs/campaign_2026-12-14/i2750/round5/.
All numerical runs use exclusive Slurm compute jobs, supplied env.sh and setpp.

Before edits, record every config digest input, function fingerprint and raw
array passed to canonicalisation on Python 3.11 and 3.14. Confirm portability
only if new identities agree, existing selector plants fire, unavailable source
raises, and raw arrays before/after are byte-identical on the same environment.
Try available Ubuntu container runtime, otherwise disable CPU features and cap
XLA ISA / select generic OpenBLAS. Record exact differing records, not just hash.
CI has ProbeResult lines but no raw records: attribution to CI remains unproved
unless the imitated environment reproduces its totals / identity.

Source literals exclude docstrings and annotations, include nested bodies and
selectors. Floating canonicalisation must survive representative ulp perturbation
and detect a 1e-6 relative change (including uniform scaling); integers remain
exact. No drift limit may increase. Rebind once after raw-array comparison.

For mesh diagnosis compare fresh builds across environments: connectivity,
coordinates, areas, thresholds and initial totals. Do not edit mesh production
code or widen identity tolerance. Report evidence and options, with unresolved
cause explicitly marked if imitation does not reproduce CI.

MPAS PE driver route: author Codex votes with supplied Claude + GLM for a
field-specific 10x largest measured round-off bound; direct and other routes
remain bitwise. Check bounds on both machines where available; over-bound,
new-field, nonfinite and other-route plants must fail.

Lat-lon PE: Codex votes A with supplied Claude A + GLM A: reuse matrix lid-work
function, accumulate at probe dt, subtract work from energy. Limit is 1.25x
measured max residual at dt=30 s, below existing limit. Half and wrong-sign work
must exceed it. All new tests must be observed failing with fix reverted after
commit, and restored. Both full gate suites must report exact summaries and
all failures, including owner-held/out-of-scope failures.

Additional mesh discrimination (registered before execution): the polygon
centroid is a fan from vertex zero, using each triangle's normalized vertex
mean. Test whether changing ONLY the cyclic starting index of the SAME region
changes the centroid / 50-iteration mesh. Fresh levels 3 and 4, cyclic shifts
0, 1, 2 without orientation reversal. Shift zero must be byte-identical to
unhooked production. A nonzero geometric/initial-total change under shift 1 or
2 confirms start-index dependence; identical outputs refute it. Reuse actual
probe constructors and initial diagnostics for sw_mpas, ocean_mpas, nh_icon.
This diagnoses a mechanism, not CI attribution: matching CI's region ordering
or raw geometry is needed to claim that specific cause. No production mesh
edit, new tolerance or new accepted initial totals. Votes requested from
Claude and GLM; execute only after majority.

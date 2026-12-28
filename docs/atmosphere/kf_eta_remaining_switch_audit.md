# KF-Eta: decisions still hard at the smooth default (#2280)

Applies to the opt-in `wrf_kfeta` variant with its default positive widths;
the production variant remains `smooth`. Retained width-zero oracle arms and
integer diagnostics alone are excluded. All rows depend on traced state.

| IDs / seam | Still-hard operation | Status / planned step |
|---|---|---|
| C-KCHECK, B2 | Candidate spacing, first deep success and shallow re-pass | Step 8, designed |
| C-KPBL, A2 | Mixed-layer top, averaging, extraction and insufficient-depth return | Step 8: A2 designed; C-KPBL as further members |
| C-KLCL, A3 | First LCL index, ascent start, masks and flux gathers; lid return | Step 8: A3 designed; C-KLCL as further members; value interpolation already smooth |
| C-L5 | LLFC half-pressure candidate bound | Step 8; L5 wind gather already smooth |
| A1 | Candidate temperature trigger | Step 8, designed |
| A4, B1 | Cloud extent rejection, deep/shallow regime and its readers | Step 8, designed; top/LET weights already smooth |
| A0 | Fired-column fills, divisor and NaN routing | Step 8: wrapper/assembly; error routing remains fail-loud |
| A6 | Overflow, bottom negative vapour and top mass-balance validation | Validation debt; preserve fail-loud behaviour |
| B3, C-LTOP, C-LET, C-LFS | Residual hard LCL-dependent masks/gathers around weighted plume/downdraft | Step 8: coupled assembly; physical top/base/acceptance already weighted |
| A5, B4 | Residual deep/zero/support predicates around weighted closure | Review with closure/assembly; convergence arms already weighted |
| D7f | Exact PROF5 endpoint overrides (a 2e-11 jump) | Open: only reached where the clipped mixing fraction is constant, so no gradient is lost |
| D7k | Positive-precipitation FRC2 support, feedback and wrapper rain | Step 8: shared precipitation assembly |
| E15 | Inflow support mask | Qualified nonbinding near recorded support; universal proof open; fold/cap already smooth |
| D7c | CONDLOAD mean-speed zero guard | Qualified unreachable on supported hard plume; survival-call proof open |
| D7h | Downdraft RH-adjustment predicate | False arm unreachable for positive descent layers; low-RH branch already smooth |
| Wrapper | Positive mass guard, precipitation support/routing, LCL clip/gather, fired cast | Step 8: wrapper seams outside core inventory |

D5 (speed sign) and D6 (3/25 kft splices) are smooth through width fields.
B5/C-ML physical melting, E17/E18/E19 closure clamps and the physical
C-LDB/C-LET/C-LFS/C-LTOP mixtures already have smooth default readers;
their retained hard oracle code does not add a row here.

Step 8 averages complete solutions over the source layers; the design, with its weights,
cost and budgets, is in `kf_eta_candidate_assembly_design.md`.

Trigger 3's humidity perturbation (D2) is C2: the ramp above a relative humidity of 0.75
sets in over a width, never below zero and never above WRF's, and WRF's jump of 0.0026
qmix/(dqs/dT) at 0.95 is blended over the same width.

The wind speeds and the shear are C1 roots of their squares (E11). A layer that the
subsidence left dry (D7i) is raised to the C1 maximum of its vapour and WRF's 1e-9
kg/kg, and the whole column pays for it in proportion to its vapour, as in
`core.conservation.conservative_positive_clip`. WRF charges the two neighbours by the
squares of what they hold; that share has no limit where both are empty, and it can
take more than a neighbour holds. Water is conserved and no level ends negative. Still
hard there is only WRF's abort for negative vapour in the lowest layer (A6).

The closure's whole numbers are smooth: TIMEC in time steps (C-NIC, with its
bounds E12), the subsidence substeps (C-NSTEP, with their limit E16) and the
base level of the closure's re-ascent (C-KLCL2) average the complete solutions of
the two neighbouring counts with one C2 weight. Two diagnostics that no caller
uses stay whole numbers: the reported `nstep`, and the lifetime NCA where the
advective time is shorter than TIMEC (it jumps by one time step, as in WRF).

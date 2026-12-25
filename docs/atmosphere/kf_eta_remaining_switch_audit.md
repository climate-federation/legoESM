# KF-Eta: decisions still hard at the smooth default (#2280)

Applies to the opt-in `wrf_kfeta` variant with its default positive widths;
the production variant remains `smooth`. Retained width-zero oracle arms and
integer diagnostics alone are excluded. All rows depend on traced state.

| IDs / seam | Still-hard operation | Status / planned step |
|---|---|---|
| C-NIC, E12 | Wind-based convective time bounds and whole-number time rounding | Next: blend complete solutions for adjacent counts |
| C-NSTEP, E16 | CFL substep limit, integer substep count and mask shared by six transports | Next: adjacent-count solutions with one shared conservative schedule |
| C-KLCL2 | Adjusted LCL insertion, re-ascent origin and carried borrow donor | Next: blend complete solutions for adjacent origins |
| D7i | Negative-vapour receiver and two-donor borrowing | Open: conservative transfer with the LCL-origin work |
| C-KCHECK, B2 | Candidate spacing, first deep success and shallow re-pass | Step 8: candidate assembly |
| C-KPBL, A2 | Mixed-layer top, averaging, extraction and insufficient-depth return | Step 8: coupled source/extraction representation |
| C-KLCL, A3 | First LCL index, ascent start, masks and flux gathers; lid return | Step 8: coupled LCL assembly; value interpolation already smooth |
| C-L5 | LLFC half-pressure candidate bound | Step 8; L5 wind gather already smooth |
| A1, D2 | Candidate temperature trigger and trigger-3 RH split | Step 8: trigger/candidate assembly |
| A4, B1 | Cloud extent rejection, deep/shallow regime and its readers | Step 8: branch assembly; top/LET weights already smooth |
| A0 | Fired-column fills, divisor and NaN routing | Step 8: wrapper/assembly; error routing remains fail-loud |
| A6 | Overflow, bottom negative vapour and top mass-balance validation | Validation debt; preserve fail-loud behaviour |
| B3, C-LTOP, C-LET, C-LFS | Residual hard LCL-dependent masks/gathers around weighted plume/downdraft | Step 8: coupled assembly; physical top/base/acceptance already weighted |
| A5, B4 | Residual deep/zero/support predicates around weighted closure | Review with closure/assembly; convergence arms already weighted |
| D7f | Exact PROF5 endpoint overrides | Open: local entrainment endpoint debt |
| D7k | Positive-precipitation FRC2 support, feedback and wrapper rain | Step 8: shared precipitation assembly |
| E11 | Zero-wind/vector-shear square roots | Open: local time/efficiency root debt |
| E15 | Inflow support mask | Qualified nonbinding near recorded support; universal proof open; fold/cap already smooth |
| D7c | CONDLOAD mean-speed zero guard | Qualified unreachable on supported hard plume; survival-call proof open |
| D7h | Downdraft RH-adjustment predicate | False arm unreachable for positive descent layers; low-RH branch already smooth |
| Wrapper | Positive mass guard, precipitation support/routing, LCL clip/gather, fired cast | Step 8: wrapper seams outside core inventory |

D5 (speed sign) and D6 (3/25 kft splices) are smooth through width fields.
B5/C-ML physical melting, E17/E18/E19 closure clamps and the physical
C-LDB/C-LET/C-LFS/C-LTOP mixtures already have smooth default readers;
their retained hard oracle code does not add a row here. Whole-number work
remains deferred until the adjacent-complete-solution implementation lands.
